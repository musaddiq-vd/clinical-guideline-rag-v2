"""In-memory cloud ingestion pipeline (Blob -> DI -> OpenAI -> Azure AI Search) and retrieval."""

from __future__ import annotations

import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

try:
    import mlflow
    _HAS_MLFLOW = True
except ImportError:
    mlflow = None
    _HAS_MLFLOW = False

from azure.ai.documentintelligence.models import DocumentContentFormat
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery
from pydantic import BaseModel, Field

from app.config import (
    CloudSettings,
    get_blob_service,
    get_di_client,
    get_openai_client,
    get_search_client,
    get_search_index_client,
    get_settings,
)

_FOOTER_PATTERNS = [
    re.compile(r"DUMMY DOCUMENT\s*[–-]\s*FOR PROOF-OF-CONCEPT USE ONLY.*?(?:\n|$)", re.IGNORECASE),
    re.compile(r"Page\s+\d+\s+of\s+\d+\s*(?:\d{1,2}/\d{1,2}/\d{4})?", re.IGNORECASE),
    re.compile(r"<!--\s*Page(?:Footer|Header|Break).*?-->", re.IGNORECASE | re.DOTALL),
]
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$")
_NUMBERED_SECTION_RE = re.compile(r"^(\d+(?:\.\d+)?\.?\s+[A-Z][^\n]{2,80})$")
_ALLCAPS_SECTION_RE = re.compile(r"^([A-Z][A-Z0-9\s/&(),\-]{3,70}):?\s*$")
_KNOWN_SECTION_RE = re.compile(
    r"^(Performance measures.*|Clinical Indicators.*|Disposition|Follow[- ]?up|Monitoring)\s*:?\s*$",
    re.IGNORECASE,
)
_TABLE_NOTE_RE = re.compile(
    r"^(?:Note:|Notes:|Source:|Legend:|Total\s+score|PRAM\s+total\s+score|Predicted\s+values|\*[A-Za-z]|[†‡§])",
    re.IGNORECASE,
)
_SKIP_SECTIONS = {
    "SEARCH METHODS", "METHODOLOGY", "REFERENCES", "BIBLIOGRAPHY", "DOCUMENT CONTROL",
    "APPENDICES", "APPENDIX", "ACKNOWLEDGEMENT", "ACKNOWLEDGMENTS", "AUTHORS",
    "CONFLICT OF INTEREST", "FUNDING",
}
_SCOPE_SECTIONS = {
    "FRONT MATTER", "BACKGROUND", "INTRODUCTION", "PURPOSE", "OBJECTIVE", "OBJECTIVES",
    "SCOPE", "TARGET POPULATION", "TARGET USERS", "INCLUSION", "EXCLUSION",
    "DEFINITION", "DEFINITIONS",
}


class GuidelineMetadata(BaseModel):
    guideline_id: str
    title: str
    version: str = "1"
    status: str = "APPROVED"
    issue_date: str = ""
    revision_date: str = ""
    target_population: str
    min_age_months: int | None = None
    max_age_months: int | None = None
    exclusions: list[str] = Field(default_factory=list)
    care_settings: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)


class PatientContext(BaseModel):
    age_months: int
    setting: str
    chief_complaint: str
    clinical_findings: str = ""
    comorbidities: list[str] = Field(default_factory=list)
    question: str = ""


class EligibilityEvaluation(BaseModel):
    guideline_id: str
    guideline_title: str
    is_eligible: bool
    eligibility_reason: str
    applicable_rules: list[str] = Field(default_factory=list)
    warnings_or_contraindications: list[str] = Field(default_factory=list)
    cited_sections: list[str] = Field(default_factory=list)


@dataclass
class CloudChunk:
    chunk_id: str
    guideline_id: str
    title: str
    version: str
    status: str
    issue_date: str
    revision_date: str
    section_path: str
    chunk_type: str
    care_settings: list[str]
    conditions: list[str]
    min_age_months: int | None
    max_age_months: int | None
    exclusions_text: str
    content: str


def _strip_headers_and_footers(markdown: str, result) -> str:
    remove_ranges: list[tuple[int, int]] = []
    if getattr(result, "paragraphs", None):
        for para in result.paragraphs:
            if getattr(para, "role", None) in ("pageHeader", "pageFooter", "pageNumber") and para.spans:
                for span in para.spans:
                    remove_ranges.append((span.offset, span.offset + span.length))
    if remove_ranges:
        remove_ranges.sort(key=lambda r: r[0], reverse=True)
        chars = list(markdown)
        for start, end in remove_ranges:
            if 0 <= start < end <= len(chars):
                del chars[start:end]
        markdown = "".join(chars)
    for pat in _FOOTER_PATTERNS:
        markdown = pat.sub("", markdown)
    return re.sub(r"\n{3,}", "\n\n", markdown).strip()


def extract_markdown_from_bytes(file_bytes: bytes, s: CloudSettings) -> tuple[str, int]:
    client = get_di_client(s)
    poller = client.begin_analyze_document(
        model_id="prebuilt-layout",
        body=io.BytesIO(file_bytes),
        output_content_format=DocumentContentFormat.MARKDOWN,
    )
    result = poller.result()
    clean_md = _strip_headers_and_footers(result.content or "", result)
    pages = len(result.pages) if getattr(result, "pages", None) else 0
    return clean_md, pages


def extract_metadata(markdown: str, s: CloudSettings) -> GuidelineMetadata:
    client = get_openai_client(s)
    head = markdown[:6000]
    tail = markdown[-2500:] if len(markdown) > 6000 else ""
    excerpt = f"--- FRONT MATTER ---\n{head}\n\n--- TAIL / DOCUMENT CONTROL ---\n{tail}"
    resp = client.beta.chat.completions.parse(
        model=s.aoai_chat_deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract structured metadata and eligibility criteria from the clinical guideline markdown. "
                    "Convert age cutoffs to months (e.g. '>12 months' -> min_age_months: 13)."
                ),
            },
            {"role": "user", "content": excerpt},
        ],
        response_format=GuidelineMetadata,
        temperature=0,
    )
    parsed = resp.choices[0].message.parsed
    if parsed is None:
        raise RuntimeError("Failed to parse GuidelineMetadata")
    return parsed


def _classify_section(title: str) -> str | None:
    upper = title.upper()
    if any(r in upper for r in _SKIP_SECTIONS):
        return None
    if any(sc in upper for sc in _SCOPE_SECTIONS):
        return "scope"
    if "DISPOSITION" in upper or "DISCHARGE" in upper or "ADMISSION" in upper:
        return "disposition"
    if "PERFORMANCE" in upper or "INDICATOR" in upper or "AUDITABLE" in upper or "AUDIT" in upper:
        return "kpi"
    return "clinical_rule"


def _is_major_heading(line: str) -> str | None:
    st = line.strip().replace(r"\.", ".")
    if not st or "|" in st:
        return None
    if m := _KNOWN_SECTION_RE.match(st):
        return m.group(1).strip().rstrip(":")
    if m := _ALLCAPS_SECTION_RE.match(st):
        cand = m.group(1).strip().rstrip(":")
        if len(cand) >= 5 and any(c.isalpha() for c in cand):
            return cand
    if m := _NUMBERED_SECTION_RE.match(st):
        if not re.match(r"^\d+\.\d+\.\d+", st):
            return m.group(1).strip()
    if m := _MD_HEADING_RE.match(st):
        lvl, text = len(m.group(1)), m.group(2).strip().rstrip(":")
        if "☒" in text or text.startswith(("·", "•", "-", "*")):
            return None
        if lvl <= 2 or _ALLCAPS_SECTION_RE.match(text) or _NUMBERED_SECTION_RE.match(text):
            return text
    return None


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    title, buf = "Front Matter", []

    def flush() -> None:
        t = "\n".join(buf).strip()
        if t:
            sections.append((title, t))
        buf.clear()

    for line in markdown.splitlines():
        if heading := _is_major_heading(line):
            flush()
            title = heading
            continue
        buf.append(line)
    flush()
    return sections


def _extract_blocks(body: str, large_table_threshold: int = 900) -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    lines = body.splitlines()
    i, tbuf = 0, []

    def flush_t() -> None:
        t = "\n".join(tbuf).strip()
        if t:
            blocks.append(("text", t))
        tbuf.clear()

    while i < len(lines):
        st = lines[i].strip()
        is_pipe = st.startswith("|") and "|" in st[1:]
        is_html = "<table" in st.lower()
        if is_pipe or is_html:
            tbl = [lines[i]]
            i += 1
            if is_pipe:
                while i < len(lines) and (
                    lines[i].strip().startswith("|") or _TABLE_NOTE_RE.match(lines[i].strip())
                ):
                    tbl.append(lines[i])
                    i += 1
            else:
                while i < len(lines) and "</table>" not in lines[i - 1].lower():
                    tbl.append(lines[i])
                    i += 1
                while i < len(lines) and _TABLE_NOTE_RE.match(lines[i].strip()):
                    tbl.append(lines[i])
                    i += 1
            tbl_text = "\n".join(tbl).strip()
            if len(tbl_text) >= large_table_threshold:
                flush_t()
                blocks.append(("table", tbl_text))
            else:
                tbuf.append(tbl_text)
            continue
        tbuf.append(lines[i])
        i += 1
    flush_t()
    return blocks


def chunk_guideline(markdown: str, meta: GuidelineMetadata, max_chars: int = 4500) -> list[CloudChunk]:
    raw_sections: list[tuple[str, str, str]] = []
    for title, body in _split_sections(markdown):
        ctype = _classify_section(title)
        if ctype is not None:
            raw_sections.append((title, ctype, body))

    merged: list[tuple[str, str, str]] = []
    for title, ctype, body in raw_sections:
        if merged:
            pt, ptype, pbody = merged[-1]
            both_scope = ptype == "scope" and ctype == "scope"
            prev_tiny = len(pbody) < 600 and ptype != "scope"
            curr_kpi = ctype == "kpi" and ptype == "disposition"
            if (both_scope or prev_tiny or curr_kpi) and (
                len(pbody) + len(body) + len(title) + 10 <= max_chars
            ):
                new_t = "Scope, Target Population & Exclusions" if both_scope else (
                    f"{pt} + {title}" if pt != title else pt
                )
                merged[-1] = (new_t, ptype if not prev_tiny else ctype, f"{pbody}\n\n## {title}\n{body}")
                continue
        merged.append((title, ctype, body))

    chunks: list[CloudChunk] = []
    excl_str = "; ".join(meta.exclusions)
    cond_str = ", ".join(meta.conditions) if meta.conditions else meta.title
    ver_tag = re.sub(r"[^A-Za-z0-9_-]", "_", meta.version.strip() or "1")
    idx = 0

    def add(sec_path: str, ctype: str, body: str) -> None:
        nonlocal idx
        idx += 1
        clean_body = re.sub(r"[☐☒]", "", body)
        clean_body = re.sub(r"\n{3,}", "\n\n", clean_body).strip()
        chunks.append(
            CloudChunk(
                chunk_id=f"{meta.guideline_id}_v{ver_tag}_{idx:03d}",
                guideline_id=meta.guideline_id,
                title=meta.title,
                version=meta.version,
                status=meta.status,
                issue_date=meta.issue_date,
                revision_date=meta.revision_date,
                section_path=sec_path,
                chunk_type=ctype,
                care_settings=meta.care_settings,
                conditions=meta.conditions,
                min_age_months=meta.min_age_months,
                max_age_months=meta.max_age_months,
                exclusions_text=excl_str,
                content=clean_body,
            )
        )

    for title, ctype, body in merged:
        for kind, text in _extract_blocks(body):
            if kind == "table":
                add(f"{title} (Reference Table)", "table", text)
            elif len(text) <= max_chars:
                add(title, ctype, text)
            else:
                parts = re.split(r"(?m)(?=^(?:•|-|\*|\d+\.)\s+)", text)
                if len(parts) <= 1:
                    parts = text.split("\n\n")
                if len(parts) <= 1:
                    parts = re.split(r"(?<=[.!?])\s+", text)
                cur = ""
                for p in parts:
                    p = p.strip()
                    if not p:
                        continue
                    if cur and len(cur) + len(p) + 1 > max_chars:
                        add(title, ctype, cur)
                        cur = p
                    else:
                        cur = f"{cur}\n{p}" if cur else p
                if cur.strip():
                    add(title, ctype, cur)
    return chunks


def ensure_index(s: CloudSettings | None = None) -> None:
    cfg = s or get_settings()
    fields = [
        SearchField(name="chunk_id", type=SearchFieldDataType.String, key=True, filterable=True),
        SearchField(name="guideline_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchField(name="title", type=SearchFieldDataType.String, searchable=True),
        SearchField(name="version", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchField(name="status", type=SearchFieldDataType.String, filterable=True),
        SearchField(name="issue_date", type=SearchFieldDataType.String, filterable=True),
        SearchField(name="revision_date", type=SearchFieldDataType.String, filterable=True),
        SearchField(name="section_path", type=SearchFieldDataType.String, searchable=True, filterable=True),
        SearchField(name="chunk_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchField(name="care_settings", type=SearchFieldDataType.Collection(SearchFieldDataType.String), filterable=True, facetable=True),
        SearchField(name="conditions", type=SearchFieldDataType.Collection(SearchFieldDataType.String), searchable=True, filterable=True),
        SearchField(name="min_age_months", type=SearchFieldDataType.Int32, filterable=True),
        SearchField(name="max_age_months", type=SearchFieldDataType.Int32, filterable=True),
        SearchField(name="exclusions_text", type=SearchFieldDataType.String, searchable=True),
        SearchField(name="content", type=SearchFieldDataType.String, searchable=True),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=cfg.embedding_dimensions,
            vector_search_profile_name="hnsw-profile",
        ),
    ]
    vs = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-algo")],
        profiles=[VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-algo")],
    )
    get_search_index_client(cfg).create_or_update_index(
        SearchIndex(name=cfg.search_index, fields=fields, vector_search=vs)
    )


def _embed(texts: list[str], cfg: CloudSettings) -> list[list[float]]:
    resp = get_openai_client(cfg).embeddings.create(
        model=cfg.aoai_embedding_deployment, input=texts, dimensions=cfg.embedding_dimensions
    )
    return [d.embedding for d in resp.data]


def ingest_bytes(
    blob_name: str, raw_bytes: bytes, settings: CloudSettings | None = None
) -> dict:
    """Process in-memory PDF/DOCX bytes -> cache artifacts in Blob -> upsert to Search."""
    cfg = settings or get_settings()
    blob_svc = get_blob_service(cfg)

    markdown, page_count = extract_markdown_from_bytes(raw_bytes, cfg)
    meta = extract_metadata(markdown, cfg)
    chunks = chunk_guideline(markdown, meta)

    # Cache processed markdown & metadata in processed Blob container
    prefix = f"{meta.guideline_id}/v{meta.version}"
    blob_svc.get_blob_client(cfg.processed_container, f"{prefix}/extracted.md").upload_blob(
        markdown.encode("utf-8"), overwrite=True
    )
    blob_svc.get_blob_client(cfg.processed_container, f"{prefix}/metadata.json").upload_blob(
        meta.model_dump_json(indent=2).encode("utf-8"), overwrite=True
    )

    ensure_index(cfg)
    # Include title + section_path in vector embedding while keeping stored content clean
    vectors = _embed([f"{c.title} | {c.section_path}\n{c.content}" for c in chunks], cfg)
    docs = [
        {
            "chunk_id": c.chunk_id,
            "guideline_id": c.guideline_id,
            "title": c.title,
            "version": c.version,
            "status": c.status,
            "issue_date": c.issue_date,
            "revision_date": c.revision_date,
            "section_path": c.section_path,
            "chunk_type": c.chunk_type,
            "care_settings": c.care_settings,
            "conditions": c.conditions,
            "min_age_months": c.min_age_months,
            "max_age_months": c.max_age_months,
            "exclusions_text": c.exclusions_text,
            "content": c.content,
            "content_vector": vec,
        }
        for c, vec in zip(chunks, vectors)
    ]
    res = get_search_client(cfg).merge_or_upload_documents(documents=docs)
    uploaded = sum(1 for r in res if r.succeeded)
    return {
        "blob_name": blob_name,
        "guideline_id": meta.guideline_id,
        "version": meta.version,
        "pages": page_count,
        "chunks_created": len(chunks),
        "chunks_uploaded": uploaded,
        "processed_blob_prefix": f"{cfg.processed_container}/{prefix}",
    }


def ingest_blob(blob_name: str, settings: CloudSettings | None = None) -> dict:
    """Download raw PDF/DOCX from Blob and pass bytes to ingest_bytes."""
    cfg = settings or get_settings()
    raw_bytes = (
        get_blob_service(cfg)
        .get_blob_client(cfg.raw_container, blob_name)
        .download_blob()
        .readall()
    )
    return ingest_bytes(blob_name, raw_bytes, settings=cfg)


def evaluate_patient(
    patient: PatientContext, top_k: int = 15, settings: CloudSettings | None = None
) -> dict:
    cfg = settings or get_settings()
    query_text = (
        f"{patient.chief_complaint}. {patient.clinical_findings}. "
        f"Setting: {patient.setting}. {patient.question}"
    ).strip()
    query_vec = _embed([query_text], cfg)[0]

    odata_filter = (
        "status eq 'APPROVED' and chunk_type ne 'reference' "
        f"and (min_age_months eq null or min_age_months le {patient.age_months}) "
        f"and (max_age_months eq null or max_age_months ge {patient.age_months})"
    )

    chunks = list(
        get_search_client(cfg).search(
            search_text=query_text,
            vector_queries=[
                VectorizedQuery(vector=query_vec, k_nearest_neighbors=top_k, fields="content_vector")
            ],
            filter=odata_filter,
            top=top_k,
        )
    )
    if not chunks:
        return {
            "patient": patient.model_dump(),
            "retrieved_chunks": [],
            "evaluation": EligibilityEvaluation(
                guideline_id="NONE",
                guideline_title="No eligible guideline matched",
                is_eligible=False,
                eligibility_reason=f"No approved guideline matched age ({patient.age_months}m).",
            ).model_dump(),
        }

    blocks = [
        f"[{c['chunk_id']} | {c.get('title', '')} | v{c.get('version', '?')} | "
        f"Section: {c['section_path']} | Exclusions: {c.get('exclusions_text', 'None')}]\n{c['content']}"
        for c in chunks
    ]
    resp = get_openai_client(cfg).beta.chat.completions.parse(
        model=cfg.aoai_chat_deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a clinical guideline eligibility & rule evaluator. "
                    "Check Target Population and Exclusions in chunk headers against patient age_months "
                    "and comorbidities. If any exclusion matches, set is_eligible=false and leave rules empty. "
                    "Otherwise extract exact applicable rules, doses, tables, and citations."
                ),
            },
            {
                "role": "user",
                "content": f"PATIENT:\n{json.dumps(patient.model_dump(), indent=2)}\n\nCHUNKS:\n"
                + "\n\n---\n\n".join(blocks),
            },
        ],
        response_format=EligibilityEvaluation,
        temperature=0,
    )
    ev = resp.choices[0].message.parsed
    return {
        "patient": patient.model_dump(),
        "retrieved_chunks": [
            {"chunk_id": c["chunk_id"], "version": c.get("version"), "section_path": c["section_path"]}
            for c in chunks
        ],
        "evaluation": ev.model_dump() if ev else None,
    }


class AuditPatientContext(PatientContext):
    treatment_given: str = Field(
        ..., description="Actual care, medications, labs, and disposition given to the patient"
    )


class GuidelineSelection(BaseModel):
    guideline_id: str
    guideline_title: str
    version: str
    is_eligible: bool
    eligibility_reason: str


class SectionAuditResult(BaseModel):
    chunk_id: str
    section_path: str
    status: Literal["Compliant", "Deviation", "Not Applicable"]
    compliant_items: list[str] = Field(default_factory=list)
    deviations: list[str] = Field(default_factory=list)


class ComplianceAuditReport(BaseModel):
    guideline_id: str
    guideline_title: str
    version: str
    is_eligible: bool
    eligibility_reason: str
    overall_status: Literal["Compliant", "Deviation Found", "Not Eligible"]
    section_audits: list[SectionAuditResult] = Field(default_factory=list)
    agent_steps: list[str] = Field(default_factory=list)


class ReflectionDecision(BaseModel):
    is_satisfied: bool
    reason: str
    follow_up_query: str = ""


_MLFLOW_INITIALIZED = False


def _init_mlflow_if_configured() -> None:
    """Enable MLflow OpenAI autologging only when MLFLOW_TRACKING_URI is configured."""
    global _MLFLOW_INITIALIZED
    if _MLFLOW_INITIALIZED or not _HAS_MLFLOW:
        return
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        return
    mlflow.set_tracking_uri(uri)
    if exp_id := os.getenv("MLFLOW_EXPERIMENT_ID", "").strip():
        mlflow.set_experiment(experiment_id=exp_id)
    elif exp_name := os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip():
        mlflow.set_experiment(exp_name)
    mlflow.openai.autolog()
    _MLFLOW_INITIALIZED = True


def _trace_span(name: str):
    """Decorator that wraps a function in mlflow.trace when MLflow is active."""
    def decorator(fn):
        if _HAS_MLFLOW:
            return mlflow.trace(name=name)(fn)
        return fn
    return decorator


def audit_patient(
    patient: AuditPatientContext, settings: CloudSettings | None = None, max_iters: int = 2
) -> dict:
    """Agentic section-by-section compliance audit with reflection & re-retrieval."""
    _init_mlflow_if_configured()
    return _run_agentic_audit(patient, settings=settings, max_iters=max_iters)


@_trace_span("agentic_compliance_audit")
def _run_agentic_audit(
    patient: AuditPatientContext, settings: CloudSettings | None = None, max_iters: int = 2
) -> dict:
    cfg = settings or get_settings()
    search_client = get_search_client(cfg)
    aoai = get_openai_client(cfg)
    agent_steps: list[str] = []

    # 1. Discover matching guideline using OData age/status filter + hybrid search
    query_text = f"{patient.chief_complaint}. {patient.clinical_findings}. Setting: {patient.setting}".strip()
    query_vec = _embed([query_text], cfg)[0]
    odata_filter = (
        "status eq 'APPROVED' and chunk_type ne 'reference' "
        f"and (min_age_months eq null or min_age_months le {patient.age_months}) "
        f"and (max_age_months eq null or max_age_months ge {patient.age_months})"
    )
    candidates = list(
        search_client.search(
            search_text=query_text,
            vector_queries=[
                VectorizedQuery(vector=query_vec, k_nearest_neighbors=8, fields="content_vector")
            ],
            filter=odata_filter,
            select=["guideline_id", "title", "version", "conditions", "exclusions_text"],
            top=8,
        )
    )
    if not candidates:
        return {
            "patient": patient.model_dump(),
            "audit": ComplianceAuditReport(
                guideline_id="NONE",
                guideline_title="No matching guideline found",
                version="",
                is_eligible=False,
                eligibility_reason=f"No approved guideline matched age ({patient.age_months}m).",
                overall_status="Not Eligible",
                agent_steps=["Step 1: OData + Hybrid Search returned 0 matching guidelines."],
            ).model_dump(),
        }

    unique_guides: dict[tuple[str, str], dict] = {}
    for c in candidates:
        key = (c["guideline_id"], str(c.get("version", "1")))
        unique_guides.setdefault(key, c)

    gate_resp = aoai.beta.chat.completions.parse(
        model=cfg.aoai_chat_deployment,
        messages=[
            {
                "role": "system",
                "content": (
                    "Select the single best matching guideline for the patient's chief_complaint "
                    "and verify patient age_months and comorbidities against exclusions_text. "
                    "If ANY exclusion applies, set is_eligible=false."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"PATIENT:\n{json.dumps(patient.model_dump(), indent=2)}\n\n"
                    f"CANDIDATE GUIDELINES:\n{json.dumps(list(unique_guides.values()), indent=2)}"
                ),
            },
        ],
        response_format=GuidelineSelection,
        temperature=0,
    )
    sel = gate_resp.choices[0].message.parsed
    if sel is None or not sel.is_eligible:
        return {
            "patient": patient.model_dump(),
            "audit": ComplianceAuditReport(
                guideline_id=sel.guideline_id if sel else "NONE",
                guideline_title=sel.guideline_title if sel else "Unknown",
                version=sel.version if sel else "",
                is_eligible=False,
                eligibility_reason=sel.eligibility_reason if sel else "Excluded.",
                overall_status="Not Eligible",
                agent_steps=[f"Step 1: Selected {sel.guideline_id if sel else 'NONE'} -> Not Eligible."],
            ).model_dump(),
        }

    agent_steps.append(f"Step 1: Selected {sel.guideline_id} v{sel.version} (Eligible).")

    # 2. Fetch all clinical sections for the selected guideline_id + version
    section_chunks = sorted(
        list(
            search_client.search(
                search_text="*",
                filter=(
                    f"guideline_id eq '{sel.guideline_id}' and version eq '{sel.version}' "
                    "and chunk_type ne 'scope' and chunk_type ne 'reference'"
                ),
                select=["chunk_id", "section_path", "chunk_type", "content"],
                top=50,
            )
        ),
        key=lambda d: d["chunk_id"],
    )
    seen_chunk_ids = {c["chunk_id"] for c in section_chunks}
    agent_steps.append(f"Step 2: Fetched {len(section_chunks)} clinical sections for {sel.guideline_id}.")

    patient_summary = json.dumps(patient.model_dump(), indent=2)

    @_trace_span("audit_single_section")
    def _audit_one(chunk: dict) -> SectionAuditResult:
        r = aoai.beta.chat.completions.parse(
            model=cfg.aoai_chat_deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clinical compliance auditor. Compare ONLY the provided single guideline "
                        "section against the patient's clinical_findings and treatment_given. "
                        "Return status='Not Applicable' if this section does not apply to the patient's situation "
                        "(e.g. Intubation/Mechanical Ventilation for a stable patient, or PEFR if <=6y/not relevant). "
                        "Return status='Deviation' only when a clear recommended action was missed or contradicted, "
                        "and status='Compliant' when care matches the section."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"PATIENT & TREATMENT GIVEN:\n{patient_summary}\n\n"
                        f"GUIDELINE SECTION ({chunk['chunk_id']} | {chunk['section_path']}):\n{chunk['content']}"
                    ),
                },
            ],
            response_format=SectionAuditResult,
            temperature=0,
        )
        parsed = r.choices[0].message.parsed
        if parsed is None:
            return SectionAuditResult(
                chunk_id=chunk["chunk_id"],
                section_path=chunk["section_path"],
                status="Not Applicable",
            )
        parsed.chunk_id = chunk["chunk_id"]
        parsed.section_path = chunk["section_path"]
        return parsed

    def _audit_batch(chunks_to_audit: list[dict]) -> list[SectionAuditResult]:
        if not chunks_to_audit:
            return []
        with ThreadPoolExecutor(max_workers=min(6, len(chunks_to_audit))) as pool:
            return list(pool.map(_audit_one, chunks_to_audit))

    audits = _audit_batch(section_chunks)
    agent_steps.append(f"Step 3: Audited {len(audits)} sections in parallel.")

    # 4. Agentic Reflection & Re-Retrieval Loop
    for iteration in range(1, max_iters):
        ref_resp = aoai.beta.chat.completions.parse(
            model=cfg.aoai_chat_deployment,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a clinical audit quality reviewer. Review the patient context and the "
                        "section audits performed so far. If all relevant clinical findings and treatments "
                        "have been adequately evaluated, set is_satisfied=true. "
                        "Only set is_satisfied=false and provide a targeted follow_up_query if there is a "
                        "second condition, missing rule, or cross-referenced guideline needed from the search index."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"PATIENT:\n{patient_summary}\n\n"
                        f"AUDITS SO FAR:\n{json.dumps([a.model_dump() for a in audits], indent=2)}"
                    ),
                },
            ],
            response_format=ReflectionDecision,
            temperature=0,
        )
        decision = ref_resp.choices[0].message.parsed
        if decision is None or decision.is_satisfied or not decision.follow_up_query.strip():
            agent_steps.append(
                f"Reflector (loop {iteration}): Satisfied — {decision.reason if decision else 'Complete'}."
            )
            break

        agent_steps.append(
            f"Reflector (loop {iteration}): Not satisfied ({decision.reason}) -> Re-retrieving '{decision.follow_up_query}'."
        )
        extra_vec = _embed([decision.follow_up_query], cfg)[0]
        extra_chunks = [
            c
            for c in search_client.search(
                search_text=decision.follow_up_query,
                vector_queries=[
                    VectorizedQuery(vector=extra_vec, k_nearest_neighbors=5, fields="content_vector")
                ],
                filter=odata_filter,
                select=["chunk_id", "section_path", "chunk_type", "content"],
                top=5,
            )
            if c["chunk_id"] not in seen_chunk_ids
        ]
        if not extra_chunks:
            agent_steps.append(f"Loop {iteration}: No additional unseen chunks found; stopping.")
            break

        seen_chunk_ids.update(c["chunk_id"] for c in extra_chunks)
        extra_audits = _audit_batch(extra_chunks)
        audits.extend(extra_audits)
        agent_steps.append(f"Loop {iteration}: Re-audited {len(extra_audits)} additional chunk(s).")

    has_deviation = any(a.status == "Deviation" for a in audits)
    report = ComplianceAuditReport(
        guideline_id=sel.guideline_id,
        guideline_title=sel.guideline_title,
        version=sel.version,
        is_eligible=True,
        eligibility_reason=sel.eligibility_reason,
        overall_status="Deviation Found" if has_deviation else "Compliant",
        section_audits=audits,
        agent_steps=agent_steps,
    )
    return {"patient": patient.model_dump(), "audit": report.model_dump()}
