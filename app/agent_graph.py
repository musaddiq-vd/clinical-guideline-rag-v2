"""LangGraph + LangChain Agentic Compliance & Re-Retrieval Graph."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import TypedDict

from azure.search.documents.models import VectorizedQuery
from langchain_openai import AzureChatOpenAI
from langgraph.graph import END, START, StateGraph

from app.config import CloudSettings, get_search_client, get_settings
from app.pipeline import (
    AuditPatientContext,
    ComplianceAuditReport,
    GuidelineSelection,
    ReflectionDecision,
    SectionAuditResult,
    _embed,
)

try:
    import mlflow
    _HAS_MLFLOW = True
except ImportError:
    mlflow = None
    _HAS_MLFLOW = False

_MLFLOW_LANGCHAIN_INIT = False


def _init_mlflow_langchain() -> None:
    """Enable MLflow LangChain/LangGraph autologging when MLFLOW_TRACKING_URI is set."""
    global _MLFLOW_LANGCHAIN_INIT
    if _MLFLOW_LANGCHAIN_INIT or not _HAS_MLFLOW:
        return
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        return
    mlflow.set_tracking_uri(uri)
    if exp_id := os.getenv("MLFLOW_EXPERIMENT_ID", "").strip():
        mlflow.set_experiment(experiment_id=exp_id)
    elif exp_name := os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip():
        mlflow.set_experiment(exp_name)
    mlflow.langchain.autolog()
    _MLFLOW_LANGCHAIN_INIT = True


def _get_llm(cfg: CloudSettings) -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=cfg.aoai_endpoint,
        api_key=cfg.aoai_key,
        api_version=cfg.aoai_api_version,
        azure_deployment=cfg.aoai_chat_deployment,
        temperature=0,
    )


class AuditState(TypedDict):
    patient: dict
    odata_filter: str
    guideline_id: str
    guideline_title: str
    version: str
    is_eligible: bool
    eligibility_reason: str
    pending_chunks: list[dict]
    seen_chunk_ids: list[str]
    section_audits: list[dict]
    is_satisfied: bool
    follow_up_query: str
    iteration: int
    max_iters: int
    agent_steps: list[str]


def _build_audit_graph(cfg: CloudSettings):
    search_client = get_search_client(cfg)
    llm = _get_llm(cfg)

    def discover_guideline(state: AuditState) -> dict:
        p = state["patient"]
        query_text = f"{p['chief_complaint']}. {p.get('clinical_findings', '')}. Setting: {p['setting']}".strip()
        query_vec = _embed([query_text], cfg)[0]
        odata_filter = (
            "status eq 'APPROVED' and chunk_type ne 'reference' "
            f"and (min_age_months eq null or min_age_months le {p['age_months']}) "
            f"and (max_age_months eq null or max_age_months ge {p['age_months']})"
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
                "odata_filter": odata_filter,
                "guideline_id": "NONE",
                "guideline_title": "No matching guideline found",
                "version": "",
                "is_eligible": False,
                "eligibility_reason": f"No approved guideline matched age ({p['age_months']}m).",
                "agent_steps": ["discover_guideline: 0 candidates matched OData age/status filter."],
            }

        unique_guides: dict[tuple[str, str], dict] = {}
        for c in candidates:
            unique_guides.setdefault((c["guideline_id"], str(c.get("version", "1"))), c)

        selector = llm.with_structured_output(GuidelineSelection)
        sel = selector.invoke([
            (
                "system",
                "Select the single best matching guideline for the patient's chief_complaint and verify "
                "patient age_months and comorbidities against exclusions_text. If ANY exclusion applies, "
                "set is_eligible=false.",
            ),
            (
                "user",
                f"PATIENT:\n{json.dumps(p, indent=2)}\n\n"
                f"CANDIDATES:\n{json.dumps(list(unique_guides.values()), indent=2)}",
            ),
        ])
        status_txt = f"Eligible" if sel.is_eligible else f"Excluded ({sel.eligibility_reason})"
        return {
            "odata_filter": odata_filter,
            "guideline_id": sel.guideline_id,
            "guideline_title": sel.guideline_title,
            "version": sel.version,
            "is_eligible": sel.is_eligible,
            "eligibility_reason": sel.eligibility_reason,
            "agent_steps": [f"discover_guideline: {sel.guideline_id} v{sel.version} -> {status_txt}"],
        }

    def route_after_discover(state: AuditState) -> str:
        return "fetch_sections" if state["is_eligible"] else END

    def fetch_sections(state: AuditState) -> dict:
        chunks = sorted(
            list(
                search_client.search(
                    search_text="*",
                    filter=(
                        f"guideline_id eq '{state['guideline_id']}' and version eq '{state['version']}' "
                        "and chunk_type ne 'scope' and chunk_type ne 'reference'"
                    ),
                    select=["chunk_id", "section_path", "chunk_type", "content"],
                    top=50,
                )
            ),
            key=lambda d: d["chunk_id"],
        )
        return {
            "pending_chunks": chunks,
            "seen_chunk_ids": [c["chunk_id"] for c in chunks],
            "agent_steps": state["agent_steps"]
            + [f"fetch_sections: Loaded {len(chunks)} clinical sections for {state['guideline_id']}."],
        }

    def audit_sections(state: AuditState) -> dict:
        chunks = state["pending_chunks"]
        if not chunks:
            return {}
        patient_json = json.dumps(state["patient"], indent=2)
        auditor = llm.with_structured_output(SectionAuditResult)

        def _audit_one(chunk: dict) -> dict:
            res = auditor.invoke([
                (
                    "system",
                    "You are a clinical compliance auditor. Compare ONLY this single guideline section "
                    "against the patient's clinical_findings and treatment_given. Return status='Not Applicable' "
                    "if the section does not apply to this patient's situation. Return status='Deviation' only "
                    "when a recommended action was missed or contradicted, and 'Compliant' when care matches.",
                ),
                (
                    "user",
                    f"PATIENT & TREATMENT:\n{patient_json}\n\n"
                    f"SECTION ({chunk['chunk_id']} | {chunk['section_path']}):\n{chunk['content']}",
                ),
            ])
            res.chunk_id = chunk["chunk_id"]
            res.section_path = chunk["section_path"]
            return res.model_dump()

        with ThreadPoolExecutor(max_workers=min(6, len(chunks))) as pool:
            new_audits = list(pool.map(_audit_one, chunks))

        return {
            "pending_chunks": [],
            "section_audits": state["section_audits"] + new_audits,
            "agent_steps": state["agent_steps"]
            + [f"audit_sections: Evaluated {len(new_audits)} section(s) in parallel."],
        }

    def reflector(state: AuditState) -> dict:
        nxt_iter = state["iteration"] + 1
        reflector_llm = llm.with_structured_output(ReflectionDecision)
        dec = reflector_llm.invoke([
            (
                "system",
                "You are a clinical audit quality reviewer. Review the patient context and section audits so far. "
                "If all clinical findings and treatments have been adequately evaluated, set is_satisfied=true. "
                "Only set is_satisfied=false and provide a targeted follow_up_query if a second condition, "
                "missing rule, or cross-referenced guideline needs to be retrieved from the search index.",
            ),
            (
                "user",
                f"PATIENT:\n{json.dumps(state['patient'], indent=2)}\n\n"
                f"AUDITS SO FAR:\n{json.dumps(state['section_audits'], indent=2)}",
            ),
        ])
        satisfied = dec.is_satisfied or not dec.follow_up_query.strip()
        msg = (
            f"reflector (iter {nxt_iter}): Satisfied — {dec.reason}"
            if satisfied
            else f"reflector (iter {nxt_iter}): Re-retrieving '{dec.follow_up_query}' ({dec.reason})"
        )
        return {
            "iteration": nxt_iter,
            "is_satisfied": satisfied,
            "follow_up_query": dec.follow_up_query,
            "agent_steps": state["agent_steps"] + [msg],
        }

    def route_after_reflect(state: AuditState) -> str:
        if state["is_satisfied"] or state["iteration"] >= state["max_iters"]:
            return END
        return "re_retrieve"

    def re_retrieve(state: AuditState) -> dict:
        q = state["follow_up_query"]
        q_vec = _embed([q], cfg)[0]
        seen = set(state["seen_chunk_ids"])
        extra = [
            c
            for c in search_client.search(
                search_text=q,
                vector_queries=[
                    VectorizedQuery(vector=q_vec, k_nearest_neighbors=5, fields="content_vector")
                ],
                filter=state["odata_filter"],
                select=["chunk_id", "section_path", "chunk_type", "content"],
                top=5,
            )
            if c["chunk_id"] not in seen
        ]
        if not extra:
            return {
                "pending_chunks": [],
                "is_satisfied": True,
                "agent_steps": state["agent_steps"] + ["re_retrieve: 0 new chunks found -> stopping."],
            }
        return {
            "pending_chunks": extra,
            "seen_chunk_ids": list(seen | {c["chunk_id"] for c in extra}),
            "agent_steps": state["agent_steps"]
            + [f"re_retrieve: Found {len(extra)} new chunk(s) for re-audit."],
        }

    def route_after_re_retrieve(state: AuditState) -> str:
        return "audit_sections" if state["pending_chunks"] else END

    graph = StateGraph(AuditState)
    graph.add_node("discover_guideline", discover_guideline)
    graph.add_node("fetch_sections", fetch_sections)
    graph.add_node("audit_sections", audit_sections)
    graph.add_node("reflector", reflector)
    graph.add_node("re_retrieve", re_retrieve)

    graph.add_edge(START, "discover_guideline")
    graph.add_conditional_edges("discover_guideline", route_after_discover)
    graph.add_edge("fetch_sections", "audit_sections")
    graph.add_edge("audit_sections", "reflector")
    graph.add_conditional_edges("reflector", route_after_reflect)
    graph.add_conditional_edges("re_retrieve", route_after_re_retrieve)
    return graph.compile()


def run_langgraph_audit(
    patient: AuditPatientContext, settings: CloudSettings | None = None, max_iters: int = 2
) -> dict:
    """Execute the LangGraph compliance audit workflow with optional MLflow tracing."""
    _init_mlflow_langchain()
    cfg = settings or get_settings()
    compiled = _build_audit_graph(cfg)

    final_state = compiled.invoke({
        "patient": patient.model_dump(),
        "odata_filter": "",
        "guideline_id": "",
        "guideline_title": "",
        "version": "",
        "is_eligible": False,
        "eligibility_reason": "",
        "pending_chunks": [],
        "seen_chunk_ids": [],
        "section_audits": [],
        "is_satisfied": False,
        "follow_up_query": "",
        "iteration": 0,
        "max_iters": max_iters,
        "agent_steps": [],
    })

    if not final_state["is_eligible"]:
        overall = "Not Eligible"
    elif any(a["status"] == "Deviation" for a in final_state["section_audits"]):
        overall = "Deviation Found"
    else:
        overall = "Compliant"

    report = ComplianceAuditReport(
        guideline_id=final_state["guideline_id"],
        guideline_title=final_state["guideline_title"],
        version=final_state["version"],
        is_eligible=final_state["is_eligible"],
        eligibility_reason=final_state["eligibility_reason"],
        overall_status=overall,
        section_audits=[SectionAuditResult(**a) for a in final_state["section_audits"]],
        agent_steps=final_state["agent_steps"],
    )
    return {"patient": patient.model_dump(), "audit": report.model_dump()}
