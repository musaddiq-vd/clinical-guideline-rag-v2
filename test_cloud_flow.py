"""End-to-end cloud flow test: Local PDF -> Blob (guidelines-raw) -> In-Memory Pipeline -> cles-v2 -> Evaluate."""

from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env", override=True)

from app.config import get_blob_service, get_settings  # noqa: E402
from app.pipeline import PatientContext, evaluate_patient, ingest_blob  # noqa: E402

DUMMY_PDF = Path(__file__).resolve().parent / "Pediatric_Asthma_Exacerbation_Guideline_DUMMY.pdf"


def main() -> None:
    s = get_settings()
    blob_name = DUMMY_PDF.name

    print(f"[1/3] Uploading {blob_name} to Blob container '{s.raw_container}'...")
    blob_svc = get_blob_service(s)
    with DUMMY_PDF.open("rb") as f:
        blob_svc.get_blob_client(s.raw_container, blob_name).upload_blob(f, overwrite=True)

    print("[2/3] Running in-memory cloud pipeline (DI -> OpenAI -> Processed Blob -> cles-v2)...")
    ingest_res = ingest_blob(blob_name, settings=s)
    print("      Ingest result:", ingest_res)

    print("[3/3] Testing patient evaluation against cles-v2...")
    cases = [
        PatientContext(
            age_months=48,
            setting="ED",
            chief_complaint="Acute asthma exacerbation, PRAM 9",
            clinical_findings="SpO2 90% on room air, poor response to albuterol",
            question="What systemic steroid dose and disposition apply?",
        ),
        PatientContext(
            age_months=12,
            setting="ED",
            chief_complaint="Wheezing and cough",
            question="Does this guideline apply?",
        ),
        PatientContext(
            age_months=84,
            setting="ED",
            chief_complaint="Acute wheeze",
            comorbidities=["Cystic fibrosis"],
            question="Is patient eligible?",
        ),
    ]
    for i, p in enumerate(cases, 1):
        res = evaluate_patient(p, settings=s)
        ev = res["evaluation"]
        print(
            f"   Case {i} (age={p.age_months}m, comorb={p.comorbidities}): "
            f"eligible={ev['is_eligible']} | rules={len(ev['applicable_rules'])} | {ev['eligibility_reason'][:90]}"
        )


if __name__ == "__main__":
    main()
