"""Azure Functions (Python v2) entrypoint: Blob Trigger ingestion + HTTP patient evaluation."""

from __future__ import annotations

import json
import logging
import azure.functions as func

from app.agent_graph import run_langgraph_audit
from app.config import get_settings
from app.pipeline import (
    AuditPatientContext,
    PatientContext,
    evaluate_patient,
    ingest_bytes,
)

app = func.FunctionApp()


@app.blob_trigger(
    arg_name="myblob",
    path="guidelines-raw/{name}",
    connection="AZURE_STORAGE_CONNECTION_STRING",
)
def ingest_guideline_blob(myblob: func.InputStream) -> None:
    """Automatically triggered when a PDF/DOCX is uploaded to guidelines-raw/."""
    blob_name = myblob.name or "unknown"
    logging.info("Blob trigger processing: %s (%s bytes)", blob_name, myblob.length)
    raw_bytes = myblob.read()
    result = ingest_bytes(blob_name=blob_name.split("/")[-1], raw_bytes=raw_bytes)
    logging.info("Ingested guideline: %s", json.dumps(result))


@app.route(route="health", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def health(req: func.HttpRequest) -> func.HttpResponse:
    s = get_settings()
    return func.HttpResponse(
        json.dumps({"status": "ok", "index": s.search_index, "raw_container": s.raw_container}),
        mimetype="application/json",
    )


@app.route(route="evaluate", methods=["POST"], auth_level=func.AuthLevel.FUNCTION)
def evaluate(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()
        patient = PatientContext(**body)
        result = evaluate_patient(patient)
        return func.HttpResponse(
            json.dumps(result),
            status_code=200,
            mimetype="application/json",
        )
    except Exception as exc:
        logging.exception("Evaluation failed")
        return func.HttpResponse(
            json.dumps({"error": str(exc)}),
            status_code=400,
            mimetype="application/json",
        )


@app.route(route="audit", methods=["POST"], auth_level=func.AuthLevel.FUNCTION)
def audit(req: func.HttpRequest) -> func.HttpResponse:
    try:
        body = req.get_json()
        patient = AuditPatientContext(**body)
        result = run_langgraph_audit(patient)
        return func.HttpResponse(
            json.dumps(result),
            status_code=200,
            mimetype="application/json",
        )
    except Exception as exc:
        logging.exception("Compliance audit failed")
        return func.HttpResponse(
            json.dumps({"error": str(exc)}),
            status_code=400,
            mimetype="application/json",
        )
