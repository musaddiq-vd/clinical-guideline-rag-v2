"""Cloud deployment configuration and Azure client factories."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
from azure.core.credentials import AzureKeyCredential
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.storage.blob import BlobServiceClient
from openai import AzureOpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


@dataclass(frozen=True)
class CloudSettings:
    storage_conn_str: str
    raw_container: str
    processed_container: str
    di_endpoint: str
    di_key: str
    search_endpoint: str
    search_key: str
    search_index: str
    aoai_endpoint: str
    aoai_key: str
    aoai_api_version: str
    aoai_chat_deployment: str
    aoai_embedding_deployment: str
    embedding_dimensions: int = 512


def get_settings() -> CloudSettings:
    return CloudSettings(
        storage_conn_str=os.environ["AZURE_STORAGE_CONNECTION_STRING"],
        raw_container=os.getenv("BLOB_RAW_CONTAINER", "guidelines-raw"),
        processed_container=os.getenv("BLOB_PROCESSED_CONTAINER", "guidelines-processed"),
        di_endpoint=os.environ["DOCUMENT_INTELLIGENCE_ENDPOINT"],
        di_key=os.environ["DOCUMENT_INTELLIGENCE_KEY"],
        search_endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
        search_key=os.environ["AZURE_SEARCH_ADMIN_KEY"],
        search_index=os.getenv("AZURE_SEARCH_INDEX", "cles-v2"),
        aoai_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        aoai_key=os.environ["AZURE_OPENAI_API_KEY"],
        aoai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        aoai_chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-5.4-mini"),
        aoai_embedding_deployment=os.getenv(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"
        ),
    )


def get_blob_service(s: CloudSettings | None = None) -> BlobServiceClient:
    cfg = s or get_settings()
    return BlobServiceClient.from_connection_string(cfg.storage_conn_str)


def get_di_client(s: CloudSettings | None = None) -> DocumentIntelligenceClient:
    cfg = s or get_settings()
    return DocumentIntelligenceClient(
        endpoint=cfg.di_endpoint, credential=AzureKeyCredential(cfg.di_key)
    )


def get_search_index_client(s: CloudSettings | None = None) -> SearchIndexClient:
    cfg = s or get_settings()
    return SearchIndexClient(
        endpoint=cfg.search_endpoint, credential=AzureKeyCredential(cfg.search_key)
    )


def get_search_client(s: CloudSettings | None = None) -> SearchClient:
    cfg = s or get_settings()
    return SearchClient(
        endpoint=cfg.search_endpoint,
        index_name=cfg.search_index,
        credential=AzureKeyCredential(cfg.search_key),
    )


def get_openai_client(s: CloudSettings | None = None) -> AzureOpenAI:
    cfg = s or get_settings()
    return AzureOpenAI(
        azure_endpoint=cfg.aoai_endpoint,
        api_key=cfg.aoai_key,
        api_version=cfg.aoai_api_version,
    )
