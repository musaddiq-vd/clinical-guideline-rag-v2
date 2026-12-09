# Clinical Guideline RAG v2 — Azure Functions Cloud Deployment (`cles-v2`)

Event-driven, **in-memory cloud pipeline** built on **Azure Functions (Python v2)** in an isolated Resource Group (`rg-guideline-rag-v2-gravity`). Automatically triggers when a PDF/DOCX is uploaded to Azure Blob Storage, processes it in memory, caches processed artifacts in Blob Storage, and indexes versioned, metadata-tagged chunks into Azure AI Search (`cles-v2`).

> **Note:** Cloud resources in `rg-guideline-rag-v2-gravity` are provisioned on demand via `infra/deploy.ps1` and deleted via `az group delete` when not in use.

---

## Architecture & Services

```text
PDF / DOCX Upload ──▶ Azure Blob Storage (guidelines-raw/)
                            │
                            ▼  Azure Function: Blob Trigger (function_app.py)
                      In-Memory Pipeline (app/pipeline.py):
                      1. Document Intelligence (prebuilt-layout Markdown)
                      2. gpt-5.4-mini (Metadata + Eligibility Extraction)
                      3. Versioned Chunker ({id}_v{ver}_{nnn} + Breadcrumbs)
                            │
                            ├──▶ Azure Blob Storage (guidelines-processed/{id}/v{ver}/)
                            │      • extracted.md & metadata.json cache
                            └──▶ Azure AI Search (cles-v2)
                                   • 512-dim vectors + filterable metadata tags
                                         │
                                         ▼  Azure Function: HTTP Trigger (POST /api/evaluate)
                                   OData Age Pre-Filter + Hybrid Search + Eligibility Check
```

| Service | Resource Name | Region | Tier / Purpose |
| :--- | :--- | :--- | :--- |
| **Resource Group** | `rg-guideline-rag-v2-gravity` | `qatarcentral` | Isolated v2 cloud environment |
| **Azure Function App** | `func-guideline-rag-v2-gravity` | `uaenorth` | Python 3.11 (v4) — Blob Trigger + HTTP `/api/evaluate` |
| **Storage Account** | `stguidelineragv2grv` | `qatarcentral` | `guidelines-raw` & `guidelines-processed` Blob containers |
| **Document Intelligence** | `di-guideline-rag-v2-gravity` | `qatarcentral` | `S0` — `prebuilt-layout` Markdown extraction |
| **Azure AI Search** | `srch-guideline-rag-v2-gravity` | `qatarcentral` | `Basic` — `cles-v2` index (only 1 Free Search allowed per subscription) |
| **Azure OpenAI** | `aoai-guideline-rag-v2-gravity` | `swedencentral` | `gpt-5.4-mini` & `text-embedding-3-small` (512-dim) |

---

## Project Structure

- `function_app.py` — Azure Functions v2 triggers: `ingest_guideline_blob` (`guidelines-raw/{name}`), `GET /api/health`, `POST /api/evaluate`.
- `app/config.py` — Environment settings & Azure SDK clients (Blob, DI, Search, OpenAI).
- `app/pipeline.py` — In-memory `ingest_bytes` / `ingest_blob`, versioned chunking, `cles-v2` indexing, and 1-step OData pre-filtered retrieval.
- `host.json` & `local.settings.json.example` — Azure Functions runtime configuration.
- `infra/deploy.ps1` — Reproducible Azure CLI provisioning script (includes Function App).
- `test_cloud_flow.py` — End-to-end test script (PDF → Blob → In-memory pipeline → `cles-v2`).

---

## Deploy on Another PC / New Azure Account (via GitHub)

**Purpose:** Reproduce the entire cloud stack on a fresh machine or new Azure subscription without leaking secrets (`.env` and `local.settings.json` are git-ignored).

1. **Clone & Login**:
   ```powershell
   git clone https://github.com/musaddiq-vd/clinical-guideline-rag-v2.git
   cd clinical-guideline-rag-v2
   az login
   az provider register --namespace Microsoft.Web --wait
   ```
2. **What to Change Before Running**:
   - In `infra/deploy.ps1`, update globally unique resource names (`StorageName`, `DiName`, `SearchName`, `AoaiName`, `FunctionAppName`) with your own suffix (e.g., `-prod-01`).
   - Create a fresh `.env` in this folder with the new endpoints and keys (use `local.settings.json.example` as reference).
3. **Run Steps 1 → 3 Below**: Provision via `infra/deploy.ps1`, push `.env` to Function App settings, zip-deploy, and verify.

---

## Deploy to Azure Functions

Run from the workspace root (`guide line RAG 2`):

### 1. Provision Azure Resources

```powershell
# Creates RG, Storage, DI, Search (Basic), OpenAI + deployments, and Function App
& "guide line RAG 2 v_2 on cloud deployment\infra\deploy.ps1"
```

### 2. Push App Settings from `.env` & Zip-Deploy Code

```powershell
# Push environment variables from .env to Function App
$settings = Get-Content "guide line RAG 2 v_2 on cloud deployment\.env" | Where-Object { $_ -match "=" }
az functionapp config appsettings set --name func-guideline-rag-v2-gravity --resource-group rg-guideline-rag-v2-gravity --settings $settings -o none

# Package and deploy Python code with remote Oryx build (no `func` CLI needed)
$zipPath = "$env:TEMP\func_deploy.zip"
python -c "import zipfile, pathlib; base=pathlib.Path('guide line RAG 2 v_2 on cloud deployment'); z=zipfile.ZipFile(r'$zipPath', 'w', zipfile.ZIP_DEFLATED); [z.write(p, p.relative_to(base).as_posix()) for p in [base/'function_app.py', base/'host.json', base/'requirements.txt', *list((base/'app').glob('*.py'))]]; z.close()"
az functionapp deployment source config-zip --resource-group rg-guideline-rag-v2-gravity --name func-guideline-rag-v2-gravity --src $zipPath --build-remote true --timeout 300
```

### 3. Verify & Test Live Flow

```powershell
# 1. Health Check: confirms Function App is live and connected to cles-v2
Invoke-RestMethod -Uri "https://func-guideline-rag-v2-gravity.azurewebsites.net/api/health"

# 2. Trigger Blob Ingestion: uploads PDF to guidelines-raw, triggering DI + OpenAI + cles-v2 indexing
az storage blob upload --account-name stguidelineragv2grv --container-name guidelines-raw --name Pediatric_Asthma_Exacerbation_Guideline_DUMMY.pdf --file Pediatric_Asthma_Exacerbation_Guideline_DUMMY.pdf --auth-mode key --overwrite

# 3. Verify Processed Cache: confirms extracted.md and metadata.json were cached in Blob
az storage blob list --account-name stguidelineragv2grv --container-name guidelines-processed --auth-mode key --query "[].{name:name, size:properties.contentLength}" -o table

# 4. Verify Search Index Count: confirms versioned chunks are indexed in cles-v2
.\.venv\Scripts\python.exe -c "from dotenv import load_dotenv; load_dotenv('guide line RAG 2 v_2 on cloud deployment\.env', override=True); import sys; sys.path.insert(0, 'guide line RAG 2 v_2 on cloud deployment'); from app.config import get_search_client; print('Indexed docs:', get_search_client().get_document_count())"

# 5. Test Live /api/evaluate: checks eligibility gate + clinical rule retrieval over HTTP
$funcKey = az functionapp keys list --name func-guideline-rag-v2-gravity --resource-group rg-guideline-rag-v2-gravity --query "functionKeys.default" -o tsv
$headers = @{ "x-functions-key" = $funcKey; "Content-Type" = "application/json" }
$p1 = '{"age_months":48,"setting":"ED","chief_complaint":"Acute asthma exacerbation, PRAM 9","clinical_findings":"SpO2 90%","comorbidities":[],"question":"What steroid dose and disposition apply?"}'
(Invoke-RestMethod -Uri "https://func-guideline-rag-v2-gravity.azurewebsites.net/api/evaluate" -Method Post -Headers $headers -Body $p1).evaluation | ConvertTo-Json
```

### 4. Connect OneDrive / SharePoint via Azure Logic App *(Run After Steps 1–3)*

1. **Create Logic App**: In Azure Portal (`rg-guideline-rag-v2-gravity`), create a **Logic App (Consumption)** (e.g., `logic-guideline-rag-v2-gravity`) and open **Logic app designer**.
2. **Add Trigger**: Choose **OneDrive for Business → `When a file is created`** (or **SharePoint → `When a file is created or modified`**), sign in with your Microsoft 365 account, and select your private test folder (e.g., `/Guideline-Test`).
3. **Add Blob Action**: Add **Azure Blob Storage → `Create blob (V2)`** using `stguidelineragv2grv` (Access Key from Storage `Access keys`):
   - **Folder path**: `/guidelines-raw`
   - **Blob name**: `File name` (from trigger)
   - **Blob content**: `File content` (from trigger)
4. **Save & Test**: Upload a PDF to your OneDrive/SharePoint folder — Logic App copies it to `guidelines-raw`, and `ingest_guideline_blob` automatically indexes it into `cles-v2`.

---

## Delete / Cleanup Azure Resources

To remove all v2 cloud resources and stop billing (without affecting `rg-guideline-rag-qc`):

```powershell
az group delete --name rg-guideline-rag-v2-gravity --yes --no-wait

# (Optional) Purge soft-deleted Cognitive Services accounts to immediately free quota/names
az cognitiveservices account purge --name aoai-guideline-rag-v2-gravity --resource-group rg-guideline-rag-v2-gravity --location swedencentral
az cognitiveservices account purge --name di-guideline-rag-v2-gravity --resource-group rg-guideline-rag-v2-gravity --location qatarcentral
```
