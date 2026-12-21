# DataMind AI

An AI-assisted data analytics platform: upload CSV/Excel, check and clean data quality, explore it, build dashboards, ask questions in plain English (text-to-SQL), run ML (anomalies, clusters, regression, classification), get business insights, and export Excel/PDF reports. Works **with or without an AI key**.

## Features

| Area | What you get |
|---|---|
| **Upload** | CSV / XLSX, strict validation, automatic schema detection, preview, per-user dataset library |
| **Cleaning** | Quality score (transparent formula), missing values, duplicates, type fixes, IQR & Z-score outliers, inconsistent categories, configurable operations, before/after comparison, history, reproducible (config hash + result hash). The **original upload is never modified** |
| **EDA** | Mean/median/mode/std/quartiles/skew, correlations (Pearson/Spearman), distributions, numeric-category and category-category relationships, automatic findings |
| **Dashboard** | KPI cards with period-over-period change, bar/line/scatter/pie/histogram, dynamic filters, chart builder, chart data CSV / HTML export |
| **AI analyst** | Chat with follow-up context and saved conversations; every answer shows the SQL; charts recommended from result shape |
| **Text-to-SQL** | Claude or Groq writes SQL; **validated before execution** (single SELECT, one table, function allow-list, row limit), executed on a **read-only** connection with a timeout. SQL editor + history (including rejected queries) |
| **Basic mode** | No API key needed: rule-based analyst answers common questions (counts, totals, top-N, trends, distributions, correlations) |
| **ML** | Isolation-Forest anomalies (with reasons), K-Means with silhouette-chosen k, regression, classification; train/test split, CV model selection, baselines, permutation importance, leakage warnings, predictions CSV |
| **Insights** | Deterministic facts (trend, anomalous periods + driver analysis, concentration, price/volume split, segments); rule-based recommendations; optional AI narration that must cite facts, with unmatched numbers flagged |
| **Reports** | PDF report (KPIs, charts, quality, EDA, insights), Excel workbook, EDA workbook, cleaned CSV, Markdown insights |
| **Security** | JWT auth + scrypt, per-user dataset isolation, rate limits, upload hardening, SQL safety gate, formula-injection defence in exports, security headers, secrets via env/files |
| **Databases** | SQLite (default) and PostgreSQL (tested against a real PostgreSQL server) |

## Architecture

```
Streamlit UI --HTTP/JWT--> FastAPI --> services --> Metadata DB (users, datasets, runs, history)
 (frontend/)               (routers)   (analysis) --> Analytics DB (ds_* originals, dc_* cleaned; read-only for generated SQL)
                                          '--> LLM (Anthropic / Groq over HTTPS, optional)
```
`backend/app`: `api/routers` (HTTP), `services` (cleaning, quality, eda, dashboard, analyst, rule_analyst, sql_validator, sql_executor, ml, insights, reports), `llm`, `db`, `core` (auth, security, rate limit). `frontend`: `Home.py` (shell), `views/` (10 pages), `components/`.

## Quick start (Windows PowerShell)

```powershell
cd datamind-ai
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements\dev.txt
Copy-Item .env.example .env           # optional; defaults work for development

# Terminal 1 - API (docs: http://localhost:8000/docs)
uvicorn app.main:app --app-dir backend --reload --port 8000

# Terminal 2 - UI (http://localhost:8501)
streamlit run frontend\Home.py
```
macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`, same commands with `/` paths.

Open http://localhost:8501, **create an account** (the first account becomes admin), go to **Datasets** and upload `sample_data/sales_sample.csv` (or `.xlsx`). `sample_data/messy_customers.csv` is deliberately dirty: try it on **Data cleaning**.

### Enable AI (optional)
Set one key in `.env` (never in code or the browser) and restart the API:
```
ANTHROPIC_API_KEY=...        # or GROQ_API_KEY=...
```
`ANTHROPIC_MODEL` / `GROQ_MODEL` are configurable. **Account & system** shows the active mode. Without a key the app runs in basic mode.
**Privacy:** the AI receives column names, types, a few example values (`LLM_SEND_SAMPLE_VALUES=false` disables values) and at most 25 result rows for explanations; never the full dataset.

## Testing
```powershell
pytest                                              # everything (SQLite)
pytest --cov=backend/app --cov-report=term-missing  # with coverage
ruff check .; ruff format --check .
$env:TEST_POSTGRES=1; pytest tests/integration tests/unit/test_postgres.py   # real PostgreSQL (embedded via pgserver)
```
AI features are tested with a scripted fake LLM and mocked HTTP transports. **No real Anthropic/Groq call has been made**; confirm your key and model name work in your environment.

## PostgreSQL
```
pip install -r requirements\postgres.txt
METADATA_DB_URL=postgresql+psycopg://user:PASSWORD@host:5432/datamind
ANALYTICS_DB_URL=postgresql+psycopg://user:PASSWORD@host:5432/datamind
```
Recommended: a role with `SELECT` only on the analytics tables, set as `ANALYTICS_READONLY_DB_URL` (tested: writes are denied by the database itself). Passwords are masked in logs; use `SECRETS_DIR` for file-based secrets.

## Docker / deployment
```powershell
Copy-Item .env.example .env     # set SECRET_KEY (>=32 chars) and POSTGRES_PASSWORD, optionally an AI key
docker compose up --build       # UI :8501, API :8000, PostgreSQL volume
```
**The Docker files have not been built in the authoring environment** (no Docker there); expect small fixes on first build.
Production checklist: `APP_ENV=production` (refuses to start without a strong `SECRET_KEY`, enables HSTS); TLS at a reverse proxy; proxy body-size limit >= `MAX_UPLOAD_MB`; `ENABLE_DOCS=false`; `ALLOW_REGISTRATION=false` once users exist; use several API workers only after moving rate limiting to the proxy (built-in limiter is per process); back up the Postgres volume and `/app/data`.

## API
Interactive docs at `/docs`. Errors: `{"error": {"code", "message"}}`. All `/api/v1/datasets/**` routes need `Authorization: Bearer <token>` (from `POST /api/v1/auth/login`) and return 404 for other users' data.
Groups: `auth`, `datasets`, `.../quality`, `.../cleaning/{suggestions,preview,apply,history,reset}`, `.../eda`, `.../dashboard/{kpis,chart,filter-options,suggestions}`, `.../sql/{ask,run,history,schema}`, `.../chat`, `/conversations`, `.../ml/{anomalies,clusters,regression,classification,runs}`, `.../insights`, `.../export/{csv,xlsx}`, `.../report/{pdf,eda.xlsx}`, `/ai/status`, `/health`.

## Known limitations and security notes
- Not verified: Docker build, real LLM providers, a real browser session (UI tested with Streamlit AppTest; no screenshots), Excel/PDF in desktop apps (read back programmatically; PDF pages also inspected visually).
- Only the first non-empty sheet of a workbook is loaded; `.xls`/`.xlsm` and UTF-16 CSVs are rejected.
- Auth is basic: JWT in the Streamlit session, no refresh/revocation, password reset or email verification; rate limits are in-memory per process.
- Starlette buffers multipart bodies before size checks: set a body-size limit on the reverse proxy.
- Analyses sample deterministically above `ANALYSIS_MAX_ROWS`; cleaning and exports use all rows; ML trains on at most 20,000 rows.
- Insights and ML describe associations, not causes. AI wording can still be wrong; figures are checked against computed facts, wording is not.
- CSV exports prefix formula-like text cells with `'` by default (`safe=false` disables).
- Schema upgrades use a small additive helper, not Alembic.

## License
Add a license of your choice before publishing.
