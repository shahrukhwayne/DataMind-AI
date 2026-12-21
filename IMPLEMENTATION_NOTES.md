# DataMind AI – conversational analyst update

## What changed

- Added `backend/app/services/analysis_planner.py` for bounded, schema-aware multi-step analysis planning.
- Diagnostic questions (for example, why/decline/factor/relationship questions) can request up to five SQL investigations.
- Every proposed statement still passes the existing `validate_sql()` safety gate and runs through the existing read-only `SqlExecutor` with its row cap and timeout.
- Added evidence-based synthesis. Unsupported numbers are detected and replaced with a direct summary of returned evidence.
- Chat history now gives the model previous natural-language findings as well as any previous validated SQL, improving follow-up references.
- The AI Analyst chat page now renders text, errors and warnings only. SQL, data tables and charts remain available in the separate SQL/analysis areas.
- Added unit and integration tests for bounded plan parsing, routing and text-only multi-step output.

## Apply the update

1. Make a backup of your current project folder.
2. Extract this ZIP into a new folder first, or merge the updated source files into your existing project.
3. Keep your existing local `.env` file; it is intentionally not included in this ZIP.
4. Activate your existing virtual environment and install/update dependencies from your project's requirements if needed.
5. Run the backend and Streamlit frontend using your existing commands.

## Validation performed here

- All Python files passed Python AST parsing and `compileall` syntax checks.
- Planner helper smoke checks passed.
- The full pytest suite was not run in this environment because `sqlglot` is not installed here. Run the project tests locally after applying the update.

## Security

Do not commit or share `.env`. Keep API keys only in your local environment file or secret manager.


## Conversational dataset-quality guidance update

The AI Analyst now routes dataset-cleaning, data-quality, missing-value, duplicate, outlier, and dataset-overview questions to a dedicated profile-based response path instead of forcing them through text-to-SQL. It computes bounded quality facts from the selected dataset version (including missing-value counts, duplicate rows in inspected data, numeric ranges, and sampling scope), then asks the configured LLM to explain those facts and recommend a safe cleaning workflow. If no LLM is configured or the provider fails, a deterministic factual guidance response is returned. This path does not modify uploaded data. Normal analytical questions continue through the existing validated SQL and bounded multi-step paths.
