"""Prompt construction for text-to-SQL, result explanation and insight narration."""

from app.services.datastore import DatasetContext

_DATE_HINTS = {
    "sqlite": "Dates are stored as 'YYYY-MM-DD HH:MM:SS' text. Use strftime('%Y-%m', col) for months, strftime('%Y', col) for years. Booleans are 0/1.",
    "postgresql": "Use date_trunc('month', col) or to_char(col, 'YYYY-MM') for periods. Booleans are true/false.",
}

SQL_SYSTEM = """You are a careful data analyst who writes {dialect} SQL.

Rules:
- Write exactly ONE read-only SELECT statement (a WITH clause is fine). No comments, no semicolons.
- Query only the table named data. Use only the columns listed below, spelled exactly as shown.
- Give computed columns clear aliases. Add ORDER BY for rankings and LIMIT when listing rows.
- Text comparisons: values can differ in case, so prefer LOWER(col) = 'value'.
- {date_hint}
- Never invent columns, tables or values. If the question cannot be answered from these columns, reply exactly:
  CANNOT_ANSWER: <one short reason>

Reply with one sentence describing your approach, then the query in a ```sql block.

{schema}"""

EXPLAIN_SYSTEM = """You explain query results to a business reader in plain English.
Rules: at most 110 words. Use ONLY numbers that appear in the result table below; never estimate, extrapolate or
invent figures. Do not claim causes; describe what the data shows. If the table says it was truncated, say so.
If it is empty, say that no rows matched. Do not repeat the SQL."""

INSIGHT_SYSTEM = """You are a business analyst writing for executives. You receive a JSON list of FACTS computed
from a dataset. Write using ONLY those facts.
Return ONLY a JSON object with this shape:
{"executive_summary": "<= 90 words",
 "insights": [{"text": "...", "fact_ids": ["F1"]}],
 "recommendations": [{"text": "...", "fact_ids": ["F2"], "priority": "high|medium|low"}]}
Rules: every insight and recommendation must cite the fact ids it relies on. Use only numbers present in the cited
facts. Do not invent causes; where a cause is unknown, recommend investigating it. 3-6 insights, 2-5 recommendations."""


def schema_block(ctx: DatasetContext, send_samples: bool) -> str:
    lines = [f"Table data ({ctx.row_count:,} rows). Columns:"]
    for c in ctx.columns:
        line = f"- {c.name}: {c.detected_type}"
        if c.original_name != c.name:
            line += f' (original header "{c.original_name}")'
        if send_samples and c.sample_values:
            line += "; examples: " + ", ".join(str(v)[:30] for v in c.sample_values[:5])
        lines.append(line)
    return "\n".join(lines)


def sql_system_prompt(ctx: DatasetContext, dialect: str, send_samples: bool) -> str:
    return SQL_SYSTEM.format(
        dialect={"postgresql": "PostgreSQL"}.get(dialect, "SQLite"),
        date_hint=_DATE_HINTS.get(dialect, _DATE_HINTS["sqlite"]),
        schema=schema_block(ctx, send_samples),
    )


def result_table(columns: list[str], rows: list[list], truncated: bool, max_rows: int = 25) -> str:
    shown = rows[:max_rows]
    lines = [" | ".join(columns), *(" | ".join("" if v is None else str(v)[:40] for v in r[:12]) for r in shown)]
    if len(rows) > max_rows or truncated:
        lines.append(f"... (showing {len(shown)} of {len(rows)}{'+' if truncated else ''} rows; result was truncated)")
    return "\n".join(lines)
