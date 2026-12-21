"""The analyst: natural-language question -> validated SQL -> result -> explanation.

Pipeline (AI mode):   question -> LLM writes SQL -> VALIDATE -> read-only EXECUTE -> LLM explains (grounded)
Pipeline (basic mode): question -> rule-based planner -> VALIDATE -> read-only EXECUTE -> template explanation

* The LLM's SQL is untrusted input and always goes through ``validate_sql`` (see sql_validator).
* One automatic repair attempt feeds a validation/execution error back to the model.
* If the AI provider fails, the question falls back to basic mode and the user is told so.
* Explanations are checked: numbers that do not occur in the result table are flagged.
"""

import json
import logging
import re
import time
import uuid

import pandas as pd

import sqlalchemy as sa

from app.config import Settings
from app.core.exceptions import AppError, LLMError, LLMUnavailableError, QueryExecutionError, SqlRejectedError
from app.db.models import QueryHistory
from app.db.session import Database
from app.llm import prompts
from app.llm.base import ChatMessage, LLMClient
from app.schemas.ai import Answer
from app.services.analysis_planner import (
    evidence_payload, needs_multi_step, parse_plan, plan_system_prompt, synthesis_system_prompt,
)
from app.services.datastore import DatasetContext, DataStore, json_safe, safe_table_name
from app.services.grounding import unverified_numbers
from app.services.rule_analyst import RuleAnalyst, recommend_chart, rule_explain
from app.services.sql_executor import QueryResult, SqlExecutor
from app.services.sql_validator import ValidatedQuery, validate_sql

logger = logging.getLogger(__name__)
_FENCE = re.compile(r"```(?:sql)?\s*(.*?)```", re.S | re.I)
MAX_REPAIRS = 1


def extract_sql(reply: str) -> str | None:
    """The query from a model reply: a ```sql fence, or a bare statement."""
    m = _FENCE.search(reply)
    if m:
        return m.group(1).strip().rstrip(";").strip() or None
    text = reply.strip()
    for line_start in re.finditer(r"(?im)^\s*(with|select)\b", text):
        return text[line_start.start() :].strip().rstrip(";").strip()
    return None


class Analyst:
    def __init__(self, settings: Settings, db: Database, llm: LLMClient | None) -> None:
        self.settings, self.db, self.llm = settings, db, llm
        self.store = DataStore(settings, db)
        self.executor = SqlExecutor(db, settings.sql_max_rows, settings.sql_timeout_seconds)

    # ------------------------------------------------------------- primitives
    def _validate_and_run(self, ctx: DatasetContext, sql: str) -> tuple[ValidatedQuery, QueryResult]:
        validated = validate_sql(
            sql,
            real_table=safe_table_name(ctx.table),
            dialect=self.db.dialect.replace("postgresql", "postgres"),
            max_rows=self.settings.sql_max_rows,
        )
        return validated, self.executor.run(validated.sql)

    def _record(
        self,
        ctx: DatasetContext,
        owner_id: str,
        mode: str,
        question: str | None,
        generated: str | None,
        validated: ValidatedQuery | None,
        status: str,
        error: str | None,
        result: QueryResult | None,
    ) -> str:
        entry = QueryHistory(
            id=str(uuid.uuid4()),
            dataset_id=ctx.dataset_id,
            owner_id=owner_id,
            mode=mode,
            question=question,
            generated_sql=generated,
            executed_sql=validated.display_sql if validated else None,
            status=status,
            error=error,
            row_count=result.row_count if result else None,
            duration_ms=result.duration_ms if result else None,
        )
        with self.db.session() as session:
            session.add(entry)
            session.commit()
        return entry.id

    def _values_lookup(self, ctx: DatasetContext):
        cache: dict[str, list[str]] = {}

        def lookup(col: str) -> list[str]:
            if col not in cache:
                t = sa.table(safe_table_name(ctx.table), sa.column(col))
                with self.db.analytics_engine.connect() as conn:
                    cache[col] = [
                        str(r[0])
                        for r in conn.execute(sa.select(t.c[col]).where(t.c[col].is_not(None)).distinct().limit(200))
                    ]
            return cache[col]

        return lookup

    def _correlation(self, ctx: DatasetContext):
        def corr(a: str, b: str):
            df = self.store.load_frame(ctx, [a, b]).dropna()
            if len(df) < 3 or df[a].nunique() < 2 or df[b].nunique() < 2:
                return None
            return float(df[a].corr(df[b])), int(len(df))

        return corr

    # ----------------------------------------------------------------- manual
    def run_manual(self, ctx: DatasetContext, owner_id: str, sql: str) -> Answer:
        started = time.perf_counter()
        try:
            validated, result = self._validate_and_run(ctx, sql)
        except AppError as exc:
            hid = self._record(
                ctx,
                owner_id,
                "manual",
                None,
                sql,
                None,
                "rejected" if isinstance(exc, SqlRejectedError) else "error",
                exc.message,
                None,
            )
            return Answer(
                mode="manual",
                sql=sql,
                error=exc.message,
                error_code=exc.code,
                source=ctx.source,
                history_id=hid,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        hid = self._record(ctx, owner_id, "manual", None, sql, validated, "ok", None, result)
        return Answer(
            mode="manual",
            sql=validated.display_sql,
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            truncated=result.truncated,
            chart=recommend_chart(result.columns, result.rows),
            source=ctx.source,
            history_id=hid,
            duration_ms=result.duration_ms,
            warnings=["Results were truncated to the row limit."] if result.truncated else [],
        )

    # -------------------------------------------------------------------- ask
    def ask(
        self,
        ctx: DatasetContext,
        owner_id: str,
        question: str,
        history: list[ChatMessage] | None = None,
        explain: bool = True,
    ) -> Answer:
        started = time.perf_counter()
        warnings: list[str] = []
        answer: Answer | None = None
        if self._is_dataset_guidance_question(question):
            answer = self._ask_dataset_guidance(ctx, owner_id, question, history or [], warnings)
        elif self.llm:
            try:
                answer = self._ask_ai(ctx, owner_id, question, history or [], explain, warnings)
            except (LLMError, LLMUnavailableError) as exc:
                warnings.append(f"{exc.message} Switched to basic mode for this question.")
        if answer is None:
            answer = self._ask_rules(ctx, owner_id, question, warnings)
        answer.duration_ms = int((time.perf_counter() - started) * 1000)
        answer.source = ctx.source
        return answer

    def _ask_ai(self, ctx, owner_id, question, history, explain, warnings) -> Answer:
        # Some useful analyst questions are not requests for SQL. For these, profile
        # the actual dataset first and let the model explain the measured quality facts.
        if self._is_dataset_guidance_question(question):
            return self._ask_dataset_guidance(ctx, owner_id, question, history, warnings)
        if needs_multi_step(question):
            planned = self._ask_multi_step(ctx, owner_id, question, history, warnings)
            if planned is not None:
                return planned
            warnings.append("A multi-step plan could not be used; I tried the standard single-query analysis instead.")
        system = prompts.sql_system_prompt(ctx, self.db.dialect, self.settings.llm_send_sample_values)
        messages = [*history, ChatMessage("user", question)]
        attempts: list[dict] = []
        reply = self.llm.complete(system, messages)
        for repair in range(MAX_REPAIRS + 1):
            if reply.strip().upper().startswith("CANNOT_ANSWER"):
                reason = (
                    reply.split(":", 1)[-1].strip() or "the question cannot be answered from this dataset's columns."
                )
                hid = self._record(ctx, owner_id, "ai", question, None, None, "error", f"Cannot answer: {reason}", None)
                return Answer(
                    mode="ai",
                    question=question,
                    explanation=f"I can't answer that from this dataset: {reason}",
                    provider=self.llm.provider,
                    history_id=hid,
                    warnings=warnings,
                )
            sql = extract_sql(reply)
            if not sql:
                error: AppError = SqlRejectedError("The model did not return a SQL query.")
            else:
                try:
                    validated, result = self._validate_and_run(ctx, sql)
                    break
                except (SqlRejectedError, QueryExecutionError) as exc:
                    error = exc
                    attempts.append({"sql": sql, "error": exc.message})
            if repair == MAX_REPAIRS or "longer than" in error.message:
                hid = self._record(
                    ctx,
                    owner_id,
                    "ai",
                    question,
                    sql,
                    None,
                    "rejected" if isinstance(error, SqlRejectedError) else "error",
                    error.message,
                    None,
                )
                return Answer(
                    mode="ai",
                    question=question,
                    sql=sql,
                    error=error.message,
                    error_code=error.code,
                    attempts=attempts,
                    provider=self.llm.provider,
                    history_id=hid,
                    warnings=warnings,
                )
            messages += [
                ChatMessage("assistant", reply),
                ChatMessage("user", f"That query failed: {error.message} Return a corrected query in a ```sql block."),
            ]
            reply = self.llm.complete(system, messages)
        hid = self._record(ctx, owner_id, "ai", question, sql, validated, "ok", None, result)
        answer = Answer(
            mode="ai",
            question=question,
            sql=validated.display_sql,
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            truncated=result.truncated,
            attempts=attempts,
            provider=self.llm.provider,
            history_id=hid,
            warnings=warnings,
            chart=recommend_chart(result.columns, result.rows, question),
        )
        # NB: pydantic copies list fields, so warnings must be appended to ``answer.warnings`` from here on.
        if result.truncated:
            answer.warnings.append("Results were truncated to the row limit.")
        if explain:
            answer.explanation = self._explain_ai(question, answer, answer.warnings)
        return answer

    @staticmethod
    def _is_dataset_guidance_question(question: str) -> bool:
        q = question.casefold()
        patterns = (
            r"\bhow\s+(?:can\s+i|do\s+i|to)\s+(?:clean|prepare|preprocess)\b",
            r"\b(?:clean|cleaning|preprocess|preprocessing)\s+(?:my\s+)?data(?:set)?\b",
            r"\bdata\s+quality\b",
            r"\b(?:missing\s+values?|null\s+values?|duplicates?|duplicate\s+rows?|outliers?)\b",
            r"\b(?:describe|explain|profile|summari[sz]e)\s+(?:this\s+)?(?:my\s+)?dataset\b",
            r"\b(?:dataset|data)\s+(?:overview|quality|issues|problems)\b",
        )
        return any(re.search(pattern, q) for pattern in patterns)

    def _dataset_quality_profile(self, ctx: DatasetContext) -> dict:
        """Build bounded, factual quality metrics from the selected dataset version."""
        frame = self.store.load_frame(ctx, max_rows=self.settings.analysis_max_rows)
        sampled = bool(frame.attrs.get("sampled", False))
        inspected = int(len(frame))
        denominator = max(inspected, 1)
        missing = []
        numeric = []
        other = []
        for meta in ctx.columns[:60]:
            if meta.name not in frame.columns:
                continue
            series = frame[meta.name]
            count = int(series.isna().sum())
            item = {
                "column": meta.name,
                "detected_type": meta.detected_type,
                "missing_count_in_inspected_rows": count,
                "missing_percent_in_inspected_rows": round(count * 100 / denominator, 2),
                "distinct_values_in_inspected_rows": int(series.nunique(dropna=True)),
            }
            if count:
                missing.append(item)
            if meta.detected_type == "numeric":
                values = pd.to_numeric(series, errors="coerce").dropna()
                if not values.empty:
                    item.update({
                        "minimum": json_safe(values.min()),
                        "median": json_safe(values.median()),
                        "maximum": json_safe(values.max()),
                    })
                    numeric.append(item)
            else:
                other.append(item)
        profile = {
            "dataset_name": ctx.name,
            "selected_version": ctx.source,
            "total_dataset_rows": int(ctx.row_count),
            "total_columns": len(ctx.columns),
            "rows_inspected": inspected,
            "sampled": sampled,
            "duplicate_rows_in_inspected_rows": int(frame.duplicated().sum()),
            "columns_with_missing_values": sorted(
                missing, key=lambda x: x["missing_count_in_inspected_rows"], reverse=True
            )[:25],
            "numeric_column_ranges": numeric[:20],
            "other_columns": other[:25],
        }
        return profile

    def _ask_dataset_guidance(self, ctx, owner_id, question, history, warnings) -> Answer:
        profile = self._dataset_quality_profile(ctx)
        scope = (
            f"The dataset was sampled: these quality counts describe {profile['rows_inspected']} inspected rows "
            f"out of {profile['total_dataset_rows']} total rows. Do not present sample counts as full-dataset counts."
            if profile["sampled"] else
            f"All {profile['total_dataset_rows']} dataset rows were inspected."
        )
        profile_text = json.dumps(profile, ensure_ascii=False, default=str)
        system = f"""You are DataMind AI, a practical and careful data analyst.
The user asked a general dataset question, not necessarily a SQL question. Answer naturally and directly.
Use the measured dataset profile below as evidence. Explain relevant quality issues and give an ordered,
practical cleaning plan when asked how to clean the dataset. Do not claim a problem exists unless the profile
shows it. Do not invent columns, counts, percentages, causes, or values. If a metric was not measured, say so.
Do not execute or claim to execute cleaning. Never change the original or cleaned dataset. Explain that advice
is advisory and ask before any future destructive cleaning action. Do not mention SQL or internal routing.
{scope}
DATASET PROFILE (JSON):
{profile_text}"""
        if self.llm:
            try:
                reply = self.llm.complete(system, [*history, ChatMessage("user", question)], max_tokens=850).strip()
                bad = unverified_numbers(reply, [profile])
                if bad:
                    warnings.append("The generated answer contained figures not verified by the dataset profile; a factual profile summary is shown instead.")
                    reply = self._dataset_guidance_fallback(profile)
            except (LLMError, LLMUnavailableError) as exc:
                warnings.append(f"{exc.message} A dataset-based cleaning summary is shown instead.")
                reply = self._dataset_guidance_fallback(profile)
        else:
            reply = self._dataset_guidance_fallback(profile)
        hid = self._record(ctx, owner_id, "ai" if self.llm else "rule", question, None, None, "ok", None, None)
        return Answer(
            mode="ai" if self.llm else "rule", question=question, explanation=reply,
            provider=self.llm.provider if self.llm else None, history_id=hid, warnings=warnings,
            columns=[], rows=[], row_count=0, chart=None,
        )

    @staticmethod
    def _dataset_guidance_fallback(profile: dict) -> str:
        scope = (f"I inspected {profile['rows_inspected']} sampled rows out of {profile['total_dataset_rows']} total rows."
                 if profile["sampled"] else f"I inspected all {profile['total_dataset_rows']} rows.")
        lines = [f"**Dataset quality overview**\n\n{scope}",
                 f"The dataset contains {profile['total_columns']} columns.",
                 f"Duplicate rows found in the inspected data: {profile['duplicate_rows_in_inspected_rows']}."]
        missing = profile["columns_with_missing_values"]
        if missing:
            lines.append("**Columns with missing values:**")
            for item in missing[:10]:
                lines.append(
                    f"- `{item['column']}`: {item['missing_count_in_inspected_rows']} missing "
                    f"({item['missing_percent_in_inspected_rows']}% of inspected rows)."
                )
        else:
            lines.append("No missing values were found in the inspected rows.")
        lines.extend([
            "**Recommended cleaning workflow**",
            "1. Keep an unchanged backup of the uploaded dataset.",
            "2. Review the missing-value columns above; choose to fill or remove values based on what each field means.",
            "3. Inspect duplicate rows before removing them, because repeated transactions may be valid.",
            "4. Check column types, inconsistent category spelling/case, date formats, and numeric ranges.",
            "5. Re-run quality checks after applying changes and compare the cleaned result with the original.",
            "\nThis is a recommendation only. I have not modified your dataset."
        ])
        return "\n\n".join(lines)

    def _ask_multi_step(self, ctx, owner_id, question, history, warnings) -> Answer | None:
        """Run a bounded plan of validated SELECTs, then synthesize grounded text."""
        plan_reply = self.llm.complete(
            plan_system_prompt(ctx, self.db.dialect, self.settings.llm_send_sample_values),
            [*history, ChatMessage("user", question)],
            max_tokens=1200,
        )
        try:
            steps = parse_plan(plan_reply)
        except (ValueError, TypeError) as exc:
            logger.info("Multi-step plan rejected: %s", str(exc)[:200])
            return None
        if not steps:
            return None

        evidence: list[dict] = []
        for index, step in enumerate(steps, start=1):
            try:
                validated, result = self._validate_and_run(ctx, step["sql"])
            except (SqlRejectedError, QueryExecutionError) as exc:
                self._record(
                    ctx, owner_id, "ai", f"{question} [investigation {index}: {step['purpose']}]",
                    step["sql"], None,
                    "rejected" if isinstance(exc, SqlRejectedError) else "error", exc.message, None,
                )
                warnings.append(f"One investigation was skipped: {exc.message}")
                continue
            hid = self._record(
                ctx, owner_id, "ai", f"{question} [investigation {index}: {step['purpose']}]",
                step["sql"], validated, "ok", None, result,
            )
            evidence.append({"purpose": step["purpose"], "result": result, "history_id": hid})

        if not evidence:
            return None

        evidence_text = evidence_payload(evidence)
        synthesis = self.llm.complete(
            synthesis_system_prompt(),
            [ChatMessage("user", f"Question: {question}\n\nEvidence from the dataset:\n{evidence_text}")],
            max_tokens=900,
        ).strip()
        all_rows = [item["result"].rows for item in evidence]
        bad_numbers = unverified_numbers(synthesis, all_rows)
        if bad_numbers:
            warnings.append(
                "The generated summary included figures that could not be verified, so I replaced it with a direct evidence summary."
            )
            parts = []
            for item in evidence:
                result = item["result"]
                parts.append(f"**{item['purpose']}**")
                if not result.rows:
                    parts.append("No matching rows were returned.")
                    continue
                for row in result.rows[:5]:
                    parts.append("- " + "; ".join(
                        f"{column}: {value}" for column, value in zip(result.columns, row)
                    ))
                if result.truncated:
                    parts.append("- The result was truncated by the query row limit.")
            synthesis = "\n\n".join(parts)

        last_id = evidence[-1]["history_id"]
        return Answer(
            mode="ai",
            question=question,
            explanation=synthesis or "I could not produce a reliable text summary from the query results.",
            provider=self.llm.provider,
            history_id=last_id,
            warnings=warnings,
            # Chat is intentionally text-first: no SQL, result table or chart is exposed here.
            columns=[],
            rows=[],
            row_count=0,
            chart=None,
        )

    def _explain_ai(self, question: str, a: Answer, warnings: list[str]) -> str:
        table = prompts.result_table(a.columns, a.rows, a.truncated)
        try:
            text = self.llm.complete(
                prompts.EXPLAIN_SYSTEM,
                [ChatMessage("user", f"Question: {question}\n\nSQL:\n{a.sql}\n\nResult:\n{table}")],
                max_tokens=400,
            )
        except (LLMError, LLMUnavailableError) as exc:
            warnings.append(f"{exc.message} A template explanation is shown instead.")
            return rule_explain(a.columns, a.rows, a.truncated)
        bad = unverified_numbers(text, a.rows)
        if bad:
            warnings.append(
                "Some figures in the AI explanation could not be matched to the result table: "
                + ", ".join(bad[:5])
                + ". Check them against the table."
            )
        return text

    def _ask_rules(self, ctx, owner_id, question, warnings) -> Answer:
        planner = RuleAnalyst(ctx, self.db.dialect, self._values_lookup(ctx), self._correlation(ctx))
        plan = planner.plan(question)
        if plan.unsupported:
            hid = self._record(ctx, owner_id, "rule", question, None, None, "error", "unsupported question", None)
            return Answer(mode="rule", question=question, explanation=plan.note, warnings=warnings, history_id=hid)
        if plan.table:
            cols, rows = plan.table["columns"], plan.table["rows"]
            hid = self._record(
                ctx, owner_id, "rule", question, None, None, "ok", None, QueryResult(cols, rows, False, 0)
            )
            return Answer(
                mode="rule",
                question=question,
                columns=cols,
                rows=rows,
                row_count=len(rows),
                explanation=rule_explain(cols, rows, False, plan.note),
                chart=recommend_chart(cols, rows, question),
                warnings=warnings,
                history_id=hid,
            )
        try:
            validated, result = self._validate_and_run(ctx, plan.sql)
        except AppError as exc:  # a planner bug must never become an unsafe query or a 500
            hid = self._record(ctx, owner_id, "rule", question, plan.sql, None, "error", exc.message, None)
            return Answer(
                mode="rule",
                question=question,
                sql=plan.sql,
                error=exc.message,
                error_code=exc.code,
                warnings=warnings,
                history_id=hid,
            )
        hid = self._record(ctx, owner_id, "rule", question, plan.sql, validated, "ok", None, result)
        return Answer(
            mode="rule",
            question=question,
            sql=validated.display_sql,
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            truncated=result.truncated,
            explanation=rule_explain(result.columns, result.rows, result.truncated),
            warnings=warnings,
            chart=recommend_chart(result.columns, result.rows, question),
            history_id=hid,
        )

    # ---------------------------------------------------------------- history
    def history(self, dataset_id: str, owner_id: str, limit: int = 50) -> list[dict]:
        with self.db.session() as session:
            rows = session.scalars(
                sa.select(QueryHistory)
                .where(QueryHistory.dataset_id == dataset_id, QueryHistory.owner_id == owner_id)
                .order_by(QueryHistory.created_at.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "id": r.id,
                    "mode": r.mode,
                    "question": r.question,
                    "sql": r.executed_sql or r.generated_sql,
                    "status": r.status,
                    "error": r.error,
                    "row_count": r.row_count,
                    "duration_ms": r.duration_ms,
                    "created_at": json_safe(r.created_at),
                }
                for r in rows
            ]


__all__ = ["Analyst", "extract_sql"]
