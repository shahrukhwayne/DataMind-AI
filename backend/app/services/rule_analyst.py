"""Basic (non-AI) analytical mode: maps common business questions to SQL with deterministic rules.

Used when no LLM key is configured, or when the AI provider is unavailable. It understands a fixed set
of question shapes (counts, totals/averages, group-bys, top-N, trends over time, distributions,
missing values, correlations, dataset overview). Anything else gets an honest "I can't answer that
in basic mode" with examples; it never guesses.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

from app.services.datastore import ColumnMeta, DatasetContext
from app.services.eda import strength

ADDITIVE = re.compile(r"revenue|sales|amount|total|profit|cost|quantity|qty|units|spend|income|price", re.I)
_AGG_WORDS = [
    (r"\b(average|avg|mean)\b", "AVG"), (r"\b(total|sum|combined)\b", "SUM"),
    (r"\b(maximum|max|highest|largest|biggest|most)\b", "MAX"), (r"\b(minimum|min|lowest|smallest|least)\b", "MIN"),
]  # fmt: skip
_BY = re.compile(r"\b(by|per|each|across|grouped by|group by|split by|breakdown by|broken down by|for every)\b")
_TOPN = re.compile(r"\b(top|bottom|best|worst)\s*(\d+)?\b|\b(\d+)\s+(highest|lowest|best|worst)\b")
_TREND = re.compile(
    r"\b(trend|over time|monthly|per month|by month|each month|yearly|by year|per year|annual|daily|by day|per day|weekly|by week|per week|quarterly|by quarter)\b"
)

HELP = (
    "In basic mode I can answer questions such as: 'how many rows are there', 'average revenue', 'total sales by region', "
    "'top 5 products by revenue', 'monthly revenue trend', 'count of orders by region', 'distribution of product', "
    "'missing values', 'correlation between units and revenue', 'describe the dataset', 'distinct regions'. "
    "Configure an Anthropic or Groq API key to ask free-form questions."
)


@dataclass
class Plan:
    intent: str
    sql: str | None = None
    table: dict | None = None  # {"columns": [...], "rows": [[...]]} computed without SQL
    note: str | None = None
    unsupported: bool = False


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _lit(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", s.lower())).strip()


def _singular(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def _sing_text(s: str) -> str:
    return " ".join(_singular(w) for w in _norm(s).split())


class RuleAnalyst:
    def __init__(
        self,
        ctx: DatasetContext,
        dialect: str,
        values_lookup: Callable[[str], list[str]] | None = None,
        correlation: Callable[[str, str], tuple[float, int] | None] | None = None,
    ) -> None:
        self.ctx, self.dialect = ctx, dialect
        self._values, self._corr = values_lookup, correlation

    # -------------------------------------------------------------- matching
    def _match_columns(self, qs: str) -> list[tuple[int, ColumnMeta]]:
        spans = []
        for c in self.ctx.columns:
            for label in {_sing_text(c.original_name), _sing_text(c.name.replace("_", " "))}:
                if not label:
                    continue
                m = re.search(rf"(?<!\w){re.escape(label)}(?!\w)", qs)
                if m:
                    spans.append((len(label), m.start(), m.end(), c))
        spans.sort(key=lambda s: -s[0])
        taken: list[tuple[int, int]] = []
        chosen = []
        for _, start, end, c in spans:
            if any(start < e and end > s for s, e in taken) or any(c is x[1] for x in chosen):
                continue
            taken.append((start, end))
            chosen.append((start, c))
        return sorted(chosen, key=lambda x: x[0])

    def _value_filters(self, question: str, used: set[str]) -> list[str]:
        """Filters such as WHERE LOWER(region) = 'north' when the question mentions a known category value."""
        if not self._values:
            return []
        qn, out = f" {_norm(question)} ", []
        for c in self.ctx.columns:
            if c.detected_type != "categorical" or c.name in used or (c.n_unique and c.n_unique > 50):
                continue
            for value in self._values(c.name):
                v = _norm(value)
                if len(v) >= 2 and f" {v} " in qn:
                    out.append(f"LOWER(CAST({_q(c.name)} AS TEXT)) = {_lit(value.lower())}")
                    used.add(c.name)
                    break
        return out

    def _bucket(self, col: str, grain: str) -> str:
        fmt = {
            "day": ("%Y-%m-%d", "YYYY-MM-DD"),
            "month": ("%Y-%m", "YYYY-MM"),
            "year": ("%Y", "YYYY"),
            "week": ("%Y-%W", "IYYY-IW"),
        }.get(grain)
        if grain == "quarter":
            return (f"(strftime('%Y', {_q(col)}) || '-Q' || ((CAST(strftime('%m', {_q(col)}) AS INTEGER) + 2) / 3))" if self.dialect == "sqlite"
                    else f"to_char({_q(col)}, 'YYYY-\"Q\"Q')")  # fmt: skip
        return f"strftime('{fmt[0]}', {_q(col)})" if self.dialect == "sqlite" else f"to_char({_q(col)}, '{fmt[1]}')"

    @staticmethod
    def _agg(qs: str, measure: ColumnMeta | None) -> str:
        for pattern, agg in _AGG_WORDS:
            if re.search(pattern, qs):
                return agg
        return "SUM" if measure and ADDITIVE.search(measure.name) else "AVG"

    # ------------------------------------------------------------------ plan
    def plan(self, question: str) -> Plan:
        qs = _sing_text(question)
        matches = self._match_columns(qs)
        numeric = [(p, c) for p, c in matches if c.detected_type == "numeric"]
        dates = [c for c in self.ctx.columns if c.detected_type == "datetime"]
        by = _BY.search(qs)
        after = [c for p, c in matches if by and p > by.start()]
        before = [c for p, c in matches if by and p < by.start()]
        group = next((c for c in after if c.detected_type != "numeric"), None)
        if group is None and any(c.detected_type == "numeric" for c in after):
            group = next((c for c in before if c.detected_type != "numeric"), None)  # "top 3 products BY revenue"
        non_group = [(p, c) for p, c in numeric if c is not group]
        measure = non_group[0][1] if non_group else None
        used: set[str] = {group.name} if group else set()
        used |= {c.name for _, c in numeric}
        where = self._value_filters(question, used)
        where_sql = f" WHERE {' AND '.join(where)}" if where else ""
        agg = self._agg(qs, measure)

        def select(sql: str, intent: str) -> Plan:
            return Plan(intent=intent, sql=sql)

        if (
            re.search(
                r"\b(how many|number of|count of|total number)\b.*\b(row|record|entry|observation|line)\b|\brow count\b|\b(row|record)s? (are|is) there\b",
                qs,
            )
            and not group
        ):
            return select(f"SELECT COUNT(*) AS row_count FROM data{where_sql}", "row_count")
        if re.search(r"\b(missing|null|empty|blank|incomplete)\b", qs):
            cols = self.ctx.columns[:60]
            parts = [
                f"SELECT {_lit(c.original_name)} AS column_name, SUM(CASE WHEN {_q(c.name)} IS NULL THEN 1 ELSE 0 END) AS missing_values FROM data"
                for c in cols
            ]
            return select(" UNION ALL ".join(parts), "missing")
        if (
            re.search(r"\b(describe|summary|summarize|overview|tell me about|what is in|what columns)\b", qs)
            and not measure
        ):
            rows = [[c.original_name, c.detected_type, c.n_missing, c.n_unique] for c in self.ctx.columns]
            return Plan(
                "describe",
                table={"columns": ["column", "type", "missing", "unique"], "rows": rows},
                note=f"{self.ctx.row_count:,} rows and {len(self.ctx.columns)} columns.",
            )
        if re.search(r"\b(correlation|correlate|relationship|related)\b", qs) and len(numeric) >= 2 and self._corr:
            a, b = numeric[0][1], numeric[1][1]
            res = self._corr(a.name, b.name)
            if not res:
                return Plan(
                    "correlation",
                    unsupported=True,
                    note=f"Not enough paired values to correlate {a.original_name} and {b.original_name}.",
                )
            r, n = res
            return Plan(
                "correlation",
                table={
                    "columns": ["column_a", "column_b", "pearson_r", "pairs", "strength"],
                    "rows": [[a.original_name, b.original_name, round(r, 4), n, strength(r)]],
                },
                note="Pearson correlation measures linear association; it does not show causation.",
            )
        if _TREND.search(qs) and dates:
            grain = (
                "year"
                if re.search(r"year|annual", qs)
                else "quarter"
                if "quarter" in qs
                else "week"
                if "week" in qs
                else "day"
                if re.search(r"daily|by day|per day", qs)
                else "month"
            )
            d = dates[0]
            if measure:
                expr, alias = f"{agg}({_q(measure.name)})", f"{agg.lower()}_{measure.name}"
            else:
                expr, alias = "COUNT(*)", "records"
            w = f" WHERE {_q(d.name)} IS NOT NULL" + (f" AND {' AND '.join(where)}" if where else "")
            return select(
                f"SELECT {self._bucket(d.name, grain)} AS period, {expr} AS {_q(alias)} FROM data{w} GROUP BY 1 ORDER BY 1",
                "trend",
            )
        top = _TOPN.search(qs)
        if top:
            n = int(top.group(2) or top.group(3) or 5)
            desc = (top.group(1) or top.group(4)) in ("top", "best", "highest", None)
            order = "DESC" if desc else "ASC"
            n = max(1, min(n, 100))
            if group and measure:
                alias = f"{agg.lower()}_{measure.name}"
                return select(
                    f"SELECT {_q(group.name)}, {agg}({_q(measure.name)}) AS {_q(alias)} FROM data{where_sql} GROUP BY {_q(group.name)} ORDER BY {_q(alias)} {order} LIMIT {n}",
                    "top_n",
                )
            if group:
                return select(
                    f"SELECT {_q(group.name)}, COUNT(*) AS records FROM data{where_sql} GROUP BY {_q(group.name)} ORDER BY records {order} LIMIT {n}",
                    "top_n",
                )
            if measure:
                return select(f"SELECT * FROM data{where_sql} ORDER BY {_q(measure.name)} {order} LIMIT {n}", "top_n")
        if re.search(r"\b(unique|distinct)\b", qs):
            col = next((c for _, c in matches), None)
            if col:
                if re.search(r"\b(list|which|what|show)\b", qs):
                    return select(
                        f"SELECT DISTINCT {_q(col.name)} FROM data WHERE {_q(col.name)} IS NOT NULL ORDER BY 1 LIMIT 50",
                        "distinct_list",
                    )
                return select(
                    f"SELECT COUNT(DISTINCT {_q(col.name)}) AS {_q('distinct_' + col.name)} FROM data", "distinct_count"
                )
        if group and measure:
            alias = f"{agg.lower()}_{measure.name}"
            return select(
                f"SELECT {_q(group.name)}, {agg}({_q(measure.name)}) AS {_q(alias)} FROM data{where_sql} GROUP BY {_q(group.name)} ORDER BY {_q(alias)} DESC LIMIT 50",
                "group_agg",
            )
        cat = group or next((c for _, c in matches if c.detected_type in ("categorical", "boolean")), None)
        if cat and (
            group or re.search(r"\b(distribution|breakdown|count|how many|number of|frequency|share|split)\b", qs)
        ):
            return select(
                f"SELECT {_q(cat.name)}, COUNT(*) AS records FROM data{where_sql} GROUP BY {_q(cat.name)} ORDER BY records DESC LIMIT 50",
                "count_by",
            )
        if measure and (
            any(re.search(p, qs) for p, _ in _AGG_WORDS) or re.search(r"\b(what is|what's|show|give)\b", qs)
        ):
            return select(
                f"SELECT {agg}({_q(measure.name)}) AS {_q(agg.lower() + '_' + measure.name)} FROM data{where_sql}",
                "aggregate",
            )
        if re.search(r"\b(count|how many|number of)\b", qs):
            return select(f"SELECT COUNT(*) AS records FROM data{where_sql}", "row_count")
        return Plan("unsupported", unsupported=True, note=HELP)


# ----------------------------------------------------------------- explanations
def fmt_number(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}"
    return str(v)


def rule_explain(columns: list[str], rows: list[list], truncated: bool, note: str | None = None) -> str:
    """Template explanation built only from the result table."""
    if not rows:
        return "The query returned no rows. The filters may be too strict, or the data may not contain that value."
    if len(rows) == 1:
        text = "; ".join(f"{c} = {fmt_number(v)}" for c, v in zip(columns, rows[0], strict=True)) + "."
    else:
        text = f"Returned {len(rows)} rows"
        numeric_idx = [
            i
            for i in range(len(columns))
            if all(isinstance(r[i], int | float) and not isinstance(r[i], bool) for r in rows if r[i] is not None)
            and any(r[i] is not None for r in rows)
        ]
        if numeric_idx and len(columns) >= 2:
            i = numeric_idx[-1]
            label_i = 0 if i != 0 else 1
            ranked = sorted((r for r in rows if r[i] is not None), key=lambda r: r[i])
            text += f". Highest {columns[i]}: {ranked[-1][label_i]} ({fmt_number(ranked[-1][i])}); lowest: {ranked[0][label_i]} ({fmt_number(ranked[0][i])})"
        text += "."
    if truncated:
        text += " The result was truncated to the row limit."
    return text + (f" {note}" if note else "")


# ------------------------------------------------------------ chart recommendation
_DATE_LIKE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?([ T].*)?$|^\d{4}-Q\d$")


def recommend_chart(columns: list[str], rows: list[list], question: str = "") -> dict | None:
    """Pick a sensible chart from the *shape* of a result. Deterministic; refers only to result columns."""
    if len(rows) < 2 or not columns:
        return None
    kinds = []
    for i in range(len(columns)):
        vals = [r[i] for r in rows if r[i] is not None]
        if vals and all(isinstance(v, int | float) and not isinstance(v, bool) for v in vals):
            kinds.append("num")
        elif vals and all(isinstance(v, str) and _DATE_LIKE.match(v) for v in vals):
            kinds.append("time")
        else:
            kinds.append("cat")
    nums = [i for i, k in enumerate(kinds) if k == "num"]
    times = [i for i, k in enumerate(kinds) if k == "time"]
    cats = [i for i, k in enumerate(kinds) if k == "cat"]
    if times and nums:
        return {"type": "line", "x": columns[times[0]], "y": columns[nums[0]], "title": f"{columns[nums[0]]} over time"}
    if cats and nums and len(rows) <= 60:
        wants_share = re.search(r"\b(share|proportion|percentage|breakdown|split|composition)\b", question.lower())
        if wants_share and len(rows) <= 6 and all((r[nums[0]] or 0) >= 0 for r in rows):
            return {
                "type": "pie",
                "x": columns[cats[0]],
                "y": columns[nums[0]],
                "title": f"{columns[nums[0]]} by {columns[cats[0]]}",
            }
        return {
            "type": "bar",
            "x": columns[cats[0]],
            "y": columns[nums[0]],
            "title": f"{columns[nums[0]]} by {columns[cats[0]]}",
        }
    if len(nums) >= 2 and not cats and len(rows) >= 5:
        return {
            "type": "scatter",
            "x": columns[nums[0]],
            "y": columns[nums[1]],
            "title": f"{columns[nums[1]]} vs {columns[nums[0]]}",
        }
    if len(nums) == 1 and len(columns) == 1 and len(rows) >= 10:
        return {"type": "histogram", "x": columns[nums[0]], "y": None, "title": f"Distribution of {columns[nums[0]]}"}
    return None
