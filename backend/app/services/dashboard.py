"""Dashboard backend: KPI cards, chart data, filter options and chart suggestions.

Charts are returned as plain aggregated data (never rendered server-side); the UI draws them.
Filters are applied with vectorised pandas operations only: no ``eval``, no SQL strings.
"""

import re

import numpy as np
import pandas as pd

from app.core.exceptions import BadRequestError
from app.schemas.dashboard import ChartSpec, Filter, Measure
from app.services.datastore import DatasetContext, json_safe
from app.services.eda import skew_label

MAX_SCATTER_POINTS = 5000
MAX_COLOR_SERIES = 8
_FREQ = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
_ADDITIVE = re.compile(r"revenue|sales|amount|total|profit|cost|quantity|qty|units|spend|income|price", re.I)
_ID_LIKE = re.compile(r"(^|_)(id|uuid|key|index|code)$", re.I)


# --------------------------------------------------------------------- filters
def apply_filters(df: pd.DataFrame, ctx: DatasetContext, filters: list[Filter]) -> pd.DataFrame:
    for f in filters:
        meta = ctx.col(f.column)
        s, kind = df[f.column], meta.detected_type
        op, v = f.op, f.value
        try:
            if op == "is_null":
                mask = s.isna()
            elif op == "not_null":
                mask = s.notna()
            elif kind == "numeric":
                mask = _numeric_mask(s, op, v)
            elif kind == "datetime":
                mask = _datetime_mask(s, op, v)
            else:
                mask = _text_mask(s, op, v, kind)
        except (TypeError, ValueError) as exc:
            raise BadRequestError(f"Invalid filter value for column '{f.column}' ({op}): {exc}") from exc
        df = df[mask.fillna(False).astype(bool)]
    return df


def _numeric_mask(s, op, v):
    num = lambda x: float(x)  # noqa: E731
    if op == "between":
        lo, hi = (num(i) for i in v)
        return (s >= lo) & (s <= hi)
    if op in ("in", "not_in"):
        m = s.isin([num(i) for i in v])
        return m if op == "in" else ~m
    ops = {"eq": s.eq, "ne": s.ne, "gt": s.gt, "gte": s.ge, "lt": s.lt, "lte": s.le}
    if op not in ops:
        raise ValueError(f"operator '{op}' does not apply to numeric columns")
    return ops[op](num(v))


def _datetime_mask(s, op, v):
    ts = lambda x: pd.Timestamp(x)  # noqa: E731
    if op == "between":
        lo, hi = (ts(i) for i in v)
        return (s >= lo) & (s <= hi)
    ops = {"eq": s.eq, "ne": s.ne, "gt": s.gt, "gte": s.ge, "lt": s.lt, "lte": s.le}
    if op not in ops:
        raise ValueError(f"operator '{op}' does not apply to date columns")
    return ops[op](ts(v))


def _text_mask(s, op, v, kind):
    if kind == "boolean":
        s = s.astype("object")
        vals = [bool(i) if not isinstance(i, str) else i.lower() == "true" for i in (v if isinstance(v, list) else [v])]
        m = s.isin(vals)
        return ~m if op in ("ne", "not_in") else m
    st = s.astype("string")
    if op == "contains":
        return st.str.contains(str(v), case=False, regex=False)
    if op in ("eq", "ne"):
        m = st == str(v)
        return m if op == "eq" else ~m
    if op in ("in", "not_in"):
        m = st.isin([str(i) for i in v])
        return m if op == "in" else ~m
    raise ValueError(f"operator '{op}' does not apply to text columns")


# ------------------------------------------------------------------ aggregation
def _agg(frame_or_group, y: str | None, agg: str):
    if agg == "count":
        return frame_or_group[y].count() if y else frame_or_group.size()
    if agg == "nunique":
        return frame_or_group[y].nunique()
    return getattr(frame_or_group[y], agg)()


def _check_y(ctx: DatasetContext, y: str | None, agg: str) -> None:
    if y is None:
        if agg not in ("count",):
            raise BadRequestError("Choose a value column (y), or use the 'count' aggregation.")
        return
    if agg in ("sum", "mean", "median", "min", "max") and ctx.col(y).detected_type != "numeric":
        raise BadRequestError(
            f"'{agg}' needs a numeric column but '{y}' is {ctx.col(y).detected_type}. Use 'count' or 'nunique'."
        )


def _auto_grain(s: pd.Series) -> str:
    span = (s.max() - s.min()).days if s.notna().any() else 0
    return "day" if span <= 62 else "month" if span <= 1100 else "year"


def _bucket(s: pd.Series, grain: str) -> pd.Series:
    return s.dt.to_period(_FREQ[grain]).dt.start_time


def _label(v) -> str:
    return json_safe(v) if isinstance(v, pd.Timestamp) else str(v)


def _series_name(_col, agg: str, y: str | None, ctx: DatasetContext) -> str:
    return f"{agg} of {ctx.col(y).original_name}" if y else "count of rows"


def _split_color(df: pd.DataFrame, color: str) -> pd.Series:
    top = df[color].astype(str).value_counts().head(MAX_COLOR_SERIES).index
    return df[color].astype(str).where(df[color].astype(str).isin(top), "Other")


# --------------------------------------------------------------------- charts
def build_chart(df: pd.DataFrame, ctx: DatasetContext, spec: ChartSpec) -> dict:
    df = apply_filters(df, ctx, spec.filters)
    warnings: list[str] = []
    if spec.x:
        ctx.col(spec.x)
    for c in (spec.y, spec.color):
        if c:
            ctx.col(c)
    result = {"type": spec.type, "rows_used": int(len(df)), "series": [], "warnings": warnings, "extras": {}}
    if df.empty:
        warnings.append("No rows match the current filters.")
        return result | {"title": "No data", "x_label": spec.x, "y_label": spec.y}
    {"bar": _bar, "line": _line, "scatter": _scatter, "pie": _pie, "histogram": _histogram}[spec.type](
        df, ctx, spec, result
    )
    return result


def _bar(df, ctx, spec, out):
    if not spec.x:
        raise BadRequestError("A bar chart needs an x column.")
    _check_y(ctx, spec.y, spec.agg)
    xcol = ctx.col(spec.x)
    work = df.copy()
    if xcol.detected_type == "datetime":
        work["__x"] = _bucket(work[spec.x], spec.date_grain or _auto_grain(work[spec.x]))
    else:
        work["__x"] = work[spec.x].astype("string").fillna("(missing)")
    if spec.color:
        work["__c"] = _split_color(work, spec.color)
    keys = ["__x"] + (["__c"] if spec.color else [])
    grouped = work.groupby(keys, dropna=False)
    values = _agg(grouped, spec.y, spec.agg).rename("v").reset_index()
    totals = values.groupby("__x")["v"].sum()
    if xcol.detected_type == "datetime" or spec.sort == "label":
        order = sorted(totals.index)
    else:
        order = list(totals.sort_values(ascending=spec.sort == "value_asc").index)
    truncated = len(order) > spec.top_n
    order = order[: spec.top_n]
    if truncated:
        out["warnings"].append(f"Showing the top {spec.top_n} of {len(totals)} categories.")
    values = values[values["__x"].isin(order)]
    labels = [_label(o) for o in order]
    if spec.color:
        for name, g in values.groupby("__c"):
            m = dict(zip(g["__x"], g["v"], strict=True))
            out["series"].append({"name": str(name), "x": labels, "y": [json_safe(m.get(o, 0)) for o in order]})
    else:
        m = dict(zip(values["__x"], values["v"], strict=True))
        out["series"].append(
            {"name": _series_name(None, spec.agg, spec.y, ctx), "x": labels, "y": [json_safe(m.get(o)) for o in order]}
        )
    out |= {
        "title": f"{_series_name(None, spec.agg, spec.y, ctx)} by {xcol.original_name}",
        "x_label": xcol.original_name,
        "y_label": _series_name(None, spec.agg, spec.y, ctx),
    }


def _line(df, ctx, spec, out):
    if not spec.x:
        raise BadRequestError("A line chart needs an x column (usually a date).")
    _check_y(ctx, spec.y, spec.agg)
    xcol = ctx.col(spec.x)
    work = df.dropna(subset=[spec.x]).copy()
    if xcol.detected_type == "datetime":
        grain = spec.date_grain or _auto_grain(work[spec.x])
        work["__x"] = _bucket(work[spec.x], grain)
        out["extras"]["date_grain"] = grain
    elif xcol.detected_type == "numeric":
        work["__x"] = work[spec.x]
    else:
        work["__x"] = work[spec.x].astype("string")
    if spec.color:
        work["__c"] = _split_color(work, spec.color)
    keys = ["__x"] + (["__c"] if spec.color else [])
    values = _agg(work.groupby(keys), spec.y, spec.agg).rename("v").reset_index().sort_values("__x")
    name = _series_name(None, spec.agg, spec.y, ctx)
    if spec.color:
        for cname, g in values.groupby("__c"):
            out["series"].append(
                {"name": str(cname), "x": [_label(v) for v in g["__x"]], "y": [json_safe(v) for v in g["v"]]}
            )
    else:
        out["series"].append(
            {"name": name, "x": [_label(v) for v in values["__x"]], "y": [json_safe(v) for v in values["v"]]}
        )
    out |= {"title": f"{name} over {xcol.original_name}", "x_label": xcol.original_name, "y_label": name}


def _scatter(df, ctx, spec, out):
    if not (spec.x and spec.y):
        raise BadRequestError("A scatter plot needs both x and y columns.")
    for c in (spec.x, spec.y):
        if ctx.col(c).detected_type != "numeric":
            raise BadRequestError(f"Scatter plots need numeric columns; '{c}' is {ctx.col(c).detected_type}.")
    cols = [spec.x, spec.y] + ([spec.color] if spec.color else [])
    d = df[cols].dropna(subset=[spec.x, spec.y])
    if len(d) > MAX_SCATTER_POINTS:
        out["warnings"].append(f"Showing {MAX_SCATTER_POINTS:,} of {len(d):,} points (evenly sampled).")
        d = d.iloc[:: int(np.ceil(len(d) / MAX_SCATTER_POINTS))]
    if spec.color:
        d = d.assign(__c=_split_color(d, spec.color))
        for name, g in d.groupby("__c"):
            out["series"].append(
                {"name": str(name), "x": [json_safe(v) for v in g[spec.x]], "y": [json_safe(v) for v in g[spec.y]]}
            )
    else:
        out["series"].append(
            {"name": "points", "x": [json_safe(v) for v in d[spec.x]], "y": [json_safe(v) for v in d[spec.y]]}
        )
    full = df[[spec.x, spec.y]].dropna()
    if len(full) > 2 and full[spec.x].nunique() > 1:
        slope, intercept = np.polyfit(full[spec.x].astype(float), full[spec.y].astype(float), 1)
        r = float(np.corrcoef(full[spec.x].astype(float), full[spec.y].astype(float))[0, 1])
        out["extras"]["trend"] = {
            "slope": float(slope),
            "intercept": float(intercept),
            "r": r if np.isfinite(r) else None,
            "n": int(len(full)),
        }
    out |= {
        "title": f"{ctx.col(spec.y).original_name} vs {ctx.col(spec.x).original_name}",
        "x_label": ctx.col(spec.x).original_name,
        "y_label": ctx.col(spec.y).original_name,
    }


def _pie(df, ctx, spec, out):
    if not spec.x:
        raise BadRequestError("A pie chart needs a category column (x).")
    _check_y(ctx, spec.y, spec.agg)
    if spec.y and spec.agg in ("mean", "median", "min", "max"):
        out["warnings"].append("Pie slices of an average are not parts of a whole; consider 'sum' or 'count'.")
    work = df.assign(__x=df[spec.x].astype("string").fillna("(missing)"))
    values = _agg(work.groupby("__x"), spec.y, spec.agg).sort_values(ascending=False)
    if (values < 0).any():
        raise BadRequestError("Pie charts cannot show negative values. Use a bar chart instead.")
    if len(values) > spec.top_n:
        other = values.iloc[spec.top_n :].sum()
        values = pd.concat([values.iloc[: spec.top_n], pd.Series({"Other": other})])
        out["warnings"].append(f"Smaller categories beyond the top {spec.top_n} are grouped as 'Other'.")
    total = float(values.sum())
    out["series"].append(
        {
            "name": _series_name(None, spec.agg, spec.y, ctx),
            "x": [str(i) for i in values.index],
            "y": [json_safe(v) for v in values],
        }
    )
    out["extras"]["pct"] = [round(100 * float(v) / total, 2) if total else 0.0 for v in values]
    out |= {
        "title": f"{_series_name(None, spec.agg, spec.y, ctx)} by {ctx.col(spec.x).original_name}",
        "x_label": ctx.col(spec.x).original_name,
        "y_label": None,
    }


def _histogram(df, ctx, spec, out):
    if not spec.x or ctx.col(spec.x).detected_type != "numeric":
        raise BadRequestError("A histogram needs a numeric column (x).")
    x = df[spec.x].dropna().astype(float)
    if x.nunique() < 2:
        raise BadRequestError(f"'{spec.x}' has fewer than two distinct values; a histogram would be empty.")
    edges = np.histogram_bin_edges(x, bins=spec.bins)
    out["extras"]["bin_edges"] = [float(e) for e in edges]
    centers = [float((a + b) / 2) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    if spec.color:
        groups = _split_color(df.loc[x.index], spec.color)
        for name in sorted(groups.unique()):
            counts, _ = np.histogram(x[groups == name], bins=edges)
            out["series"].append({"name": str(name), "x": centers, "y": [int(c) for c in counts]})
    else:
        counts, _ = np.histogram(x, bins=edges)
        out["series"].append({"name": "count", "x": centers, "y": [int(c) for c in counts]})
    out["extras"]["distribution"] = skew_label(float(x.skew()) if len(x) > 2 else None)
    out |= {
        "title": f"Distribution of {ctx.col(spec.x).original_name}",
        "x_label": ctx.col(spec.x).original_name,
        "y_label": "count",
    }


# ------------------------------------------------------------------------ KPIs
def _fmt_kind(name: str, agg: str) -> str:
    return (
        "currency"
        if agg in ("sum", "mean") and re.search(r"revenue|sales|amount|profit|cost|price|spend|income", name, re.I)
        else "number"
    )


def default_measures(ctx: DatasetContext, df: pd.DataFrame) -> list[Measure]:
    nums = [
        c
        for c in ctx.columns
        if c.detected_type == "numeric"
        and not _ID_LIKE.search(c.name)
        and not (df[c.name].nunique() == len(df) and len(df) > 20)
    ]
    nums.sort(key=lambda c: (0 if _ADDITIVE.search(c.name) else 1, c.position))
    return [Measure(column=c.name, agg="sum" if _ADDITIVE.search(c.name) else "mean") for c in nums[:3]]


def build_kpis(df: pd.DataFrame, ctx: DatasetContext, measures: list[Measure] | None, filters: list[Filter]) -> dict:
    total_rows = len(df)
    df = apply_filters(df, ctx, filters)
    use = measures or default_measures(ctx, df)
    dates = [c for c in ctx.columns if c.detected_type == "datetime"]
    kpis = [
        {
            "id": "rows",
            "label": "Records",
            "value": int(len(df)),
            "format": "number",
            "column": None,
            "agg": "count",
            "delta_pct": None,
            "delta_label": None,
        }
    ]
    for m in use:
        meta = ctx.col(m.column)
        _check_y(ctx, m.column, m.agg)
        value = json_safe(_agg(df, m.column, m.agg)) if len(df) else None
        delta = None
        if dates and len(df) and m.agg in ("sum", "mean", "count"):
            delta = _period_delta(df, dates[0].name, m)
        kpis.append(
            {
                "id": f"{m.agg}_{m.column}",
                "label": f"{m.agg.capitalize() if m.agg != 'nunique' else 'Distinct'} {meta.original_name}",
                "value": value,
                "format": _fmt_kind(m.column, m.agg),
                "column": m.column,
                "agg": m.agg,
                "delta_pct": delta[0] if delta else None,
                "delta_label": delta[1] if delta else None,
            }
        )
    if not measures:
        cats = sorted((c for c in ctx.columns if c.detected_type == "categorical"), key=lambda c: c.n_unique or 0)
        for c in [c for c in cats if (c.n_unique or 0) > 1][:1]:
            kpis.append(
                {
                    "id": f"nunique_{c.name}",
                    "label": f"Distinct {c.original_name}",
                    "value": int(df[c.name].nunique()),
                    "format": "number",
                    "column": c.name,
                    "agg": "nunique",
                    "delta_pct": None,
                    "delta_label": None,
                }
            )
        if dates and df[dates[0].name].notna().any():
            d = df[dates[0].name].dropna()
            kpis.append(
                {
                    "id": "date_range",
                    "label": f"{dates[0].original_name} range",
                    "value": f"{d.min():%Y-%m-%d} → {d.max():%Y-%m-%d}",
                    "format": "text",
                    "column": dates[0].name,
                    "agg": "range",
                    "delta_pct": None,
                    "delta_label": None,
                }
            )
    return {"total_rows": total_rows, "filtered_rows": int(len(df)), "kpis": kpis}


def _period_delta(df: pd.DataFrame, date_col: str, m: Measure) -> tuple[float, str] | None:
    d = df.dropna(subset=[date_col])
    if d.empty:
        return None
    months = d.assign(__p=d[date_col].dt.to_period("M"))
    per = months.groupby("__p")
    s = _agg(per, m.column, m.agg)
    if len(s) < 2:
        return None
    last, prev = float(s.iloc[-1]), float(s.iloc[-2])
    if prev == 0 or not np.isfinite(prev) or not np.isfinite(last):
        return None
    return round(100 * (last - prev) / abs(prev), 2), f"{s.index[-1]} vs {s.index[-2]}"


# ------------------------------------------------------------ options & ideas
def filter_options(df: pd.DataFrame, ctx: DatasetContext) -> list[dict]:
    out = []
    for c in ctx.columns:
        s = df[c.name]
        item = {
            "column": c.name,
            "original_name": c.original_name,
            "type": c.detected_type,
            "n_unique": int(s.nunique()),
        }
        nn = s.dropna()
        if c.detected_type in ("numeric", "datetime") and len(nn):
            item |= {"min": json_safe(nn.min()), "max": json_safe(nn.max())}
        elif (
            c.detected_type in ("categorical", "boolean", "text")
            and c.detected_type != "text"
            or (c.detected_type == "text" and s.nunique() <= 50)
        ):
            vc = nn.astype(str).value_counts().head(50)
            item["values"] = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
        out.append(item)
    return out


def suggest_charts(df: pd.DataFrame, ctx: DatasetContext) -> list[dict]:
    measures = default_measures(ctx, df)
    dates = [c for c in ctx.columns if c.detected_type == "datetime"]
    cats = [
        c for c in ctx.columns if c.detected_type == "categorical" and 1 < (c.n_unique or df[c.name].nunique()) <= 30
    ]
    out: list[dict] = []
    if dates and measures:
        m = measures[0]
        out.append(
            {
                "title": f"{ctx.col(m.column).original_name} over time",
                "spec": {"type": "line", "x": dates[0].name, "y": m.column, "agg": m.agg},
            }
        )
    if cats and measures:
        out.append(
            {
                "title": f"{ctx.col(measures[0].column).original_name} by {cats[0].original_name}",
                "spec": {"type": "bar", "x": cats[0].name, "y": measures[0].column, "agg": measures[0].agg},
            }
        )
    for c in cats[:2]:
        if (c.n_unique or 0) <= 8:
            out.append(
                {
                    "title": f"Share of records by {c.original_name}",
                    "spec": {"type": "pie", "x": c.name, "agg": "count"},
                }
            )
            break
    if measures:
        out.append(
            {
                "title": f"Distribution of {ctx.col(measures[0].column).original_name}",
                "spec": {"type": "histogram", "x": measures[0].column},
            }
        )
    nums = [c for c in ctx.columns if c.detected_type == "numeric" and not _ID_LIKE.search(c.name)]
    if len(nums) >= 2:
        out.append(
            {
                "title": f"{nums[1].original_name} vs {nums[0].original_name}",
                "spec": {"type": "scatter", "x": nums[0].name, "y": nums[1].name},
            }
        )
    return out
