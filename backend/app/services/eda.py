"""Exploratory data analysis. Every statement in the narrative is derived from a computed number."""

import math

import numpy as np
import pandas as pd

from app.services import outliers as outlier_lib
from app.services.datastore import ColumnMeta, json_safe

MAX_CORR_COLUMNS = 30
MAX_CAT_LEVELS = 30
MAX_RELATION_CATEGORICALS = 8


def _f(x) -> float | None:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) or pd.isna(x) else float(x)


def skew_label(skew: float | None) -> str:
    if skew is None:
        return "unknown"
    a = abs(skew)
    if a < 0.5:
        return "approximately symmetric"
    side = "right" if skew > 0 else "left"
    return f"{'highly' if a >= 1 else 'moderately'} {side}-skewed"


def strength(r: float) -> str:
    a = abs(r)
    return "strong" if a >= 0.7 else "moderate" if a >= 0.4 else "weak" if a >= 0.2 else "negligible"


def numeric_summary(s: pd.Series) -> dict:
    x = pd.to_numeric(s, errors="coerce").astype("float64")
    nn = x.dropna()
    base = {"count": int(len(nn)), "missing": int(x.isna().sum())}
    if nn.empty:
        return base | {
            k: None
            for k in (
                "mean",
                "median",
                "mode",
                "mode_count",
                "std",
                "min",
                "q1",
                "q3",
                "max",
                "iqr",
                "skew",
                "kurtosis",
                "outliers_iqr",
                "distribution",
            )
        }
    modes = nn.mode()
    q1, q3 = nn.quantile(0.25), nn.quantile(0.75)
    skew = _f(nn.skew()) if len(nn) > 2 else None
    return base | {
        "mean": _f(nn.mean()),
        "median": _f(nn.median()),
        "mode": _f(modes.iloc[0]),
        "mode_count": int((nn == modes.iloc[0]).sum()),
        "std": _f(nn.std(ddof=1)) if len(nn) > 1 else None,
        "min": _f(nn.min()),
        "q1": _f(q1),
        "q3": _f(q3),
        "max": _f(nn.max()),
        "iqr": _f(q3 - q1),
        "skew": skew,
        "kurtosis": _f(nn.kurt()) if len(nn) > 3 else None,
        "outliers_iqr": int(outlier_lib.mask(nn, "iqr").sum()),
        "distribution": skew_label(skew),
    }


def histogram(s: pd.Series, max_bins: int = 40) -> dict | None:
    nn = pd.to_numeric(s, errors="coerce").dropna().astype("float64")
    if len(nn) < 2 or nn.nunique() < 2:
        return None
    edges = np.histogram_bin_edges(nn, bins="auto")
    if len(edges) - 1 > max_bins:
        edges = np.histogram_bin_edges(nn, bins=max_bins)
    if len(edges) - 1 < 5:
        edges = np.histogram_bin_edges(nn, bins=5)
    counts, edges = np.histogram(nn, bins=edges)
    return {"bin_edges": [float(e) for e in edges], "counts": [int(c) for c in counts]}


def categorical_summary(s: pd.Series, top: int = 10) -> dict:
    nn = s.dropna().astype(str)
    vc = nn.value_counts()
    n = int(len(nn))
    out = {
        "count": n,
        "missing": int(s.isna().sum()),
        "unique": int(len(vc)),
        "mode": None,
        "mode_pct": None,
        "entropy": None,
        "top_values": [],
    }
    if n:
        p = vc / n
        out |= {
            "mode": str(vc.index[0]),
            "mode_pct": round(100 * float(p.iloc[0]), 2),
            "entropy": round(float(-(p * np.log2(p)).sum() / math.log2(len(vc))), 4) if len(vc) > 1 else 0.0,
            "top_values": [
                {"value": str(v), "count": int(c), "pct": round(100 * c / n, 2)} for v, c in vc.head(top).items()
            ],
        }
    return out


def correlation(df: pd.DataFrame, numeric: list[str], method: str) -> dict | None:
    cols = [c for c in numeric if df[c].nunique(dropna=True) > 1][:MAX_CORR_COLUMNS]
    if len(cols) < 2:
        return None
    m = df[cols].apply(pd.to_numeric, errors="coerce").astype("float64").corr(method=method)
    pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            r = _f(m.loc[a, b])
            if r is not None:
                pairs.append(
                    {
                        "a": a,
                        "b": b,
                        "r": round(r, 4),
                        "strength": strength(r),
                        "direction": "positive" if r > 0 else "negative",
                    }
                )
    pairs.sort(key=lambda p: -abs(p["r"]))
    return {
        "method": method,
        "columns": cols,
        "matrix": [[None if _f(v) is None else round(float(v), 4) for v in row] for row in m.to_numpy()],
        "top_pairs": pairs[:15],
    }


def eta_squared(values: pd.Series, groups: pd.Series) -> float | None:
    d = pd.DataFrame({"v": pd.to_numeric(values, errors="coerce"), "g": groups.astype(str)}).dropna()
    if len(d) < 3 or d["g"].nunique() < 2:
        return None
    total = ((d["v"] - d["v"].mean()) ** 2).sum()
    if total == 0:
        return None
    between = d.groupby("g")["v"].apply(lambda x: len(x) * (x.mean() - d["v"].mean()) ** 2).sum()
    return _f(between / total)


def cramers_v(a: pd.Series, b: pd.Series) -> float | None:
    ct = pd.crosstab(a.astype(str), b.astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return None
    obs = ct.to_numpy().astype(float)
    n = obs.sum()
    expected = np.outer(obs.sum(1), obs.sum(0)) / n
    chi2 = ((obs - expected) ** 2 / expected).sum()
    return _f(math.sqrt(chi2 / (n * (min(obs.shape) - 1))))


def relationships(df: pd.DataFrame, columns: list[ColumnMeta], corr: dict | None) -> dict:
    cats = [
        c.name
        for c in columns
        if c.detected_type in ("categorical", "boolean") and 2 <= df[c.name].nunique() <= MAX_CAT_LEVELS
    ]
    nums = [c.name for c in columns if c.detected_type == "numeric" and df[c.name].nunique() > 1]
    num_cat = []
    for n in nums[:15]:
        for c in cats[:MAX_RELATION_CATEGORICALS]:
            e = eta_squared(df[n], df[c])
            if e is not None:
                num_cat.append(
                    {"numeric": n, "categorical": c, "eta_squared": round(e, 4), "strength": strength(math.sqrt(e))}
                )
    cat_cat = []
    use = cats[:MAX_RELATION_CATEGORICALS]
    for i, a in enumerate(use):
        for b in use[i + 1 :]:
            v = cramers_v(df[a], df[b])
            if v is not None:
                cat_cat.append({"a": a, "b": b, "cramers_v": round(v, 4), "strength": strength(v)})
    return {
        "numeric_categorical": sorted(num_cat, key=lambda r: -r["eta_squared"])[:15],
        "categorical_pairs": sorted(cat_cat, key=lambda r: -r["cramers_v"])[:10],
        "scatter_suggestions": [{"x": p["a"], "y": p["b"], "r": p["r"]} for p in (corr or {}).get("top_pairs", [])[:5]],
    }


def narrative(report: dict) -> list[dict]:
    """Plain-language findings. Each is a direct consequence of numbers present in the report."""
    out: list[dict] = []
    ov = report["overview"]
    out.append(
        {
            "level": "info",
            "text": f"The dataset has {ov['rows']:,} rows and {ov['columns']} columns "
            f"({len(report['numeric'])} numeric, {len(report['categorical'])} categorical/text, {len(report['datetime'])} date).",
            "columns": [],
        }
    )
    if ov.get("sampled"):
        out.append(
            {
                "level": "info",
                "text": f"Statistics were computed on a deterministic sample of {ov['analysed_rows']:,} rows.",
                "columns": [],
            }
        )
    sparse = [(c["column"], c["missing_pct"]) for c in report["missing"] if c["missing_pct"] >= 20]
    if sparse:
        out.append(
            {
                "level": "warning",
                "text": "High share of missing values: " + ", ".join(f"{n} ({p:.0f}%)" for n, p in sparse) + ".",
                "columns": [n for n, _ in sparse],
            }
        )
    for n in report["numeric"]:
        if n["skew"] is not None and abs(n["skew"]) >= 1:
            out.append(
                {
                    "level": "info",
                    "text": f"'{n['column']}' is {n['distribution']} (skewness {n['skew']:.2f}); the median ({n['median']:,.4g}) is a better 'typical value' than the mean ({n['mean']:,.4g}).",
                    "columns": [n["column"]],
                }
            )
        if n["count"] and n["outliers_iqr"] / n["count"] > 0.05:
            out.append(
                {
                    "level": "warning",
                    "text": f"'{n['column']}' has {n['outliers_iqr']} IQR outliers ({100 * n['outliers_iqr'] / n['count']:.1f}% of values).",
                    "columns": [n["column"]],
                }
            )
        if n["std"] == 0:
            out.append(
                {
                    "level": "warning",
                    "text": f"'{n['column']}' is constant and carries no information.",
                    "columns": [n["column"]],
                }
            )
    corr = report.get("correlation")
    for p in (corr or {}).get("top_pairs", [])[:3]:
        if abs(p["r"]) >= 0.5:
            out.append(
                {
                    "level": "info",
                    "text": f"'{p['a']}' and '{p['b']}' show a {p['strength']} {p['direction']} {corr['method']} correlation (r = {p['r']:.2f}). Correlation does not imply causation.",
                    "columns": [p["a"], p["b"]],
                }
            )
    for c in report["categorical"]:
        if c["mode_pct"] is not None and c["mode_pct"] >= 80 and c["unique"] > 1:
            out.append(
                {
                    "level": "info",
                    "text": f"'{c['column']}' is dominated by '{c['mode']}' ({c['mode_pct']:.0f}% of rows).",
                    "columns": [c["column"]],
                }
            )
        if c["unique"] == 1:
            out.append(
                {
                    "level": "warning",
                    "text": f"'{c['column']}' has a single value and carries no information.",
                    "columns": [c["column"]],
                }
            )
        elif c["count"] and c["unique"] / c["count"] > 0.9 and c["count"] > 20:
            out.append(
                {
                    "level": "info",
                    "text": f"'{c['column']}' is almost entirely unique values, so it is probably an identifier rather than a category.",
                    "columns": [c["column"]],
                }
            )
    for d in report["datetime"]:
        if d["min"]:
            out.append(
                {
                    "level": "info",
                    "text": f"'{d['column']}' spans {d['span_days']:,.0f} days, from {d['min'][:10]} to {d['max'][:10]}.",
                    "columns": [d["column"]],
                }
            )
    for r in report["relationships"]["numeric_categorical"][:2]:
        if r["eta_squared"] >= 0.14:
            out.append(
                {
                    "level": "info",
                    "text": f"'{r['categorical']}' explains about {100 * r['eta_squared']:.0f}% of the variation in '{r['numeric']}' (eta² = {r['eta_squared']:.2f}).",
                    "columns": [r["numeric"], r["categorical"]],
                }
            )
    return out


def build_eda(df: pd.DataFrame, columns: list[ColumnMeta], method: str = "pearson") -> dict:
    by_type = lambda *t: [c for c in columns if c.detected_type in t]  # noqa: E731
    numeric = [
        {"column": c.name, "original_name": c.original_name, **numeric_summary(df[c.name])} for c in by_type("numeric")
    ]
    categorical = [
        {"column": c.name, "original_name": c.original_name, "type": c.detected_type, **categorical_summary(df[c.name])}
        for c in by_type("categorical", "text", "boolean")
    ]
    dates = []
    for c in by_type("datetime"):
        nn = df[c.name].dropna()
        dates.append(
            {
                "column": c.name,
                "original_name": c.original_name,
                "missing": int(df[c.name].isna().sum()),
                "min": json_safe(nn.min()) if len(nn) else None,
                "max": json_safe(nn.max()) if len(nn) else None,
                "span_days": float((nn.max() - nn.min()).days) if len(nn) else 0.0,
                "unique": int(nn.nunique()),
            }
        )
    n = len(df)
    missing = [
        {
            "column": c.name,
            "missing": int(df[c.name].isna().sum()),
            "missing_pct": round(100 * df[c.name].isna().mean(), 2) if n else 0.0,
        }
        for c in columns
    ]
    corr = correlation(df, [c.name for c in by_type("numeric")], method)
    distributions = [{"column": s["column"], **(histogram(df[s["column"]]) or {})} for s in numeric]
    report = {
        "overview": {
            "rows": int(df.attrs.get("total_rows", n)),
            "analysed_rows": n,
            "columns": len(columns),
            "sampled": bool(df.attrs.get("sampled")),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()) if n else 0,
        },
        "numeric": numeric,
        "categorical": categorical,
        "datetime": dates,
        "missing": missing,
        "correlation": corr,
        "distributions": distributions,
        "relationships": relationships(df, columns, corr),
    }
    report["narrative"] = narrative(report)
    return report
