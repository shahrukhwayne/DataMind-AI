"""Data quality analysis: missing values, duplicates, type problems, inconsistent categories, outliers.

The quality score is a transparent weighted sum (all components are 0..1):

    completeness 35%  - 1 - missing cells / all cells
    uniqueness   20%  - 1 - duplicate rows / rows
    validity     20%  - 1 - (columns with type issues or placeholder tokens) / columns
    consistency  15%  - 1 - (text columns with inconsistent categories or stray whitespace) / text columns
    outliers     10%  - 1 - min(1, 5 * IQR-outlier cells / numeric cells)   (outliers are not necessarily errors)
"""

import difflib
import re
import unicodedata
from collections import Counter

import numpy as np
import pandas as pd

from app.services import outliers as outlier_lib
from app.services.datastore import ColumnMeta

WEIGHTS = {"completeness": 0.35, "uniqueness": 0.20, "validity": 0.20, "consistency": 0.15, "outliers": 0.10}
PLACEHOLDER_TOKENS = (
    "na", "n/a", "none", "null", "nan", "-", "--", "?", "??", "unknown", "missing", "not available", "undefined",
    "tbd", "nil", "#n/a",
)  # fmt: skip
SAMPLE_ROWS = 50_000
MAX_CATEGORY_UNIQUE = 200
BOOL_TOKENS = {"y": True, "n": False, "yes": True, "no": False, "true": True, "false": False, "t": True, "f": False}
_CURRENCY = re.compile(r"[\s$€£₹¥]")
_THOUSANDS = re.compile(r"[+-]?\d{1,3}(,\d{3})+(\.\d+)?")
_NUMBERISH = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATEISH = re.compile(r"\d")


# ------------------------------------------------------------------ coercions
def _clean_number(value: object) -> float:
    s = str(value).strip()
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1]
    s = _CURRENCY.sub("", s).rstrip("%")
    if _THOUSANDS.fullmatch(s):
        s = s.replace(",", "")
    if not _NUMBERISH.fullmatch(s):
        return np.nan
    num = float(s)
    return -num if negative else num


def coerce_numeric(series: pd.Series) -> pd.Series:
    """Parse text such as ``$1,200.50``, ``12%`` or ``(5)`` into numbers; unparseable values become NaN."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype("float64")
    uniques = series.dropna().unique()
    mapping = {u: _clean_number(u) for u in uniques}
    return series.map(mapping).astype("float64")


def coerce_datetime(series: pd.Series, dayfirst: bool = False) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=dayfirst, utc=False)
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed


def coerce_boolean(series: pd.Series) -> pd.Series:
    lowered = series.astype("string").str.strip().str.lower()
    return lowered.map(BOOL_TOKENS).astype("boolean")


# ----------------------------------------------------------------- categories
def _norm_key(value: str) -> str:
    s = unicodedata.normalize("NFKC", str(value)).casefold()
    s = re.sub(r"[_\-./,]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def category_groups(series: pd.Series, fuzzy_threshold: float | None = None) -> list[dict]:
    """Groups of distinct values that probably mean the same thing (case, spacing, punctuation, typos)."""
    counts = series.dropna().astype(str).value_counts()
    if counts.empty or len(counts) > MAX_CATEGORY_UNIQUE:
        return []
    keys: dict[str, list[str]] = {}
    for value in counts.index:
        keys.setdefault(_norm_key(value), []).append(value)

    parent = {k: k for k in keys}

    def find(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    similar: set[str] = set()
    if fuzzy_threshold:
        ordered = sorted(keys)
        for i, a in enumerate(ordered):
            for b in ordered[i + 1 :]:
                if len(a) < 4 or len(b) < 4 or abs(len(a) - len(b)) > 2:
                    continue
                m = difflib.SequenceMatcher(None, a, b)
                if m.quick_ratio() >= fuzzy_threshold and m.ratio() >= fuzzy_threshold:
                    parent[find(b)] = find(a)
                    similar.update((a, b))

    merged: dict[str, list[str]] = {}
    for k, variants in keys.items():
        merged.setdefault(find(k), []).extend(variants)

    groups = []
    for key_root, variants in merged.items():
        if len(variants) < 2:
            continue
        # Most frequent spelling wins; on a tie prefer a mixed-case form ("Paris") over ALL CAPS / all lower,
        # then alphabetical, so the choice is always deterministic.
        ranked = sorted(variants, key=lambda v: (-counts[v], v in (v.upper(), v.lower()), v))
        fuzzy = any(k in similar for k in keys if find(k) == key_root)
        groups.append(
            {
                "canonical": ranked[0],
                "reason": "similar spelling" if fuzzy and len({_norm_key(v) for v in variants}) > 1 else "case/spacing",
                "variants": [{"value": v, "count": int(counts[v])} for v in ranked],
            }
        )
    return sorted(groups, key=lambda g: g["canonical"])


# ------------------------------------------------------------------ the report
def _text_cols(columns: list[ColumnMeta]) -> list[str]:
    return [c.name for c in columns if c.detected_type in ("text", "categorical")]


def type_suggestions(df: pd.DataFrame, columns: list[ColumnMeta]) -> list[dict]:
    """Text columns whose values (almost) all parse as numbers, dates or booleans."""
    out = []
    for name in _text_cols(columns):
        nn = df[name].dropna().astype(str).str.strip()
        nn = nn[nn != ""]
        if len(nn) == 0:
            continue
        nn = nn.head(SAMPLE_ROWS)
        num = coerce_numeric(nn)
        rate = float(num.notna().mean())
        suggestion, bad = None, None
        if rate >= 0.9:
            suggestion, bad = "numeric", nn[num.isna()]
        elif nn.str.lower().isin(BOOL_TOKENS).mean() >= 0.99:
            suggestion, rate, bad = "boolean", 1.0, nn[~nn.str.lower().isin(BOOL_TOKENS)]
        elif nn.str.contains(_DATEISH).mean() >= 0.9:
            sample = nn.head(2000)
            dates = coerce_datetime(sample)
            drate = float(dates.notna().mean())
            if drate >= 0.9:
                suggestion, rate, bad = "datetime", drate, sample[dates.isna()]
        if suggestion:
            out.append(
                {
                    "column": name,
                    "current_type": next(c.detected_type for c in columns if c.name == name),
                    "suggested_type": suggestion,
                    "parse_rate": round(rate, 4),
                    "bad_examples": [str(v) for v in pd.unique(bad)[:3]] if bad is not None else [],
                }
            )
    return out


def quality_report(df: pd.DataFrame, columns: list[ColumnMeta]) -> dict:
    n_rows, n_cols = df.shape
    total_cells = n_rows * n_cols
    missing_per_col = df.isna().sum()
    missing_cells = int(missing_per_col.sum())
    dup_rows = int(df.duplicated().sum()) if n_rows else 0

    by_name = {c.name: c for c in columns}
    col_rows = [
        {
            "column": name,
            "type": by_name[name].detected_type,
            "missing": int(missing_per_col[name]),
            "missing_pct": round(100 * missing_per_col[name] / n_rows, 2) if n_rows else 0.0,
            "unique": int(df[name].nunique(dropna=True)),
        }
        for name in df.columns
    ]

    text = _text_cols(columns)
    placeholders, whitespace, cat_issues = [], [], []
    for name in text:
        s = df[name].dropna().astype(str)
        tokens = Counter(v for v in s.str.strip().str.lower() if v in PLACEHOLDER_TOKENS)
        if tokens:
            placeholders.append({"column": name, "tokens": dict(tokens), "count": int(sum(tokens.values()))})
        if int((s != s.str.strip()).sum()):
            whitespace.append({"column": name, "count": int((s != s.str.strip()).sum())})
        groups = category_groups(s)
        if groups:
            cat_issues.append({"column": name, "groups": groups})

    type_issues = type_suggestions(df, columns)
    numeric = [c.name for c in columns if c.detected_type == "numeric"]
    out_summary = outlier_lib.summarize(df, numeric)
    numeric_cells = sum(v["n"] for v in out_summary.values())
    outlier_cells = sum(v["iqr_count"] for v in out_summary.values())

    invalid_cols = {t["column"] for t in type_issues} | {p["column"] for p in placeholders}
    inconsistent_cols = {c["column"] for c in cat_issues} | {w["column"] for w in whitespace}
    components = {
        "completeness": 1 - missing_cells / total_cells if total_cells else 1.0,
        "uniqueness": 1 - dup_rows / n_rows if n_rows else 1.0,
        "validity": 1 - len(invalid_cols) / n_cols if n_cols else 1.0,
        "consistency": 1 - len(inconsistent_cols) / len(text) if text else 1.0,
        "outliers": 1 - min(1.0, 5 * outlier_cells / numeric_cells) if numeric_cells else 1.0,
    }
    score = round(100 * sum(WEIGHTS[k] * max(0.0, min(1.0, v)) for k, v in components.items()), 1)

    return {
        "rows": n_rows,
        "columns": n_cols,
        "missing_cells": missing_cells,
        "missing_pct": round(100 * missing_cells / total_cells, 2) if total_cells else 0.0,
        "duplicate_rows": dup_rows,
        "duplicate_pct": round(100 * dup_rows / n_rows, 2) if n_rows else 0.0,
        "column_quality": col_rows,
        "type_issues": type_issues,
        "placeholders": placeholders,
        "whitespace": whitespace,
        "category_issues": cat_issues,
        "outliers": out_summary,
        "outlier_cells": outlier_cells,
        "components": {k: round(v, 4) for k, v in components.items()},
        "weights": WEIGHTS,
        "score": score,
        "grade": "excellent" if score >= 90 else "good" if score >= 75 else "fair" if score >= 55 else "poor",
        "sampled": bool(df.attrs.get("sampled")),
    }
