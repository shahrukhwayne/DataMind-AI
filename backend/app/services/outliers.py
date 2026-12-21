"""Outlier detection (IQR and Z-score). Pure functions on pandas Series."""

import numpy as np
import pandas as pd

DEFAULT_THRESHOLD = {"iqr": 1.5, "zscore": 3.0}


def bounds(series: pd.Series, method: str = "iqr", threshold: float | None = None) -> tuple[float, float] | None:
    """Lower/upper fences, or ``None`` when the column cannot define them (too few values / no spread)."""
    x = pd.to_numeric(series, errors="coerce").dropna().astype("float64")
    k = DEFAULT_THRESHOLD[method] if threshold is None else threshold
    if len(x) < 4:
        return None
    if method == "iqr":
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        return (float(q1 - k * iqr), float(q3 + k * iqr)) if iqr > 0 else None
    std = x.std(ddof=1)
    if not np.isfinite(std) or std == 0:
        return None
    mean = x.mean()
    return float(mean - k * std), float(mean + k * std)


def mask(series: pd.Series, method: str = "iqr", threshold: float | None = None) -> pd.Series:
    """Boolean mask, True where a value lies outside the fences. Missing values are never outliers."""
    b = bounds(series, method, threshold)
    x = pd.to_numeric(series, errors="coerce")
    if b is None:
        return pd.Series(False, index=series.index)
    return ((x < b[0]) | (x > b[1])).fillna(False)


def summarize(df: pd.DataFrame, columns: list[str]) -> dict[str, dict]:
    """Per numeric column: outlier count under both methods, plus the IQR fences."""
    out: dict[str, dict] = {}
    for c in columns:
        n = int(df[c].notna().sum())
        iqr_b = bounds(df[c], "iqr")
        out[c] = {
            "n": n,
            "iqr_count": int(mask(df[c], "iqr").sum()),
            "zscore_count": int(mask(df[c], "zscore").sum()),
            "lower_fence": iqr_b[0] if iqr_b else None,
            "upper_fence": iqr_b[1] if iqr_b else None,
        }
    return out
