"""Helpers shared by every export (CSV / Excel / PDF)."""

import re

import pandas as pd

_FORMULA_START = re.compile(r"^[=+\-@\t\r]")


def neutralize_formulas(df: pd.DataFrame) -> pd.DataFrame:
    """Defuse CSV/Excel formula injection in TEXT cells.

    A cell such as ``=HYPERLINK(...)`` or ``+cmd|...`` is executed by spreadsheet apps when the file is
    opened. Text cells that start with ``= + - @`` (or tab/CR) get a leading apostrophe, which every
    spreadsheet app treats as "this is text". Numeric and date columns are never touched, so negative
    numbers stay numbers.
    """
    out = df.copy()
    for col in out.columns:
        s = out[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        mask = s.notna() & s.astype(str).str.match(_FORMULA_START)
        if mask.any():
            out[col] = s.where(~mask, "'" + s.astype(str))
    return out


def safe_filename(name: str, extension: str) -> str:
    """ASCII-only file name: safe in HTTP headers and on every file system."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-") or "export"
    return f"{stem[:80]}.{extension}"


def attachment(name: str, extension: str) -> dict[str, str]:
    return {"Content-Disposition": f'attachment; filename="{safe_filename(name, extension)}"'}
