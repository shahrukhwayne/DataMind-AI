"""Automatic schema detection.

Takes a raw DataFrame (as read from CSV/Excel) and returns:

* a DataFrame whose columns have been converted to proper types,
* a ``ColumnProfile`` per column (detected type, missing/unique counts, samples),
* human-readable warnings about anything surprising.

Design principle: **conversion is strict and conservative.** A text column is
only converted to numbers / booleans / dates when *every* non-empty value
parses. A column that is "almost numeric" stays text; the Data Cleaning module
(Module 2) is the place that reports and repairs such columns. This guarantees
ingestion never silently destroys data.
"""

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd

MAX_SQL_NAME_LENGTH = 55  # leaves room for de-duplication suffixes under the 63-char Postgres limit
MAX_SAMPLE_VALUES = 5
MAX_CATEGORICAL_UNIQUE = 50
MAX_CATEGORICAL_RATIO = 0.5
MAX_CATEGORICAL_VALUE_LENGTH = 100


class DetectedType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    TEXT = "text"
    BOOLEAN = "boolean"


@dataclass
class ColumnProfile:
    name: str  # sanitised, SQL-friendly
    original_name: str  # exactly as in the file (made unique)
    position: int
    detected_type: DetectedType
    dtype: str  # integer | float | boolean | datetime | string
    n_missing: int
    n_unique: int
    sample_values: list[Any] = field(default_factory=list)


# --------------------------------------------------------------------------
# Column names
# --------------------------------------------------------------------------


def clean_original_names(columns: list[Any]) -> list[str]:
    """Stringify, trim, name blanks, and make unique while keeping the user's wording."""
    result: list[str] = []
    seen: dict[str, int] = {}
    for idx, col in enumerate(columns):
        name = str(col).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"column_{idx + 1}"
        base, count = name, seen.get(name.lower(), 0)
        seen[name.lower()] = count + 1
        if count:
            name = f"{base} ({count + 1})"
        result.append(name)
    return result


def sanitize_column_names(originals: list[str]) -> list[str]:
    """Produce unique, lower-case, SQL-friendly names (unicode letters are kept)."""
    names: list[str] = []
    used: set[str] = set()
    for idx, original in enumerate(originals):
        s = unicodedata.normalize("NFKC", original).lower()
        s = re.sub(r"[^\w]+", "_", s).strip("_")
        if not s:
            s = f"column_{idx + 1}"
        if s[0].isdigit():
            s = f"c_{s}"
        s = s[:MAX_SQL_NAME_LENGTH]
        candidate, n = s, 1
        while candidate in used:
            n += 1
            candidate = f"{s}_{n}"
        used.add(candidate)
        names.append(candidate)
    return names


# --------------------------------------------------------------------------
# Type inference
# --------------------------------------------------------------------------

_INT_RE = re.compile(r"[+-]?\d{1,15}")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_LEADING_ZERO_RE = re.compile(r"[+-]?0\d")  # "007", "01234": identifiers, not numbers
_LONG_INT_RE = re.compile(r"[+-]?\d{16,}")  # pure-digit IDs this long would lose precision as a float

_ISO_DATE_RE = re.compile(
    r"\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:\s?(?:Z|[+-]\d{2}:?\d{2}))?)?"
)
_DMY_DATE_RE = re.compile(r"(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{4}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?")
_TZ_SUFFIX_RE = re.compile(r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s?(?:Z|[+-]\d{2}:?\d{2})$")

_BOOL_MAP = {"true": True, "false": False, "yes": True, "no": False}

_BOOL_TYPES = (bool, np.bool_)
_DATE_TYPES = (datetime, date, np.datetime64)
_NUM_TYPES = (int, float, np.integer, np.floating)


def _dtype_label(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "string"


def _json_safe(value: Any) -> Any:
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)[:100]


def _infer_native_object(series: pd.Series) -> pd.Series | None:
    """Handle object columns holding real Python values (typical for Excel)."""
    types = set(series.dropna().map(type).unique())
    if not types:
        return None
    if all(issubclass(t, _BOOL_TYPES) for t in types):
        return series.astype("boolean")
    if all(issubclass(t, _DATE_TYPES) for t in types):
        return pd.to_datetime(series, errors="coerce")
    if all(issubclass(t, _NUM_TYPES) and not issubclass(t, _BOOL_TYPES) for t in types):
        return pd.to_numeric(series, errors="coerce")
    return None


def _try_bool(stripped: pd.Series) -> pd.Series | None:
    lowered = stripped.str.lower()
    if lowered.dropna().isin(_BOOL_MAP).all():
        return lowered.map(_BOOL_MAP).astype("boolean")
    return None


def _try_numeric(stripped: pd.Series) -> pd.Series | None:
    nn = stripped.dropna()
    if nn.str.match(_LEADING_ZERO_RE).any() or nn.str.fullmatch(_LONG_INT_RE).any():
        return None
    if nn.str.fullmatch(_INT_RE).all():
        return pd.to_numeric(stripped).astype("Int64")
    if nn.str.fullmatch(_FLOAT_RE).all():
        return pd.to_numeric(stripped).astype("float64")
    return None


def _try_datetime(stripped: pd.Series, ambiguous_dayfirst: bool, notes: list[str], col: str) -> pd.Series | None:
    nn = stripped.dropna()
    if nn.str.fullmatch(_ISO_DATE_RE).all():
        has_tz = bool(nn.str.contains(_TZ_SUFFIX_RE).any())
        parsed = pd.to_datetime(
            stripped.str.replace("/", "-", regex=False), format="ISO8601", errors="coerce", utc=has_tz
        )
        if parsed.isna().sum() != stripped.isna().sum():
            parsed = pd.to_datetime(stripped, format="mixed", errors="coerce", utc=has_tz)
    elif nn.str.fullmatch(_DMY_DATE_RE).all():
        parts = nn.str.extract(_DMY_DATE_RE).astype(int)
        first_gt12, second_gt12 = (parts[0] > 12).any(), (parts[1] > 12).any()
        if first_gt12 and second_gt12:
            return None  # contradictory: cannot be a single date format
        if first_gt12:
            dayfirst = True
        elif second_gt12:
            dayfirst = False
        else:
            dayfirst = ambiguous_dayfirst
            if (parts[0] != parts[1]).any():  # genuinely ambiguous, not just 05/05/2024
                order = "day/month" if dayfirst else "month/day"
                notes.append(f"Column '{col}' has ambiguous dates (e.g. 03/04/2024); interpreted as {order}.")
        parsed = pd.to_datetime(stripped, format="mixed", dayfirst=dayfirst, errors="coerce")
    else:
        return None

    if parsed.isna().sum() != stripped.isna().sum():
        return None  # some value looked like a date but is not one
    if getattr(parsed.dt, "tz", None) is not None:
        parsed = parsed.dt.tz_convert(None)
    return parsed


def _classify_text(series: pd.Series) -> DetectedType:
    nn = series.dropna()
    if nn.empty:
        return DetectedType.TEXT
    n_unique = nn.nunique()
    ratio = n_unique / len(nn)
    if (
        n_unique <= MAX_CATEGORICAL_UNIQUE
        and ratio <= MAX_CATEGORICAL_RATIO
        and nn.str.len().max() <= MAX_CATEGORICAL_VALUE_LENGTH
    ):
        return DetectedType.CATEGORICAL
    return DetectedType.TEXT


def _infer_series(
    series: pd.Series, ambiguous_dayfirst: bool, notes: list[str], col: str
) -> tuple[pd.Series, DetectedType]:
    # 1. Already-typed columns (Excel gives us real ints / floats / bools / datetimes).
    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean"), DetectedType.BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, DetectedType.DATETIME
    if pd.api.types.is_integer_dtype(series):
        return series.astype("Int64"), DetectedType.NUMERIC
    if pd.api.types.is_float_dtype(series):
        non_null = series.dropna()
        if (
            len(non_null)
            and np.isfinite(non_null).all()
            and (non_null == non_null.round()).all()
            and non_null.abs().max() < 1e15
        ):
            return series.astype("Int64"), DetectedType.NUMERIC  # Excel stores ints as floats when blanks exist
        return series, DetectedType.NUMERIC

    # 2. Everything is empty.
    if series.dropna().empty:
        notes.append(f"Column '{col}' is completely empty.")
        return series.astype("object"), DetectedType.TEXT

    # 3. Object columns that hold real Python values.
    native = _infer_native_object(series)
    if native is not None:
        return _infer_series(native, ambiguous_dayfirst, notes, col)

    # 4. Text: stringify anything non-string, then try strict conversions on a trimmed copy.
    if not all(isinstance(v, str) for v in series.dropna()):
        series = series.map(lambda v: v if pd.isna(v) else str(v))
    series = series.astype("str") if not pd.api.types.is_string_dtype(series) else series
    stripped = series.str.strip()
    stripped = stripped.mask(stripped == "")
    if stripped.dropna().empty:
        return series, DetectedType.TEXT

    as_bool = _try_bool(stripped)
    if as_bool is not None:
        return as_bool, DetectedType.BOOLEAN
    as_number = _try_numeric(stripped)
    if as_number is not None:  # final: "1.0" in a CSV stays a float, it is not re-guessed as int
        return as_number, DetectedType.NUMERIC
    converted = _try_datetime(stripped, ambiguous_dayfirst, notes, col)
    if converted is not None:
        return converted, DetectedType.DATETIME

    return series, _classify_text(series)


def infer_dataframe(
    df: pd.DataFrame, *, ambiguous_dayfirst: bool = False
) -> tuple[pd.DataFrame, list[ColumnProfile], list[str]]:
    """Convert column types and build profiles. Returns (typed_df, profiles, warnings)."""
    originals = clean_original_names(list(df.columns))
    names = sanitize_column_names(originals)
    notes: list[str] = []

    columns: dict[str, pd.Series] = {}
    profiles: list[ColumnProfile] = []
    for pos, (orig, name) in enumerate(zip(originals, names, strict=True)):
        raw = df.iloc[:, pos].reset_index(drop=True)
        converted, detected = _infer_series(raw, ambiguous_dayfirst, notes, orig)

        if pd.api.types.is_float_dtype(converted):
            infinite = np.isinf(converted.astype("float64"))
            if infinite.any():
                converted = converted.mask(infinite)
                notes.append(
                    f"Column '{orig}': {int(infinite.sum())} infinite value(s) were replaced with empty values."
                )

        columns[name] = converted
        non_null = converted.dropna()
        profiles.append(
            ColumnProfile(
                name=name,
                original_name=orig,
                position=pos,
                detected_type=detected,
                dtype=_dtype_label(converted),
                n_missing=int(converted.isna().sum()),
                n_unique=int(non_null.nunique()),
                sample_values=[_json_safe(v) for v in non_null.drop_duplicates().head(MAX_SAMPLE_VALUES)],
            )
        )

    return pd.DataFrame(columns), profiles, notes


def describe_frame(df: pd.DataFrame, original_names: dict[str, str] | None = None) -> list[ColumnProfile]:
    """Profile an already-typed DataFrame (no conversion). Used for cleaned tables."""
    originals = original_names or {}
    profiles: list[ColumnProfile] = []
    for pos, name in enumerate(df.columns):
        col = df[name]
        if pd.api.types.is_bool_dtype(col):
            detected = DetectedType.BOOLEAN
        elif pd.api.types.is_datetime64_any_dtype(col):
            detected = DetectedType.DATETIME
        elif pd.api.types.is_numeric_dtype(col):
            detected = DetectedType.NUMERIC
        else:
            detected = _classify_text(col.astype("object").where(col.notna(), None).dropna().astype(str))
        non_null = col.dropna()
        profiles.append(
            ColumnProfile(
                name=str(name),
                original_name=originals.get(str(name), str(name)),
                position=pos,
                detected_type=detected,
                dtype=_dtype_label(col),
                n_missing=int(col.isna().sum()),
                n_unique=int(non_null.nunique()),
                sample_values=[_json_safe(v) for v in non_null.drop_duplicates().head(MAX_SAMPLE_VALUES)],
            )
        )
    return profiles
