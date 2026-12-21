"""File -> typed DataFrame pipeline. Pure: no database, no HTTP.

read raw table  ->  drop empty rows/columns  ->  enforce limits  ->  detect schema
"""

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.core.exceptions import DatasetTooLargeError, EmptyDatasetError
from app.core.security import FileType
from app.services.file_readers import read_table
from app.services.schema_detection import ColumnProfile, infer_dataframe


@dataclass
class ParsedDataset:
    df: pd.DataFrame
    columns: list[ColumnProfile]
    source_sheet: str | None = None
    warnings: list[str] = field(default_factory=list)


def _drop_empty(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []

    # Spreadsheet exports often carry blank, header-less trailing columns.
    unnamed_empty = [
        i for i, c in enumerate(df.columns) if str(c).lower().startswith("unnamed:") and df.iloc[:, i].isna().all()
    ]
    if unnamed_empty:
        df = df.drop(columns=df.columns[unnamed_empty])
        warnings.append(f"Removed {len(unnamed_empty)} empty column(s) without a header.")

    before = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    if before - len(df):
        warnings.append(f"Removed {before - len(df)} completely empty row(s).")
    return df, warnings


def parse_dataset(
    path: Path,
    file_type: FileType,
    *,
    max_rows: int,
    max_columns: int,
    ambiguous_dayfirst: bool = False,
) -> ParsedDataset:
    raw = read_table(path, file_type, max_rows)
    warnings = list(raw.warnings)

    df, drop_notes = _drop_empty(raw.df)
    warnings += drop_notes

    if df.shape[1] == 0 or df.shape[0] == 0:
        raise EmptyDatasetError(
            "The file has a header but no data rows." if df.shape[1] else "The file contains no data."
        )
    if df.shape[1] > max_columns:
        raise DatasetTooLargeError(f"The file has {df.shape[1]} columns; the limit is {max_columns}.")
    if df.shape[0] > max_rows:
        raise DatasetTooLargeError(f"The file has more than {max_rows:,} rows, which is the limit.")

    typed, profiles, notes = infer_dataframe(df, ambiguous_dayfirst=ambiguous_dayfirst)
    return ParsedDataset(df=typed, columns=profiles, source_sheet=raw.source_sheet, warnings=warnings + notes)
