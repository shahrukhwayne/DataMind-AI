"""Read CSV / XLSX files into raw DataFrames.

CSV files are read with every column as text (``dtype=str``) so that nothing is
guessed by the parser; type detection happens later in ``schema_detection``.
Excel cells already carry types, so those are kept as read.
"""

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app.core.exceptions import AppError, DatasetParseError, EmptyDatasetError
from app.core.security import FileType

logger = logging.getLogger(__name__)

CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")  # latin-1 never fails, so it is the last resort
SNIFF_BYTES = 64 * 1024

# Tokens read as "missing". This is pandas' default list *minus* "NA": that token is also a real
# value (Namibia's ISO country code, "not applicable" in surveys) and silently deleting it is worse
# than leaving it for the Data Cleaning module to flag.
CSV_NA_VALUES = (
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
    "<NA>", "N/A", "NULL", "NaN", "None", "n/a", "nan", "null",
)  # fmt: skip
CSV_DELIMITERS = ",;\t|"


@dataclass
class RawTable:
    df: pd.DataFrame
    source_sheet: str | None = None
    warnings: list[str] = field(default_factory=list)


def _sniff_delimiter(path: Path, encoding: str) -> str:
    with path.open("rb") as fh:
        sample = fh.read(SNIFF_BYTES).decode(encoding, errors="replace")
    if "\n" in sample:
        sample = sample.rsplit("\n", 1)[0]  # the last line may be cut in half
    try:
        return csv.Sniffer().sniff(sample, delimiters=CSV_DELIMITERS).delimiter
    except csv.Error:
        return ","


def read_csv(path: Path, max_rows: int) -> RawTable:
    warnings: list[str] = []
    for encoding in CSV_ENCODINGS:
        try:
            df = pd.read_csv(
                path,
                sep=_sniff_delimiter(path, encoding),
                dtype=str,
                keep_default_na=False,
                na_values=list(CSV_NA_VALUES),
                encoding=encoding,
                low_memory=False,
                nrows=max_rows + 1,  # one extra row lets the caller detect "too many rows"
            )
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise EmptyDatasetError("The CSV file contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetParseError(f"The CSV file could not be parsed: {str(exc)[:300]}") from exc
        if encoding != "utf-8-sig":
            warnings.append(f"The file is not UTF-8; it was read as {encoding}. Check accented characters.")
        return RawTable(df=df, warnings=warnings)
    raise DatasetParseError("The CSV file's text encoding could not be determined.")  # pragma: no cover


def read_excel(path: Path, max_rows: int) -> RawTable:
    try:
        with pd.ExcelFile(path, engine="openpyxl") as workbook:
            sheet_names = workbook.sheet_names
            for sheet in sheet_names:
                # dtype=object returns each cell exactly as stored. Without it pandas "helpfully" turns
                # text cells such as "00123" into the number 123, destroying identifiers and zip codes.
                df = pd.read_excel(workbook, sheet_name=sheet, nrows=max_rows + 1, dtype=object)
                if df.dropna(how="all").shape[0] > 0 and df.shape[1] > 0:
                    warnings = []
                    if len(sheet_names) > 1:
                        count = len(sheet_names)
                        warnings.append(
                            f"The workbook has {count} sheets; only the first with data, '{sheet}', was loaded."
                        )
                    return RawTable(df=df, source_sheet=str(sheet), warnings=warnings)
    except AppError:
        raise
    except Exception as exc:  # untrusted input: any parser failure becomes a clean 422
        logger.warning("Excel parse failure: %s", exc, exc_info=True)
        raise DatasetParseError("The workbook could not be read. It may be corrupted or password-protected.") from exc
    raise EmptyDatasetError("The workbook contains no data rows.")


def read_table(path: Path, file_type: FileType, max_rows: int) -> RawTable:
    if file_type is FileType.CSV:
        return read_csv(path, max_rows)
    return read_excel(path, max_rows)
