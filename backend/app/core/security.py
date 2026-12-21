"""Secure handling of untrusted uploads.

Nothing from the client is trusted: not the file name, not the extension, not the
declared size, not the content type. The checks here run *before* any parser
(pandas / openpyxl) touches the file.
"""

import re
import unicodedata
import zipfile
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO

from app.core.exceptions import (
    FileTooLargeError,
    InvalidFileError,
    UnsupportedFileTypeError,
)

CHUNK_SIZE = 1024 * 1024  # 1 MiB
MAX_FILENAME_LENGTH = 200
MAX_ZIP_ENTRIES = 10_000

ZIP_MAGIC = b"PK\x03\x04"
OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # legacy .xls / .doc container


class FileType(StrEnum):
    CSV = "csv"
    XLSX = "xlsx"


_ALLOWED = {".csv": FileType.CSV, ".xlsx": FileType.XLSX}

_REJECTED_HINTS = {
    ".xls": "Legacy .xls files are not supported. Please re-save the file as .xlsx or .csv.",
    ".xlsm": "Macro-enabled workbooks (.xlsm) are not accepted. Please save as .xlsx or .csv.",
    ".xlsb": "Binary workbooks (.xlsb) are not supported. Please save as .xlsx or .csv.",
}


def sanitize_filename(raw: str | None) -> str:
    """Return a safe display name. Never used to build a path on disk."""
    name = unicodedata.normalize("NFC", raw or "")
    name = re.split(r"[\\/]", name)[-1]  # drop any directory part (../, C:\ ...)
    name = re.sub(r"[^\w\s.\-()]", "_", name)  # \w is unicode-aware
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        return "upload"
    if len(name) > MAX_FILENAME_LENGTH:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: MAX_FILENAME_LENGTH - len(ext) - 1] + dot + ext) if dot else name[:MAX_FILENAME_LENGTH]
    return name


def detect_file_type(filename: str) -> FileType:
    suffix = Path(filename).suffix.lower()
    if suffix in _ALLOWED:
        return _ALLOWED[suffix]
    if suffix in _REJECTED_HINTS:
        raise UnsupportedFileTypeError(_REJECTED_HINTS[suffix])
    shown = suffix or "(none)"
    raise UnsupportedFileTypeError(f"File type {shown} is not supported. Upload a .csv or .xlsx file.")


def save_stream_with_limit(stream: BinaryIO, dest: Path, max_bytes: int) -> int:
    """Copy ``stream`` to ``dest`` in chunks, aborting once ``max_bytes`` is exceeded.

    The partial file is deleted on failure. Returns the number of bytes written.
    """
    written = 0
    try:
        with dest.open("wb") as out:
            while chunk := stream.read(CHUNK_SIZE):
                written += len(chunk)
                if written > max_bytes:
                    raise FileTooLargeError(f"File is larger than the {max_bytes // (1024 * 1024)} MB upload limit.")
                out.write(chunk)
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return written


def verify_content(path: Path, file_type: FileType, max_uncompressed_bytes: int) -> None:
    """Check that the bytes on disk really look like the claimed file type."""
    if path.stat().st_size == 0:
        raise InvalidFileError("The file is empty.")

    with path.open("rb") as fh:
        head = fh.read(8192)

    if file_type is FileType.CSV:
        if head.startswith(ZIP_MAGIC) or head.startswith(OLE_MAGIC):
            raise InvalidFileError(
                "This looks like a spreadsheet or archive, not a CSV. Rename it to .xlsx if it is an Excel file."
            )
        if b"\x00" in head:
            raise InvalidFileError(
                "The file contains binary data and is not a valid CSV (UTF-16 CSVs must be re-saved as UTF-8)."
            )
        return

    # XLSX
    if head.startswith(OLE_MAGIC):
        raise InvalidFileError(
            "This is a legacy .xls or password-protected workbook. Please remove the password and save it as .xlsx."
        )
    if not head.startswith(ZIP_MAGIC):
        raise InvalidFileError("The file is not a valid .xlsx workbook.")
    _check_xlsx_archive(path, max_uncompressed_bytes)


def _check_xlsx_archive(path: Path, max_uncompressed_bytes: int) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise InvalidFileError("The workbook archive contains too many entries.")
            if sum(i.file_size for i in infos) > max_uncompressed_bytes:
                raise FileTooLargeError("The workbook expands to more data than the allowed limit.")
            names = {i.filename for i in infos}
    except zipfile.BadZipFile as exc:
        raise InvalidFileError("The file is corrupted or is not a valid .xlsx workbook.") from exc

    if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
        raise InvalidFileError("The archive is not an Excel workbook (missing workbook parts).")
    if any(n.lower().endswith("vbaproject.bin") for n in names):
        raise InvalidFileError("Workbooks containing macros are not accepted.")
