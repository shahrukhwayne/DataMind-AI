import io

import pandas as pd
import pytest

from app.core.exceptions import FileTooLargeError, InvalidFileError, UnsupportedFileTypeError
from app.core.security import (
    FileType,
    detect_file_type,
    sanitize_filename,
    save_stream_with_limit,
    verify_content,
)
from tests.conftest import csv_bytes, xlsx_bytes, zip_bytes

LIMIT = 10 * 1024 * 1024


class TestSanitizeFilename:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("data.csv", "data.csv"),
            ("../../etc/passwd", "passwd"),
            ("C:\\Users\\me\\sales.csv", "sales.csv"),
            ("/abs/path/file.xlsx", "file.xlsx"),
            ("my report (final).csv", "my report (final).csv"),
            ("données été.csv", "données été.csv"),
            ('bad<>:"|?*name.csv', "bad_______name.csv"),
            ("   ...   ", "upload"),
            ("", "upload"),
            (None, "upload"),
        ],
    )
    def test_cases(self, raw, expected):
        assert sanitize_filename(raw) == expected

    def test_control_characters_removed(self):
        assert "\x00" not in sanitize_filename("a\x00b\nc.csv")

    def test_long_names_keep_extension(self):
        result = sanitize_filename("a" * 500 + ".csv")
        assert len(result) <= 200 and result.endswith(".csv")


class TestDetectFileType:
    @pytest.mark.parametrize(
        ("name", "expected"), [("a.csv", FileType.CSV), ("A.CSV", FileType.CSV), ("b.XLSX", FileType.XLSX)]
    )
    def test_supported(self, name, expected):
        assert detect_file_type(name) is expected

    @pytest.mark.parametrize("name", ["a.txt", "a.exe", "a.json", "noext", "a.csv.exe", "a.pdf"])
    def test_unsupported(self, name):
        with pytest.raises(UnsupportedFileTypeError):
            detect_file_type(name)

    @pytest.mark.parametrize(
        ("name", "hint"), [("a.xls", "xlsx or .csv"), ("a.xlsm", "(?i)macro"), ("a.xlsb", "xlsx or .csv")]
    )
    def test_helpful_messages(self, name, hint):
        with pytest.raises(UnsupportedFileTypeError, match=hint):
            detect_file_type(name)


class TestSaveStreamWithLimit:
    def test_saves_and_returns_size(self, tmp_path):
        dest = tmp_path / "x.csv"
        assert save_stream_with_limit(io.BytesIO(b"abc"), dest, 100) == 3
        assert dest.read_bytes() == b"abc"

    def test_over_limit_raises_and_removes_partial_file(self, tmp_path):
        dest = tmp_path / "x.csv"
        with pytest.raises(FileTooLargeError):
            save_stream_with_limit(io.BytesIO(b"x" * 2_000_000), dest, 1_500_000)
        assert not dest.exists()

    def test_exactly_at_limit_is_allowed(self, tmp_path):
        assert save_stream_with_limit(io.BytesIO(b"x" * 10), tmp_path / "x", 10) == 10


class TestVerifyContent:
    def _write(self, tmp_path, data, name="f"):
        path = tmp_path / name
        path.write_bytes(data)
        return path

    def test_valid_csv(self, tmp_path):
        verify_content(self._write(tmp_path, csv_bytes("a,b\n1,2\n")), FileType.CSV, LIMIT)

    def test_valid_xlsx(self, tmp_path):
        data = xlsx_bytes({"S": pd.DataFrame({"a": [1]})})
        verify_content(self._write(tmp_path, data), FileType.XLSX, LIMIT)

    def test_empty_file(self, tmp_path):
        with pytest.raises(InvalidFileError, match="empty"):
            verify_content(self._write(tmp_path, b""), FileType.CSV, LIMIT)

    def test_binary_data_named_csv(self, tmp_path):
        with pytest.raises(InvalidFileError, match="binary"):
            verify_content(self._write(tmp_path, b"\x89PNG\r\n\x1a\n\x00\x00\x00"), FileType.CSV, LIMIT)

    def test_utf16_csv_is_rejected_with_guidance(self, tmp_path):
        with pytest.raises(InvalidFileError, match="UTF-8"):
            verify_content(self._write(tmp_path, "a,b\n1,2\n".encode("utf-16")), FileType.CSV, LIMIT)

    def test_xlsx_renamed_to_csv(self, tmp_path):
        data = xlsx_bytes({"S": pd.DataFrame({"a": [1]})})
        with pytest.raises(InvalidFileError, match="not a CSV"):
            verify_content(self._write(tmp_path, data), FileType.CSV, LIMIT)

    def test_text_named_xlsx(self, tmp_path):
        with pytest.raises(InvalidFileError, match="not a valid .xlsx"):
            verify_content(self._write(tmp_path, b"a,b\n1,2\n"), FileType.XLSX, LIMIT)

    def test_legacy_xls_named_xlsx(self, tmp_path):
        with pytest.raises(InvalidFileError, match="legacy .xls or password-protected"):
            verify_content(
                self._write(tmp_path, b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"0" * 100), FileType.XLSX, LIMIT
            )

    def test_corrupt_zip(self, tmp_path):
        with pytest.raises(InvalidFileError, match="corrupted"):
            verify_content(self._write(tmp_path, b"PK\x03\x04" + b"garbage" * 20), FileType.XLSX, LIMIT)

    def test_plain_zip_is_not_a_workbook(self, tmp_path):
        with pytest.raises(InvalidFileError, match="not an Excel workbook"):
            verify_content(self._write(tmp_path, zip_bytes({"notes.txt": b"hello"})), FileType.XLSX, LIMIT)

    def test_macro_workbook_rejected(self, tmp_path):
        data = zip_bytes({"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"<x/>", "xl/vbaProject.bin": b"macro"})
        with pytest.raises(InvalidFileError, match="macros"):
            verify_content(self._write(tmp_path, data), FileType.XLSX, LIMIT)

    def test_zip_bomb_rejected(self, tmp_path):
        data = zip_bytes({"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"<x/>", "xl/big.xml": b"0" * 5_000_000})
        assert len(data) < 50_000  # tiny on disk...
        with pytest.raises(FileTooLargeError, match="expands"):
            verify_content(self._write(tmp_path, data), FileType.XLSX, 1_000_000)  # ...huge when unzipped
