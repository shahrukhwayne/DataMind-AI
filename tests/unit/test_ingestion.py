import pandas as pd
import pytest

from app.core.exceptions import DatasetParseError, DatasetTooLargeError, EmptyDatasetError
from app.core.security import FileType
from app.services.ingestion import parse_dataset
from tests.conftest import csv_bytes, xlsx_bytes, zip_bytes

LIMITS = {"max_rows": 1000, "max_columns": 50}


def parse_csv(tmp_path, data: bytes, **overrides):
    path = tmp_path / "f.csv"
    path.write_bytes(data)
    return parse_dataset(path, FileType.CSV, **{**LIMITS, **overrides})


def parse_xlsx(tmp_path, data: bytes, **overrides):
    path = tmp_path / "f.xlsx"
    path.write_bytes(data)
    return parse_dataset(path, FileType.XLSX, **{**LIMITS, **overrides})


class TestCsv:
    def test_basic(self, tmp_path, sales_csv):
        result = parse_csv(tmp_path, sales_csv)
        assert result.df.shape == (4, 6)
        types = {c.name: c.detected_type.value for c in result.columns}
        assert types["order_id"] == "numeric" and types["order_date"] == "datetime" and types["paid"] == "boolean"
        assert types["zip"] == "text"  # leading zeros preserved
        assert result.df["zip"].iloc[0] == "01234"
        assert result.warnings == []

    @pytest.mark.parametrize("delimiter", [";", "\t", "|"])
    def test_delimiter_detection(self, tmp_path, delimiter):
        text = (
            delimiter.join(["a", "b", "c"]) + "\n" + "\n".join(delimiter.join(["1", "2", "3"]) for _ in range(5)) + "\n"
        )
        assert parse_csv(tmp_path, csv_bytes(text)).df.shape == (5, 3)

    def test_utf8_bom_is_stripped_from_header(self, tmp_path):
        result = parse_csv(tmp_path, b"\xef\xbb\xbfname,age\nAnn,30\n")
        assert result.columns[0].original_name == "name"

    def test_non_utf8_falls_back_with_warning(self, tmp_path):
        result = parse_csv(tmp_path, csv_bytes("name,city\nRené,Zürich\n", "cp1252"))
        assert result.df["name"].iloc[0] == "René"
        assert any("not UTF-8" in w for w in result.warnings)

    def test_quoted_fields_with_commas_and_newlines(self, tmp_path):
        result = parse_csv(tmp_path, b'id,note\n1,"hello, world"\n2,"line1\nline2"\n')
        assert result.df["note"].tolist() == ["hello, world", "line1\nline2"]

    def test_header_only_is_empty(self, tmp_path):
        with pytest.raises(EmptyDatasetError, match="no data rows"):
            parse_csv(tmp_path, b"a,b,c\n")

    def test_blank_file_is_empty(self, tmp_path):
        with pytest.raises(EmptyDatasetError):
            parse_csv(tmp_path, b"\n\n")

    def test_ragged_rows_give_clear_error(self, tmp_path):
        with pytest.raises(DatasetParseError, match="could not be parsed"):
            parse_csv(tmp_path, b"a,b\n1,2\n3,4,5,6\n")

    def test_empty_rows_and_columns_removed_with_warnings(self, tmp_path):
        result = parse_csv(tmp_path, b"a,b,\n1,2,\n,,\n3,4,\n")
        assert result.df.shape == (2, 2)
        assert any("empty row" in w for w in result.warnings) and any("empty column" in w for w in result.warnings)

    def test_duplicate_headers_are_made_unique(self, tmp_path):
        result = parse_csv(tmp_path, b"a,a,A\n1,2,3\n")
        assert [c.original_name for c in result.columns] == ["a", "a.1", "A (2)"]
        assert len({c.name for c in result.columns}) == 3

    def test_too_many_columns(self, tmp_path):
        header = ",".join(f"c{i}" for i in range(60))
        with pytest.raises(DatasetTooLargeError, match="60 columns"):
            parse_csv(tmp_path, csv_bytes(header + "\n" + ",".join("1" * 60) + "\n"))

    def test_too_many_rows(self, tmp_path):
        with pytest.raises(DatasetTooLargeError, match="more than"):
            parse_csv(tmp_path, csv_bytes("a\n" + "1\n" * 20), max_rows=10)

    def test_exactly_max_rows_is_allowed(self, tmp_path):
        assert parse_csv(tmp_path, csv_bytes("a\n" + "1\n" * 10), max_rows=10).df.shape == (10, 1)

    def test_null_tokens_become_missing_but_NA_is_kept_as_a_value(self, tmp_path):
        result = parse_csv(tmp_path, b"country,score\nNA,10\nFR,NULL\nDE,n/a\nUS,None\n")
        assert result.df["country"].tolist() == ["NA", "FR", "DE", "US"]  # Namibia survives
        score = next(c for c in result.columns if c.name == "score")
        assert score.n_missing == 3 and score.detected_type.value == "numeric"

    def test_formula_like_text_is_kept_as_plain_text(self, tmp_path):
        result = parse_csv(tmp_path, b"cmd\n=SUM(1+1)\n@evil\n")
        assert result.df["cmd"].tolist() == ["=SUM(1+1)", "@evil"]


class TestExcel:
    def test_types_survive_round_trip(self, tmp_path):
        frame = pd.DataFrame(
            {
                "Qty": [1, 2, None],
                "Price": [1.5, 2.5, 3.5],
                "When": pd.to_datetime(["2024-01-01", "2024-01-02", None]),
                "Flag": [True, False, True],
                "Name": ["a", "b", None],
            }
        )
        result = parse_xlsx(tmp_path, xlsx_bytes({"Data": frame}))
        got = {c.name: (c.detected_type.value, c.dtype) for c in result.columns}
        assert got == {
            "qty": ("numeric", "integer"),
            "price": ("numeric", "float"),
            "when": ("datetime", "datetime"),
            "flag": ("boolean", "boolean"),
            "name": ("text", "string"),
        }
        assert result.source_sheet == "Data"

    def test_multiple_sheets_load_first_and_warn(self, tmp_path):
        data = xlsx_bytes({"First": pd.DataFrame({"a": [1]}), "Second": pd.DataFrame({"b": [2]})})
        result = parse_xlsx(tmp_path, data)
        assert result.source_sheet == "First" and any("2 sheets" in w for w in result.warnings)

    def test_empty_first_sheet_is_skipped(self, tmp_path):
        data = xlsx_bytes({"Empty": pd.DataFrame(), "Real": pd.DataFrame({"a": [1, 2]})})
        assert parse_xlsx(tmp_path, data).source_sheet == "Real"

    def test_workbook_without_data(self, tmp_path):
        with pytest.raises(EmptyDatasetError):
            parse_xlsx(tmp_path, xlsx_bytes({"Empty": pd.DataFrame({"a": []})}))

    def test_unreadable_workbook_gives_clean_error(self, tmp_path):
        junk = zip_bytes({"[Content_Types].xml": b"<x/>", "xl/workbook.xml": b"not xml at all"})
        with pytest.raises(DatasetParseError, match="could not be read"):
            parse_xlsx(tmp_path, junk)

    def test_text_that_looks_numeric_in_excel_text_cells(self, tmp_path):
        frame = pd.DataFrame({"code": ["001", "002"], "n": ["10", "20"]})
        result = parse_xlsx(tmp_path, xlsx_bytes({"S": frame}))
        got = {c.name: c.detected_type.value for c in result.columns}
        assert got["code"] == "text" and got["n"] == "numeric"
        assert result.df["code"].tolist() == ["001", "002"]  # leading zeros survive an Excel round trip
