import io
from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from tests.integration.test_api_insights import sales_frame, upload_df

URL = "/api/v1/datasets"
SALES_PATH = Path(__file__).resolve().parents[2] / "sample_data" / "sales_sample.csv"
DF = pd.read_csv(SALES_PATH)


@pytest.fixture
def ds(client):
    return client.post(URL, files={"file": ("sales.csv", SALES_PATH.read_bytes(), "text/csv")}).json()["dataset"]["id"]


def pdf_text(content: bytes) -> str:
    return "\n".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)


# ================================================================================ CSV
class TestCsvExport:
    def test_original_roundtrip_is_faithful(self, client, ds):
        r = client.get(f"{URL}/{ds}/export/csv")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
        assert 'filename="sales-original.csv"' in r.headers["content-disposition"]
        out = pd.read_csv(io.StringIO(r.text))
        assert list(out.columns) == list(DF.columns)  # original headers
        assert len(out) == 300 and out["Revenue"].sum() == pytest.approx(DF["Revenue"].sum())
        assert out["Order Date"].iloc[0].startswith(DF["Order Date"].iloc[0])

    def test_sanitized_headers(self, client, ds):
        out = pd.read_csv(io.StringIO(client.get(f"{URL}/{ds}/export/csv", params={"header": "sanitized"}).text))
        assert "order_date" in out.columns and "Order Date" not in out.columns

    def test_exports_the_cleaned_version_when_requested_or_default(self, client, ds):
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"outliers": {"action": "remove"}}})
        cleaned = pd.read_csv(io.StringIO(client.get(f"{URL}/{ds}/export/csv").text))
        original = pd.read_csv(io.StringIO(client.get(f"{URL}/{ds}/export/csv", params={"source": "original"}).text))
        assert len(original) == 300 and len(cleaned) < 300
        assert 'filename="sales-cleaned.csv"' in client.get(f"{URL}/{ds}/export/csv").headers["content-disposition"]

    def test_large_exports_are_complete_and_chunked(self, client):
        df = pd.DataFrame({"i": range(120_000), "v": [f"row{i}" for i in range(120_000)]})
        big = upload_df(client, df, "big.csv")
        r = client.get(f"{URL}/{big}/export/csv")
        out = pd.read_csv(io.StringIO(r.text))
        assert len(out) == 120_000 and out["i"].tolist()[-1] == 119_999 and r.text.count("i,v") == 1  # one header only

    @pytest.mark.parametrize("payload", ['=HYPERLINK("http://evil","x")', "+1+1", "@SUM(A1)", "-2+3", "\t=1"])
    def test_formula_injection_is_neutralised_by_default(self, client, payload):
        ds = upload_df(client, pd.DataFrame({"name": [payload, "ok", "fine"], "n": [-5, 1, 2]}))
        text = client.get(f"{URL}/{ds}/export/csv").text
        out = pd.read_csv(io.StringIO(text), dtype=str)
        assert (
            out["name"].iloc[0].startswith("'") and out["n"].iloc[0] == "-5"
        )  # text defused; negative NUMBERS untouched

    def test_raw_mode_is_available_and_documented(self, client):
        ds = upload_df(client, pd.DataFrame({"name": ["=1+1", "b", "c"]}))
        assert "=1+1" in client.get(f"{URL}/{ds}/export/csv", params={"safe": "false"}).text

    def test_isolation_and_auth(self, client, other_client, ds):
        assert other_client.get(f"{URL}/{ds}/export/csv").status_code == 404
        assert TestClient(client.app).get(f"{URL}/{ds}/export/csv").status_code == 401

    def test_unicode_dataset_names_do_not_break_headers(self, client):
        r = client.post(URL, files={"file": ("données été 数据.csv", b"a,b\n1,2\n3,4\n", "text/csv")})
        ds = r.json()["dataset"]["id"]
        resp = client.get(f"{URL}/{ds}/export/csv")
        assert resp.status_code == 200 and resp.headers["content-disposition"].isascii()


# =============================================================================== Excel
class TestExcelExport:
    def test_workbook_structure_and_data(self, client, ds):
        r = client.get(f"{URL}/{ds}/export/xlsx")
        assert r.status_code == 200 and "spreadsheetml" in r.headers["content-type"]
        wb = openpyxl.load_workbook(io.BytesIO(r.content))
        assert wb.sheetnames == [
            "Summary",
            "Data",
            "Schema",
            "Quality",
            "Quality score",
            "Cleaning history",
            "AI-BI insights",
            "Facts",
        ]
        data = pd.read_excel(io.BytesIO(r.content), sheet_name="Data")
        assert len(data) == 300 and list(data.columns) == list(DF.columns) and data["Units"].sum() == DF["Units"].sum()
        summary = dict(pd.read_excel(io.BytesIO(r.content), sheet_name="Summary").values)
        assert (
            summary["Rows"] == 300
            and summary["Version analysed"] == "original"
            and "DataMind AI" in summary["Generator"]
        )
        schema = pd.read_excel(io.BytesIO(r.content), sheet_name="Schema")
        assert schema.loc[schema.column == "Revenue", "type"].item() == "numeric"
        score = pd.read_excel(io.BytesIO(r.content), sheet_name="Quality score")
        assert score["weight"].sum() == pytest.approx(1.0)

    def test_cleaning_history_and_insights_sheets_are_populated(self, client, ds):
        client.post(
            f"{URL}/{ds}/cleaning/apply", json={"config": {"drop_duplicates": True, "outliers": {"action": "cap"}}}
        )
        client.post(f"{URL}/{ds}/insights", json={"use_ai": False})
        content = client.get(f"{URL}/{ds}/export/xlsx").content
        hist = pd.read_excel(io.BytesIO(content), sheet_name="Cleaning history")
        assert (
            len(hist) == 1
            and hist["active"].item()
            and "Capped" in hist["steps"].item()
            or "duplicate" in hist["steps"].item()
        )
        ins = pd.read_excel(io.BytesIO(content), sheet_name="AI-BI insights")
        assert ins["kind"].iloc[0] == "summary" and ins["text"].iloc[0]
        assert pd.read_excel(io.BytesIO(content), sheet_name="Facts")["id"].iloc[0] == "F1"
        assert dict(pd.read_excel(io.BytesIO(content), sheet_name="Summary").values)["Version analysed"] == "cleaned"

    def test_formulas_in_data_stay_text(self, client):
        """Spreadsheet apps must never execute data as a formula."""
        ds = upload_df(
            client, pd.DataFrame({"x": ['=HYPERLINK("http://evil")', "+cmd|' /C calc'!A0", "@SUM(1)", "ok"]})
        )
        wb = openpyxl.load_workbook(io.BytesIO(client.get(f"{URL}/{ds}/export/xlsx").content))
        cells = [wb["Data"].cell(row=i, column=1) for i in range(2, 6)]
        assert [c.data_type for c in cells] == ["s", "s", "s", "s"]
        assert cells[0].value == '=HYPERLINK("http://evil")' and not any(c.hyperlink for c in cells)

    def test_isolation(self, client, other_client, ds):
        assert other_client.get(f"{URL}/{ds}/export/xlsx").status_code == 404

    def test_eda_workbook(self, client, ds):
        r = client.get(f"{URL}/{ds}/report/eda.xlsx")
        assert r.status_code == 200
        sheets = pd.read_excel(io.BytesIO(r.content), sheet_name=None)
        assert {
            "Overview",
            "Numeric",
            "Categorical",
            "Datetime",
            "Missing",
            "Narrative",
            "Correlation matrix",
            "Top correlations",
            "Histograms",
        } <= set(sheets)
        num = sheets["Numeric"].set_index("column")
        assert num.loc["revenue", "mean"] == pytest.approx(DF["Revenue"].mean(), rel=1e-6)
        assert sheets["Histograms"].query("column == 'revenue'")["count"].sum() == 300
        corr = sheets["Correlation matrix"].set_index("column")
        assert corr.loc["revenue", "revenue"] == 1.0 and corr.shape[0] == corr.shape[1]


# ================================================================================= PDF
class TestPdfReport:
    def test_report_contents(self, client, ds):
        client.post(f"{URL}/{ds}/insights", json={"use_ai": False})
        r = client.get(f"{URL}/{ds}/report/pdf")
        assert (
            r.status_code == 200 and r.headers["content-type"] == "application/pdf" and r.content.startswith(b"%PDF-")
        )
        assert 'filename="sales-report.pdf"' in r.headers["content-disposition"]
        reader = PdfReader(io.BytesIO(r.content))
        text = pdf_text(r.content)
        assert len(reader.pages) >= 4 and reader.metadata.title == "sales - analytical report"
        for expected in [
            "Executive summary",
            "Recommendations",
            "Charts",
            "Data quality",
            "Schema",
            "Exploratory analysis",
            "Supporting facts",
            "Reproducibility",
        ]:
            assert expected in text, expected
        # real numbers from the data are present
        assert f"{DF['Revenue'].sum():,.0f}" in text.replace("\n", "")
        assert "Order Date" in text and "Records" in text and "300" in text
        assert "causation" in text and "deterministic rules" in text
        assert "Page 1" in text and "DataMind AI" in text

    def test_report_draws_charts(self, client, ds):
        content = client.get(f"{URL}/{ds}/report/pdf").content
        text = pdf_text(content)
        assert "revenue over order_date" in text.lower() or "Revenue over Order Date" in text
        assert "by Region" in text and "Distribution of" in text

    def test_cleaned_version_and_history_appear(self, client, ds):
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"drop_duplicates": True, "trim_whitespace": True}})
        text = pdf_text(client.get(f"{URL}/{ds}/report/pdf").content)
        assert "version analysed: cleaned" in text and "Cleaning applied" in text and "cleaning run" in text

    def test_ai_generated_narrative_is_labelled_as_such(self, make_ai_client):
        import json

        c, llm = make_ai_client()
        dsid = upload_df(c, sales_frame(months=12))
        facts = c.post(f"{URL}/{dsid}/insights", json={"use_ai": False}).json()["facts"]
        fid = next(f["id"] for f in facts if f["type"] == "trend")
        llm.replies = [
            json.dumps(
                {
                    "executive_summary": "AI says things are fine.",
                    "insights": [{"text": "Fine.", "fact_ids": [fid]}],
                    "recommendations": [],
                }
            )
        ]
        c.post(f"{URL}/{dsid}/insights", json={"use_ai": True})
        text = pdf_text(c.get(f"{URL}/{dsid}/report/pdf").content)
        assert "AI says things are fine." in text and "AI (llm:fake)" in text and "listed below" in text

    def test_hostile_text_cannot_inject_markup_or_break_the_pdf(self, client):
        df = pd.DataFrame(
            {
                "<b>evil</b> & <font size=500>col": ["<script>alert(1)</script>", "a & b", "ünïcödé ✓ 数据"] * 20,
                "n": range(60),
            }
        )
        ds = upload_df(client, df, "<i>weird</i>&name.csv")
        r = client.get(f"{URL}/{ds}/report/pdf")
        assert r.status_code == 200
        text = pdf_text(r.content)
        assert "<script>" in text or "script" in text  # shown literally, not interpreted
        assert len(PdfReader(io.BytesIO(r.content)).pages) >= 3

    def test_report_for_minimal_dataset(self, client):
        ds = upload_df(client, pd.DataFrame({"name": ["a", "b", "c"], "flag": ["x", "y", "x"]}))
        r = client.get(f"{URL}/{ds}/report/pdf")
        assert r.status_code == 200 and "not enough numeric" in pdf_text(r.content)

    def test_wide_dataset_is_truncated_gracefully(self, client):
        df = pd.DataFrame({f"col_{i}": range(30) for i in range(60)})
        text = pdf_text(client.get(f"{URL}/{upload_df(client, df)}/report/pdf").content)
        assert "and 20 more columns" in text

    def test_isolation_and_auth_and_rate_limit(self, client, other_client, ds, make_settings):
        assert other_client.get(f"{URL}/{ds}/report/pdf").status_code == 404
        assert TestClient(client.app).get(f"{URL}/{ds}/report/pdf").status_code == 401
        from app.main import create_app
        from tests.conftest import register_and_login

        with TestClient(create_app(make_settings(heavy_rate_limit_per_minute=2)), raise_server_exceptions=False) as c:
            register_and_login(c)
            d = upload_df(c, pd.DataFrame({"a": range(40), "b": range(40)}))  # 1 heavy call
            assert c.get(f"{URL}/{d}/report/pdf").status_code == 200
            assert c.get(f"{URL}/{d}/report/pdf").status_code == 429


# ============================================================================ chart data
class TestChartCsv:
    def test_matches_the_chart(self, client, ds):
        spec = {"type": "bar", "x": "region", "y": "revenue", "agg": "sum"}
        chart = client.post(f"{URL}/{ds}/dashboard/chart", json=spec).json()
        r = client.post(f"{URL}/{ds}/dashboard/chart/csv", json=spec)
        out = pd.read_csv(io.StringIO(r.text))
        assert list(out.columns) == ["series", "x", "y"] and r.headers["content-type"].startswith("text/csv")
        assert out["x"].tolist() == chart["series"][0]["x"] and out["y"].tolist() == pytest.approx(
            chart["series"][0]["y"]
        )

    def test_invalid_spec_is_400(self, client, ds):
        assert client.post(f"{URL}/{ds}/dashboard/chart/csv", json={"type": "bar"}).status_code == 400
