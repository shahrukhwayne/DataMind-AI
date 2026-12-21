from pathlib import Path

import pandas as pd
import pytest

URL = "/api/v1/datasets"
SALES_PATH = Path(__file__).resolve().parents[2] / "sample_data" / "sales_sample.csv"
SALES = SALES_PATH.read_bytes()
DF = pd.read_csv(SALES_PATH)


@pytest.fixture
def ds(client):
    r = client.post(URL, files={"file": ("sales.csv", SALES, "text/csv")})
    return r.json()["dataset"]["id"]


def chart(client, ds, **spec):
    return client.post(f"{URL}/{ds}/dashboard/chart", json=spec)


class TestEda:
    def test_report(self, client, ds):
        r = client.get(f"{URL}/{ds}/eda")
        assert r.status_code == 200
        body = r.json()
        rev = next(n for n in body["numeric"] if n["column"] == "revenue")
        assert rev["mean"] == pytest.approx(DF["Revenue"].mean(), rel=1e-6)
        assert rev["median"] == pytest.approx(DF["Revenue"].median())
        assert body["overview"]["rows"] == 300 and not body["overview"]["sampled"]
        pairs = {frozenset((p["a"], p["b"])): p for p in body["correlation"]["top_pairs"]}
        assert pairs[frozenset(("units", "revenue"))]["r"] > 0.3
        region = next(c for c in body["categorical"] if c["column"] == "region")
        assert region["unique"] == 4 and sum(v["count"] for v in region["top_values"]) == 300
        assert next(d for d in body["distributions"] if d["column"] == "revenue")["counts"]
        assert body["narrative"]

    def test_spearman_and_validation(self, client, ds):
        assert (
            client.get(f"{URL}/{ds}/eda", params={"method": "spearman"}).json()["correlation"]["method"] == "spearman"
        )
        assert client.get(f"{URL}/{ds}/eda", params={"method": "kendall"}).status_code == 422

    def test_large_datasets_are_sampled_deterministically(self, make_settings):
        from fastapi.testclient import TestClient

        from app.main import create_app
        from tests.conftest import register_and_login

        csv = "id,v\n" + "\n".join(f"{i},{i % 7}" for i in range(3000))
        with TestClient(create_app(make_settings(analysis_max_rows=1000)), raise_server_exceptions=False) as c:
            register_and_login(c)
            d = c.post(URL, files={"file": ("big.csv", csv.encode(), "text/csv")}).json()["dataset"]["id"]
            a, b = c.get(f"{URL}/{d}/eda").json(), c.get(f"{URL}/{d}/eda").json()
        assert a["overview"]["sampled"] and a["overview"]["rows"] == 3000
        assert 1000 <= a["overview"]["analysed_rows"] < 1600
        assert a == b  # reproducible

    def test_isolation_and_auth(self, client, other_client, ds):
        from fastapi.testclient import TestClient

        assert other_client.get(f"{URL}/{ds}/eda").status_code == 404
        assert TestClient(client.app).get(f"{URL}/{ds}/eda").status_code == 401  # no Authorization header


class TestFilters:
    @pytest.mark.parametrize(
        ("flt", "expected"),
        [
            ({"column": "region", "op": "eq", "value": "North"}, (DF.Region == "North").sum()),
            ({"column": "region", "op": "in", "value": ["North", "South"]}, DF.Region.isin(["North", "South"]).sum()),
            ({"column": "region", "op": "not_in", "value": ["North"]}, (DF.Region != "North").sum()),
            ({"column": "region", "op": "contains", "value": "ort"}, (DF.Region == "North").sum()),
            ({"column": "units", "op": "gte", "value": 6}, (DF.Units >= 6).sum()),
            ({"column": "units", "op": "between", "value": [3, 5]}, DF.Units.between(3, 5).sum()),
            (
                {"column": "order_date", "op": "gte", "value": "2024-07-01"},
                (pd.to_datetime(DF["Order Date"]) >= "2024-07-01").sum(),
            ),
            ({"column": "paid", "op": "eq", "value": True}, (DF.Paid == "yes").sum()),
        ],
    )
    def test_filter_row_counts_match_pandas(self, client, ds, flt, expected):
        r = client.post(f"{URL}/{ds}/dashboard/kpis", json={"filters": [flt]}).json()
        assert r["filtered_rows"] == expected and r["total_rows"] == 300

    def test_filters_combine_with_and(self, client, ds):
        f = [{"column": "region", "op": "eq", "value": "North"}, {"column": "units", "op": "gte", "value": 6}]
        r = client.post(f"{URL}/{ds}/dashboard/kpis", json={"filters": f}).json()
        assert r["filtered_rows"] == ((DF.Region == "North") & (DF.Units >= 6)).sum()

    @pytest.mark.parametrize(
        "flt",
        [
            {"column": "nope", "op": "eq", "value": 1},
            {"column": "units", "op": "contains", "value": "x"},
            {"column": "units", "op": "gt", "value": "abc"},
            {"column": "units", "op": "between", "value": [1]},
            {"column": "order_date", "op": "gt", "value": "not a date"},
            {"column": "region", "op": "gt", "value": "a"},
        ],
    )
    def test_bad_filters_are_400(self, client, ds, flt):
        assert client.post(f"{URL}/{ds}/dashboard/kpis", json={"filters": [flt]}).status_code == 400

    def test_injection_attempt_is_just_a_string(self, client, ds):
        f = {"column": "region", "op": "eq", "value": "North'; DROP TABLE datasets;--"}
        assert client.post(f"{URL}/{ds}/dashboard/kpis", json={"filters": [f]}).json()["filtered_rows"] == 0
        assert client.get(f"{URL}/{ds}").status_code == 200

    def test_unknown_op_rejected_by_schema(self, client, ds):
        f = {"column": "units", "op": "regex", "value": "."}
        assert client.post(f"{URL}/{ds}/dashboard/kpis", json={"filters": [f]}).status_code == 422


class TestKpis:
    def test_default_kpis(self, client, ds):
        body = client.post(f"{URL}/{ds}/dashboard/kpis", json={}).json()
        by_id = {k["id"]: k for k in body["kpis"]}
        assert by_id["rows"]["value"] == 300
        assert by_id["sum_revenue"]["value"] == pytest.approx(DF.Revenue.sum(), rel=1e-6)
        assert by_id["sum_revenue"]["format"] == "currency"
        assert by_id["sum_revenue"]["delta_pct"] is not None and "vs" in by_id["sum_revenue"]["delta_label"]
        assert "date_range" in by_id and not any(k["column"] == "order_id" for k in body["kpis"])

    def test_custom_measures(self, client, ds):
        body = client.post(f"{URL}/{ds}/dashboard/kpis", json={"measures": [{"column": "units", "agg": "mean"}]}).json()
        assert [k["id"] for k in body["kpis"]] == ["rows", "mean_units"]
        assert body["kpis"][1]["value"] == pytest.approx(DF.Units.mean())

    def test_sum_of_text_column_rejected(self, client, ds):
        r = client.post(f"{URL}/{ds}/dashboard/kpis", json={"measures": [{"column": "region", "agg": "sum"}]})
        assert r.status_code == 400

    def test_empty_filter_result_is_safe(self, client, ds):
        f = {"column": "units", "op": "gt", "value": 9999}
        body = client.post(f"{URL}/{ds}/dashboard/kpis", json={"filters": [f]}).json()
        assert body["filtered_rows"] == 0 and body["kpis"][0]["value"] == 0


class TestCharts:
    def test_bar_matches_groupby(self, client, ds):
        r = chart(client, ds, type="bar", x="region", y="revenue", agg="sum").json()
        expected = DF.groupby("Region")["Revenue"].sum().sort_values(ascending=False)
        s = r["series"][0]
        assert s["x"] == list(expected.index) and s["y"] == pytest.approx(list(expected.values))
        assert r["title"].startswith("sum of Revenue by Region")

    def test_bar_count_without_y_and_sort(self, client, ds):
        r = chart(client, ds, type="bar", x="product", agg="count", sort="label").json()
        assert r["series"][0]["x"] == sorted(DF.Product.unique()) and sum(r["series"][0]["y"]) == 300

    def test_bar_with_colour_series(self, client, ds):
        r = chart(client, ds, type="bar", x="region", y="units", agg="sum", color="product").json()
        assert {s["name"] for s in r["series"]} == set(DF.Product.unique())
        assert sum(sum(s["y"]) for s in r["series"]) == DF.Units.sum()

    def test_top_n_warns(self, client, ds):
        r = chart(client, ds, type="bar", x="order_id", agg="count", top_n=5).json()
        assert len(r["series"][0]["x"]) == 5 and any("top 5" in w for w in r["warnings"])

    def test_line_by_month(self, client, ds):
        r = chart(client, ds, type="line", x="order_date", y="revenue", agg="sum", date_grain="month").json()
        exp = DF.assign(m=pd.to_datetime(DF["Order Date"]).dt.to_period("M")).groupby("m")["Revenue"].sum()
        assert len(r["series"][0]["x"]) == len(exp) and r["series"][0]["y"] == pytest.approx(list(exp.values))
        assert r["series"][0]["x"] == sorted(r["series"][0]["x"])

    def test_line_auto_grain_and_colour(self, client, ds):
        r = chart(client, ds, type="line", x="order_date", y="units", agg="sum", color="region").json()
        assert r["extras"]["date_grain"] == "month" and len(r["series"]) == 4

    def test_scatter_with_trend(self, client, ds):
        r = chart(client, ds, type="scatter", x="units", y="revenue").json()
        assert len(r["series"][0]["x"]) == 300
        assert r["extras"]["trend"]["r"] == pytest.approx(DF.Units.corr(DF.Revenue), abs=1e-6)

    def test_pie_percentages(self, client, ds):
        r = chart(client, ds, type="pie", x="region", agg="count").json()
        assert sum(r["extras"]["pct"]) == pytest.approx(100, abs=0.1) and sum(r["series"][0]["y"]) == 300

    def test_pie_groups_small_slices(self, client, ds):
        r = chart(client, ds, type="pie", x="order_id", agg="count", top_n=3).json()
        assert r["series"][0]["x"][-1] == "Other" and any("Other" in w for w in r["warnings"])

    def test_histogram(self, client, ds):
        r = chart(client, ds, type="histogram", x="revenue", bins=10).json()
        assert sum(r["series"][0]["y"]) == 300 and len(r["extras"]["bin_edges"]) == 11

    def test_filters_apply_to_charts(self, client, ds):
        f = [{"column": "region", "op": "eq", "value": "East"}]
        r = chart(client, ds, type="bar", x="region", agg="count", filters=f).json()
        assert r["series"][0]["x"] == ["East"] and r["rows_used"] == (DF.Region == "East").sum()

    def test_empty_result_is_not_an_error(self, client, ds):
        f = [{"column": "units", "op": "gt", "value": 999}]
        r = chart(client, ds, type="bar", x="region", agg="count", filters=f)
        assert r.status_code == 200 and r.json()["series"] == [] and r.json()["warnings"]

    @pytest.mark.parametrize(
        "spec",
        [
            {"type": "bar"},
            {"type": "bar", "x": "region", "y": "city"},
            {"type": "bar", "x": "region", "y": "product", "agg": "sum"},
            {"type": "bar", "x": "region", "agg": "sum"},
            {"type": "scatter", "x": "units"},
            {"type": "scatter", "x": "region", "y": "units"},
            {"type": "histogram", "x": "region"},
            {"type": "line"},
            {"type": "pie"},
            {"type": "donut", "x": "region"},
            {"type": "bar", "x": "region", "top_n": 0},
        ],
    )
    def test_invalid_specs_are_4xx(self, client, ds, spec):
        assert 400 <= chart(client, ds, **spec).status_code < 500

    def test_cleaned_source(self, client, ds):
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"outliers": {"action": "remove"}}})
        orig = chart(client, ds, type="histogram", x="revenue", source="original").json()
        cleaned = chart(client, ds, type="histogram", x="revenue", source="cleaned").json()
        assert sum(orig["series"][0]["y"]) == 300
        assert sum(cleaned["series"][0]["y"]) < 300 and cleaned["source"] == "cleaned"


class TestOptionsAndSuggestions:
    def test_filter_options(self, client, ds):
        cols = {c["column"]: c for c in client.post(f"{URL}/{ds}/dashboard/filter-options", json={}).json()["columns"]}
        assert cols["units"]["min"] == DF.Units.min() and cols["units"]["max"] == DF.Units.max()
        assert {v["value"] for v in cols["region"]["values"]} == set(DF.Region.unique())
        assert cols["order_date"]["min"].startswith(DF["Order Date"].min())

    def test_every_suggested_chart_actually_renders(self, client, ds):
        sug = client.get(f"{URL}/{ds}/dashboard/suggestions").json()["suggestions"]
        assert len(sug) >= 4 and {s["spec"]["type"] for s in sug} >= {"line", "bar", "histogram"}
        for s in sug:
            r = chart(client, ds, **s["spec"])
            assert r.status_code == 200 and r.json()["series"], s

    def test_isolation(self, client, other_client, ds):
        assert chart(other_client, ds, type="histogram", x="units").status_code == 404
        assert other_client.post(f"{URL}/{ds}/dashboard/kpis", json={}).status_code == 404
