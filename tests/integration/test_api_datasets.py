import pandas as pd
import sqlalchemy as sa

from tests.conftest import csv_bytes, register_and_login, xlsx_bytes

URL = "/api/v1/datasets"


def upload(client, name, data, mime="application/octet-stream"):
    return client.post(URL, files={"file": (name, data, mime)})


def error_code(response):
    return response.json()["error"]["code"]


def upload_dir_files(settings):
    return list(settings.upload_dir.iterdir())


def analytics_tables(client):
    """Names of dataset tables (ds_*/dc_*) in the analytics database, on any dialect."""
    names = sa.inspect(client.app.state.db.analytics_engine).get_table_names()
    return {n for n in names if n.startswith(("ds_", "dc_"))}


class TestHealth:
    def test_health(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok" and body["database"] == "ok"

    def test_request_id_header(self, client):
        assert client.get("/health", headers={"x-request-id": "abc123"}).headers["x-request-id"] == "abc123"
        assert client.get("/health").headers["x-request-id"]


class TestUploadCsv:
    def test_success_returns_schema_and_preview(self, client, sales_csv):
        r = upload(client, "sales.csv", sales_csv, "text/csv")
        assert r.status_code == 201
        body = r.json()
        ds = body["dataset"]
        assert (ds["name"], ds["original_filename"], ds["file_type"]) == ("sales", "sales.csv", "csv")
        assert (ds["row_count"], ds["col_count"]) == (4, 6) and ds["status"] == "ready"

        cols = {c["name"]: c for c in ds["columns"]}
        assert cols["order_id"]["detected_type"] == "numeric"
        assert cols["amount"]["n_missing"] == 1
        assert cols["order_date"]["detected_type"] == "datetime"
        assert cols["paid"]["detected_type"] == "boolean"
        assert cols["zip"]["sample_values"][0] == "01234"
        assert cols["customer"]["original_name"] == "Customer"

        preview = body["preview"]
        assert preview["total_rows"] == 4 and len(preview["rows"]) == 4
        assert [c["original_name"] for c in preview["columns"]][:2] == ["Order ID", "Customer"]
        assert preview["rows"][0][:3] == [1, "Alice", 10.5]
        assert preview["rows"][1][2] is None  # missing value
        assert preview["rows"][0][4] is True  # real booleans, not 1/0
        assert preview["rows"][0][3].startswith("2024-01-05")
        assert body["warnings"] == []

    def test_data_really_lands_in_analytics_database(self, client, sales_csv):
        ds = upload(client, "sales.csv", sales_csv).json()["dataset"]
        table = _table(client, ds["id"])
        with client.app.state.db.analytics_engine.connect() as conn:
            count = conn.execute(sa.text(f'SELECT COUNT(*) FROM "{table}"')).scalar_one()  # noqa: S608
            total = conn.execute(sa.text(f'SELECT SUM(amount) FROM "{table}"')).scalar_one()  # noqa: S608
        assert count == 4 and total == 39.75

    def test_file_stored_under_server_chosen_name(self, client, settings, sales_csv):
        ds = upload(client, "sales.csv", sales_csv).json()["dataset"]
        (stored,) = upload_dir_files(settings)
        assert stored.name == f"{ds['id']}.csv"

    def test_path_traversal_filename_is_neutralised(self, client, settings, sales_csv):
        r = upload(client, "../../../evil.csv", sales_csv)
        assert r.status_code == 201 and r.json()["dataset"]["original_filename"] == "evil.csv"
        assert all(p.parent == settings.upload_dir for p in upload_dir_files(settings))
        assert not (settings.data_dir.parent / "evil.csv").exists()

    def test_semicolon_csv_with_warnings(self, client):
        r = upload(client, "x.csv", csv_bytes("a;b\n1;2\n;\n3;4\n"))
        assert r.status_code == 201
        assert r.json()["dataset"]["col_count"] == 2 and any("empty row" in w for w in r.json()["warnings"])

    def test_special_column_names_are_queryable(self, client):
        r = upload(client, "x.csv", csv_bytes('Order,select,"Total ($)",2024\n1,2,3,4\n'))
        assert r.status_code == 201
        names = [c["name"] for c in r.json()["dataset"]["columns"]]
        assert names == ["order", "select", "total", "c_2024"]
        assert r.json()["preview"]["rows"] == [[1, 2, 3, 4]]


def _table(client, dataset_id):
    from app.db.models import Dataset

    with client.app.state.db.session() as s:
        return s.get(Dataset, dataset_id).analytics_table


class TestUploadExcel:
    def test_success(self, client):
        frame = pd.DataFrame(
            {"Region": ["N", "S"], "Sales": [100.5, 200], "Day": pd.to_datetime(["2024-01-01", "2024-01-02"])}
        )
        r = upload(client, "book.xlsx", xlsx_bytes({"Q1": frame}))
        assert r.status_code == 201
        ds = r.json()["dataset"]
        assert ds["file_type"] == "xlsx" and ds["source_sheet"] == "Q1" and ds["row_count"] == 2
        assert [c["detected_type"] for c in ds["columns"]] == ["text", "numeric", "datetime"]

    def test_multi_sheet_warning(self, client):
        data = xlsx_bytes({"A": pd.DataFrame({"x": [1]}), "B": pd.DataFrame({"y": [2]})})
        assert any("only the first" in w for w in upload(client, "b.xlsx", data).json()["warnings"])


class TestInvalidUploads:
    def test_unsupported_extension(self, client, settings):
        r = upload(client, "notes.txt", b"hello")
        assert r.status_code == 415 and error_code(r) == "unsupported_file_type"
        assert upload_dir_files(settings) == []

    def test_legacy_xls(self, client):
        r = upload(client, "old.xls", b"whatever")
        assert r.status_code == 415 and ".xlsx" in r.json()["error"]["message"]

    def test_empty_file(self, client, settings):
        r = upload(client, "empty.csv", b"")
        assert r.status_code == 400 and error_code(r) == "invalid_file"
        assert upload_dir_files(settings) == []

    def test_binary_content_named_csv(self, client, settings):
        r = upload(client, "img.csv", b"\x89PNG\r\n\x1a\n\x00\x00")
        assert r.status_code == 400 and upload_dir_files(settings) == []

    def test_fake_xlsx(self, client, settings):
        r = upload(client, "fake.xlsx", b"just text, not a workbook")
        assert r.status_code == 400 and upload_dir_files(settings) == []

    def test_corrupt_xlsx(self, client):
        r = upload(client, "bad.xlsx", b"PK\x03\x04" + b"junk" * 50)
        assert r.status_code == 400 and error_code(r) == "invalid_file"

    def test_header_only_csv(self, client, settings):
        r = upload(client, "h.csv", b"a,b,c\n")
        assert r.status_code == 422 and error_code(r) == "empty_dataset"
        assert upload_dir_files(settings) == [] and analytics_tables(client) == set()

    def test_ragged_csv(self, client, settings):
        r = upload(client, "r.csv", b"a,b\n1,2\n3,4,5,6\n")
        assert r.status_code == 422 and error_code(r) == "dataset_parse_error"
        assert upload_dir_files(settings) == []

    def test_missing_file_field(self, client):
        assert client.post(URL, data={"x": "y"}).status_code == 422

    def test_too_many_columns(self, client, make_settings):
        from fastapi.testclient import TestClient

        from app.main import create_app

        with TestClient(create_app(make_settings(max_columns=3)), raise_server_exceptions=False) as c:
            register_and_login(c)
            r = upload(c, "wide.csv", csv_bytes("a,b,c,d\n1,2,3,4\n"))
            assert r.status_code == 422 and error_code(r) == "dataset_too_large"


class TestSizeLimits:
    def _client(self, make_settings):
        from fastapi.testclient import TestClient

        from app.main import create_app

        c = TestClient(create_app(make_settings(max_upload_mb=1)), raise_server_exceptions=False)
        c.__enter__()
        register_and_login(c)
        return c

    def test_file_over_limit_is_rejected_by_streaming_check(self, make_settings):
        with self._client(make_settings) as c:
            big = b"a\n" + b"1\n" * 700_000  # ~1.4 MB: passes the header guard, fails the stream guard
            r = upload(c, "big.csv", big)
            assert r.status_code == 413 and error_code(r) == "file_too_large"
            assert list(c.app.state.settings.upload_dir.iterdir()) == []

    def test_declared_size_far_over_limit_is_rejected_early(self, make_settings):
        with self._client(make_settings) as c:
            r = upload(c, "huge.csv", b"a\n" + b"1\n" * 1_500_000)  # ~3 MB
            assert r.status_code == 413 and error_code(r) == "file_too_large"

    def test_file_within_limit_is_accepted(self, make_settings):
        with self._client(make_settings) as c:
            assert upload(c, "ok.csv", b"a\n" + b"1\n" * 100_000).status_code == 201


class TestReadEndpoints:
    def test_list_get_preview_paging(self, client):
        rows = "\n".join(f"{i},name{i}" for i in range(250))
        ds = upload(client, "many.csv", csv_bytes("id,name\n" + rows + "\n")).json()["dataset"]

        listing = client.get(URL).json()
        assert [d["id"] for d in listing] == [ds["id"]] and "columns" not in listing[0]

        detail = client.get(f"{URL}/{ds['id']}").json()
        assert detail["row_count"] == 250 and len(detail["columns"]) == 2

        page = client.get(f"{URL}/{ds['id']}/preview", params={"limit": 10, "offset": 20}).json()
        assert [r[0] for r in page["rows"]] == list(range(20, 30))
        assert page["total_rows"] == 250 and page["limit"] == 10 and page["offset"] == 20

    def test_preview_limit_is_capped(self, client):
        ds = upload(client, "many.csv", csv_bytes("id\n" + "\n".join(map(str, range(500))) + "\n")).json()["dataset"]
        page = client.get(f"{URL}/{ds['id']}/preview", params={"limit": 100000}).json()
        assert page["limit"] == 200 and len(page["rows"]) == 200

    def test_preview_offset_past_end_is_empty(self, client, sales_csv):
        ds = upload(client, "s.csv", sales_csv).json()["dataset"]
        assert client.get(f"{URL}/{ds['id']}/preview", params={"offset": 999}).json()["rows"] == []

    def test_preview_rejects_bad_params(self, client, sales_csv):
        ds = upload(client, "s.csv", sales_csv).json()["dataset"]
        assert client.get(f"{URL}/{ds['id']}/preview", params={"limit": 0}).status_code == 422
        assert client.get(f"{URL}/{ds['id']}/preview", params={"offset": -1}).status_code == 422

    def test_unknown_dataset_is_404_with_envelope(self, client):
        for path in ("", "/preview"):
            r = client.get(f"{URL}/does-not-exist{path}")
            assert r.status_code == 404 and error_code(r) == "dataset_not_found"

    def test_list_is_newest_first(self, client, sales_csv):
        first = upload(client, "one.csv", sales_csv).json()["dataset"]["id"]
        second = upload(client, "two.csv", sales_csv).json()["dataset"]["id"]
        assert [d["id"] for d in client.get(URL).json()] == [second, first]


class TestDelete:
    def test_delete_removes_everything(self, client, settings, sales_csv):
        ds = upload(client, "s.csv", sales_csv).json()["dataset"]
        assert len(analytics_tables(client)) == 1 and len(upload_dir_files(settings)) == 1

        assert client.delete(f"{URL}/{ds['id']}").status_code == 204
        assert client.get(f"{URL}/{ds['id']}").status_code == 404
        assert analytics_tables(client) == set() and upload_dir_files(settings) == []

    def test_delete_unknown_is_404(self, client):
        assert client.delete(f"{URL}/nope").status_code == 404

    def test_delete_leaves_other_datasets_alone(self, client, sales_csv):
        a = upload(client, "a.csv", sales_csv).json()["dataset"]["id"]
        b = upload(client, "b.csv", sales_csv).json()["dataset"]["id"]
        client.delete(f"{URL}/{a}")
        assert client.get(f"{URL}/{b}/preview").status_code == 200


class TestFailureCleanup:
    def test_metadata_failure_rolls_back_file_and_table(self, client, settings, sales_csv, monkeypatch):
        from app.services.datasets import DatasetService

        def boom(*args, **kwargs):
            raise RuntimeError("database exploded")

        monkeypatch.setattr(DatasetService, "_persist_metadata", boom)
        r = upload(client, "s.csv", sales_csv)
        assert r.status_code == 500 and error_code(r) == "internal_error"
        assert "exploded" not in r.text  # internals are never leaked
        assert upload_dir_files(settings) == [] and analytics_tables(client) == set()
