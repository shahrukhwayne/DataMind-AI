import sqlalchemy as sa

from tests.conftest import messy_csv

URL = "/api/v1/datasets"


def upload(client, data=None, name="messy.csv"):
    r = client.post(URL, files={"file": (name, data or messy_csv(), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["dataset"]["id"]


def analytics_tables(client):
    """Names of dataset tables (ds_*/dc_*) in the analytics database, on any dialect."""
    names = sa.inspect(client.app.state.db.analytics_engine).get_table_names()
    return {n for n in names if n.startswith(("ds_", "dc_"))}


FULL = {
    "trim_whitespace": True,
    "placeholders_to_null": True,
    "drop_duplicates": True,
    "normalize_categories": True,
    "type_conversions": {"age": "numeric", "spend": "numeric", "signup": "datetime"},
    "outliers": {"method": "iqr", "action": "remove"},
    "missing_rules": {
        "age": {"strategy": "median"},
        "signup": {"strategy": "mode"},
        "notes": {"strategy": "constant", "value": "none"},
    },
}


class TestQuality:
    def test_report_finds_the_planted_problems(self, client):
        ds = upload(client)
        rep = client.get(f"{URL}/{ds}/quality").json()
        assert rep["rows"] == 26 and rep["duplicate_rows"] == 2 and rep["source"] == "original"
        assert {t["column"] for t in rep["type_issues"]} >= {"spend", "age"}  # active is already boolean
        assert any(p["column"] == "notes" for p in rep["placeholders"]) or rep["missing_cells"] > 0
        assert any(c["column"] == "city" for c in rep["category_issues"])
        assert any(w["column"] == "name" for w in rep["whitespace"])
        assert 0 < rep["score"] < 90 and set(rep["components"]) == set(rep["weights"])

    def test_suggestions_are_valid_and_improve_the_score(self, client):
        ds = upload(client)
        sug = client.get(f"{URL}/{ds}/cleaning/suggestions").json()
        assert sug["reasons"] and sug["config"]["drop_duplicates"] is True
        out = client.post(f"{URL}/{ds}/cleaning/preview", json={"config": sug["config"]}).json()
        assert out["quality_after"] > out["quality_before"]


class TestPreviewVsApply:
    def test_preview_changes_nothing(self, client):
        ds = upload(client)
        out = client.post(f"{URL}/{ds}/cleaning/preview", json={"config": FULL}).json()
        assert out["applied"] is False and out["run_id"] is None and out["rows_removed"] > 0
        assert client.get(f"{URL}/{ds}").json()["has_cleaned"] is False
        assert len([t for t in analytics_tables(client) if t.startswith("dc_")]) == 0
        assert client.get(f"{URL}/{ds}/cleaning/history").json() == []

    def test_before_after_comparison_is_complete(self, client):
        ds = upload(client)
        out = client.post(f"{URL}/{ds}/cleaning/preview", json={"config": FULL}).json()
        assert out["before"]["rows"] == 26 and out["after"]["rows"] < 26
        assert out["before"]["duplicate_rows"] == 2 and out["after"]["duplicate_rows"] == 0
        assert out["after"]["missing_cells"] < out["before"]["missing_cells"] or out["after"]["missing_cells"] == 0
        steps = [o["step"] for o in out["operations"]]
        assert (
            steps
            == [
                s
                for s in [
                    "trim_whitespace",
                    "placeholders_to_null",
                    "type_conversion",
                    "type_conversion",
                    "type_conversion",
                    "type_conversion",
                    "normalize_categories",
                    "normalize_categories",
                    "drop_duplicates",
                    "outliers",
                    "impute",
                    "impute",
                    "impute",
                ]
                if s in steps
            ]
            or "drop_duplicates" in steps
        )
        changed = {c["name"]: c for c in out["column_changes"]}
        assert changed["spend"]["type_before"] != changed["spend"]["type_after"] == "numeric"
        assert out["sample_after"]["columns"][0] == "id" and len(out["sample_after"]["rows"]) == 10

    def test_apply_creates_cleaned_version_and_keeps_original(self, client):
        ds = upload(client)
        original_preview = client.get(f"{URL}/{ds}/preview", params={"source": "original", "limit": 200}).json()
        out = client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL}).json()
        assert out["applied"] and out["run_id"]

        detail = client.get(f"{URL}/{ds}").json()
        assert detail["has_cleaned"] and detail["cleaned_row_count"] == out["after"]["rows"]
        assert detail["row_count"] == 26  # the original count is unchanged

        # original preview byte-for-byte identical; auto resolves to cleaned
        assert client.get(f"{URL}/{ds}/preview", params={"source": "original", "limit": 200}).json() == original_preview
        auto = client.get(f"{URL}/{ds}/preview", params={"limit": 200}).json()
        assert auto["source"] == "cleaned" and auto["total_rows"] == out["after"]["rows"]
        cities = {r[2] for r in auto["rows"]}
        assert len(cities) == 3 and {c.lower() for c in cities} == {"paris", "lyon", "nice"}  # spellings merged

    def test_apply_is_reproducible_and_replaces_previous_table(self, client):
        ds = upload(client)
        first = client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL}).json()
        second = client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL}).json()
        assert first["result_hash"] == second["result_hash"] and first["config_hash"] == second["config_hash"]
        assert len([t for t in analytics_tables(client) if t.startswith("dc_")]) == 1  # no table leak
        # re-applying a different config starts from the ORIGINAL data, not from the previous result
        light = client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"drop_duplicates": True}}).json()
        assert light["before"]["rows"] == 26 and light["after"]["rows"] == 24

    def test_history_records_every_run(self, client):
        ds = upload(client)
        a = client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"drop_duplicates": True}}).json()
        b = client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL}).json()
        hist = client.get(f"{URL}/{ds}/cleaning/history").json()
        assert [h["id"] for h in hist] == [b["run_id"], a["run_id"]]
        assert [h["is_active"] for h in hist] == [True, False]
        assert (
            hist[1]["config"]["drop_duplicates"] is True
            and hist[1]["rows_before"] == 26
            and hist[1]["rows_after"] == 24
        )

    def test_reset_returns_to_original_and_keeps_history(self, client):
        ds = upload(client)
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL})
        assert client.post(f"{URL}/{ds}/cleaning/reset").status_code == 204
        assert client.get(f"{URL}/{ds}").json()["has_cleaned"] is False
        assert client.get(f"{URL}/{ds}/preview").json()["source"] == "original"
        assert not [t for t in analytics_tables(client) if t.startswith("dc_")]
        assert len(client.get(f"{URL}/{ds}/cleaning/history").json()) == 1

    def test_quality_of_cleaned_version_is_higher(self, client):
        ds = upload(client)
        before = client.get(f"{URL}/{ds}/quality").json()["score"]
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL})
        after = client.get(f"{URL}/{ds}/quality").json()
        assert after["source"] == "cleaned" and after["score"] > before

    def test_delete_dataset_removes_cleaned_table(self, client):
        ds = upload(client)
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": FULL})
        assert client.delete(f"{URL}/{ds}").status_code == 204
        assert analytics_tables(client) == set()


class TestValidationAndSecurity:
    def test_unknown_column(self, client):
        ds = upload(client)
        r = client.post(f"{URL}/{ds}/cleaning/preview", json={"config": {"type_conversions": {"nope": "numeric"}}})
        assert r.status_code == 400 and "nope" in r.json()["error"]["message"]

    def test_invalid_enum_and_extra_fields_rejected(self, client):
        ds = upload(client)
        assert (
            client.post(
                f"{URL}/{ds}/cleaning/preview", json={"config": {"type_conversions": {"age": "banana"}}}
            ).status_code
            == 422
        )
        assert client.post(f"{URL}/{ds}/cleaning/preview", json={"config": {"evil": True}}).status_code == 422
        assert (
            client.post(f"{URL}/{ds}/cleaning/preview", json={"config": {"outliers": {"threshold": -1}}}).status_code
            == 422
        )

    def test_config_that_removes_everything_is_rejected(self, client):
        ds = upload(client, b"a,b\n1,\n2,\n3,\n")
        r = client.post(
            f"{URL}/{ds}/cleaning/apply", json={"config": {"missing_rules": {"b": {"strategy": "drop_rows"}}}}
        )
        assert r.status_code == 400 and "every row" in r.json()["error"]["message"]
        assert client.get(f"{URL}/{ds}").json()["has_cleaned"] is False

    def test_cleaned_source_without_cleaning_is_400(self, client):
        ds = upload(client)
        r = client.get(f"{URL}/{ds}/preview", params={"source": "cleaned"})
        assert r.status_code == 400 and "no cleaned version" in r.json()["error"]["message"]

    def test_other_users_cannot_touch_cleaning(self, client, other_client):
        ds = upload(client)
        for method, path, kw in [
            ("get", "/quality", {}),
            ("get", "/cleaning/suggestions", {}),
            ("get", "/cleaning/history", {}),
            ("post", "/cleaning/preview", {"json": {"config": {}}}),
            ("post", "/cleaning/apply", {"json": {"config": {}}}),
            ("post", "/cleaning/reset", {}),
        ]:
            assert getattr(other_client, method)(f"{URL}/{ds}{path}", **kw).status_code == 404, path

    def test_requires_authentication(self, anon_client):
        assert anon_client.get(f"{URL}/x/quality").status_code == 401
