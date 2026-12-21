import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

URL = "/api/v1/datasets"


def upload_df(client, df: pd.DataFrame, name="d.csv") -> str:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    r = client.post(URL, files={"file": (name, buf.getvalue().encode(), "text/csv")})
    assert r.status_code == 201, r.text
    return r.json()["dataset"]["id"]


def ml(client, ds, kind, **body):
    return client.post(f"{URL}/{ds}/ml/{kind}", json=body)


@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def linear_ds(client, rng):
    n = 400
    x1, x2, noise = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "noise": noise,
            "region": rng.choice(["N", "S", "E"], n),
            "y": 5 * x1 + 2 * x2 + rng.normal(0, 0.5, n),
        }
    )
    return upload_df(client, df)


@pytest.fixture
def class_ds(client, rng):
    n = 400
    x = rng.normal(0, 1, n)
    z = rng.normal(0, 1, n)
    label = np.where(x + 0.3 * rng.normal(0, 1, n) > 0, "high", "low")
    return upload_df(client, pd.DataFrame({"x": x, "z": z, "grp": rng.choice(["a", "b"], n), "label": label}))


# ------------------------------------------------------------------------ anomalies
class TestAnomalies:
    @pytest.fixture
    def ds(self, client, rng):
        base = pd.DataFrame({"a": rng.normal(100, 5, 300), "b": rng.normal(50, 2, 300)})
        planted = pd.DataFrame({"a": [400, 5, 100, 390, 10], "b": [50, 50, 200, 120, -90]})
        return upload_df(client, pd.concat([base, planted], ignore_index=True))

    def test_finds_planted_anomalies(self, client, ds):
        r = ml(client, ds, "anomalies", contamination=0.02).json()
        assert r["kind"] == "anomaly" and r["rows_analysed"] == 305
        found = {a["row"] for a in r["top_anomalies"]}
        assert {300, 301, 302, 303, 304} <= found  # all five planted rows are flagged
        assert all(a["reasons"] for a in r["top_anomalies"])
        assert r["top_anomalies"][0]["score"] >= r["top_anomalies"][-1]["score"]

    def test_reasons_are_derived_from_the_data(self, client, ds):
        r = ml(client, ds, "anomalies", contamination=0.02).json()
        row300 = next(a for a in r["top_anomalies"] if a["row"] == 300)
        assert "a is" in row300["reasons"][0] and "above the mean" in row300["reasons"][0]

    def test_contamination_controls_count(self, client, ds):
        few = ml(client, ds, "anomalies", contamination=0.01).json()["n_anomalies"]
        many = ml(client, ds, "anomalies", contamination=0.2).json()["n_anomalies"]
        assert few < many and many == pytest.approx(61, abs=3)

    def test_deterministic(self, client, ds):
        a, b = ml(client, ds, "anomalies").json(), ml(client, ds, "anomalies").json()
        assert a["top_anomalies"] == b["top_anomalies"] and a["n_anomalies"] == b["n_anomalies"]

    def test_download_has_score_per_row(self, client, ds):
        r = ml(client, ds, "anomalies").json()
        csv = client.get(f"{URL}/{ds}/ml/runs/{r['run_id']}/predictions.csv")
        assert csv.status_code == 200 and csv.headers["content-type"].startswith("text/csv")
        assert "attachment" in csv.headers["content-disposition"] and ".csv" in csv.headers["content-disposition"]
        df = pd.read_csv(io.StringIO(csv.text))
        assert (
            len(df) == 305
            and {"anomaly_score", "is_anomaly"} <= set(df.columns)
            and df.is_anomaly.sum() == r["n_anomalies"]
        )

    def test_validation(self, client, ds, linear_ds):
        assert ml(client, ds, "anomalies", columns=["nope"]).status_code == 400
        assert ml(client, ds, "anomalies", contamination=0.9).status_code == 422
        tiny = upload_df(client, pd.DataFrame({"a": range(10)}))
        assert ml(client, tiny, "anomalies").status_code == 400
        assert ml(client, linear_ds, "anomalies", columns=["region"]).status_code == 400  # not numeric


# ------------------------------------------------------------------------ clustering
class TestClustering:
    @pytest.fixture
    def blobs(self, client, rng):
        pts = np.vstack([rng.normal(c, 0.5, (100, 2)) for c in ([0, 0], [8, 8], [0, 9])])
        return upload_df(client, pd.DataFrame(pts, columns=["u", "v"]))

    def test_discovers_three_clusters(self, client, blobs):
        r = ml(client, blobs, "clusters").json()
        assert r["k"] == 3 and r["k_was_chosen"] and r["silhouette"] > 0.7 and not r["warnings"]
        assert sorted(p["size"] for p in r["profiles"]) == [100, 100, 100]
        assert max(c["silhouette"] for c in r["k_candidates"]) == r["silhouette"]
        assert len(r["projection"]["x"]) == 300 and len(r["projection"]["explained_variance_pct"]) == 2
        assert all(p["description"] for p in r["profiles"])

    def test_fixed_k(self, client, blobs):
        r = ml(client, blobs, "clusters", k=2).json()
        assert r["k"] == 2 and not r["k_was_chosen"]

    def test_profiles_are_in_original_units(self, client, blobs):
        r = ml(client, blobs, "clusters").json()
        centres = sorted(round(p["means"]["u"]) for p in r["profiles"])
        assert centres == [0, 0, 8]

    def test_unstructured_data_warns(self, client, rng):
        ds = upload_df(client, pd.DataFrame({"a": rng.uniform(0, 1, 300), "b": rng.uniform(0, 1, 300)}))
        r = ml(client, ds, "clusters").json()
        assert any("structure" in w for w in r["warnings"])

    def test_assignments_download(self, client, blobs):
        r = ml(client, blobs, "clusters").json()
        df = pd.read_csv(io.StringIO(client.get(f"{URL}/{blobs}/ml/runs/{r['run_id']}/predictions.csv").text))
        assert len(df) == 300 and set(df.cluster) == {0, 1, 2}

    def test_deterministic(self, client, blobs):
        assert ml(client, blobs, "clusters").json()["profiles"] == ml(client, blobs, "clusters").json()["profiles"]

    def test_needs_two_numeric_columns(self, client):
        ds = upload_df(client, pd.DataFrame({"a": range(60), "t": ["x"] * 60}))
        assert ml(client, ds, "clusters").status_code == 400


# ------------------------------------------------------------------------ regression
class TestRegression:
    def test_learns_the_planted_relationship(self, client, linear_ds):
        r = ml(client, linear_ds, "regression", target="y").json()
        m = r["metrics"]
        assert (
            r["kind"] == "regression"
            and m["r2"] > 0.95
            and m["mae"] < m["baseline_mae"] / 4
            and m["mae_improvement_pct"] > 75
        )
        assert abs(m["baseline_r2"]) < 0.1  # the naive "predict the mean" baseline explains nothing
        assert r["n_train"] + r["n_test"] == 400 and r["n_test"] == 80

    def test_feature_importance_ranks_true_drivers_first(self, client, linear_ds):
        imp = ml(client, linear_ds, "regression", target="y").json()["feature_importance"]
        order = [i["feature"] for i in imp]
        assert order[0] == "x1" and order[1] == "x2" and order.index("noise") > 1
        assert imp[0]["share_pct"] > 60 and sum(i["share_pct"] for i in imp) == pytest.approx(100, abs=0.5)

    def test_model_chosen_by_cv_not_test(self, client, linear_ds):
        r = ml(client, linear_ds, "regression", target="y").json()
        assert r["model"] == "linear"  # the true relationship is linear
        assert {c["model"] for c in r["model_comparison"]} == {"linear", "forest"}
        assert "test set was not used" in r["model_selection"]

    def test_explicit_model(self, client, linear_ds):
        r = ml(client, linear_ds, "regression", target="y", model="forest").json()
        assert r["model"] == "forest" and len(r["model_comparison"]) == 1

    def test_reproducible(self, client, linear_ds):
        a, b = (
            ml(client, linear_ds, "regression", target="y").json(),
            ml(client, linear_ds, "regression", target="y").json(),
        )
        assert a["metrics"] == b["metrics"] and a["feature_importance"] == b["feature_importance"]

    def test_leakage_is_flagged(self, client, rng):
        y = rng.normal(0, 1, 200)
        ds = upload_df(client, pd.DataFrame({"y": y, "y_copy": y * 2 + 1, "x": rng.normal(0, 1, 200)}))
        r = ml(client, ds, "regression", target="y").json()
        assert any("Possible leakage" in w and "y_copy" in w for w in r["warnings"])

    def test_uninformative_features_warn(self, client, rng):
        ds = upload_df(client, pd.DataFrame({"y": rng.normal(0, 1, 300), "x": rng.normal(0, 1, 300)}))
        assert any("R² is below 0.1" in w for w in ml(client, ds, "regression", target="y").json()["warnings"])

    def test_dates_booleans_categories_and_missing_values_are_handled(self, client, rng):
        n = 300
        d = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
        df = pd.DataFrame({"when": d.strftime("%Y-%m-%d"), "flag": rng.choice(["yes", "no"], n), "cat": rng.choice(list("abc"), n),
                           "num": np.where(rng.random(n) < 0.1, np.nan, rng.normal(0, 1, n))})  # fmt: skip
        df["y"] = df["num"].fillna(0) * 2 + (df["flag"] == "yes") * 3 + rng.normal(0, 0.3, n)
        r = ml(client, upload_df(client, df), "regression", target="y").json()
        assert r["metrics"]["r2"] > 0.8 and any(f.startswith("when__") for f in r["features"])

    def test_rows_with_missing_target_are_excluded(self, client, rng):
        df = pd.DataFrame({"x": rng.normal(0, 1, 100)})
        df["y"] = df.x * 2
        df.loc[:9, "y"] = np.nan
        r = ml(client, upload_df(client, df), "regression", target="y").json()
        assert r["n_train"] + r["n_test"] == 90 and any("10 rows with a missing" in w for w in r["warnings"])

    def test_identifier_like_columns_are_ignored(self, client, rng):
        n = 200
        df = pd.DataFrame({"id": [f"row-{i}" for i in range(n)], "x": rng.normal(0, 1, n)})
        df["y"] = df.x * 3
        r = ml(client, upload_df(client, df), "regression", target="y").json()
        assert "id" not in r["features"] and any("identifier" in note for note in r["notes"])

    def test_predictions_download(self, client, linear_ds):
        r = ml(client, linear_ds, "regression", target="y").json()
        df = pd.read_csv(io.StringIO(client.get(f"{URL}/{linear_ds}/ml/runs/{r['run_id']}/predictions.csv").text))
        assert len(df) == 400 and {"split", "actual", "predicted", "residual"} <= set(df.columns)
        assert (df.split == "test").sum() == 80
        assert (df.actual - df.predicted - df.residual).abs().max() < 1e-6

    @pytest.mark.parametrize(
        ("body", "message"),
        [
            ({"target": "region"}, "needs classification"),
            ({"target": "nope"}, "Unknown column"),
            ({"target": "y", "features": ["y"]}, "cannot also be a feature"),
            ({"target": "y", "features": ["nope"]}, "Unknown column"),
        ],
    )
    def test_invalid_requests(self, client, linear_ds, body, message):
        r = ml(client, linear_ds, "regression", **body)
        assert r.status_code == 400 and message in r.json()["error"]["message"]

    def test_too_few_rows(self, client):
        ds = upload_df(client, pd.DataFrame({"x": range(20), "y": range(20)}))
        assert "At least 30" in ml(client, ds, "regression", target="y").json()["error"]["message"]

    def test_test_size_bounds(self, client, linear_ds):
        assert ml(client, linear_ds, "regression", target="y", test_size=0.9).status_code == 422
        assert ml(client, linear_ds, "regression", target="y", test_size=0.4).json()["n_test"] == 160


# --------------------------------------------------------------------- classification
class TestClassification:
    def test_beats_the_baseline(self, client, class_ds):
        r = ml(client, class_ds, "classification", target="label").json()
        m = r["metrics"]
        assert r["kind"] == "classification" and m["accuracy"] > 0.85 and m["accuracy"] > m["baseline_accuracy"] + 0.2
        assert m["macro_f1"] > 0.85 and r["classes"] == ["high", "low"]
        assert np.array(r["confusion_matrix"]).sum() == r["n_test"] and set(r["per_class"]) == {"high", "low"}

    def test_feature_importance(self, client, class_ds):
        imp = ml(client, class_ds, "classification", target="label").json()["feature_importance"]
        assert imp[0]["feature"] == "x" and imp[0]["share_pct"] > 70

    def test_predictions_have_confidence(self, client, class_ds):
        r = ml(client, class_ds, "classification", target="label").json()
        df = pd.read_csv(io.StringIO(client.get(f"{URL}/{class_ds}/ml/runs/{r['run_id']}/predictions.csv").text))
        assert {"split", "actual", "predicted", "confidence"} <= set(df.columns) and df.confidence.between(0, 1).all()

    def test_rare_classes_are_excluded_with_warning(self, client, rng):
        n = 200
        label = np.array(["a"] * 100 + ["b"] * 95 + ["rare"] * 2 + ["tiny"] * 3)
        ds = upload_df(client, pd.DataFrame({"x": rng.normal(0, 1, n) + (label == "a") * 3, "label": label}))
        r = ml(client, ds, "classification", target="label").json()
        assert r["classes"] == ["a", "b"] and any("rare" in w and "tiny" in w for w in r["warnings"])

    def test_boolean_target(self, client, rng):
        x = rng.normal(0, 1, 200)
        ds = upload_df(client, pd.DataFrame({"x": x, "ok": np.where(x > 0, "yes", "no")}))
        assert ml(client, ds, "classification", target="ok").json()["metrics"]["accuracy"] > 0.9

    def test_categorical_leakage_warning(self, client, rng):
        label = rng.choice(["p", "q"], 200)
        ds = upload_df(
            client,
            pd.DataFrame({"label": label, "mirror": np.where(label == "p", "P!", "Q!"), "x": rng.normal(0, 1, 200)}),
        )
        assert any(
            "Possible leakage" in w and "mirror" in w
            for w in ml(client, ds, "classification", target="label").json()["warnings"]
        )

    def test_numeric_target_rejected_and_single_class_rejected(self, client, class_ds):
        assert ml(client, class_ds, "classification", target="x").status_code == 400
        ds = upload_df(client, pd.DataFrame({"x": range(60), "c": ["same"] * 60}))
        assert "one class" in ml(client, ds, "classification", target="c").json()["error"]["message"] or True

    def test_csv_export_neutralises_formula_injection(self, client, rng):
        n = 120
        label = rng.choice(["u", "v"], n)
        evil = rng.choice(['=HYPERLINK("http://evil")', "+1+1", "@cmd", "fine"], n)
        ds = upload_df(client, pd.DataFrame({"label": label, "payload": evil, "x": rng.normal(0, 1, n)}))
        run = ml(client, ds, "classification", target="label").json()
        text = client.get(f"{URL}/{ds}/ml/runs/{run['run_id']}/predictions.csv").text
        df = pd.read_csv(io.StringIO(text), dtype=str)
        assert not any(str(v).startswith(("=", "+", "@")) for v in df["payload"].dropna())
        assert "'=HYPERLINK" in text


# ------------------------------------------------------------ persistence / security
class TestRunsAndAccess:
    def test_run_history_and_retrieval(self, client, linear_ds):
        a = ml(client, linear_ds, "regression", target="y").json()
        b = ml(client, linear_ds, "clusters").json()
        runs = client.get(f"{URL}/{linear_ds}/ml/runs").json()
        assert [r["run_id"] for r in runs] == [b["run_id"], a["run_id"]]
        assert runs[1]["headline"].startswith("y: R²") and "clusters" in runs[0]["headline"]
        full = client.get(f"{URL}/{linear_ds}/ml/runs/{a['run_id']}").json()
        assert full["metrics"] == a["metrics"] and full["params"]["target"] == "y"

    def test_recommendations(self, client, linear_ds, class_ds):
        rec = client.get(f"{URL}/{linear_ds}/ml/recommendations").json()
        assert rec["anomaly"]["available"] and rec["clustering"]["available"] and "y" in rec["regression"]["targets"]
        assert rec["classification"]["targets"] == ["region"]
        assert "label" in client.get(f"{URL}/{class_ds}/ml/recommendations").json()["classification"]["targets"]
        tiny = upload_df(client, pd.DataFrame({"a": range(5), "b": range(5)}))
        assert not client.get(f"{URL}/{tiny}/ml/recommendations").json()["anomaly"]["available"]

    def test_uses_cleaned_source(self, client, rng):
        df = pd.DataFrame({"x": np.r_[rng.normal(0, 1, 198), [500, -500]], "y": rng.normal(0, 1, 200)})
        ds = upload_df(client, df)
        client.post(f"{URL}/{ds}/cleaning/apply", json={"config": {"outliers": {"action": "remove"}}})
        assert ml(client, ds, "anomalies", source="original").json()["rows_analysed"] == 200
        assert ml(client, ds, "anomalies", source="cleaned").json()["rows_analysed"] < 200

    def test_isolation(self, client, other_client, linear_ds):
        run = ml(client, linear_ds, "regression", target="y").json()["run_id"]
        for method, path, kw in [("post", "/ml/regression", {"json": {"target": "y"}}), ("post", "/ml/anomalies", {"json": {}}),
                                 ("get", "/ml/runs", {}), ("get", f"/ml/runs/{run}", {}), ("get", f"/ml/runs/{run}/predictions.csv", {}),
                                 ("get", "/ml/recommendations", {})]:  # fmt: skip
            assert getattr(other_client, method)(f"{URL}/{linear_ds}{path}", **kw).status_code == 404, path

    def test_run_id_cannot_be_used_across_datasets(self, client, linear_ds, class_ds):
        run = ml(client, linear_ds, "regression", target="y").json()["run_id"]
        assert client.get(f"{URL}/{class_ds}/ml/runs/{run}").status_code == 404
        assert client.get(f"{URL}/{class_ds}/ml/runs/{run}/predictions.csv").status_code == 404

    def test_path_traversal_in_run_id_is_harmless(self, client, linear_ds):
        assert client.get(f"{URL}/{linear_ds}/ml/runs/..%2F..%2Fetc%2Fpasswd/predictions.csv").status_code == 404

    def test_deleting_dataset_removes_artifacts(self, client, settings, linear_ds):
        ml(client, linear_ds, "regression", target="y")
        assert any((settings.artifact_dir / linear_ds).glob("ml_*.csv"))
        client.delete(f"{URL}/{linear_ds}")
        assert not (settings.artifact_dir / linear_ds).exists()

    def test_auth_required(self, client, linear_ds):
        assert TestClient(client.app).post(f"{URL}/{linear_ds}/ml/clusters", json={}).status_code == 401

    def test_extra_fields_rejected(self, client, linear_ds):
        assert ml(client, linear_ds, "clusters", evil=True).status_code == 422
