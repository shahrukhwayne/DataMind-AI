import numpy as np
import pandas as pd
import pytest

from app.services import eda
from app.services.datastore import ColumnMeta
from app.services.schema_detection import describe_frame


def meta(df):
    return [ColumnMeta(p.name, p.name, p.detected_type.value, p.dtype, p.position) for p in describe_frame(df)]


@pytest.fixture
def df():
    rng = np.random.default_rng(0)
    x = rng.normal(50, 10, 300)
    return pd.DataFrame(
        {
            "x": x,
            "y": 2 * x + rng.normal(0, 1, 300),  # strongly correlated with x
            "noise": rng.normal(0, 1, 300),
            "grp": rng.choice(["a", "b", "c"], 300),
            "skewed": rng.exponential(2, 300),
        }
    )


class TestNumericSummary:
    def test_matches_pandas(self, df):
        s = eda.numeric_summary(df["x"])
        assert (
            s["count"] == 300
            and s["mean"] == pytest.approx(df["x"].mean())
            and s["median"] == pytest.approx(df["x"].median())
        )
        assert s["std"] == pytest.approx(df["x"].std()) and s["q1"] == pytest.approx(df["x"].quantile(0.25))
        assert s["iqr"] == pytest.approx(s["q3"] - s["q1"])

    def test_mode_with_ties_is_smallest(self):
        s = eda.numeric_summary(pd.Series([3, 1, 1, 3, 2]))
        assert s["mode"] == 1 and s["mode_count"] == 2

    def test_missing_and_empty(self):
        assert eda.numeric_summary(pd.Series([1.0, None, 3.0]))["missing"] == 1
        assert eda.numeric_summary(pd.Series([None, None], dtype="float64"))["mean"] is None

    def test_skew_labels(self, df):
        assert "right-skewed" in eda.numeric_summary(df["skewed"])["distribution"]
        assert eda.numeric_summary(df["x"])["distribution"] == "approximately symmetric"

    def test_histogram_counts_add_up(self, df):
        h = eda.histogram(df["x"])
        assert sum(h["counts"]) == 300 and len(h["bin_edges"]) == len(h["counts"]) + 1
        assert eda.histogram(pd.Series([1, 1, 1])) is None


class TestCategorical:
    def test_summary(self):
        s = eda.categorical_summary(pd.Series(["a"] * 6 + ["b"] * 3 + ["c"] + [None]))
        assert s["unique"] == 3 and s["mode"] == "a" and s["mode_pct"] == 60.0 and s["missing"] == 1
        assert s["top_values"][0] == {"value": "a", "count": 6, "pct": 60.0}
        assert 0 < s["entropy"] < 1

    def test_uniform_entropy_is_one(self):
        assert eda.categorical_summary(pd.Series(list("abcd") * 5))["entropy"] == 1.0


class TestRelationships:
    def test_correlation_pairs(self, df):
        c = eda.correlation(df, ["x", "y", "noise"], "pearson")
        top = c["top_pairs"][0]
        assert {top["a"], top["b"]} == {"x", "y"} and top["r"] > 0.99 and top["strength"] == "strong"
        assert c["matrix"][0][0] == 1.0 and len(c["matrix"]) == 3

    def test_spearman_handles_monotonic_nonlinear(self):
        d = pd.DataFrame({"a": range(1, 30), "b": [i**3 for i in range(1, 30)]})
        assert eda.correlation(d, ["a", "b"], "spearman")["top_pairs"][0]["r"] == 1.0
        assert eda.correlation(d, ["a", "b"], "pearson")["top_pairs"][0]["r"] < 1.0

    def test_constant_columns_are_skipped(self):
        assert eda.correlation(pd.DataFrame({"a": [1, 1, 1], "b": [1, 2, 3]}), ["a", "b"], "pearson") is None

    def test_cramers_v_extremes(self):
        a = pd.Series(list("xyxyxyxy") * 10)
        assert eda.cramers_v(a, a) == pytest.approx(1.0)
        rng = np.random.default_rng(1)
        assert eda.cramers_v(pd.Series(rng.choice(list("ab"), 2000)), pd.Series(rng.choice(list("cd"), 2000))) < 0.1

    def test_eta_squared_extremes(self):
        g = pd.Series(["a"] * 50 + ["b"] * 50)
        assert eda.eta_squared(pd.Series([1.0] * 50 + [9.0] * 50), g) == pytest.approx(1.0)
        rng = np.random.default_rng(2)
        assert eda.eta_squared(pd.Series(rng.normal(size=1000)), pd.Series(rng.choice(list("ab"), 1000))) < 0.02
        assert eda.eta_squared(pd.Series([1.0, 1.0, 1.0]), pd.Series(list("aab"))) is None  # no variance


class TestReport:
    def test_full_report_structure_and_narrative(self, df):
        report = eda.build_eda(df, meta(df))
        assert {
            "overview",
            "numeric",
            "categorical",
            "datetime",
            "correlation",
            "distributions",
            "relationships",
            "narrative",
        } <= set(report)
        texts = " ".join(n["text"] for n in report["narrative"])
        assert "300 rows" in texts and "'skewed' is" in texts and "correlation" in texts
        assert "causation" in texts  # honest framing

    def test_narrative_only_states_what_the_numbers_support(self):
        d = pd.DataFrame({"a": np.arange(100, dtype=float), "b": ["k"] * 100})
        report = eda.build_eda(d, meta(d))
        texts = " ".join(n["text"] for n in report["narrative"])
        assert "single value" in texts and "correlation" not in texts and "missing values" not in texts
