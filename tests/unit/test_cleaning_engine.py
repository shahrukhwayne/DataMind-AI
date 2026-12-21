import numpy as np
import pandas as pd
import pytest

from app.core.exceptions import BadRequestError
from app.schemas.cleaning import CleaningConfig, MissingRule, OutlierConfig
from app.services import outliers as ol
from app.services import quality as q
from app.services.cleaning import apply_config
from app.services.datastore import ColumnMeta
from app.services.schema_detection import describe_frame


def meta_of(df: pd.DataFrame) -> list[ColumnMeta]:
    return [
        ColumnMeta(
            name=p.name, original_name=p.name, detected_type=p.detected_type.value, dtype=p.dtype, position=p.position
        )
        for p in describe_frame(df)
    ]


def run(df, **cfg):
    out, ops, warnings = apply_config(df, meta_of(df), CleaningConfig(**cfg))
    return out, ops, warnings


class TestCoercions:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1,200.50", 1200.5),
            ("$99", 99.0),
            ("€ 1,000", 1000.0),
            ("12%", 12.0),
            ("(5)", -5.0),
            (" 7 ", 7.0),
            ("-3.5", -3.5),
            ("1e3", 1000.0),
        ],
    )
    def test_numbers(self, text, expected):
        assert q.coerce_numeric(pd.Series([text])).iloc[0] == expected

    @pytest.mark.parametrize("text", ["abc", "1,5", "12abc", "", "1.2.3", "--5"])
    def test_unparseable_numbers_become_nan(self, text):
        assert np.isnan(q.coerce_numeric(pd.Series([text])).iloc[0])

    def test_dayfirst(self):
        s = pd.Series(["03/04/2024"])
        assert q.coerce_datetime(s, dayfirst=True).iloc[0] == pd.Timestamp("2024-04-03")
        assert q.coerce_datetime(s, dayfirst=False).iloc[0] == pd.Timestamp("2024-03-04")

    def test_boolean(self):
        assert q.coerce_boolean(pd.Series(["Y", "no", "maybe"])).tolist()[:2] == [True, False]


class TestCategoryGroups:
    def test_case_and_spacing_variants(self):
        s = pd.Series(["Paris"] * 5 + ["paris"] * 2 + ["PARIS "] + ["Lyon"] * 3)
        (g,) = q.category_groups(s)
        assert g["canonical"] == "Paris" and {v["value"] for v in g["variants"]} == {"Paris", "paris", "PARIS "}

    def test_punctuation_variants(self):
        assert len(q.category_groups(pd.Series(["new-york", "New York", "new_york"]))) == 1

    def test_distinct_values_are_not_merged(self):
        assert q.category_groups(pd.Series(["Paris", "Lyon", "Nice"])) == []

    def test_typos_only_with_fuzzy(self):
        s = pd.Series(["Germany"] * 4 + ["Germnay"] + ["France"] * 3)
        assert q.category_groups(s) == []
        (g,) = q.category_groups(s, fuzzy_threshold=0.85)
        assert g["canonical"] == "Germany" and g["reason"] == "similar spelling"

    def test_deterministic_tie_break(self):
        assert q.category_groups(pd.Series(["b", "B"]))[0]["canonical"] == "B"  # tie -> alphabetical
        assert q.category_groups(pd.Series(["PARIS", "Paris", "paris"]))[0]["canonical"] == "Paris"  # prefer mixed case


class TestOutliers:
    DATA = pd.Series([10, 11, 12, 11, 10, 12, 11, 10, 500])

    def test_iqr_and_zscore_find_the_spike(self):
        assert ol.mask(self.DATA, "iqr").tolist()[-1] is True or ol.mask(self.DATA, "iqr").iloc[-1]
        assert ol.mask(self.DATA, "iqr").sum() == 1
        assert ol.mask(self.DATA, "zscore", 2.5).sum() == 1  # z of the spike is ~2.67 with n=9

    def test_thresholds_matter(self):
        assert ol.mask(self.DATA, "zscore", 3.0).sum() == 0
        assert ol.mask(self.DATA, "iqr", 1000).sum() == 0

    def test_no_spread_or_too_few_values(self):
        assert ol.bounds(pd.Series([5, 5, 5, 5, 5])) is None
        assert ol.bounds(pd.Series([1, 2, 3])) is None
        assert not ol.mask(pd.Series([5, 5, 5, 5, 5])).any()

    def test_missing_values_are_never_outliers(self):
        s = pd.Series([1.0, 2, 3, 2, 1, np.nan, 100])
        assert not ol.mask(s).iloc[5]


class TestQualityScore:
    def test_perfect_data_scores_100(self):
        df = pd.DataFrame({"a": range(20), "b": [f"v{i % 3}" for i in range(20)]})
        rep = q.quality_report(df, meta_of(df))
        assert rep["score"] == 100.0 and rep["grade"] == "excellent"

    def test_dirty_data_scores_lower_and_components_explain_why(self):
        df = pd.DataFrame({"a": [1, 1, 2, None, None, None], "b": ["x", "X ", "x", "y", "y", "y"]})
        rep = q.quality_report(df, meta_of(df))
        assert rep["score"] < 90
        assert rep["components"]["completeness"] < 1 and rep["components"]["consistency"] < 1
        assert rep["missing_cells"] == 3 and rep["duplicate_rows"] >= 0
        assert abs(sum(rep["weights"].values()) - 1.0) < 1e-9

    def test_score_is_bounded(self):
        df = pd.DataFrame({"a": [None] * 10})
        rep = q.quality_report(df, meta_of(df))
        assert 0 <= rep["score"] <= 100

    def test_detects_type_issues_and_placeholders(self):
        df = pd.DataFrame(
            {"n": ["1", "2", "3", "x", "5", "6", "7", "8", "9", "10", "11", "12"] * 2, "p": ["N/A", "a", "b", "?"] * 6}
        )
        rep = q.quality_report(df, meta_of(df))
        assert rep["type_issues"][0]["column"] == "n" and rep["type_issues"][0]["suggested_type"] == "numeric"
        assert rep["placeholders"][0]["column"] == "p" and rep["placeholders"][0]["count"] == 12


class TestOperations:
    def test_trim_blank_to_missing(self):
        out, ops, _ = run(pd.DataFrame({"a": [" x ", "y", "   "]}))
        assert out["a"].tolist()[:2] == ["x", "y"] and out["a"].isna().tolist() == [False, False, True]
        assert ops[0]["cells_affected"] == 2

    def test_placeholders(self):
        out, _, _ = run(pd.DataFrame({"a": ["ok", "N/A", "null", "-"]}), placeholders_to_null=True)
        assert out["a"].isna().sum() == 3

    def test_custom_placeholder_tokens(self):
        out, _, _ = run(
            pd.DataFrame({"a": ["ok", "zzz", "N/A"]}), placeholders_to_null=True, placeholder_tokens=["zzz"]
        )
        assert out["a"].isna().tolist() == [False, True, False]

    def test_type_conversion_reports_failures(self):
        out, _, warns = run(pd.DataFrame({"a": ["1", "2", "oops", "$4"]}), type_conversions={"a": "numeric"})
        assert out["a"].dropna().tolist() == [1.0, 2.0, 4.0] and any(
            "1 value(s) could not be converted" in w for w in warns
        )

    def test_integer_conversion_and_fractional_fallback(self):
        out, _, _ = run(pd.DataFrame({"a": ["1", "2"]}), type_conversions={"a": "integer"})
        assert str(out["a"].dtype) == "Int64"
        out, _, warns = run(pd.DataFrame({"a": ["1.5", "2"]}), type_conversions={"a": "integer"})
        assert out["a"].dtype == "float64" and warns

    def test_datetime_and_boolean_conversion(self):
        out, _, _ = run(
            pd.DataFrame({"d": ["2024-01-05", "bad"], "b": ["yes", "no"]}),
            type_conversions={"d": "datetime", "b": "boolean"},
        )
        assert out["d"].isna().tolist() == [False, True] and out["b"].tolist() == [True, False]

    def test_category_normalisation(self):
        df = pd.DataFrame({"c": ["Paris"] * 3 + ["paris", "PARIS ", "Lyon"]})
        out, ops, _ = run(df, trim_whitespace=False, normalize_categories=True)
        assert set(out["c"]) == {"Paris", "Lyon"} and ops[-1]["cells_affected"] == 2

    def test_duplicates_keep_first_and_subset(self):
        df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
        assert len(run(df, drop_duplicates=True)[0]) == 2
        df2 = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "z", "y"]})
        assert len(run(df2, drop_duplicates=True)[0]) == 3
        assert run(df2, drop_duplicates=True, duplicate_subset=["a"], keep="last")[0]["b"].tolist() == ["z", "y"]

    def test_drop_sparse_columns(self):
        df = pd.DataFrame({"keep": [1, 2, 3, 4], "sparse": [None, None, None, 1]})
        assert list(run(df, drop_columns_missing_over=50)[0].columns) == ["keep"]

    @pytest.mark.parametrize(("action", "expected_rows"), [("remove", 9), ("cap", 10), ("set_null", 10), ("none", 10)])
    def test_outlier_actions(self, action, expected_rows):
        df = pd.DataFrame({"x": [10, 11, 12, 11, 10, 12, 11, 10, 11, 500]})
        out, _, _ = run(df, outliers=OutlierConfig(action=action))
        assert len(out) == expected_rows
        if action == "cap":
            assert out["x"].max() < 500
        if action == "set_null":
            assert out["x"].isna().sum() == 1

    def test_outlier_then_impute_uses_cleaner_statistics(self):
        df = pd.DataFrame({"x": [10.0, 11, 12, 11, 10, 12, 11, 10, 500, None]})
        out, _, _ = run(df, outliers=OutlierConfig(action="set_null"), missing_default=MissingRule(strategy="mean"))
        assert abs(out["x"].iloc[-1] - 10.875) < 1e-9  # the 500 did not pollute the mean

    def test_missing_strategies(self):
        df = pd.DataFrame({"n": [1.0, 2, 3, None], "t": ["a", "a", "b", None]})
        out, _, _ = run(df, missing_rules={"n": MissingRule(strategy="median"), "t": MissingRule(strategy="mode")})
        assert out["n"].iloc[-1] == 2.0 and out["t"].iloc[-1] == "a"
        out, _, _ = run(
            df,
            missing_rules={
                "n": MissingRule(strategy="constant", value="0"),
                "t": MissingRule(strategy="constant", value="?"),
            },
        )
        assert out["n"].iloc[-1] == 0.0 and out["t"].iloc[-1] == "?"
        out, _, _ = run(df, missing_default=MissingRule(strategy="drop_rows"))
        assert len(out) == 3

    def test_default_mean_skips_text_columns_but_explicit_rule_errors(self):
        df = pd.DataFrame({"t": ["a", None]})
        out, _, _ = run(df, missing_default=MissingRule(strategy="mean"))
        assert out["t"].isna().sum() == 1
        with pytest.raises(BadRequestError, match="not numeric"):
            run(df, missing_rules={"t": MissingRule(strategy="mean")})

    def test_validation(self):
        df = pd.DataFrame({"a": [1]})
        with pytest.raises(BadRequestError, match="unknown column"):
            run(df, type_conversions={"nope": "numeric"})
        with pytest.raises(BadRequestError, match="constant value is required"):
            run(df, missing_rules={"a": MissingRule(strategy="constant")})

    def test_input_frame_is_not_mutated(self):
        df = pd.DataFrame({"a": [" x ", "y"]})
        before = df.copy()
        run(df, drop_duplicates=True)
        pd.testing.assert_frame_equal(df, before)

    def test_same_config_same_result(self):
        df = pd.DataFrame({"a": [3, 1, 3, None], "b": ["x ", "X", "x", None]})
        cfg = dict(drop_duplicates=True, normalize_categories=True, missing_default=MissingRule(strategy="mode"))
        pd.testing.assert_frame_equal(run(df, **cfg)[0], run(df, **cfg)[0])
