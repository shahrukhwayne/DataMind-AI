import numpy as np
import pandas as pd
import pytest

from app.services.schema_detection import (
    DetectedType,
    clean_original_names,
    infer_dataframe,
    sanitize_column_names,
)


def infer(values, **kwargs):
    """Infer a single text column (as a CSV would deliver it)."""
    df = pd.DataFrame({"col": pd.Series(values, dtype="object")})
    typed, profiles, notes = infer_dataframe(df, **kwargs)
    return typed["col"], profiles[0], notes


class TestColumnNames:
    def test_sanitize(self):
        assert sanitize_column_names(["Order ID", "Unit Price ($)", "  Café  "]) == ["order_id", "unit_price", "café"]

    def test_digit_prefix_and_blank(self):
        assert sanitize_column_names(["2024 Sales", "***"]) == ["c_2024_sales", "column_2"]

    def test_duplicates_after_sanitising_are_unique(self):
        assert sanitize_column_names(["Sales", "sales", "SALES!"]) == ["sales", "sales_2", "sales_3"]

    def test_long_names_truncated(self):
        assert len(sanitize_column_names(["x" * 200])[0]) <= 55

    def test_reserved_row_id_cannot_collide(self):
        assert sanitize_column_names(["_row_id"]) == ["row_id"]

    def test_original_names_made_unique_and_filled(self):
        assert clean_original_names(["a", "a", " b ", "", "Unnamed: 4", 7]) == [
            "a",
            "a (2)",
            "b",
            "column_4",
            "column_5",
            "7",
        ]


class TestNumeric:
    def test_integers_with_missing(self):
        col, p, _ = infer(["1", "2", None, "4"])
        assert p.detected_type is DetectedType.NUMERIC and p.dtype == "integer" and str(col.dtype) == "Int64"
        assert p.n_missing == 1 and p.n_unique == 3

    def test_floats(self):
        _, p, _ = infer(["1.5", "2", "-3.25e2"])
        assert p.detected_type is DetectedType.NUMERIC and p.dtype == "float"

    def test_whole_floats_in_csv_stay_float(self):
        _, p, _ = infer(["1.0", "2.0", "3.0"])
        assert p.dtype == "float"

    def test_whitespace_around_numbers_is_tolerated(self):
        col, p, _ = infer([" 1 ", "2 "])
        assert p.dtype == "integer" and list(col) == [1, 2]

    @pytest.mark.parametrize("values", [["01234", "02345"], ["007", "8"], ["-05", "3"]])
    def test_leading_zeros_stay_text(self, values):
        assert infer(values)[1].detected_type is not DetectedType.NUMERIC

    def test_floats_with_many_decimal_digits_are_numeric(self):
        # Regression: pandas and most tools write 16-17 significant digits for random floats.
        _, p, _ = infer(["0.8444218515250481", "0.7579544029403025", "-0.420571580830845"])
        assert p.detected_type is DetectedType.NUMERIC and p.dtype == "float"

    def test_long_identifiers_stay_text(self):
        _, p, _ = infer(["1234567890123456", "1234567890123457"])
        assert p.detected_type is not DetectedType.NUMERIC

    @pytest.mark.parametrize(
        "values", [["1", "2", "abc"], ["1,000", "2,000"], ["$5", "$6"], ["NaN-ish", "1"], ["inf", "1"]]
    )
    def test_not_strictly_numeric_stays_text(self, values):
        assert infer(values)[1].detected_type in (DetectedType.TEXT, DetectedType.CATEGORICAL)

    def test_native_float_with_integral_values_becomes_int(self):  # Excel: ints + blanks arrive as float64
        df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
        _, profiles, _ = infer_dataframe(df)
        assert profiles[0].dtype == "integer"

    def test_native_float_with_fractions_stays_float(self):
        _, profiles, _ = infer_dataframe(pd.DataFrame({"a": [1.5, np.nan, 3.0]}))
        assert profiles[0].dtype == "float"

    def test_infinity_replaced_with_warning(self):
        typed, _, notes = infer_dataframe(pd.DataFrame({"a": [1.5, np.inf, 2.5]}))
        assert typed["a"].isna().sum() == 1 and any("infinite" in n for n in notes)


class TestBoolean:
    @pytest.mark.parametrize("values", [["yes", "no", "YES"], ["True", "False"], ["true", None, "false"]])
    def test_boolean_words(self, values):
        assert infer(values)[1].detected_type is DetectedType.BOOLEAN

    def test_values_are_converted(self):
        col, _, _ = infer(["yes", "no", None])
        assert col.iloc[0] is True or col.iloc[0] == True  # noqa: E712
        assert col.iloc[1] == False  # noqa: E712
        assert pd.isna(col.iloc[2])

    def test_native_bools(self):
        _, profiles, _ = infer_dataframe(pd.DataFrame({"a": [True, False, True]}))
        assert profiles[0].detected_type is DetectedType.BOOLEAN

    def test_yes_maybe_is_not_boolean(self):
        assert infer(["yes", "maybe"])[1].detected_type is not DetectedType.BOOLEAN


class TestDatetime:
    def test_iso_dates(self):
        col, p, _ = infer(["2024-01-05", "2024-02-10", None])
        assert p.detected_type is DetectedType.DATETIME and col.iloc[0] == pd.Timestamp("2024-01-05")

    def test_iso_datetimes_and_slash_variants(self):
        assert infer(["2024-01-05 10:30:00", "2024-01-06T11:00"])[1].detected_type is DetectedType.DATETIME
        assert infer(["2024/01/05", "2024/02/10"])[1].detected_type is DetectedType.DATETIME

    def test_timezones_are_normalised_to_naive_utc(self):
        col, p, _ = infer(["2024-01-05T10:00:00+02:00", "2024-01-05T10:00:00Z"])
        assert p.detected_type is DetectedType.DATETIME and col.dt.tz is None
        assert col.iloc[0] == pd.Timestamp("2024-01-05 08:00:00")

    def test_unambiguous_day_first(self):
        col, p, notes = infer(["13/05/2024", "01/06/2024"])
        assert p.detected_type is DetectedType.DATETIME and not notes
        assert col.iloc[1] == pd.Timestamp("2024-06-01")  # day first, inferred from "13"

    def test_unambiguous_month_first(self):
        col, _, notes = infer(["05/13/2024", "06/01/2024"])
        assert not notes and col.iloc[1] == pd.Timestamp("2024-06-01")

    def test_ambiguous_dates_warn_and_follow_setting(self):
        col, _, notes = infer(["03/04/2024", "05/06/2024"])
        assert any("ambiguous" in n for n in notes) and col.iloc[0] == pd.Timestamp("2024-03-04")
        col, _, notes = infer(["03/04/2024", "05/06/2024"], ambiguous_dayfirst=True)
        assert col.iloc[0] == pd.Timestamp("2024-04-03") and "day/month" in notes[0]

    def test_contradictory_dates_stay_text(self):
        assert infer(["13/05/2024", "05/13/2024"])[1].detected_type is not DetectedType.DATETIME

    def test_one_bad_value_keeps_column_as_text(self):
        assert infer(["2024-01-05", "2024-13-45"])[1].detected_type is not DetectedType.DATETIME
        assert infer(["2024-01-05", "hello"])[1].detected_type is not DetectedType.DATETIME

    def test_native_datetimes_with_blank(self):
        _, profiles, _ = infer_dataframe(pd.DataFrame({"d": pd.to_datetime(["2024-01-01", None])}))
        assert profiles[0].detected_type is DetectedType.DATETIME and profiles[0].n_missing == 1

    def test_plain_years_are_numbers_not_dates(self):
        assert infer(["2019", "2020", "2021"])[1].detected_type is DetectedType.NUMERIC


class TestTextVsCategorical:
    def test_low_cardinality_is_categorical(self):
        values = ["red", "green", "blue"] * 20
        assert infer(values)[1].detected_type is DetectedType.CATEGORICAL

    def test_high_cardinality_is_text(self):
        assert infer([f"name{i}" for i in range(100)])[1].detected_type is DetectedType.TEXT

    def test_long_values_are_text(self):
        assert infer(["x" * 150, "y" * 150] * 10)[1].detected_type is DetectedType.TEXT

    def test_text_is_left_untouched(self):
        col, _, _ = infer(["  padded  ", "plain"])
        assert col.iloc[0] == "  padded  "


class TestMisc:
    def test_all_empty_column_warns(self):
        _, p, notes = infer([None, None, None])
        assert p.n_missing == 3 and p.n_unique == 0 and any("completely empty" in n for n in notes)

    def test_mixed_native_types_become_text(self):
        col, p, _ = infer_dataframe(pd.DataFrame({"a": pd.Series([1, "two", 3.5], dtype="object")}))
        assert p[0].detected_type in (DetectedType.TEXT, DetectedType.CATEGORICAL) and col["a"].iloc[0] == "1"

    def test_sample_values_are_json_safe_and_limited(self):
        df = pd.DataFrame({"d": pd.to_datetime([f"2024-01-{i:02d}" for i in range(1, 11)]), "n": range(10)})
        _, profiles, _ = infer_dataframe(df)
        assert len(profiles[0].sample_values) == 5 and isinstance(profiles[0].sample_values[0], str)
        assert all(isinstance(v, int) for v in profiles[1].sample_values)

    def test_profile_positions_and_names(self):
        _, profiles, _ = infer_dataframe(pd.DataFrame({"A b": [1], "C": ["x"]}))
        assert [(p.position, p.name, p.original_name) for p in profiles] == [(0, "a_b", "A b"), (1, "c", "C")]
