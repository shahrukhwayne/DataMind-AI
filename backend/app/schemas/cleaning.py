"""Cleaning configuration and results.

Operations always run in this fixed order (so a config is fully reproducible):

1 trim whitespace -> 2 placeholders to null -> 3 type conversions -> 4 normalise categories ->
5 drop sparse columns -> 6 remove duplicates -> 7 outliers -> 8 missing values
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TargetType = Literal["numeric", "integer", "datetime", "boolean", "text"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MissingRule(_Strict):
    strategy: Literal["none", "drop_rows", "mean", "median", "mode", "constant"] = "none"
    value: str | float | int | bool | None = None  # only for "constant"


class OutlierConfig(_Strict):
    method: Literal["iqr", "zscore"] = "iqr"
    threshold: float | None = Field(default=None, gt=0, le=100)  # default 1.5 (IQR) / 3.0 (z-score)
    action: Literal["none", "remove", "cap", "set_null"] = "none"
    columns: list[str] | None = None  # None = all numeric columns


class CleaningConfig(_Strict):
    trim_whitespace: bool = True
    placeholders_to_null: bool = False
    placeholder_tokens: list[str] | None = None  # None = built-in list
    type_conversions: dict[str, TargetType] = Field(default_factory=dict)
    dayfirst: bool = False  # for datetime conversions
    normalize_categories: bool = False
    normalize_columns: list[str] | None = None  # None = all text columns
    fuzzy_threshold: float | None = Field(default=None, ge=0.5, le=1.0)  # also merge near-identical spellings
    drop_columns_missing_over: float | None = Field(default=None, ge=0, le=100)  # percent
    drop_duplicates: bool = False
    duplicate_subset: list[str] | None = None
    keep: Literal["first", "last"] = "first"
    outliers: OutlierConfig = Field(default_factory=OutlierConfig)
    missing_default: MissingRule = Field(default_factory=MissingRule)
    missing_rules: dict[str, MissingRule] = Field(default_factory=dict)


class CleaningRequest(_Strict):
    config: CleaningConfig = Field(default_factory=CleaningConfig)


class CleaningOutcome(BaseModel):
    run_id: str | None = None  # set when applied
    applied: bool = False
    config: dict[str, Any]
    config_hash: str
    operations: list[dict[str, Any]]
    warnings: list[str]
    before: dict[str, Any]
    after: dict[str, Any]
    quality_before: float
    quality_after: float
    rows_removed: int
    column_changes: list[dict[str, Any]]
    result_hash: str
    sample_after: dict[str, Any]


class CleaningRunSummary(BaseModel):
    id: str
    created_at: str
    is_active: bool
    config: dict[str, Any]
    config_hash: str
    operations: list[dict[str, Any]]
    quality_before: float
    quality_after: float
    rows_before: int
    rows_after: int
