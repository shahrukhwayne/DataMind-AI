from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Agg = Literal["sum", "mean", "median", "min", "max", "count", "nunique"]
Op = Literal["eq", "ne", "in", "not_in", "gt", "gte", "lt", "lte", "between", "contains", "is_null", "not_null"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Filter(_Strict):
    column: str
    op: Op
    value: Any = None


class ChartSpec(_Strict):
    type: Literal["bar", "line", "scatter", "pie", "histogram"]
    x: str | None = None
    y: str | None = None
    agg: Agg = "sum"
    color: str | None = None
    date_grain: Literal["day", "week", "month", "quarter", "year"] | None = None
    top_n: int = Field(default=20, ge=1, le=100)
    sort: Literal["value_desc", "value_asc", "label"] = "value_desc"
    bins: int = Field(default=20, ge=2, le=100)
    filters: list[Filter] = Field(default_factory=list)
    source: Literal["auto", "original", "cleaned"] = "auto"


class Measure(_Strict):
    column: str
    agg: Agg = "sum"


class KpiRequest(_Strict):
    measures: list[Measure] | None = None
    filters: list[Filter] = Field(default_factory=list)
    source: Literal["auto", "original", "cleaned"] = "auto"


class FilterOptionsRequest(_Strict):
    source: Literal["auto", "original", "cleaned"] = "auto"
