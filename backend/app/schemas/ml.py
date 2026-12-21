from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["auto", "original", "cleaned"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AnomalyRequest(_Strict):
    columns: list[str] | None = None  # None = all numeric columns
    contamination: float = Field(default=0.05, ge=0.001, le=0.5)
    source: Source = "auto"


class ClusterRequest(_Strict):
    columns: list[str] | None = None
    k: int | None = Field(default=None, ge=2, le=12)  # None = choose by silhouette score
    max_k: int = Field(default=8, ge=3, le=12)
    source: Source = "auto"


class SupervisedRequest(_Strict):
    target: str
    features: list[str] | None = None  # None = every other usable column
    model: Literal["auto", "linear", "forest"] = "auto"
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)
    source: Source = "auto"
