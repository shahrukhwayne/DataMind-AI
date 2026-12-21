"""Pydantic models: the shape of every request/response in the datasets API."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class ColumnOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    position: int
    name: str
    original_name: str
    detected_type: str
    dtype: str
    n_missing: int
    n_unique: int
    sample_values: list[Any]


class DatasetSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    has_cleaned: bool = False
    cleaned_row_count: int | None = None

    id: str
    name: str
    original_filename: str
    file_type: str
    file_size: int
    row_count: int
    col_count: int
    source_sheet: str | None
    status: str
    created_at: datetime


class DatasetDetail(DatasetSummary):
    columns: list[ColumnOut]


class PreviewColumn(BaseModel):
    name: str
    original_name: str
    detected_type: str


class PreviewResponse(BaseModel):
    dataset_id: str
    source: str = "original"
    columns: list[PreviewColumn]
    rows: list[list[Any]]
    total_rows: int
    limit: int
    offset: int


class UploadResponse(BaseModel):
    dataset: DatasetDetail
    preview: PreviewResponse
    warnings: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    database: str
    dialect: str = ""
