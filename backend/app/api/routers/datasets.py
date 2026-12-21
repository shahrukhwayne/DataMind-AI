from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Response, UploadFile

from app.api.deps import CurrentUser, get_current_user, get_dataset_service, heavy_rate_limit
from app.schemas.dataset import DatasetDetail, DatasetSummary, PreviewResponse, UploadResponse
from app.services.datasets import DatasetService

router = APIRouter(prefix="/api/v1/datasets", tags=["datasets"])

Service = Annotated[DatasetService, Depends(get_dataset_service)]
User = Annotated[CurrentUser, Depends(get_current_user)]


@router.post("", response_model=UploadResponse, status_code=201, summary="Upload a CSV or XLSX file")
def upload_dataset(
    service: Service, user: Annotated[CurrentUser, Depends(heavy_rate_limit)], file: UploadFile = File(...)
) -> UploadResponse:
    return service.upload(file.file, file.filename, user.id)


@router.get("", response_model=list[DatasetSummary], summary="List your datasets")
def list_datasets(service: Service, user: User) -> list[DatasetSummary]:
    return service.list(user.id)


@router.get("/{dataset_id}", response_model=DatasetDetail, summary="Dataset details and detected schema")
def get_dataset(dataset_id: str, service: Service, user: User) -> DatasetDetail:
    return service.get(dataset_id, user.id)


@router.get("/{dataset_id}/preview", response_model=PreviewResponse, summary="Preview rows")
def preview_dataset(
    dataset_id: str,
    service: Service,
    user: User,
    limit: int | None = Query(default=None, ge=1),
    offset: int = Query(default=0, ge=0),
    source: str = Query(default="auto", pattern="^(auto|original|cleaned)$"),
) -> PreviewResponse:
    return service.preview(dataset_id, user.id, limit, offset, source)


@router.delete("/{dataset_id}", status_code=204, summary="Delete a dataset and all derived data")
def delete_dataset(dataset_id: str, service: Service, user: User) -> Response:
    service.delete(dataset_id, user.id)
    return Response(status_code=204)
