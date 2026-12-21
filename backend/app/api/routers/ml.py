from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from app.api.deps import CurrentUser, get_current_user, heavy_rate_limit
from app.schemas.ml import AnomalyRequest, ClusterRequest, SupervisedRequest
from app.services.export_utils import safe_filename
from app.services.ml_service import MlService

router = APIRouter(prefix="/api/v1/datasets/{dataset_id}/ml", tags=["machine-learning"])
User = Annotated[CurrentUser, Depends(get_current_user)]
Heavy = Annotated[CurrentUser, Depends(heavy_rate_limit)]


def svc(request: Request) -> MlService:
    return MlService(request.app.state.settings, request.app.state.db)


@router.get("/recommendations", summary="Which ML tasks fit this dataset")
def recommendations(
    dataset_id: str,
    request: Request,
    user: User,
    source: str = Query(default="auto", pattern="^(auto|original|cleaned)$"),
) -> dict:
    return svc(request).recommendations(dataset_id, user.id, source)


@router.post("/anomalies", summary="Detect anomalous rows (Isolation Forest)")
def anomalies(dataset_id: str, body: AnomalyRequest, request: Request, user: Heavy) -> dict:
    return svc(request).run(dataset_id, user.id, "anomaly", body)


@router.post("/clusters", summary="Cluster rows (K-Means)")
def clusters(dataset_id: str, body: ClusterRequest, request: Request, user: Heavy) -> dict:
    return svc(request).run(dataset_id, user.id, "clustering", body)


@router.post("/regression", summary="Predict a numeric column")
def regression(dataset_id: str, body: SupervisedRequest, request: Request, user: Heavy) -> dict:
    return svc(request).run(dataset_id, user.id, "regression", body)


@router.post("/classification", summary="Predict a categorical column")
def classification(dataset_id: str, body: SupervisedRequest, request: Request, user: Heavy) -> dict:
    return svc(request).run(dataset_id, user.id, "classification", body)


@router.get("/runs", summary="Previous ML runs")
def runs(dataset_id: str, request: Request, user: User) -> list[dict]:
    return svc(request).list_runs(dataset_id, user.id)


@router.get("/runs/{run_id}", summary="One ML run with full results")
def run_detail(dataset_id: str, run_id: str, request: Request, user: User) -> dict:
    return svc(request).get_run(dataset_id, run_id, user.id)


@router.get("/runs/{run_id}/predictions.csv", summary="Download predictions / assignments as CSV")
def predictions(dataset_id: str, run_id: str, request: Request, user: User) -> FileResponse:
    s = svc(request)
    path = s.predictions_path(dataset_id, run_id, user.id)
    kind = s.get_run(dataset_id, run_id, user.id)["kind"]
    return FileResponse(path, media_type="text/csv", filename=safe_filename(f"{kind}-results-{run_id[:8]}", "csv"))
