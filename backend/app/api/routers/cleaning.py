from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request, Response

from app.api.deps import CurrentUser, get_current_user, heavy_rate_limit
from app.schemas.cleaning import CleaningOutcome, CleaningRequest, CleaningRunSummary
from app.services.cleaning import CleaningService

router = APIRouter(prefix="/api/v1/datasets/{dataset_id}", tags=["cleaning"])
User = Annotated[CurrentUser, Depends(get_current_user)]
Heavy = Annotated[CurrentUser, Depends(heavy_rate_limit)]
Source = Query(default="auto", pattern="^(auto|original|cleaned)$")


def svc(request: Request) -> CleaningService:
    return CleaningService(request.app.state.settings, request.app.state.db)


@router.get("/quality", summary="Data quality report and score")
def quality(dataset_id: str, request: Request, user: User, source: str = Source) -> dict:
    return svc(request).quality(dataset_id, user.id, source)


@router.get("/cleaning/suggestions", summary="Recommended cleaning configuration")
def suggestions(dataset_id: str, request: Request, user: User) -> dict:
    return svc(request).suggestions(dataset_id, user.id)


@router.post("/cleaning/preview", response_model=CleaningOutcome, summary="Dry-run a cleaning configuration")
def preview(dataset_id: str, body: CleaningRequest, request: Request, user: Heavy) -> CleaningOutcome:
    return svc(request).preview(dataset_id, user.id, body.config)


@router.post("/cleaning/apply", response_model=CleaningOutcome, summary="Apply a cleaning configuration")
def apply(dataset_id: str, body: CleaningRequest, request: Request, user: Heavy) -> CleaningOutcome:
    return svc(request).apply(dataset_id, user.id, body.config)


@router.get("/cleaning/history", response_model=list[CleaningRunSummary], summary="Cleaning history")
def history(dataset_id: str, request: Request, user: User) -> list[CleaningRunSummary]:
    return svc(request).history(dataset_id, user.id)


@router.post("/cleaning/reset", status_code=204, summary="Discard the cleaned version (original is untouched)")
def reset(dataset_id: str, request: Request, user: User) -> Response:
    svc(request).reset(dataset_id, user.id)
    return Response(status_code=204)
