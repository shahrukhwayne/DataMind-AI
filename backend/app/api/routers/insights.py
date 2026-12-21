from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

from app.api.deps import CurrentUser, get_current_user, heavy_rate_limit
from app.services.export_utils import safe_filename
from app.services.insights_service import InsightService

router = APIRouter(prefix="/api/v1/datasets/{dataset_id}/insights", tags=["insights"])
User = Annotated[CurrentUser, Depends(get_current_user)]
Heavy = Annotated[CurrentUser, Depends(heavy_rate_limit)]


class InsightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Literal["auto", "original", "cleaned"] = "auto"
    use_ai: bool = True  # ignored (rules only) when no AI provider is configured
    measure: str | None = None
    date_column: str | None = None
    dimensions: list[str] | None = None


def svc(request: Request) -> InsightService:
    return InsightService(request.app.state.settings, request.app.state.db, request.app.state.llm)


@router.post("", summary="Generate business insights (facts + narrative)")
def generate(dataset_id: str, body: InsightRequest, request: Request, user: Heavy) -> dict:
    return svc(request).generate(
        dataset_id, user.id, body.source, body.use_ai, body.measure, body.date_column, body.dimensions
    )


@router.get("", summary="Previous insight runs")
def runs(dataset_id: str, request: Request, user: User) -> list[dict]:
    return svc(request).list(dataset_id, user.id)


@router.get("/{run_id}", summary="One insight run")
def get_run(dataset_id: str, run_id: str, request: Request, user: User) -> dict:
    return svc(request).get(dataset_id, run_id, user.id)


@router.get("/{run_id}/export.md", summary="Download the insights as Markdown")
def export_markdown(dataset_id: str, run_id: str, request: Request, user: User) -> Response:
    text, name = svc(request).markdown(dataset_id, run_id, user.id)
    headers = {"Content-Disposition": f'attachment; filename="{safe_filename(name + "-insights", "md")}"'}
    return Response(text, media_type="text/markdown; charset=utf-8", headers=headers)
