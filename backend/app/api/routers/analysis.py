"""EDA and dashboard endpoints (read-only analysis over a dataset version)."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from app.api.deps import CurrentUser, get_current_user, heavy_rate_limit
from app.schemas.dashboard import ChartSpec, FilterOptionsRequest, KpiRequest
from app.services import dashboard as dash
from app.services import eda
from app.services.datastore import DataStore

router = APIRouter(prefix="/api/v1/datasets/{dataset_id}", tags=["analysis"])
User = Annotated[CurrentUser, Depends(get_current_user)]
Heavy = Annotated[CurrentUser, Depends(heavy_rate_limit)]
Source = Query(default="auto", pattern="^(auto|original|cleaned)$")


def _store(request: Request) -> DataStore:
    return DataStore(request.app.state.settings, request.app.state.db)


@router.get("/eda", summary="Automatic exploratory data analysis report")
def get_eda(
    dataset_id: str,
    request: Request,
    user: Heavy,
    source: str = Source,
    method: str = Query(default="pearson", pattern="^(pearson|spearman)$"),
) -> dict:
    store = _store(request)
    ctx = store.context(dataset_id, user.id, source)
    report = eda.build_eda(store.load_frame(ctx), ctx.columns, method)
    return {"dataset_id": dataset_id, "source": ctx.source, **report}


@router.post("/dashboard/kpis", summary="KPI cards (optionally filtered)")
def kpis(dataset_id: str, body: KpiRequest, request: Request, user: User) -> dict:
    store = _store(request)
    ctx = store.context(dataset_id, user.id, body.source)
    return {"source": ctx.source, **dash.build_kpis(store.load_frame(ctx), ctx, body.measures, body.filters)}


@router.post("/dashboard/chart", summary="Aggregated data for one chart")
def chart(dataset_id: str, body: ChartSpec, request: Request, user: User) -> dict:
    store = _store(request)
    ctx = store.context(dataset_id, user.id, body.source)
    return {"source": ctx.source, **dash.build_chart(store.load_frame(ctx), ctx, body)}


@router.post("/dashboard/filter-options", summary="Per-column filter choices (ranges, values)")
def filter_options(dataset_id: str, body: FilterOptionsRequest, request: Request, user: User) -> dict:
    store = _store(request)
    ctx = store.context(dataset_id, user.id, body.source)
    return {"source": ctx.source, "columns": dash.filter_options(store.load_frame(ctx), ctx)}


@router.get("/dashboard/suggestions", summary="Recommended charts for this dataset")
def suggestions(dataset_id: str, request: Request, user: User, source: str = Source) -> dict:
    store = _store(request)
    ctx = store.context(dataset_id, user.id, source)
    return {"source": ctx.source, "suggestions": dash.suggest_charts(store.load_frame(ctx), ctx)}
