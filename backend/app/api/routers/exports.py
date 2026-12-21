"""Downloads: cleaned/original CSV, Excel workbook, EDA export, PDF report, chart data."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import Response, StreamingResponse

from app.api.deps import CurrentUser, heavy_rate_limit
from app.schemas.dashboard import ChartSpec
from app.services import dashboard as dash
from app.services.export_utils import attachment
from app.services.reports import ReportService

router = APIRouter(prefix="/api/v1/datasets/{dataset_id}", tags=["exports"])
Heavy = Annotated[CurrentUser, Depends(heavy_rate_limit)]
Source = Query(default="auto", pattern="^(auto|original|cleaned)$")
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def svc(request: Request) -> ReportService:
    return ReportService(request.app.state.settings, request.app.state.db, request.app.state.llm)


@router.get("/export/csv", summary="Download the dataset as CSV (cleaned version when one exists)")
def export_csv(
    dataset_id: str, request: Request, user: Heavy, source: str = Source,
    safe: bool = Query(default=True, description="Prefix text cells that start with = + - @ so spreadsheets cannot run them as formulas"),
    header: str = Query(default="original", pattern="^(original|sanitized)$"),
) -> StreamingResponse:  # fmt: skip
    s = svc(request)
    ctx = s.store.context(dataset_id, user.id, source)
    return StreamingResponse(
        s.csv_stream(ctx, safe, header),
        media_type="text/csv; charset=utf-8",
        headers=attachment(f"{ctx.name}-{ctx.source}", "csv"),
    )


@router.get("/export/xlsx", summary="Download an Excel workbook: data, schema, quality, cleaning history, insights")
def export_xlsx(dataset_id: str, request: Request, user: Heavy, source: str = Source) -> Response:
    s = svc(request)
    b = s.bundle(dataset_id, user.id, source)
    return Response(s.excel_workbook(b), media_type=XLSX, headers=attachment(f"{b.ctx.name}-{b.ctx.source}", "xlsx"))


@router.get("/report/eda.xlsx", summary="Export the EDA results as an Excel workbook")
def export_eda(dataset_id: str, request: Request, user: Heavy, source: str = Source) -> Response:
    s = svc(request)
    b = s.bundle(dataset_id, user.id, source)
    return Response(s.eda_workbook(b), media_type=XLSX, headers=attachment(f"{b.ctx.name}-eda", "xlsx"))


@router.get("/report/pdf", summary="Generate a PDF analytical report with KPIs, charts, quality, EDA and insights")
def export_pdf(dataset_id: str, request: Request, user: Heavy, source: str = Source) -> Response:
    s = svc(request)
    b = s.bundle(dataset_id, user.id, source)
    return Response(s.pdf_report(b), media_type="application/pdf", headers=attachment(f"{b.ctx.name}-report", "pdf"))


@router.post("/dashboard/chart/csv", summary="Download the data behind a chart as CSV")
def chart_csv(dataset_id: str, body: ChartSpec, request: Request, user: Heavy) -> Response:
    s = svc(request)
    ctx = s.store.context(dataset_id, user.id, body.source)
    chart = dash.build_chart(s.store.load_frame(ctx), ctx, body)
    return Response(
        s.chart_csv(chart),
        media_type="text/csv; charset=utf-8",
        headers=attachment(f"{ctx.name}-{body.type}-chart", "csv"),
    )
