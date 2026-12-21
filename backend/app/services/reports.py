"""Exports and reports: cleaned CSV, Excel workbooks, EDA export and a PDF analytical report.

Everything is built from one ``ReportBundle`` (data + quality + EDA + insights + history), so the PDF,
the Excel workbook and the on-screen results can never disagree. Charts in the PDF are drawn with
reportlab's own vector graphics (no browser / image libraries needed).
"""

import io
import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from xml.sax.saxutils import escape

import pandas as pd
import sqlalchemy as sa
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app import __version__
from app.config import Settings
from app.db.models import CleaningRun, InsightRun
from app.db.session import Database
from app.llm.base import LLMClient
from app.services import dashboard as dash
from app.services import insights as insight_lib
from app.services.datastore import DatasetContext, DataStore, json_safe
from app.services.eda import build_eda
from app.services.export_utils import neutralize_formulas
from app.services.quality import quality_report

logger = logging.getLogger(__name__)
EXCEL_MAX_ROWS = 1_000_000
CSV_CHUNK_ROWS = 50_000
BRAND = colors.HexColor("#4F46E5")
INK = colors.HexColor("#111827")
MUTED = colors.HexColor("#6B7280")
LINE = colors.HexColor("#E5E7EB")
SOFT = colors.HexColor("#F3F4F6")


# ------------------------------------------------------------------ data bundle
@dataclass
class ReportBundle:
    ctx: DatasetContext
    df: pd.DataFrame  # analysis frame (possibly sampled)
    quality: dict
    eda: dict
    kpis: dict
    insights: dict
    cleaning_runs: list[dict] = field(default_factory=list)
    generated_at: str = ""


class ReportService:
    def __init__(self, settings: Settings, db: Database, llm: LLMClient | None = None) -> None:
        self.settings, self.db, self.llm = settings, db, llm
        self.store = DataStore(settings, db)

    # ------------------------------------------------------------------ data
    def full_frame(self, ctx: DatasetContext) -> pd.DataFrame:
        return self.store.load_frame(ctx, max_rows=self.settings.max_rows)

    def bundle(self, dataset_id: str, owner_id: str, source: str) -> ReportBundle:
        ctx = self.store.context(dataset_id, owner_id, source)
        df = self.store.load_frame(ctx)
        with self.db.session() as session:
            runs = session.scalars(
                sa.select(CleaningRun)
                .where(CleaningRun.dataset_id == dataset_id)
                .order_by(CleaningRun.created_at.desc())
            ).all()
            cleaning = [{"id": r.id, "created_at": json_safe(r.created_at), "operations": r.operations, "quality_before": r.quality_before,
                         "quality_after": r.quality_after, "rows_after": r.row_count, "is_active": r.is_active, "config_hash": r.config_hash} for r in runs]  # fmt: skip
            stored = session.scalars(
                sa.select(InsightRun)
                .where(InsightRun.dataset_id == dataset_id, InsightRun.source == ctx.source)
                .order_by(InsightRun.created_at.desc())
                .limit(1)
            ).first()
            insight = dict(stored.result) if stored else None
        if insight is None:  # no saved run: compute the deterministic (rule-based) one, never calling an AI implicitly
            insight = insight_lib.generate(df, ctx, None, False)
        return ReportBundle(
            ctx=ctx, df=df, quality=quality_report(df, ctx.columns), eda=build_eda(df, ctx.columns), kpis=dash.build_kpis(df, ctx, None, []),
            insights=insight, cleaning_runs=cleaning, generated_at=datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        )  # fmt: skip

    # ------------------------------------------------------------------- CSV
    def csv_stream(self, ctx: DatasetContext, safe: bool, header: str) -> Iterator[bytes]:
        df = self.full_frame(ctx)
        names = {c.name: c.original_name for c in ctx.columns} if header == "original" else {}
        first = True
        for start in range(0, max(len(df), 1), CSV_CHUNK_ROWS):
            chunk = df.iloc[start : start + CSV_CHUNK_ROWS]
            chunk = neutralize_formulas(chunk) if safe else chunk
            buf = io.StringIO()
            chunk.rename(columns=names).to_csv(buf, index=False, header=first, lineterminator="\r\n")
            first = False
            yield buf.getvalue().encode("utf-8")

    @staticmethod
    def chart_csv(chart: dict) -> bytes:
        rows = [
            {"series": s["name"], "x": x, "y": y} for s in chart["series"] for x, y in zip(s["x"], s["y"], strict=True)
        ]
        return (
            neutralize_formulas(pd.DataFrame(rows, columns=["series", "x", "y"]))
            .to_csv(index=False, lineterminator="\r\n")
            .encode("utf-8")
        )

    # ----------------------------------------------------------------- Excel
    def excel_workbook(self, b: ReportBundle) -> bytes:
        full = self.full_frame(b.ctx)
        capped = len(full) > EXCEL_MAX_ROWS
        data = full.iloc[:EXCEL_MAX_ROWS].rename(columns={c.name: c.original_name for c in b.ctx.columns})
        schema = pd.DataFrame([{"column": c.original_name, "sql_name": c.name, "type": c.detected_type, "storage": c.dtype, "missing": c.n_missing,
                                "unique": c.n_unique, "examples": ", ".join(map(str, c.sample_values))} for c in b.ctx.columns])  # fmt: skip
        q = b.quality
        quality = pd.DataFrame(q["column_quality"]).rename(columns={"column": "column", "missing_pct": "missing_%"})
        components = pd.DataFrame(
            [{"component": k, "score_0_to_1": v, "weight": q["weights"][k]} for k, v in q["components"].items()]
        )
        summary = pd.DataFrame(
            [("Dataset", b.ctx.name), ("Version analysed", b.ctx.source), ("Rows", b.ctx.row_count), ("Columns", len(b.ctx.columns)), ("Quality score", f"{q['score']} ({q['grade']})"),
             ("Generated", b.generated_at), ("Generator", f"DataMind AI {__version__}"),
             ("Note", f"Data sheet truncated to {EXCEL_MAX_ROWS:,} rows." if capped else "Data sheet contains every row."),
             ("Insights generated by", b.insights.get("generator", "rules"))], columns=["item", "value"],
        )  # fmt: skip
        history = pd.DataFrame([{"run": r["id"][:8], "when": r["created_at"], "active": r["is_active"], "quality_before": r["quality_before"], "quality_after": r["quality_after"],
                                 "rows_after": r["rows_after"], "steps": " | ".join(o["detail"] for o in r["operations"])} for r in b.cleaning_runs])  # fmt: skip
        ins = pd.DataFrame(
            [{"kind": "summary", "priority": "", "text": b.insights.get("executive_summary", ""), "facts": ""}]
            + [{"kind": "recommendation", "priority": r.get("priority", ""), "text": r["text"], "facts": ", ".join(r["fact_ids"])} for r in b.insights.get("recommendations", [])]
            + [{"kind": "insight", "priority": "", "text": i["text"], "facts": ", ".join(i["fact_ids"])} for i in b.insights.get("insights", [])]
        )  # fmt: skip
        return self._write_workbook(
            {
                "Summary": summary,
                "Data": data,
                "Schema": schema,
                "Quality": quality,
                "Quality score": components,
                "Cleaning history": history,
                "AI-BI insights": ins,
                "Facts": pd.DataFrame(
                    [{"id": f["id"], "type": f["type"], "fact": f["text"]} for f in b.insights.get("facts", [])]
                ),
            }  # fmt: skip
        )

    def eda_workbook(self, b: ReportBundle) -> bytes:
        e = b.eda
        sheets: dict[str, pd.DataFrame] = {
            "Overview": pd.DataFrame([{"item": k, "value": v} for k, v in e["overview"].items()]),
            "Numeric": pd.DataFrame(e["numeric"]),
            "Categorical": pd.DataFrame([{k: v for k, v in c.items() if k != "top_values"} | {"top_values": "; ".join(f"{t['value']} ({t['count']})" for t in c["top_values"])} for c in e["categorical"]]),
            "Datetime": pd.DataFrame(e["datetime"]),
            "Missing": pd.DataFrame(e["missing"]),
            "Narrative": pd.DataFrame(e["narrative"]).assign(columns=lambda d: d["columns"].map(", ".join)) if e["narrative"] else pd.DataFrame(),
        }  # fmt: skip
        if e["correlation"]:
            c = e["correlation"]
            sheets["Correlation matrix"] = pd.DataFrame(
                c["matrix"], index=c["columns"], columns=c["columns"]
            ).reset_index(names="column")
            sheets["Top correlations"] = pd.DataFrame(c["top_pairs"])
        rel = e["relationships"]
        if rel["numeric_categorical"]:
            sheets["Numeric vs category"] = pd.DataFrame(rel["numeric_categorical"])
        if rel["categorical_pairs"]:
            sheets["Category pairs"] = pd.DataFrame(rel["categorical_pairs"])
        hist = [{"column": d["column"], "bin_start": lo, "bin_end": hi, "count": n} for d in e["distributions"] if d.get("counts")
                for lo, hi, n in zip(d["bin_edges"][:-1], d["bin_edges"][1:], d["counts"], strict=True)]  # fmt: skip
        if hist:
            sheets["Histograms"] = pd.DataFrame(hist)
        return self._write_workbook(sheets)

    @staticmethod
    def _write_workbook(sheets: dict[str, pd.DataFrame]) -> bytes:
        buf = io.BytesIO()
        opts = {
            "strings_to_formulas": False,
            "strings_to_urls": False,
            "nan_inf_to_errors": True,
        }  # text stays text: no formula injection
        with pd.ExcelWriter(buf, engine="xlsxwriter", engine_kwargs={"options": opts}) as writer:
            head = writer.book.add_format({"bold": True, "bg_color": "#EEF2FF", "border": 1})
            for name, frame in sheets.items():
                frame = frame.copy()
                for col in frame.columns:  # lists / dicts cannot be written to a cell
                    if frame[col].map(lambda v: isinstance(v, list | dict)).any():
                        frame[col] = frame[col].map(lambda v: str(v) if isinstance(v, list | dict) else v)
                frame.to_excel(writer, sheet_name=name[:31], index=False)
                ws = writer.sheets[name[:31]]
                ws.freeze_panes(1, 0)
                for i, col in enumerate(frame.columns):
                    ws.write(0, i, str(col), head)
                    sample = frame[col].astype(str).head(200)
                    width = min(60, max(len(str(col)), int(sample.str.len().max()) if len(sample) else 0) + 2)
                    ws.set_column(i, i, width)
        return buf.getvalue()

    # ------------------------------------------------------------------- PDF
    def pdf_report(self, b: ReportBundle) -> bytes:
        return build_pdf(b)


# ===================================================================== PDF
def _t(text) -> str:
    """Escape for reportlab markup and keep to characters the built-in fonts can draw."""
    text = (
        str(text).replace("\u00b2", "2").replace("\u2192", "->").replace("\u2212", "-")
    )  # glyphs the built-in fonts do not draw
    return escape(text).encode("cp1252", "replace").decode("cp1252")


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "t", parent=base["Title"], fontSize=24, leading=28, textColor=INK, alignment=0, spaceAfter=4
        ),
        "sub": ParagraphStyle("s", parent=base["Normal"], fontSize=10, textColor=MUTED, spaceAfter=10),
        "h1": ParagraphStyle(
            "h1", parent=base["Heading1"], fontSize=15, leading=19, textColor=BRAND, spaceBefore=14, spaceAfter=6
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontSize=11, leading=14, textColor=INK, spaceBefore=8, spaceAfter=3
        ),
        "body": ParagraphStyle("b", parent=base["BodyText"], fontSize=9.5, leading=13.5, textColor=INK),
        "small": ParagraphStyle("sm", parent=base["BodyText"], fontSize=8, leading=10.5, textColor=MUTED),
        "cell": ParagraphStyle("c", parent=base["BodyText"], fontSize=8, leading=10, textColor=INK),
        "kpi_v": ParagraphStyle(
            "kv", parent=base["Normal"], fontSize=17, leading=20, textColor=INK, fontName="Helvetica-Bold"
        ),
        "kpi_l": ParagraphStyle("kl", parent=base["Normal"], fontSize=7.5, leading=9, textColor=MUTED),
        "bullet": ParagraphStyle(
            "bl", parent=base["BodyText"], fontSize=9.5, leading=13.5, leftIndent=12, bulletIndent=2, textColor=INK
        ),
    }


def _fmt(v, kind: str = "number") -> str:
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if kind == "currency" or abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:,.2f}" if isinstance(v, float) and v != int(v) else f"{int(v):,}"


def _table(rows: list[list], col_widths=None, header=True, font=8) -> Table:
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [("FONTSIZE", (0, 0), (-1, -1), font), ("TEXTCOLOR", (0, 0), (-1, -1), INK), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]  # fmt: skip
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), SOFT), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(style))
    return t


def _bar_chart(labels: list[str], values: list[float], title: str, width=480, height=170) -> Drawing:
    d = Drawing(width, height)
    d.add(String(0, height - 10, _t(title), fontSize=9, fillColor=INK, fontName="Helvetica-Bold"))
    c = VerticalBarChart()
    c.x, c.y, c.width, c.height = 40, 38, width - 55, height - 62
    c.data = [[0 if v is None else float(v) for v in values]]
    c.categoryAxis.categoryNames = [_t(label)[:14] for label in labels]
    c.categoryAxis.labels.angle, c.categoryAxis.labels.boxAnchor = 30, "ne"
    c.categoryAxis.labels.fontSize = c.valueAxis.labels.fontSize = 6.5
    c.categoryAxis.labels.fontName = c.valueAxis.labels.fontName = "Helvetica"
    c.bars[0].fillColor, c.bars[0].strokeColor = BRAND, None
    c.valueAxis.valueMin = 0
    c.valueAxis.labelTextFormat = lambda v: _fmt(float(v))
    d.add(c)
    return d


def _line_chart(labels: list[str], values: list[float], title: str, width=480, height=170) -> Drawing:
    d = Drawing(width, height)
    d.add(String(0, height - 10, _t(title), fontSize=9, fillColor=INK, fontName="Helvetica-Bold"))
    c = LinePlot()
    c.x, c.y, c.width, c.height = 45, 32, width - 60, height - 58
    c.data = [list(enumerate(float(v) for v in values))]
    c.lines[0].strokeColor, c.lines[0].strokeWidth = BRAND, 1.6
    c.xValueAxis.valueMin, c.xValueAxis.valueMax = 0, max(1, len(values) - 1)
    step = max(1, len(labels) // 8)
    c.xValueAxis.valueSteps = list(range(0, len(labels), step))
    c.xValueAxis.labelTextFormat = lambda i: _t(labels[int(i)])[:10] if 0 <= int(i) < len(labels) else ""
    c.xValueAxis.labels.fontSize = c.yValueAxis.labels.fontSize = 6.5
    c.xValueAxis.labels.fontName = c.yValueAxis.labels.fontName = "Helvetica"
    c.yValueAxis.labelTextFormat = lambda v: _fmt(float(v))
    d.add(c)
    return d


def _bin_label(v: float) -> str:
    a = abs(v)
    return f"{v:,.0f}" if a >= 1000 else f"{v:.0f}" if a >= 100 else f"{v:.1f}" if a >= 1 else f"{v:.2g}"


def _is_identifier(meta, rows: int) -> bool:
    return bool(insight_lib._ID_LIKE.search(meta.name)) or (
        meta.dtype == "integer" and rows > 20 and (meta.n_unique or 0) / rows >= 0.95
    )


def _heat_cell(r: float | None):
    if r is None:
        return colors.white
    a = min(1.0, abs(r))
    return colors.Color(1 - 0.55 * a, 1 - 0.55 * a, 1) if r >= 0 else colors.Color(1, 1 - 0.55 * a, 1 - 0.55 * a)


def _footer(generated: str, dataset_name: str):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, _t(f"DataMind AI {__version__} · {dataset_name} · {generated}"))
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    return draw


def build_pdf(b: ReportBundle) -> bytes:  # noqa: C901 - one linear document, easier to read top to bottom
    s = _styles()
    ctx, q, e, ins = b.ctx, b.quality, b.eda, b.insights
    story: list = []
    width = A4[0] - 36 * mm

    story += [Paragraph(_t(ctx.name), s["title"]),
              Paragraph(_t(f"Analytical report · {b.generated_at} · version analysed: {ctx.source} · {ctx.row_count:,} rows × {len(ctx.columns)} columns"), s["sub"])]  # fmt: skip

    # --- KPI cards -----------------------------------------------------------
    cards = []
    for k in b.kpis["kpis"][:4]:
        extra = f"  ({k['delta_pct']:+.1f}% {k['delta_label']})" if k.get("delta_pct") is not None else ""
        cards.append(
            [Paragraph(_t(_fmt(k["value"], k["format"])), s["kpi_v"]), Paragraph(_t(k["label"] + extra), s["kpi_l"])]
        )
    cards.append(
        [Paragraph(f"{q['score']:.0f}/100", s["kpi_v"]), Paragraph(f"Data quality ({q['grade']})", s["kpi_l"])]
    )
    kpi = Table([[c[0] for c in cards], [c[1] for c in cards]], colWidths=[width / len(cards)] * len(cards))
    kpi.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, LINE), ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE), ("BACKGROUND", (0, 0), (-1, -1), SOFT),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))  # fmt: skip
    story += [kpi, Spacer(1, 8)]

    # --- executive summary & recommendations --------------------------------
    story.append(Paragraph("Executive summary", s["h1"]))
    story.append(Paragraph(_t(ins.get("executive_summary", "")), s["body"]))
    gen = ins.get("generator", "rules")
    story.append(
        Paragraph(
            _t(
                "Narrative generated by: "
                + (
                    "deterministic rules over computed facts"
                    if gen == "rules"
                    else f"AI ({gen}) over computed facts, which are listed below"
                )
            ),
            s["small"],
        )
    )
    if ins.get("recommendations"):
        story.append(Paragraph("Recommendations", s["h2"]))
        for r in ins["recommendations"][:8]:
            story.append(Paragraph(_t(f"[{r.get('priority', 'medium')}] {r['text']}"), s["bullet"], bulletText="•"))
    for w in ins.get("warnings", [])[:5]:
        story.append(Paragraph(_t("Caveat: " + w), s["small"]))

    # --- charts --------------------------------------------------------------
    story.append(Paragraph("Charts", s["h1"]))
    chart_count = 0
    meta = ins.get("meta", {})
    if meta.get("measure") and meta.get("date_column"):
        from app.schemas.dashboard import ChartSpec

        ps = dash.build_chart(
            b.df,
            ctx,
            ChartSpec(
                type="line",
                x=meta["date_column"],
                y=meta["measure"],
                agg="sum" if insight_lib.ADDITIVE.search(meta["measure"]) else "mean",
            ),
        )
        if ps["series"] and len(ps["series"][0]["x"]) >= 3:
            story.append(
                KeepTogether(
                    [_line_chart([str(x)[:7] for x in ps["series"][0]["x"]], ps["series"][0]["y"], ps["title"])]
                )
            )
            chart_count += 1
    for dim in meta.get("dimensions", [])[:2]:
        if meta.get("measure"):
            from app.schemas.dashboard import ChartSpec

            bc = dash.build_chart(
                b.df,
                ctx,
                ChartSpec(
                    type="bar",
                    x=dim,
                    y=meta["measure"],
                    agg="sum" if insight_lib.ADDITIVE.search(meta["measure"]) else "mean",
                    top_n=10,
                ),
            )
            if bc["series"]:
                story.append(KeepTogether([_bar_chart(bc["series"][0]["x"], bc["series"][0]["y"], bc["title"])]))
                chart_count += 1
    usable = [
        d for d in e["distributions"] if d.get("counts") and not _is_identifier(ctx.col(d["column"]), ctx.row_count)
    ]
    usable.sort(key=lambda d: (d["column"] != meta.get("measure"), 0))  # the business measure first
    for d in usable[:2]:
        centers = [_bin_label((lo + hi) / 2) for lo, hi in zip(d["bin_edges"][:-1], d["bin_edges"][1:], strict=True)]
        story.append(
            KeepTogether([_bar_chart(centers, d["counts"], f"Distribution of {ctx.col(d['column']).original_name}")])
        )
        chart_count += 1
    if not chart_count:
        story.append(Paragraph("No suitable numeric, date or category columns for charts.", s["small"]))

    # --- data quality --------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Data quality", s["h1"]))
    story.append(Paragraph(_t(f"Score {q['score']:.1f}/100 ({q['grade']}): {q['missing_pct']}% of cells missing, {q['duplicate_rows']} duplicate rows, "
                              f"{len(q['type_issues'])} column(s) stored as the wrong type, {len(q['category_issues'])} with inconsistent categories."), s["body"]))  # fmt: skip
    comp = [["Component", "Score", "Weight"]] + [
        [k.title(), f"{v:.2f}", f"{q['weights'][k]:.0%}"] for k, v in q["components"].items()
    ]
    story += [Spacer(1, 4), _table(comp, [60 * mm, 25 * mm, 25 * mm])]
    if b.cleaning_runs:
        active = next((r for r in b.cleaning_runs if r["is_active"]), b.cleaning_runs[0])
        story.append(Paragraph("Cleaning applied", s["h2"]))
        story.append(
            Paragraph(
                _t(
                    f"Run {active['id'][:8]}: quality {active['quality_before']:.1f} -> {active['quality_after']:.1f}; {active['rows_after']:,} rows kept."
                ),
                s["body"],
            )
        )
        for op in active["operations"][:10]:
            story.append(Paragraph(_t(op["detail"]), s["bullet"], bulletText="•"))

    # --- schema --------------------------------------------------------------
    story.append(Paragraph("Schema", s["h1"]))
    rows = [["Column", "Type", "Missing", "Unique", "Examples"]] + [
        [Paragraph(_t(c.original_name), s["cell"]), c.detected_type, f"{c.n_missing:,}", f"{c.n_unique:,}", Paragraph(_t(", ".join(map(str, c.sample_values[:3]))), s["cell"])]
        for c in ctx.columns[:40]
    ]  # fmt: skip
    story.append(_table(rows, [45 * mm, 22 * mm, 18 * mm, 18 * mm, width - 103 * mm]))
    if len(ctx.columns) > 40:
        story.append(Paragraph(f"... and {len(ctx.columns) - 40} more columns.", s["small"]))

    # --- EDA -----------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Exploratory analysis", s["h1"]))
    for n in e["narrative"][:12]:
        story.append(Paragraph(_t(n["text"]), s["bullet"], bulletText="•"))
    if e["numeric"]:
        story.append(Paragraph("Numeric summary", s["h2"]))
        cols = ["Column", "Mean", "Median", "Std", "Min", "Max", "Missing"]
        rows = [cols] + [
            [Paragraph(_t(n["original_name"]), s["cell"])]
            + [_fmt(n[k]) for k in ("mean", "median", "std", "min", "max")]
            + [f"{n['missing']:,}"]
            for n in e["numeric"][:15]
        ]
        story.append(_table(rows, [48 * mm] + [(width - 48 * mm) / 6] * 6))
    corr = e["correlation"]
    if corr and len(corr["columns"]) >= 2:
        story.append(Paragraph("Correlation matrix", s["h2"]))
        cols = corr["columns"][:8]
        names = [_t(ctx.col(c).original_name)[:9] for c in cols]
        grid = [[""] + names] + [
            [names[i]]
            + [f"{corr['matrix'][i][j]:.2f}" if corr["matrix"][i][j] is not None else "" for j in range(len(cols))]
            for i in range(len(cols))
        ]
        t = _table(grid, font=7)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (j + 1, i + 1), (j + 1, i + 1), _heat_cell(corr["matrix"][i][j]))
                    for i in range(len(cols))
                    for j in range(len(cols))
                ]
            )
        )
        story.append(t)
        story.append(Paragraph("Pearson/Spearman correlation measures association, not causation.", s["small"]))

    # --- insights facts + reproducibility ------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("Supporting facts", s["h1"]))
    story.append(
        Paragraph(
            "Every figure in the summary above comes from these facts, computed directly from the data.", s["small"]
        )
    )
    for f in ins.get("facts", [])[:25]:
        story.append(Paragraph(_t(f"{f['id']}: {f['text']}"), s["bullet"], bulletText="•"))
    story.append(Paragraph("Reproducibility", s["h1"]))
    story.append(Paragraph(_t(f"Dataset id {ctx.dataset_id} · version {ctx.source} · {ctx.row_count:,} rows · "
                              + (f"cleaning run {ctx.cleaned_run_id[:8]} · " if ctx.cleaned_run_id and ctx.source == "cleaned" else "")
                              + f"analysis rows {len(b.df):,}{' (deterministic sample)' if b.df.attrs.get('sampled') else ''} · DataMind AI {__version__}."), s["small"]))  # fmt: skip

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
                            title=f"{ctx.name} - analytical report", author="DataMind AI")  # fmt: skip
    footer = _footer(b.generated_at, ctx.name)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()
