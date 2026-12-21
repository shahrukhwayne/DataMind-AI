"""Visual design system: CSS, KPI cards, headers, empty states, Plotly styling.

Everything that comes from data (column names, categories, AI text) is HTML-escaped before it is placed
in ``unsafe_allow_html`` markup: a dataset can never inject markup into the page.
"""

import html

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BRAND = "#4F46E5"
PALETTE = ["#4F46E5", "#06B6D4", "#F59E0B", "#10B981", "#EF4444", "#8B5CF6", "#EC4899", "#64748B"]

CSS = """
<style>
:root { --brand:#4F46E5; --ink:#111827; --muted:#6B7280; --line:#E5E7EB; --soft:#F8FAFC; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; color: var(--ink); }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#F8FAFF 0%,#F1F5F9 100%); border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .stSelectbox label, [data-testid="stSidebar"] .stRadio label { font-size: .8rem; color: var(--muted); }
.dm-brand { display:flex; align-items:center; gap:.55rem; font-weight:700; font-size:1.15rem; color:var(--ink); padding:.2rem 0 .6rem; }
.dm-brand .logo { background:var(--brand); color:#fff; border-radius:9px; width:30px; height:30px; display:inline-flex; align-items:center; justify-content:center; font-size:1rem; }
.dm-header { margin-bottom: 1.1rem; }
.dm-header h1 { font-size: 1.75rem; font-weight: 700; margin: 0; padding: 0; }
.dm-header p { color: var(--muted); margin: .25rem 0 0; font-size: .98rem; }
.dm-kpi { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px rgba(16,24,40,.05); height:100%; }
.dm-kpi .label { font-size:.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:.06em; font-weight:600; }
.dm-kpi .value { font-size:1.65rem; font-weight:700; color:var(--ink); line-height:1.25; margin-top:.15rem; word-break:break-word; }
.dm-kpi .delta { font-size:.8rem; margin-top:.2rem; font-weight:600; }
.dm-kpi .delta.up { color:#059669; } .dm-kpi .delta.down { color:#DC2626; } .dm-kpi .delta.flat { color:var(--muted); }
.dm-kpi .sub { font-size:.74rem; color:var(--muted); margin-top:.1rem; }
.dm-card { background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; margin-bottom:.8rem; box-shadow:0 1px 2px rgba(16,24,40,.04); }
.dm-card.high { border-left:4px solid #EF4444; } .dm-card.medium { border-left:4px solid #F59E0B; } .dm-card.low { border-left:4px solid #10B981; }
.dm-card.warning { border-left:4px solid #F59E0B; } .dm-card.positive { border-left:4px solid #10B981; } .dm-card.info { border-left:4px solid #94A3B8; }
.dm-empty { text-align:center; padding:2.6rem 1rem; border:1.5px dashed #CBD5E1; border-radius:16px; background:var(--soft); }
.dm-empty .icon { font-size:2.2rem; } .dm-empty h3 { margin:.4rem 0 .2rem; } .dm-empty p { color:var(--muted); margin:0; }
.dm-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.72rem; font-weight:600; background:#EEF2FF; color:#4338CA; margin-right:.3rem; }
.dm-pill.good { background:#D1FAE5; color:#065F46; } .dm-pill.warn { background:#FEF3C7; color:#92400E; } .dm-pill.bad { background:#FEE2E2; color:#991B1B; } .dm-pill.gray { background:#F1F5F9; color:#475569; }
.dm-section { margin:1.4rem 0 .5rem; font-weight:700; font-size:1.05rem; color:var(--ink); }
.dm-caption { color:var(--muted); font-size:.85rem; margin-top:-.2rem; margin-bottom:.6rem; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:12px; padding:12px 14px; }
button[kind="primary"] { border-radius:10px; font-weight:600; }
[data-testid="stChatMessage"] { background:#fff; border:1px solid var(--line); border-radius:14px; padding:.6rem .9rem; }
@media (max-width: 640px) { .dm-kpi .value { font-size:1.3rem; } .block-container { padding-left:1rem; padding-right:1rem; } }
</style>
"""


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
    if "dm_template" not in st.session_state:
        pio.templates["datamind"] = go.layout.Template(
            layout=go.Layout(
                colorway=PALETTE,
                font={"family": "Inter, system-ui, sans-serif", "size": 12, "color": "#111827"},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin={"l": 40, "r": 20, "t": 50, "b": 40},
                xaxis={"gridcolor": "#EEF2F7", "linecolor": "#CBD5E1", "zerolinecolor": "#E2E8F0"},
                yaxis={"gridcolor": "#EEF2F7", "linecolor": "#CBD5E1", "zerolinecolor": "#E2E8F0"},
                legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
                hoverlabel={"font_size": 12},
                title={"font": {"size": 15}},
            )
        )
        pio.templates.default = "datamind"
        st.session_state["dm_template"] = True


def page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    st.markdown(
        f'<div class="dm-header"><h1>{esc(icon)} {esc(title)}</h1>'
        + (f"<p>{esc(subtitle)}</p>" if subtitle else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    st.markdown(
        f'<div class="dm-section">{esc(title)}</div>'
        + (f'<div class="dm-caption">{esc(caption)}</div>' if caption else ""),
        unsafe_allow_html=True,
    )


def kpi_card_html(
    label: str, value, delta: float | None = None, delta_label: str | None = None, sub: str | None = None
) -> str:
    d = ""
    if delta is not None:
        cls = "up" if delta > 0.05 else "down" if delta < -0.05 else "flat"
        arrow = "▲" if cls == "up" else "▼" if cls == "down" else "■"
        d = (
            f'<div class="delta {cls}">{arrow} {delta:+.1f}%'
            + (f' <span style="font-weight:400;color:#6B7280">{esc(delta_label)}</span>' if delta_label else "")
            + "</div>"
        )
    return (
        f'<div class="dm-kpi"><div class="label">{esc(label)}</div><div class="value">{esc(value)}</div>{d}'
        + (f'<div class="sub">{esc(sub)}</div>' if sub else "")
        + "</div>"
    )


def kpi_row(cards: list[dict], per_row: int = 4) -> None:
    for start in range(0, len(cards), per_row):
        row = cards[start : start + per_row]
        cols = st.columns(per_row)
        for col, c in zip(cols, row, strict=False):
            col.markdown(kpi_card_html(**c), unsafe_allow_html=True)


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="dm-empty"><div class="icon">{esc(icon)}</div><h3>{esc(title)}</h3><p>{esc(text)}</p></div>',
        unsafe_allow_html=True,
    )


def pill(text: str, kind: str = "") -> str:
    return f'<span class="dm-pill {esc(kind)}">{esc(text)}</span>'


def card(body_html: str, kind: str = "") -> None:
    """``body_html`` must already be escaped by the caller (use ``esc``)."""
    st.markdown(f'<div class="dm-card {esc(kind)}">{body_html}</div>', unsafe_allow_html=True)


def fmt_value(v, kind: str = "number") -> str:
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int) or (isinstance(v, float) and v == int(v) and abs(v) < 1e15):
        return f"{int(v):,}"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:,.2f}"
