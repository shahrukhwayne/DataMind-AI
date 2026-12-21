import json
from datetime import date

import streamlit as st

from api_client import ApiClient, ApiError
from components import charts, state, theme

ds = state.page("Dashboard", "KPIs, filters and interactive charts for the active dataset.", "📊")
c = state.client()
src = state.effective_source(ds)
tok = state.token()
base = f"/api/v1/datasets/{ds['id']}/dashboard"
version = f"{ds['id']}|{src}|{ds.get('cleaned_row_count')}"


@st.cache_data(ttl=120, show_spinner=False)
def cached_call(token: str, method: str, path: str, payload: str, version: str) -> dict:
    """Cached API call. EVERY parameter is part of the cache key (no leading underscore!): the token keeps
    users' results apart, ``version`` invalidates the entry when the dataset or its cleaned version changes."""
    client = ApiClient(token=token)
    return client.post(path, json.loads(payload)) if method == "POST" else client.get(path, **json.loads(payload))


def api_post(path: str, payload: dict) -> dict | None:
    try:
        return cached_call(tok, "POST", path, json.dumps(payload, sort_keys=True), version)
    except ApiError as exc:
        if exc.is_auth_error:
            state.sign_out()
            st.rerun()
        st.error(exc.message)
        return None


options = state.must(lambda: cached_call(tok, "POST", f"{base}/filter-options", json.dumps({"source": src}), version))[
    "columns"
]
by_name = {o["column"]: o for o in options}


def filter_panel() -> list[dict]:
    filters: list[dict] = []
    with st.expander("🔎 Filters", expanded=False):
        picked = st.multiselect(
            "Columns to filter",
            [o["column"] for o in options],
            format_func=lambda k: by_name[k]["original_name"],
            key="flt_cols",
        )
        for key in picked:
            o, label = by_name[key], by_name[key]["original_name"]
            if o["type"] == "numeric" and o.get("min") is not None and o["min"] != o["max"]:
                is_int = all(float(v).is_integer() for v in (o["min"], o["max"]))
                lo, hi = (int(o["min"]), int(o["max"])) if is_int else (float(o["min"]), float(o["max"]))
                sel = st.slider(label, lo, hi, (lo, hi), key=f"flt_{key}")
                if sel != (lo, hi):
                    filters.append({"column": key, "op": "between", "value": list(sel)})
            elif o["type"] == "datetime" and o.get("min"):
                lo, hi = date.fromisoformat(o["min"][:10]), date.fromisoformat(o["max"][:10])
                sel = st.date_input(label, (lo, hi), min_value=lo, max_value=hi, key=f"flt_{key}")
                if isinstance(sel, tuple) and len(sel) == 2 and sel != (lo, hi):
                    filters.append({"column": key, "op": "between", "value": [sel[0].isoformat(), sel[1].isoformat()]})
            elif o["type"] == "boolean":
                choice = st.selectbox(label, ["Any", "True", "False"], key=f"flt_{key}")
                if choice != "Any":
                    filters.append({"column": key, "op": "eq", "value": choice == "True"})
            elif o.get("values"):
                sel = st.multiselect(label, [v["value"] for v in o["values"]], key=f"flt_{key}")
                if sel:
                    filters.append({"column": key, "op": "in", "value": sel})
            else:
                st.caption(f"{label}: too many distinct values for a picker.")
        if filters and st.button("Clear filters"):
            st.session_state["flt_cols"] = []
            st.rerun()
    return filters


filters = filter_panel()
kpi = api_post(f"{base}/kpis", {"filters": filters, "source": src})
if kpi:
    if kpi["filtered_rows"] != kpi["total_rows"]:
        st.caption(f"Filtered to {kpi['filtered_rows']:,} of {kpi['total_rows']:,} rows.")
    cards = []
    for k in kpi["kpis"]:
        cards.append(
            {
                "label": k["label"],
                "value": theme.fmt_value(k["value"], k["format"]),
                "delta": k.get("delta_pct"),
                "delta_label": k.get("delta_label"),
            }
        )
    theme.kpi_row(cards, per_row=4)

overview_tab, builder_tab = st.tabs(["Overview", "Chart builder"])

with overview_tab:
    sug = state.must(lambda: cached_call(tok, "GET", f"{base}/suggestions", json.dumps({"source": src}), version))[
        "suggestions"
    ]
    if not sug:
        theme.empty_state(
            "📈",
            "No automatic charts",
            "This dataset has no obvious measure/category/date columns. Use the chart builder.",
        )
    cols = st.columns(2)
    for i, item in enumerate(sug[:6]):
        with cols[i % 2]:
            chart = api_post(f"{base}/chart", {**item["spec"], "filters": filters, "source": src})
            if chart and chart["series"]:
                st.plotly_chart(charts.chart_figure(chart, height=340), use_container_width=True, key=f"auto_{i}")
            elif chart:
                st.info(f"{item['title']}: no rows match the filters.")

with builder_tab:
    names = {o["column"]: o["original_name"] for o in options}
    types = {o["column"]: o["type"] for o in options}
    left, right = st.columns([1, 3])
    with left:
        kind = st.selectbox("Chart type", ["bar", "line", "scatter", "pie", "histogram"], key="cb_type")
        x = st.selectbox("X axis / category", list(names), format_func=names.get, key="cb_x")
        numeric = [k for k in names if types[k] == "numeric"]
        y = None
        agg = "count"
        if kind in ("bar", "line", "pie"):
            y = st.selectbox(
                "Value (optional)",
                [None, *numeric],
                format_func=lambda k: "— count rows —" if k is None else names[k],
                key="cb_y",
            )
            agg = st.selectbox(
                "Aggregate",
                ["sum", "mean", "median", "min", "max", "count", "nunique"] if y else ["count"],
                key="cb_agg",
            )
        elif kind == "scatter":
            y = st.selectbox("Y axis", numeric or list(names), format_func=names.get, key="cb_y2")
        color = st.selectbox(
            "Split by",
            [None] + [k for k in names if types[k] in ("categorical", "boolean")],
            format_func=lambda k: "— none —" if k is None else names[k],
            key="cb_color",
        )
        grain = (
            st.selectbox(
                "Date grain",
                [None, "day", "week", "month", "quarter", "year"],
                format_func=lambda g: "auto" if g is None else g,
                key="cb_grain",
            )
            if types.get(x) == "datetime"
            else None
        )
        top_n = st.slider("Top N categories", 3, 50, 15, key="cb_top") if kind in ("bar", "pie") else 20
        bins = st.slider("Bins", 5, 60, 20, key="cb_bins") if kind == "histogram" else 20
        stacked = st.checkbox("Stacked", key="cb_stack") if kind == "bar" and color else False
    spec = {
        "type": kind,
        "x": x,
        "y": y,
        "agg": agg,
        "color": color,
        "date_grain": grain,
        "top_n": top_n,
        "bins": bins,
        "filters": filters,
        "source": src,
    }
    with right:
        chart = api_post(f"{base}/chart", spec)
        if chart:
            if not chart["series"]:
                st.info("No rows match the current filters.")
            else:
                fig = charts.chart_figure(chart, stacked=stacked, height=480)
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="builder_chart",
                    config={"toImageButtonOptions": {"format": "png", "filename": "datamind-chart", "scale": 2}},
                )
                for w in chart["warnings"]:
                    st.caption(f"ℹ️ {w}")
                d1, d2, _ = st.columns([1, 1, 2])
                client = state.client()
                d1.download_button(
                    "⬇ Chart data (CSV)",
                    data=lambda: client.download(f"{base}/chart/csv", method="POST", json=spec)[0],
                    file_name="chart-data.csv",
                    mime="text/csv",
                )
                d2.download_button(
                    "⬇ Interactive chart (HTML)",
                    data=fig.to_html(include_plotlyjs="cdn"),
                    file_name="chart.html",
                    mime="text/html",
                )
                st.caption("Tip: use the camera icon in the chart toolbar to save a PNG.")
