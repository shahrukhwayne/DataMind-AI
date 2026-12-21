import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import charts, state, theme
from components.theme import BRAND

ds = state.page("Exploration", "Statistics, distributions, correlations and an automatic report.", "🔭")
c = state.client()
src = state.effective_source(ds)
api = f"/api/v1/datasets/{ds['id']}"
version = f"{ds['id']}|{src}|{ds.get('cleaned_row_count')}"

method = st.radio(
    "Correlation method",
    ["pearson", "spearman"],
    horizontal=True,
    key="eda_method",
    help="Spearman is rank-based and robust to outliers and curved relationships.",
)
eda = state.cached(f"{api}/eda", version, source=src, method=method)
ov = eda["overview"]
theme.kpi_row(
    [
        {
            "label": "Rows",
            "value": f"{ov['rows']:,}",
            "sub": f"{ov['analysed_rows']:,} analysed (sample)" if ov["sampled"] else None,
        },
        {"label": "Columns", "value": ov["columns"]},
        {"label": "Missing cells", "value": f"{ov['missing_cells']:,}"},
        {"label": "Duplicate rows", "value": f"{ov['duplicate_rows']:,}"},
    ]
)

tabs = st.tabs(["Summary", "Distributions", "Correlations", "Relationships", "Automatic report"])

with tabs[0]:
    if eda["numeric"]:
        theme.section("Numeric columns")
        keep = [
            "original_name",
            "count",
            "missing",
            "mean",
            "median",
            "mode",
            "std",
            "min",
            "q1",
            "q3",
            "max",
            "skew",
            "distribution",
        ]
        st.dataframe(
            pd.DataFrame(eda["numeric"])[keep].rename(columns={"original_name": "column"}),
            hide_index=True,
            use_container_width=True,
        )
    if eda["categorical"]:
        theme.section("Categorical & text columns")
        rows = [{"column": x["original_name"], "type": x["type"], "unique": x["unique"], "missing": x["missing"], "mode": x["mode"], "mode %": x["mode_pct"],
                 "top values": ", ".join(f"{t['value']} ({t['pct']:.0f}%)" for t in x["top_values"][:4])} for x in eda["categorical"]]  # fmt: skip
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if eda["datetime"]:
        theme.section("Date columns")
        st.dataframe(pd.DataFrame(eda["datetime"]).drop(columns=["column"]), hide_index=True, use_container_width=True)

with tabs[1]:
    nums = {
        d["column"]: next(n for n in eda["numeric"] if n["column"] == d["column"])
        for d in eda["distributions"]
        if d.get("counts")
    }
    cats = [x for x in eda["categorical"] if x["top_values"]]
    kind = (
        st.radio("Column type", ["Numeric", "Categorical"], horizontal=True, key="dist_kind")
        if nums and cats
        else ("Numeric" if nums else "Categorical")
    )
    if kind == "Numeric" and nums:
        col = st.selectbox("Column", list(nums), format_func=lambda k: nums[k]["original_name"], key="dist_col")
        d, n = next(x for x in eda["distributions"] if x["column"] == col), nums[col]
        widths = [b - a for a, b in zip(d["bin_edges"][:-1], d["bin_edges"][1:], strict=True)]
        centers = [(a + b) / 2 for a, b in zip(d["bin_edges"][:-1], d["bin_edges"][1:], strict=True)]
        fig = go.Figure(go.Bar(x=centers, y=d["counts"], width=widths, marker_color=BRAND))
        for label, value, dash in (("mean", n["mean"], "solid"), ("median", n["median"], "dash")):
            if value is not None:
                fig.add_vline(x=value, line_dash=dash, line_color="#111827", annotation_text=label)
        fig.update_layout(title=f"Distribution of {n['original_name']}", bargap=0.02, showlegend=False)
        st.plotly_chart(charts.style(fig, 380), use_container_width=True, key="dist_fig")
        theme.kpi_row([{"label": "Shape", "value": n["distribution"]}, {"label": "Skewness", "value": f"{n['skew']:.2f}" if n["skew"] is not None else "—"},
                       {"label": "IQR outliers", "value": f"{n['outliers_iqr']:,}"}, {"label": "Std deviation", "value": theme.fmt_value(n["std"])}])  # fmt: skip
    elif cats:
        col = st.selectbox(
            "Column",
            [x["column"] for x in cats],
            format_func=lambda k: next(x["original_name"] for x in cats if x["column"] == k),
            key="dist_cat",
        )
        x = next(x for x in cats if x["column"] == col)
        st.plotly_chart(
            charts.horizontal_bars(
                [t["value"] for t in x["top_values"]],
                [t["count"] for t in x["top_values"]],
                f"Most common values of {x['original_name']}",
            ),
            use_container_width=True,
            key="cat_fig",
        )
        st.caption(
            f"{x['unique']:,} distinct values · entropy {x['entropy']} (0 = one value dominates, 1 = perfectly even)"
        )
    else:
        theme.empty_state("📊", "Nothing to plot", "No numeric or categorical columns with values.")

with tabs[2]:
    corr = eda["correlation"]
    if not corr:
        theme.empty_state(
            "🔗", "Not enough numeric columns", "Correlation needs at least two numeric columns that vary."
        )
    else:
        labels = [next(n["original_name"] for n in eda["numeric"] if n["column"] == k) for k in corr["columns"]]
        st.plotly_chart(
            charts.heatmap(corr["matrix"], labels, f"{corr['method'].title()} correlation"),
            use_container_width=True,
            key="heat",
        )
        st.dataframe(
            pd.DataFrame(corr["top_pairs"]).rename(columns={"a": "column A", "b": "column B"}),
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Correlation measures association, not causation.")

with tabs[3]:
    rel = eda["relationships"]
    if rel["scatter_suggestions"]:
        s = rel["scatter_suggestions"][0]
        theme.section("Strongest numeric relationship", f"{s['x']} vs {s['y']} (r = {s['r']})")
        chart = state.must(
            c.post, f"{api}/dashboard/chart", {"type": "scatter", "x": s["x"], "y": s["y"], "source": src}
        )
        st.plotly_chart(charts.chart_figure(chart), use_container_width=True, key="rel_scatter")
    if rel["numeric_categorical"]:
        theme.section(
            "Categories that explain numeric columns",
            "eta² = share of the numeric column's variation explained by the category",
        )
        st.dataframe(pd.DataFrame(rel["numeric_categorical"]), hide_index=True, use_container_width=True)
    if rel["categorical_pairs"]:
        theme.section("Associated category pairs", "Cramér's V from 0 (independent) to 1 (perfectly associated)")
        st.dataframe(pd.DataFrame(rel["categorical_pairs"]), hide_index=True, use_container_width=True)
    if not (rel["scatter_suggestions"] or rel["numeric_categorical"] or rel["categorical_pairs"]):
        theme.empty_state("🧩", "No relationships to show", "The dataset needs more numeric or categorical columns.")

with tabs[4]:
    theme.section("Automatic findings", "Every statement is derived from a computed number; nothing is guessed.")
    for n in eda["narrative"]:
        theme.card(theme.esc(n["text"]), "warning" if n["level"] == "warning" else "info")
    client, path = state.client(), f"{api}/report/eda.xlsx"
    st.download_button("⬇ Download EDA results (Excel)", data=lambda: client.download(path, source=src)[0], file_name="eda-results.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")  # fmt: skip
