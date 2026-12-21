"""Renders an analyst answer (explanation, warnings, SQL, table, chart)."""

import pandas as pd
import streamlit as st

from components import charts


def render_answer(a: dict, key: str, show_sql: bool = True) -> None:
    if a.get("explanation"):
        st.markdown(a["explanation"])
    if a.get("error"):
        st.error(a["error"])
        for att in a.get("attempts", [])[:-1]:
            st.caption(f"Earlier attempt failed: {att['error']}")
    for w in a.get("warnings", []):
        st.caption(f"⚠️ {w}")
    if show_sql and a.get("sql"):
        with st.expander("Generated SQL (validated, read-only)"):
            st.code(a["sql"], language="sql")
            who = {
                "ai": f"written by AI ({a.get('provider')})",
                "rule": "built by the basic-mode rules",
                "manual": "typed by you",
            }.get(a["mode"], a["mode"])
            st.caption(
                f"Query {who}; checked by the SQL safety gate and run on a read-only connection · {a.get('duration_ms', 0)} ms"
            )
    if a.get("rows") and a.get("columns"):
        df = pd.DataFrame(a["rows"], columns=a["columns"])
        st.dataframe(df, use_container_width=True, hide_index=True)
        fig = charts.result_figure(a["columns"], a["rows"], a.get("chart"))
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True, key=f"ans_chart_{key}")
        if a.get("truncated"):
            st.caption("Only the first rows are shown (row limit).")
