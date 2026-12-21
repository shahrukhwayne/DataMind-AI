import pandas as pd
import streamlit as st

from components import state, theme
from components.answer import render_answer

ds = state.page(
    "SQL studio", "Natural language → SQL, or write your own. Queries are validated and run read-only.", "🧪"
)
c = state.client()
api = f"/api/v1/datasets/{ds['id']}"
src = state.effective_source(ds)
st.caption(
    "Safety: one SELECT only · only the table `data` · no writes, PRAGMA/ATTACH or system functions · row limit and timeout enforced · executed on a read-only connection."
)
ask_tab, edit_tab, hist_tab = st.tabs(["Ask in plain English", "SQL editor", "History"])

with ask_tab:
    q = st.text_input(
        "Your question", placeholder="e.g. total revenue by region, top 5 products by units", key="studio_q"
    )
    if st.button("Generate & run", type="primary", disabled=len(q.strip()) < 2):
        with st.spinner("Working…"):
            ok, ans = state.attempt(c.post, f"{api}/sql/ask", {"question": q, "source": src, "explain": True})
        st.session_state["studio_answer"] = ans if ok else None
    ans = st.session_state.get("studio_answer")
    if ans:
        render_answer(ans, "studio")
        if ans.get("sql") and st.button("Edit this query in the SQL editor"):
            st.session_state["editor_sql"] = ans["sql"]
            st.toast("Copied to the SQL editor tab.")

with edit_tab:
    schema = state.must(c.get, f"{api}/sql/schema", source=src)
    left, right = st.columns([3, 1])
    with right:
        st.markdown("**Table `data`**")
        st.caption(f"{schema['rows']:,} rows · {schema['source']} version")
        st.dataframe(
            pd.DataFrame(schema["columns"])[["name", "type"]], hide_index=True, use_container_width=True, height=320
        )
    with left:
        sql = st.text_area(
            "SQL", value=st.session_state.get("editor_sql", "SELECT * FROM data LIMIT 10"), height=180, key="editor_sql"
        )
        if st.button("▶ Run query", type="primary"):
            with st.spinner("Running…"):
                ok, ans = state.attempt(c.post, f"{api}/sql/run", {"sql": sql, "source": src})
            st.session_state["editor_answer"] = ans if ok else None
        if st.session_state.get("editor_answer"):
            render_answer(st.session_state["editor_answer"], "editor")

with hist_tab:
    hist = state.must(c.get, f"{api}/sql/history", limit=100)
    if not hist:
        theme.empty_state("🕘", "No queries yet", "Questions and SQL you run appear here, including rejected ones.")
    else:
        df = pd.DataFrame(hist)[
            ["created_at", "mode", "status", "question", "sql", "row_count", "duration_ms", "error"]
        ]
        df["created_at"] = df["created_at"].str[:19].str.replace("T", " ")
        st.dataframe(df, hide_index=True, use_container_width=True)
