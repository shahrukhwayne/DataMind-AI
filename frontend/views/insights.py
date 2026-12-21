import streamlit as st

from components import state, theme

ds = state.page(
    "Business insights",
    "Trends, anomalies, segments and recommendations: facts computed from data, then narrated.",
    "💡",
)
c = state.client()
src = state.effective_source(ds)
api = f"/api/v1/datasets/{ds['id']}/insights"
status = state.must(c.get, "/api/v1/ai/status")
cols = state.must(c.get_dataset, ds["id"])["columns"]

with st.expander("Options"):
    a, b = st.columns(2)
    nums = [x for x in cols if x["detected_type"] == "numeric"]
    measure = a.selectbox(
        "Measure",
        [None] + [x["name"] for x in nums],
        format_func=lambda k: "auto-detect" if k is None else next(x["original_name"] for x in nums if x["name"] == k),
        key="ins_measure",
    )
    use_ai = b.checkbox(
        "Let the AI narrate the facts",
        status["mode"] == "ai",
        disabled=status["mode"] != "ai",
        key="ins_ai",
        help="The AI only rephrases computed facts, must cite them, and unmatched numbers are flagged.",
    )
if st.button("Generate insights", type="primary"):
    with st.spinner("Computing facts and writing the summary…"):
        ok, res = state.attempt(c.post, api, {"source": src, "use_ai": use_ai, "measure": measure})
    if ok:
        st.session_state["insight"] = res
        st.rerun()

res = st.session_state.get("insight")
if not res or res.get("meta", {}).get("rows") is None:
    runs = state.must(c.get, api)
    if runs and not res:
        res = state.must(c.get, f"{api}/{runs[0]['run_id']}")
if not res:
    theme.empty_state(
        "💡", "No insights yet", "Click “Generate insights”. Works without an AI key; the AI only improves the wording."
    )
    st.stop()

gen = res["generator"]
st.markdown(
    theme.pill(
        "Rule-based narrative" if gen == "rules" else f"AI narrative · {gen.split(':')[1]}",
        "gray" if gen == "rules" else "good",
    ),
    unsafe_allow_html=True,
)
theme.card(f"<b>Executive summary</b><br>{theme.esc(res['executive_summary'])}", "info")
for w in res["warnings"]:
    st.caption(f"⚠️ {w}")

left, right = st.columns(2)
with left:
    theme.section("Recommendations", "Things to investigate or test, not proven causes")
    for r in res["recommendations"] or []:
        theme.card(
            theme.pill(r["priority"], {"high": "bad", "medium": "warn", "low": "good"}.get(r["priority"], ""))
            + " "
            + theme.esc(r["text"])
            + f"<br><span style='color:#6B7280;font-size:.78rem'>evidence: {theme.esc(', '.join(r['fact_ids']))}</span>",
            r["priority"],
        )
    if not res["recommendations"]:
        st.caption("No recommendations: nothing in the data calls for action.")
with right:
    theme.section("Insights")
    for i in res["insights"]:
        theme.card(
            theme.esc(i["text"])
            + f"<br><span style='color:#6B7280;font-size:.78rem'>{theme.esc(', '.join(i['fact_ids']))}</span>",
            i.get("severity", "info"),
        )
with st.expander(f"Supporting facts ({len(res['facts'])}): every figure above comes from these"):
    for f in res["facts"]:
        st.markdown(f"**{f['id']}** · _{f['type']}_ · {f['text']}")
if res.get("run_id"):
    client, path = state.client(), f"{api}/{res['run_id']}/export.md"
    st.download_button(
        "⬇ Download as Markdown", data=lambda: client.download(path)[0], file_name="insights.md", mime="text/markdown"
    )
