import streamlit as st

from components import state, theme

ds = state.page(
    "AI analyst", "Ask questions about your data in plain English. Get evidence-based answers in a natural conversation.", "🤖"
)
c = state.client()
did = ds["id"]
src = state.effective_source(ds)
api = f"/api/v1/datasets/{did}"

status = state.must(c.get, "/api/v1/ai/status")
if status["mode"] == "ai":
    st.markdown(theme.pill(f"AI mode · {status['provider']} · {status['model']}", "good"), unsafe_allow_html=True)
    if status["sends_sample_values"]:
        st.caption(
            "Column names, types and (if enabled) a few example values are sent to the AI provider. Your full dataset stays on the server; only limited query results are sent back to the provider to write and explain the analysis."
        )
else:
    st.markdown(theme.pill("Basic mode · no AI key configured", "warn"), unsafe_allow_html=True)
    st.info(
        "Basic mode answers common questions (totals, averages, top-N, trends, distributions, correlations) with built-in rules. Set ANTHROPIC_API_KEY or GROQ_API_KEY on the server for free-form questions."
    )

convs = state.must(c.get, f"{api}/conversations")
labels = {"": "➕ New conversation", **{x["id"]: x["title"] for x in convs}}
key = f"conv_{did}"
if (
    pending_conv := st.session_state.pop(f"_pending_{key}", None)
) is not None:  # widget keys cannot be set after render
    st.session_state[key] = pending_conv
if st.session_state.get(key) not in labels:
    st.session_state[key] = ""
top = st.columns([3, 1])
conv_id = top[0].selectbox("Conversation", list(labels), format_func=labels.get, key=key, label_visibility="collapsed")
if conv_id and top[1].button("🗑 Delete", use_container_width=True):
    state.attempt(c.delete, f"/api/v1/conversations/{conv_id}")
    st.session_state[f"_pending_{key}"] = ""
    st.rerun()

messages = state.must(c.get, f"/api/v1/conversations/{conv_id}")["messages"] if conv_id else []
for i, m in enumerate(messages):
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.markdown(m["content"])
        else:
            payload = m["payload"] or {"explanation": m["content"], "mode": "rule"}
            if payload.get("explanation"):
                st.markdown(payload["explanation"])
            if payload.get("error"):
                st.error(payload["error"])
            for warning in payload.get("warnings", []):
                st.caption(f"⚠️ {warning}")

pending = st.session_state.pop("chat_prefill", None)
if not messages:
    theme.empty_state("💬", "Ask your first question", "Try one of these:")
    meta = state.must(c.get_dataset, did)["columns"]
    num = next((x for x in meta if x["detected_type"] == "numeric" and "id" not in x["name"].split("_")), None)
    cat = next((x for x in meta if x["detected_type"] == "categorical"), None)
    date_col = next((x for x in meta if x["detected_type"] == "datetime"), None)
    ideas = ["How many rows are there?", "Describe the dataset", "Which columns have missing values?"]
    if num and cat:
        ideas += [
            f"What is the total {num['original_name']} by {cat['original_name']}?",
            f"Top 5 {cat['original_name']} by {num['original_name']}",
        ]
    if num and date_col:
        ideas.append(f"Monthly {num['original_name']} trend")
    cols = st.columns(2)
    for i, idea in enumerate(ideas):
        if cols[i % 2].button(idea, key=f"idea_{i}", use_container_width=True):
            st.session_state["chat_prefill"] = idea
            st.rerun()

prompt = st.chat_input("Ask about your data…") or pending
if prompt:
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"), st.spinner("Analysing…"):
        ok, res = state.attempt(
            c.post, f"{api}/chat", {"message": prompt, "conversation_id": conv_id or None, "source": src}
        )
    if ok:
        st.session_state[f"_pending_{key}"] = res["conversation_id"]
        st.rerun()
