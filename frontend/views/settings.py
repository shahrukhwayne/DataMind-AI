import pandas as pd
import streamlit as st

from components import state, theme

state.page("Account & system", "Your account, server status and AI configuration.", "⚙️", needs_dataset=False)
c = state.client()
user = state.must(c.me)
health = state.must(c.health)
ai = state.must(c.get, "/api/v1/ai/status")
theme.kpi_row([
    {"label": "Signed in as", "value": user["email"]}, {"label": "Role", "value": user["role"]},
    {"label": "Backend", "value": health["status"].upper(), "sub": f"v{health['version']} · {health['environment']}"},
    {"label": "Database", "value": health.get("dialect", "—"), "sub": health["database"]},
])  # fmt: skip
theme.section("AI configuration")
if ai["mode"] == "ai":
    st.success(
        f"AI mode: {ai['provider']} ({ai['model']}). Sample values sent to the provider: {'yes' if ai['sends_sample_values'] else 'no'}."
    )
else:
    st.warning(
        "Basic mode: no API key configured. Set ANTHROPIC_API_KEY or GROQ_API_KEY in the server environment (never in the browser)."
    )
st.caption(f"SQL limits: {ai['sql_max_rows']:,} rows, {ai['sql_timeout_seconds']:g}s timeout.")
if user["role"] == "admin":
    theme.section("Users (admin)")
    users = state.must(c.get, "/api/v1/admin/users")
    st.dataframe(
        pd.DataFrame(users)[["email", "role", "is_active", "created_at"]], hide_index=True, use_container_width=True
    )
    target = st.selectbox(
        "Deactivate user",
        [u["id"] for u in users if u["id"] != user["id"]],
        format_func=lambda i: next(u["email"] for u in users if u["id"] == i),
        index=None,
    )
    if target and st.button("Deactivate"):
        state.attempt(c.post, f"/api/v1/admin/users/{target}/deactivate")
        st.rerun()
