"""DataMind AI: application shell (sign-in, sidebar, navigation).

Run with:  streamlit run frontend/Home.py
"""

import streamlit as st

st.set_page_config(page_title="DataMind AI", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

from api_client import ApiClient, ApiError  # noqa: E402
from components import state, theme  # noqa: E402


def auth_screen() -> None:
    theme.inject_css()
    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.markdown(
            '<div class="dm-brand" style="font-size:1.6rem;justify-content:center;margin-top:3rem"><span class="logo">🧠</span> DataMind AI</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p style="text-align:center;color:#6B7280">Upload data, clean it, explore it, ask questions in plain English.</p>',
            unsafe_allow_html=True,
        )
        if flash := st.session_state.pop("flash", None):
            st.info(flash)
        client = ApiClient()
        try:
            client.health()
        except ApiError as exc:
            st.error(exc.message)
            st.code("uvicorn app.main:app --app-dir backend --reload", language="bash")
            return
        login_tab, register_tab = st.tabs(["Sign in", "Create account"])
        with login_tab, st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            if st.form_submit_button("Sign in", type="primary", use_container_width=True):
                try:
                    body = client.login(email, password)
                except ApiError as exc:
                    st.error(exc.message)
                else:
                    state.sign_in(body["access_token"], body["user"])
                    st.rerun()
        with register_tab, st.form("register_form"):
            email = st.text_input("Email", key="reg_email")
            password = st.text_input("Password (min. 8 characters)", type="password", key="reg_password")
            if st.form_submit_button("Create account", type="primary", use_container_width=True):
                try:
                    client.register(email, password)
                    body = client.login(email, password)
                except ApiError as exc:
                    st.error(exc.message)
                else:
                    state.sign_in(body["access_token"], body["user"])
                    st.rerun()


def sidebar() -> None:
    client = state.client()
    with st.sidebar:
        st.markdown('<div class="dm-brand"><span class="logo">🧠</span> DataMind AI</div>', unsafe_allow_html=True)
    ok, datasets = state.attempt(client.list_datasets)
    datasets = datasets or []
    state.consume_pending()
    with st.sidebar:
        st.divider()
        if datasets:
            ids = [d["id"] for d in datasets]
            if st.session_state.get("dataset_id") not in ids:
                st.session_state["dataset_id"] = ids[0]
            st.selectbox(
                "Active dataset",
                ids,
                format_func=lambda i: next(d["name"] for d in datasets if d["id"] == i),
                key="dataset_id",
            )
            ds = next(d for d in datasets if d["id"] == st.session_state["dataset_id"])
            options = ["auto", "original"] + (["cleaned"] if ds.get("has_cleaned") else [])
            if st.session_state.get("source") not in options:
                st.session_state["source"] = "auto"
            st.radio(
                "Data version",
                options,
                format_func=state.SOURCE_LABELS.get,
                key="source",
                help="Analysis pages use this version. The original upload is never modified.",
            )
        else:
            st.caption("No datasets yet. Upload one to begin.")
        st.divider()
        user = st.session_state.get("user", {})
        st.markdown(f"**{theme.esc(user.get('email', ''))}**", unsafe_allow_html=True)
        st.markdown(theme.pill(user.get("role", "user"), "gray"), unsafe_allow_html=True)
        if st.button("Sign out", use_container_width=True):
            state.sign_out()
            st.rerun()


if not state.token():
    auth_screen()
    st.stop()

theme.inject_css()
navigation = st.navigation(
    {
        "Workspace": [
            st.Page("views/overview.py", title="Dashboard", icon=":material/dashboard:", default=True),
            st.Page("views/datasets.py", title="Datasets", icon=":material/folder_open:"),
        ],
        "Prepare & explore": [
            st.Page("views/cleaning.py", title="Data cleaning", icon=":material/cleaning_services:"),
            st.Page("views/explore.py", title="Exploration (EDA)", icon=":material/query_stats:"),
        ],
        "Intelligence": [
            st.Page("views/ai_chat.py", title="AI analyst", icon=":material/smart_toy:"),
            st.Page("views/sql_studio.py", title="SQL studio", icon=":material/terminal:"),
            st.Page("views/ml.py", title="Machine learning", icon=":material/model_training:"),
            st.Page("views/insights.py", title="Business insights", icon=":material/insights:"),
        ],
        "Output": [
            st.Page("views/reports.py", title="Reports & exports", icon=":material/description:"),
            st.Page("views/settings.py", title="Account & system", icon=":material/settings:"),
        ],
    }
)
sidebar()
navigation.run()
