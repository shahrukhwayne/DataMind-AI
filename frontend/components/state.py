"""Session state, authentication guard and shared page scaffolding."""

import streamlit as st

from api_client import ApiClient, ApiError
from components import theme

SOURCE_LABELS = {"auto": "Auto (cleaned if available)", "original": "Original data", "cleaned": "Cleaned data"}


def token() -> str | None:
    return st.session_state.get("token")


def client() -> ApiClient:
    """A client bound to THIS session's token (never shared across users)."""
    return ApiClient(token=token())


def sign_in(token_value: str, user: dict) -> None:
    st.session_state["token"] = token_value
    st.session_state["user"] = user


def sign_out() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]


def attempt(fn, *args, **kwargs):
    """Call the API. Returns (ok, value). Shows a friendly error; an expired session signs the user out."""
    try:
        return True, fn(*args, **kwargs)
    except ApiError as exc:
        if exc.is_auth_error and token():
            sign_out()
            st.session_state["flash"] = "Your session expired. Please sign in again."
            st.rerun()
        st.error(exc.message)
        return False, None


def must(fn, *args, **kwargs):
    """Like ``attempt`` but halts the page when the call fails."""
    ok, value = attempt(fn, *args, **kwargs)
    if not ok:
        st.stop()
    return value


def consume_pending() -> None:
    """Apply a dataset switch requested earlier in the run (widgets cannot be changed after they render)."""
    pending = st.session_state.pop("_select_dataset", None)
    if pending:
        st.session_state["dataset_id"] = pending


def select_dataset(dataset_id: str) -> None:
    st.session_state["_select_dataset"] = dataset_id


def source() -> str:
    return st.session_state.get("source", "auto")


def effective_source(ds: dict) -> str:
    s = source()
    return "auto" if s == "cleaned" and not ds.get("has_cleaned") else s


def page(title: str, subtitle: str = "", icon: str = "", needs_dataset: bool = True) -> dict | None:
    """Common page start: CSS, auth guard, header, and (optionally) the active dataset."""
    theme.inject_css()
    if not token():
        st.warning("Please sign in to continue.")
        st.stop()
    consume_pending()
    theme.page_header(title, subtitle, icon)
    if not needs_dataset:
        return None
    datasets = must(client().list_datasets)
    if not datasets:
        theme.empty_state("📂", "No datasets yet", "Upload a CSV or Excel file on the Datasets page to get started.")
        st.stop()
    ids = [d["id"] for d in datasets]
    if st.session_state.get("dataset_id") not in ids:
        st.session_state["dataset_id"] = ids[0]
    ds = next(d for d in datasets if d["id"] == st.session_state["dataset_id"])
    badge = theme.pill(ds["name"]) + theme.pill(SOURCE_LABELS[effective_source(ds)], "gray")
    if ds.get("has_cleaned"):
        badge += theme.pill("cleaned version available", "good")
    st.markdown(badge, unsafe_allow_html=True)
    return ds


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"  # pragma: no cover


@st.cache_data(ttl=300, show_spinner="Analysing…")
def cached_get(token: str, path: str, params_json: str, version: str) -> dict:
    """Cached GET. EVERY parameter is part of the cache key: never prefix one with an underscore, because
    Streamlit then leaves it out of the key and users could be served each other's results.
    (tests/frontend/test_cache_safety.py enforces this.)"""
    import json

    return ApiClient(token=token).get(path, **json.loads(params_json))


def cached(path: str, version: str, **params):
    """``cached_get`` bound to this session's token; stops the page on error."""
    import json

    return must(lambda: cached_get(token() or "", path, json.dumps(params, sort_keys=True), version))
