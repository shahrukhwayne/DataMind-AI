"""Renders every Streamlit view against a real backend (threaded uvicorn) with real data."""

import socket
import threading
import time
from pathlib import Path

import pytest
import streamlit as st
import uvicorn
from streamlit.testing.v1 import AppTest

from api_client import ApiClient
from app.config import Settings
from app.main import create_app
from tests.conftest import FakeLLM

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ROOT / "frontend" / "views"
SALES = (ROOT / "sample_data" / "sales_sample.csv").read_bytes()


def start(settings, llm=None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings, llm=llm), host="127.0.0.1", port=port, log_level="warning")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    assert server.started
    return server, t, f"http://127.0.0.1:{port}"


@pytest.fixture
def env(tmp_path, monkeypatch):
    server, t, url = start(Settings(_env_file=None, data_dir=tmp_path / "d", log_level="WARNING"))
    monkeypatch.setenv("API_BASE_URL", url)
    st.cache_data.clear()
    api = ApiClient(url)
    api.register("demo@example.com", "correct horse battery")
    token = api.login("demo@example.com", "correct horse battery")["access_token"]
    authed = ApiClient(url, token=token)
    ds = authed.upload("sales.csv", SALES)["dataset"]["id"]
    yield authed, ds, token
    server.should_exit = True
    t.join(timeout=5)


def view(name, token, ds=None, **state):
    at = AppTest.from_file(str(VIEWS / f"{name}.py"), default_timeout=60)
    at.session_state["token"] = token
    at.session_state["user"] = {"email": "demo@example.com", "role": "admin"}
    if ds:
        at.session_state["dataset_id"] = ds
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


@pytest.mark.parametrize(
    "name",
    ["overview", "datasets", "cleaning", "explore", "ai_chat", "sql_studio", "ml", "insights", "reports", "settings"],
)
def test_every_view_renders_without_errors(env, name):
    _, ds, token = env
    at = view(name, token, ds)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_views_require_sign_in(env):
    _, ds, _ = env
    at = AppTest.from_file(str(VIEWS / "overview.py"), default_timeout=30).run()
    assert not at.exception and any("sign in" in w.value.lower() for w in at.warning)


def test_empty_state_without_datasets(tmp_path, monkeypatch):
    server, t, url = start(Settings(_env_file=None, data_dir=tmp_path / "d", log_level="WARNING"))
    monkeypatch.setenv("API_BASE_URL", url)
    api = ApiClient(url)
    api.register("a@example.com", "correct horse battery")
    token = api.login("a@example.com", "correct horse battery")["access_token"]
    at = view("overview", token)
    assert (
        not at.exception
        and "No datasets yet" in at.markdown[-1].value
        or any("No datasets yet" in m.value for m in at.markdown)
    )
    server.should_exit = True
    t.join(timeout=5)


def test_dashboard_shows_real_kpis_and_charts(env):
    _, ds, token = env
    at = view("overview", token, ds)
    html = " ".join(m.value for m in at.markdown)
    assert "Records" in html and "300" in html and "Sum Revenue" in html
    assert len(at.get("plotly_chart")) >= 3


def test_cleaning_preview_and_apply_flow(env):
    from tests.conftest import messy_csv

    api, _, token = env
    ds = api.upload("messy.csv", messy_csv())["dataset"]["id"]
    at = view("cleaning", token, ds)
    next(b for b in at.button if "recommended" in b.label).click().run()
    next(b for b in at.button if "Preview" in b.label).click().run()
    assert not at.exception and any("Before" in m.value for m in at.markdown)
    assert api.get_dataset(ds)["has_cleaned"] is False  # preview never changes anything
    next(b for b in at.button if "Apply cleaning" in b.label).click().run()
    assert not at.exception
    assert api.get_dataset(ds)["has_cleaned"] is True and api.get_dataset(ds)["row_count"] == 26  # original untouched


def test_chat_basic_mode_end_to_end(env):
    api, ds, token = env
    at = view("ai_chat", token, ds)
    assert any("Basic mode" in m.value for m in at.markdown)
    at.chat_input[0].set_value("what is the total revenue by region").run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(api.get(f"/api/v1/datasets/{ds}/conversations")) == 1
    assert any("Generated SQL" in e.label for e in at.expander)
    assert len(at.dataframe) >= 1


def test_sql_studio_run_and_rejection(env):
    _, ds, token = env
    at = view("sql_studio", token, ds)
    at.text_area[0].set_value("DROP TABLE data").run()
    next(b for b in at.button if "Run query" in b.label).click().run()
    assert not at.exception and any("Only SELECT" in e.value for e in at.error)
    at.text_area[0].set_value("SELECT region, COUNT(*) AS n FROM data GROUP BY region").run()
    next(b for b in at.button if "Run query" in b.label).click().run()
    assert not at.exception and len(at.dataframe) >= 2


def test_ml_and_insights_flows(env):
    api, ds, token = env
    at = view("ml", token, ds)
    next(b for b in at.button if b.key == "cl_go").click().run()
    assert (
        not at.exception
        and any("Silhouette" in m.label for m in at.metric)
        or any("Silhouette" in m.value for m in at.markdown)
    )
    at = view("insights", token, ds)
    next(b for b in at.button if "Generate insights" in b.label).click().run()
    assert not at.exception and any("Executive summary" in m.value for m in at.markdown)


def test_ai_mode_banner_and_hostile_html_is_escaped(tmp_path, monkeypatch):
    server, t, url = start(Settings(_env_file=None, data_dir=tmp_path / "d", log_level="WARNING"), llm=FakeLLM())
    monkeypatch.setenv("API_BASE_URL", url)
    st.cache_data.clear()
    api = ApiClient(url)
    api.register("x@example.com", "correct horse battery")
    authed = ApiClient(url, token=api.login("x@example.com", "correct horse battery")["access_token"])
    ds = authed.upload("<img src=x onerror=alert(1)>.csv", b"<script>alert(1)</script>,b\n1,2\n3,4\n")["dataset"]["id"]
    at = view("ai_chat", authed.token, ds)
    assert any("AI mode" in m.value for m in at.markdown)
    at = view("overview", authed.token, ds)
    assert not at.exception
    assert not any(
        "<script>" in m.value or "<img" in m.value for m in at.markdown if "unsafe" not in m.value and "dm-" in m.value
    )
    server.should_exit = True
    t.join(timeout=5)


def test_shell_login_register_and_navigation(tmp_path, monkeypatch):
    server, t, url = start(Settings(_env_file=None, data_dir=tmp_path / "d", log_level="WARNING"))
    monkeypatch.setenv("API_BASE_URL", url)
    st.cache_data.clear()
    home = str(ROOT / "frontend" / "Home.py")
    at = AppTest.from_file(home, default_timeout=60).run()
    assert not at.exception and len(at.tabs) == 2 and any("DataMind AI" in m.value for m in at.markdown)
    # wrong password
    at.text_input(key="login_email").set_value("nobody@example.com")
    at.text_input(key="login_password").set_value("wrongwrongwrong")
    at.button[0].click().run()
    assert any("Incorrect" in e.value for e in at.error)
    # register -> lands in the app shell with sidebar + navigation
    at.text_input(key="reg_email").set_value("new@example.com")
    at.text_input(key="reg_password").set_value("correct horse battery")
    at.button[1].click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["token"] and at.session_state["user"]["role"] == "admin"
    assert any("Sign out" in b.label for b in at.sidebar.button)
    assert any("No datasets yet" in m.value for m in at.markdown)  # default page = Dashboard, empty state
    next(b for b in at.sidebar.button if "Sign out" in b.label).click().run()
    assert not at.session_state["token"] if "token" in at.session_state else True
    server.should_exit = True
    t.join(timeout=5)
