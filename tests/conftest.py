"""Shared fixtures and file builders."""

import io
import os
import uuid
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture(scope="session")
def pg_server(tmp_path_factory):
    """A real PostgreSQL (embedded via ``pgserver``) when TEST_POSTGRES=1; otherwise None (SQLite is used)."""
    if not os.getenv("TEST_POSTGRES"):
        yield None
        return
    import pgserver

    server = pgserver.get_server(tmp_path_factory.mktemp("pg"), cleanup_mode="stop")
    yield server
    server.cleanup()


def _pg_database(server, request) -> str:
    """Create a fresh database for one test and return its SQLAlchemy URL."""
    import psycopg
    from sqlalchemy.engine import make_url

    base = make_url(server.get_uri().replace("postgresql://", "postgresql+psycopg://", 1))
    name = f"t_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(server.get_uri(), autocommit=True) as conn:
        conn.execute(f"CREATE DATABASE {name}")

    def drop():
        with psycopg.connect(server.get_uri(), autocommit=True) as conn:
            conn.execute(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)")

    request.addfinalizer(drop)
    return base.set(database=name).render_as_string(hide_password=False)


@pytest.fixture
def make_settings(tmp_path: Path, pg_server, request):
    def _make(**overrides) -> Settings:
        if pg_server is not None and "metadata_db_url" not in overrides:
            url = _pg_database(pg_server, request)
            overrides = {"metadata_db_url": url, "analytics_db_url": url, **overrides}
        return Settings(_env_file=None, data_dir=tmp_path / "data", log_level="WARNING", **overrides)

    return _make


@pytest.fixture
def settings(make_settings) -> Settings:
    return make_settings()


PASSWORD = "correct horse battery"


def register_and_login(client: TestClient, email: str = "owner@example.com", password: str = PASSWORD) -> dict:
    """Create the account (if new), sign in, and set the bearer token as a default header."""
    client.post("/api/v1/auth/register", json={"email": email, "password": password})
    body = client.post("/api/v1/auth/login", json={"email": email, "password": password}).json()
    client.headers["Authorization"] = f"Bearer {body['access_token']}"
    return body


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def anon_client(app):
    # raise_server_exceptions=False: behave like a real server and return the 500 JSON envelope.
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def client(anon_client):
    """A client signed in as the first (admin) user."""
    register_and_login(anon_client)
    return anon_client


@pytest.fixture
def other_client(app, client):
    """A second, independent user on the same app (for isolation tests)."""
    c = TestClient(app, raise_server_exceptions=False)  # no lifespan: the app is already running
    register_and_login(c, "other@example.com")
    return c


def csv_bytes(text: str, encoding: str = "utf-8") -> bytes:
    return text.encode(encoding)


def xlsx_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    return buf.getvalue()


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


SALES_CSV = (
    "Order ID,Customer,Amount,Order Date,Paid,Zip\n"
    "1,Alice,10.50,2024-01-05,yes,01234\n"
    "2,Bob,,2024-02-10,no,02345\n"
    "3,Alice,7,2024-03-15,yes,03456\n"
    "4,Carol,22.25,2024-03-20,yes,04567\n"
)


@pytest.fixture
def sales_csv() -> bytes:
    return csv_bytes(SALES_CSV)


def messy_csv() -> bytes:
    """A deliberately dirty dataset: duplicates, placeholders, mixed case, text numbers, an outlier."""
    rows = ["id,name,city,age,spend,signup,active,notes"]
    cities = ["Paris", "paris", "PARIS ", "Lyon", "Lyon", "Nice"]
    for i in range(1, 25):
        city = cities[i % len(cities)]
        age = "" if i == 3 else ("abc" if i == 7 else str(25 + i))
        spend = '"$1,000,000"' if i == 10 else f"{50 + i * 3}"
        signup = "" if i == 6 else f"2023-{(i % 12) + 1:02d}-15"
        notes = ["ok", "N/A", "?", "unknown"][i % 4]
        rows.append(f"{i}, Name{i} ,{city},{age},{spend},{signup},{'yes' if i % 3 else 'no'},{notes}")
    rows.append(rows[2])  # exact duplicate of row id=1 ... and one more
    rows.append(rows[5])
    return "\n".join(rows).encode()


class FakeLLM:
    """A scripted LLM: returns queued replies (or raises queued exceptions) and records every call."""

    provider = "fake"
    model = "fake-1"

    def __init__(self, replies=()):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def complete(self, system, messages, *, max_tokens=None, temperature=0.0):
        self.calls.append({"system": system, "messages": list(messages), "max_tokens": max_tokens})
        reply = self.replies.pop(0) if self.replies else "CANNOT_ANSWER: no scripted reply"
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def make_ai_client(make_settings):
    """Factory: ``client, llm = make_ai_client([...replies...], **settings_overrides)``."""
    opened: list[TestClient] = []

    def _make(replies=(), **overrides):
        llm = FakeLLM(replies)
        c = TestClient(create_app(make_settings(**overrides), llm=llm), raise_server_exceptions=False)
        c.__enter__()
        opened.append(c)
        register_and_login(c)
        return c, llm

    yield _make
    for c in opened:
        c.__exit__(None, None, None)
