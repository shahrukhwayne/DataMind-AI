"""Database engines and sessions.

Two logically separate databases are used:

* **metadata**  - application state (users, datasets, history, ...).
* **analytics** - one table per uploaded dataset (``ds_*``) and per cleaned version (``dc_*``).

SQLite (default, zero setup) and PostgreSQL are supported. Generated SQL only ever runs through
``readonly_engine``: a read-only SQLite handle, or a READ ONLY PostgreSQL transaction / role.
"""

import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings

logger = logging.getLogger(__name__)


def _make_engine(url: str | URL) -> Engine:
    parsed = make_url(url) if isinstance(url, str) else url
    kwargs: dict = {"pool_pre_ping": True}
    is_sqlite = parsed.get_backend_name() == "sqlite"
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(parsed, **kwargs)
    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn, _record):  # pragma: no cover - trivial
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return engine


def safe_url(url: str | URL) -> str:
    """URL with the password masked, safe for logs and status pages."""
    return (
        make_url(url).render_as_string(hide_password=True)
        if isinstance(url, str)
        else url.render_as_string(hide_password=True)
    )


class Database:
    """Holds the engines for the lifetime of the application."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.metadata_engine = _make_engine(settings.resolved_metadata_db_url)
        self.analytics_engine = _make_engine(settings.resolved_analytics_db_url)
        self._session_factory = sessionmaker(self.metadata_engine, expire_on_commit=False)
        self._readonly: Engine | None = None
        self._lock = threading.Lock()

    @property
    def dialect(self) -> str:
        """``sqlite`` or ``postgresql`` (the analytics database)."""
        return self.analytics_engine.dialect.name

    @property
    def readonly_engine(self) -> Engine:
        with self._lock:
            if self._readonly is None:
                self._readonly = self._build_readonly()
            return self._readonly

    def _build_readonly(self) -> Engine:
        if self._settings.analytics_readonly_db_url:
            return _make_engine(self._settings.analytics_readonly_db_url)
        url = self.analytics_engine.url
        if url.get_backend_name() == "sqlite":
            # Touch the file so it exists, then reopen it read-only at the SQLite level.
            with self.analytics_engine.connect():
                pass
            path = url.database
            ro = URL.create("sqlite", database=f"file:{path}?mode=ro", query={"uri": "true"})
            engine = _make_engine(ro)

            # "checkout" (not "connect"): re-asserted every time a pooled connection is handed out, so a
            # statement that flipped the flag can never leak into the next query. mode=ro is the real lock.
            @event.listens_for(engine, "checkout")
            def _query_only(dbapi_conn, _record, _proxy):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA query_only=ON")
                cur.close()

            return engine
        return _make_engine(url)  # PostgreSQL: the executor wraps queries in a READ ONLY transaction

    @contextmanager
    def session(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dispose(self) -> None:
        self.metadata_engine.dispose()
        self.analytics_engine.dispose()
        if self._readonly is not None:
            self._readonly.dispose()
