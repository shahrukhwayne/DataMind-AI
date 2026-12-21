"""Execute validated SQL on a read-only connection with a timeout and a row cap (layers 2 and 3)."""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from app.core.exceptions import QueryExecutionError
from app.db.session import Database
from app.services.datastore import json_safe

logger = logging.getLogger(__name__)
PROGRESS_STEPS = 10_000  # SQLite VM instructions between timeout checks


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    duration_ms: int
    row_count: int = field(init=False)

    def __post_init__(self) -> None:
        self.row_count = len(self.rows)


def _friendly(exc: DBAPIError) -> str:
    text = str(getattr(exc, "orig", exc)).splitlines()[0][:200]
    return f"The query failed: {text}"


class SqlExecutor:
    def __init__(self, db: Database, max_rows: int, timeout_seconds: float) -> None:
        self.db = db
        self.max_rows = max_rows
        self.timeout = timeout_seconds

    def run(self, sql: str) -> QueryResult:
        engine = self.db.readonly_engine
        dialect = engine.dialect.name
        started = time.perf_counter()
        try:
            with engine.connect() as conn:
                if dialect == "sqlite":
                    raw = conn.connection.driver_connection
                    deadline = time.monotonic() + self.timeout
                    raw.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, PROGRESS_STEPS)
                    try:
                        result = conn.exec_driver_sql(sql)
                        fetched = result.fetchmany(self.max_rows + 1)
                    finally:
                        raw.set_progress_handler(None, 0)
                else:  # PostgreSQL: read-only transaction + server-side timeout
                    conn.exec_driver_sql("SET TRANSACTION READ ONLY")
                    conn.exec_driver_sql(f"SET LOCAL statement_timeout = {int(self.timeout * 1000)}")
                    result = conn.exec_driver_sql(sql.replace("%", "%%"))
                    fetched = result.fetchmany(self.max_rows + 1)
                    conn.rollback()
                columns = list(result.keys())
        except SQLAlchemyError as exc:
            if not isinstance(exc, DBAPIError):  # e.g. a statement that does not return rows
                raise QueryExecutionError("The statement did not return any rows or columns.") from exc
            message = str(getattr(exc, "orig", exc)).lower()
            if "interrupted" in message or "statement timeout" in message or "canceling statement" in message:
                raise QueryExecutionError(
                    f"The query took longer than {self.timeout:g} seconds and was stopped."
                ) from exc
            logger.info("Query failed: %s", message[:200])
            raise QueryExecutionError(_friendly(exc)) from exc
        truncated = len(fetched) > self.max_rows
        rows = [[json_safe(v) for v in row] for row in fetched[: self.max_rows]]
        return QueryResult(columns, rows, truncated, int((time.perf_counter() - started) * 1000))
