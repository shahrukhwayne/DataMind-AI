"""PostgreSQL-specific behaviour. Runs only with TEST_POSTGRES=1 (uses an embedded real PostgreSQL)."""

import os
from decimal import Decimal

import pytest
import sqlalchemy as sa

from app.core.exceptions import QueryExecutionError, SqlRejectedError
from app.db.session import Database, safe_url
from app.services.datastore import json_safe
from app.services.sql_executor import SqlExecutor
from app.services.sql_validator import validate_sql

REAL = "ds_abcdef123456"


def test_json_safe_converts_decimals_without_needing_postgres():
    assert json_safe(Decimal("6.0266666666666667")) == pytest.approx(6.0266666666666667)
    assert json_safe(Decimal("12")) == 12 and isinstance(json_safe(Decimal("12")), int)
    assert json_safe(Decimal("1E+3")) == 1000.0 or json_safe(Decimal("1E+3")) == 1000


def test_safe_url_masks_passwords():
    assert "hunter2" not in safe_url("postgresql+psycopg://user:hunter2@db:5432/app")
    assert safe_url("postgresql+psycopg://user:hunter2@db:5432/app").startswith("postgresql+psycopg://user:***@")


pg = pytest.mark.skipif(not os.getenv("TEST_POSTGRES"), reason="set TEST_POSTGRES=1 to run PostgreSQL tests")


@pytest.fixture
def db(make_settings):
    settings = make_settings()
    settings.ensure_directories()
    database = Database(settings)
    with database.analytics_engine.begin() as conn:
        conn.execute(sa.text(f'CREATE TABLE "{REAL}" (region TEXT, units INTEGER, d TIMESTAMP)'))
        conn.execute(
            sa.text(
                f"INSERT INTO \"{REAL}\" VALUES ('North', 1, '2024-01-05'), ('South', 2, '2024-02-10'), ('North', 3, '2024-02-20')"
            )
        )
    yield database
    database.dispose()


def run(db, sql, rows=1000, timeout=5.0):
    v = validate_sql(sql, real_table=REAL, dialect="postgres", max_rows=rows)
    return SqlExecutor(db, rows, timeout).run(v.sql)


@pg
class TestPostgresExecutor:
    def test_dialect_detected(self, db):
        assert db.dialect == "postgresql"

    def test_query_runs_and_decimals_become_numbers(self, db):
        r = run(db, "SELECT region, AVG(units) AS a, SUM(units) AS s FROM data GROUP BY region ORDER BY region")
        assert r.rows[0][0] == "North" and r.rows[0][1] == pytest.approx(2.0) and isinstance(r.rows[0][1], int | float)
        assert all(isinstance(v, int | float) for row in r.rows for v in row[1:])

    def test_percent_signs_survive(self, db):
        assert run(db, "SELECT units % 2 AS odd FROM data ORDER BY units").rows == [[1], [0], [1]]
        assert run(db, "SELECT COUNT(*) FROM data WHERE region LIKE '%orth%'").rows == [[2]]

    def test_dates_and_postgres_functions(self, db):
        r = run(db, "SELECT to_char(d, 'YYYY-MM') AS m, COUNT(*) FROM data GROUP BY 1 ORDER BY 1")
        assert r.rows == [["2024-01", 1], ["2024-02", 2]]
        assert run(db, "SELECT date_trunc('month', d) FROM data LIMIT 1").rows[0][0].startswith("2024-01-01")

    def test_writes_fail_inside_the_read_only_transaction_even_if_validation_were_bypassed(self, db):
        ex = SqlExecutor(db, 10, 5)
        for sql in [
            f'DELETE FROM "{REAL}"',
            f'DROP TABLE "{REAL}"',
            f"INSERT INTO \"{REAL}\" VALUES ('x', 9, NULL)",
            f'UPDATE "{REAL}" SET units = 0',
            "CREATE TABLE evil (a INT)",
        ]:
            with pytest.raises(QueryExecutionError, match="read-only"):
                ex.run(sql)
        assert run(db, "SELECT COUNT(*) FROM data").rows == [[3]]

    def test_statement_timeout(self, db):
        with pytest.raises(QueryExecutionError, match="longer than"):
            SqlExecutor(db, 10, 0.5).run("SELECT pg_sleep(10)")
        assert run(db, "SELECT COUNT(*) FROM data").rows == [[3]]  # connection is healthy afterwards

    def test_errors_roll_back_cleanly(self, db):
        with pytest.raises(QueryExecutionError, match="does not exist"):
            run(db, "SELECT nope FROM data")
        assert run(db, "SELECT 1").rows == [[1]]

    def test_validator_still_blocks_pg_specific_attacks(self, db):
        for sql in ["SELECT pg_sleep(5)", "SELECT pg_read_file('/etc/passwd')", "SELECT * FROM pg_user", "SELECT * FROM information_schema.tables",
                    "SELECT current_user", "SELECT version()", "SELECT * FROM public.data", "COPY data TO '/tmp/x'"]:  # fmt: skip
            with pytest.raises(SqlRejectedError):
                validate_sql(sql, real_table=REAL, dialect="postgres", max_rows=10)

    def test_dedicated_read_only_role(self, make_settings):
        """The recommended production hardening: a role that can only SELECT (ANALYTICS_READONLY_DB_URL)."""
        import psycopg
        from sqlalchemy.engine import make_url

        settings = make_settings()
        settings.ensure_directories()
        admin = Database(settings)
        with admin.analytics_engine.begin() as conn:
            conn.execute(sa.text(f'CREATE TABLE "{REAL}" (region TEXT, units INTEGER)'))
            conn.execute(sa.text(f"INSERT INTO \"{REAL}\" VALUES ('N', 1)"))
        url = make_url(settings.analytics_db_url)
        role = f"dm_ro_{url.database}"
        with psycopg.connect(url.render_as_string(hide_password=False).replace("+psycopg", ""), autocommit=True) as c:
            c.execute(f'CREATE ROLE "{role}" LOGIN')
            c.execute(f'GRANT CONNECT ON DATABASE "{url.database}" TO "{role}"')
            c.execute(f'GRANT USAGE ON SCHEMA public TO "{role}"')
            c.execute(f'GRANT SELECT ON "{REAL}" TO "{role}"')
        ro_settings = settings.model_copy(
            update={"analytics_readonly_db_url": url.set(username=role).render_as_string(hide_password=False)}
        )
        db = Database(ro_settings)
        try:
            assert run(db, "SELECT region FROM data").rows == [["N"]]
            engine = db.readonly_engine
            with engine.connect() as conn, pytest.raises(sa.exc.DBAPIError, match="permission denied"):
                conn.execute(
                    sa.text(f'DELETE FROM "{REAL}"')
                )  # denied by the role itself, not just by a transaction flag
        finally:
            db.dispose()
            admin.dispose()


@pg
def test_schema_upgrade_on_postgres(make_settings):
    from app.db.migrations import upgrade_schema

    settings = make_settings()
    engine = sa.create_engine(settings.metadata_db_url)
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE datasets (id VARCHAR(36) PRIMARY KEY, name VARCHAR(255), original_filename VARCHAR(255), stored_path VARCHAR(500),"
                             " file_type VARCHAR(10), file_size INTEGER, row_count INTEGER, col_count INTEGER, analytics_table VARCHAR(64) UNIQUE,"
                             " source_sheet VARCHAR(255), status VARCHAR(20), created_at TIMESTAMPTZ)"))  # fmt: skip
        conn.execute(
            sa.text("INSERT INTO datasets VALUES ('x','n','f.csv','p','csv',1,1,1,'ds_aaaaaaaaaaaa',NULL,'ready',NULL)")
        )
    upgrade_schema(engine)
    upgrade_schema(engine)
    cols = {c["name"] for c in sa.inspect(engine).get_columns("datasets")}
    assert {"owner_id", "cleaned_table", "cleaned_run_id"} <= cols
    with engine.connect() as conn:
        assert conn.execute(sa.text("SELECT COUNT(*) FROM datasets")).scalar_one() == 1
    engine.dispose()
