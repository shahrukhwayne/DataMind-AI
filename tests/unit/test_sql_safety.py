"""The SQL safety gate, attacked from every angle I could think of."""

import sqlite3

import pytest
import sqlalchemy as sa

from app.config import Settings
from app.core.exceptions import QueryExecutionError, SqlRejectedError
from app.db.session import Database
from app.services.sql_executor import SqlExecutor
from app.services.sql_validator import validate_sql

REAL = "ds_abcdef123456"


def v(sql, dialect="sqlite", max_rows=1000):
    return validate_sql(sql, real_table=REAL, dialect=dialect, max_rows=max_rows)


class TestAcceptsLegitimateQueries:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM data",
            "select region, sum(revenue) as total from data group by region order by total desc",
            "SELECT COUNT(*) FROM data WHERE units > 3 AND region IN ('North','South')",
            "WITH t AS (SELECT region, SUM(revenue) r FROM data GROUP BY 1) SELECT * FROM t WHERE r > 10",
            "SELECT strftime('%Y-%m', order_date) m, SUM(revenue) FROM data GROUP BY m",
            "SELECT a.region FROM data a JOIN data b ON a.region = b.region",
            "SELECT region FROM data WHERE revenue > (SELECT AVG(revenue) FROM data)",
            "SELECT region FROM data UNION SELECT product FROM data",
            "SELECT data.region, data.units FROM data",
            "SELECT CASE WHEN units > 5 THEN 'big' ELSE 'small' END, COUNT(*) FROM data GROUP BY 1",
            "SELECT 1",
            "SELECT region FROM data WHERE region LIKE '%rth' LIMIT 5 OFFSET 2",
            "SELECT * FROM data WHERE note = '12:30; DROP TABLE data'",  # semicolon inside a string literal
            "SELECT ifnull(units, 0), round(revenue, 2), upper(region) FROM data",
        ],
    )
    def test_accepted(self, sql):
        out = v(sql)
        assert REAL in out.sql or "data" not in sql.lower().replace("data.", "")
        assert "LIMIT" in out.sql.upper()

    def test_real_table_is_substituted_and_display_hides_it(self):
        out = v("SELECT region FROM data")
        assert f'"{REAL}"' in out.sql and REAL not in out.display_sql and "data" in out.display_sql

    def test_qualified_columns_still_resolve(self):
        assert "AS data" in v("SELECT data.region FROM data").sql

    def test_postgres_dialect(self):
        out = v("SELECT date_trunc('month', order_date), COUNT(*) FROM data GROUP BY 1", dialect="postgres")
        assert REAL in out.sql


class TestRejectsWrites:
    @pytest.mark.parametrize(
        "sql",
        [
            "DROP TABLE data",
            "DELETE FROM data",
            "DELETE FROM data WHERE 1=1",
            "INSERT INTO data VALUES (1)",
            "UPDATE data SET units = 0",
            "CREATE TABLE x AS SELECT * FROM data",
            "ALTER TABLE data ADD COLUMN x INT",
            "TRUNCATE TABLE data",
            "REPLACE INTO data VALUES (1)",
            "SELECT * INTO newt FROM data",
            "WITH x AS (SELECT 1) DELETE FROM data",
            "WITH x AS (SELECT 1) INSERT INTO data SELECT * FROM x",
        ],
    )
    def test_rejected(self, sql):
        with pytest.raises(SqlRejectedError):
            v(sql)

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT 1; DROP TABLE data",
            "SELECT * FROM data; SELECT * FROM data",
            "SELECT 1;DELETE FROM data;",
            "/**/SELECT 1; /**/ DROP TABLE data",
        ],
    )
    def test_stacked_statements_rejected(self, sql):
        with pytest.raises(SqlRejectedError, match="single"):
            v(sql)

    @pytest.mark.parametrize(
        "sql",
        ["PRAGMA table_info(data)", "PRAGMA writable_schema=1", "ATTACH DATABASE 'x.db' AS x", "DETACH DATABASE x", "VACUUM",
         "EXPLAIN SELECT 1", "BEGIN", "COMMIT", "SET search_path = public", "COPY data TO '/tmp/x'", "GRANT ALL ON data TO x"],
    )  # fmt: skip
    def test_admin_commands_rejected(self, sql):
        with pytest.raises(SqlRejectedError):
            v(sql)

    @pytest.mark.parametrize("sql", ["", "   ", ";", "-- just a comment", "hello world", "SELEC * FROM data"])
    def test_garbage_and_empty(self, sql):
        with pytest.raises(SqlRejectedError):
            v(sql)

    def test_overlong_and_nul(self):
        with pytest.raises(SqlRejectedError, match="too long"):
            v("SELECT " + "1," * 5000 + "1")
        with pytest.raises(SqlRejectedError):
            v("SELECT 1\x00; DROP TABLE data")


class TestRejectsOtherTables:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT * FROM sqlite_master",
            "SELECT * FROM sqlite_schema",
            "SELECT * FROM users",
            "SELECT * FROM datasets",
            f"SELECT * FROM {REAL}",  # internal name is not addressable
            "SELECT * FROM ds_000000000000",
            "SELECT * FROM main.data",
            "SELECT * FROM main.sqlite_master",
            "SELECT * FROM information_schema.tables",
            "SELECT * FROM pg_catalog.pg_user",
            "SELECT * FROM data JOIN users ON 1=1",
            "SELECT * FROM data WHERE a IN (SELECT password_hash FROM users)",
            "SELECT (SELECT password_hash FROM users LIMIT 1)",
            "WITH x AS (SELECT * FROM users) SELECT * FROM x",
            "SELECT * FROM data UNION SELECT * FROM users",
            'SELECT * FROM "users"',
            "SELECT * FROM `users`",
            "SELECT * FROM [users]",
        ],
    )
    def test_rejected(self, sql):
        with pytest.raises(SqlRejectedError):
            v(sql)

    def test_cte_cannot_shadow_the_data_table(self):
        with pytest.raises(SqlRejectedError, match="CTE"):
            v("WITH data AS (SELECT * FROM users) SELECT * FROM data")


class TestRejectsDangerousFunctions:
    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT load_extension('/tmp/evil.so')",
            "SELECT readfile('/etc/passwd')",
            "SELECT writefile('/tmp/x', 'y')",
            "SELECT randomblob(1000000000)",
            "SELECT zeroblob(1000000000)",
            "SELECT pg_sleep(100)",
            "SELECT pg_read_file('/etc/passwd')",
            "SELECT lo_import('/etc/passwd')",
            "SELECT set_config('x','y',false)",
            "SELECT current_setting('data_directory')",
            "SELECT dblink('host=x', 'select 1')",
            "SELECT * FROM pragma_table_info('data')",
            "SELECT * FROM json_each('[1]')",
            "SELECT * FROM generate_series(1, 100000000)",
            "SELECT printf('%1000000000d', 1)",
            "SELECT sqlite_version()",
            "SELECT version()",
            "SELECT current_user",
            "SELECT current_database()",
            "SELECT pg_backend_pid()",
            "SELECT load_extension('x') FROM data",
        ],
    )
    def test_rejected(self, sql):
        with pytest.raises(SqlRejectedError):
            v(sql)

    @pytest.mark.parametrize("sql", ["SELECT session_user", "SELECT current_user", "SELECT version()", "SELECT pg_sleep(5)",
                                     "SELECT * FROM pg_user", "SELECT * FROM information_schema.tables"])  # fmt: skip
    def test_postgres_dialect_rejections(self, sql):
        with pytest.raises(SqlRejectedError):
            v(sql, dialect="postgres")

    def test_error_names_the_function(self):
        with pytest.raises(SqlRejectedError, match="load_extension"):
            v("SELECT load_extension('x')")


class TestLimitEnforcement:
    def test_added_when_missing(self):
        assert v("SELECT * FROM data", max_rows=50).sql.upper().endswith("LIMIT 50")

    def test_lowered_when_too_high(self):
        assert "LIMIT 50" in v("SELECT * FROM data LIMIT 999999", max_rows=50).sql.upper()

    def test_smaller_limit_kept(self):
        assert "LIMIT 5" in v("SELECT * FROM data LIMIT 5", max_rows=50).sql.upper()

    def test_union_is_wrapped(self):
        sql = v("SELECT region FROM data UNION ALL SELECT product FROM data", max_rows=10).sql.upper()
        assert sql.startswith("SELECT * FROM (") and sql.endswith("LIMIT 10")

    def test_non_literal_limit_rejected(self):
        with pytest.raises(SqlRejectedError):
            v("SELECT * FROM data LIMIT (SELECT COUNT(*) FROM data)")

    def test_comments_are_stripped(self):
        out = v("SELECT region /* hi */ FROM data -- trailing")
        assert "/*" not in out.sql and "--" not in out.sql


class TestExecutor:
    """Layers 2 and 3 against a real SQLite file."""

    @pytest.fixture
    def db(self, tmp_path):
        s = Settings(_env_file=None, data_dir=tmp_path)
        s.ensure_directories()
        database = Database(s)
        with database.analytics_engine.begin() as conn:
            conn.execute(sa.text(f'CREATE TABLE "{REAL}" (region TEXT, units INTEGER)'))
            conn.execute(sa.text(f"INSERT INTO \"{REAL}\" VALUES ('N', 1), ('S', 2), ('N', 3)"))
        yield database
        database.dispose()

    def run(self, db, sql, rows=1000, timeout=5):
        return SqlExecutor(db, rows, timeout).run(
            validate_sql(sql, real_table=REAL, dialect="sqlite", max_rows=rows).sql
        )

    def test_runs_and_returns_json_safe_rows(self, db):
        r = self.run(db, "SELECT region, SUM(units) AS u FROM data GROUP BY region ORDER BY region")
        assert r.columns == ["region", "u"] and r.rows == [["N", 4], ["S", 2]] and not r.truncated

    def test_row_cap_and_truncation_flag(self, db):
        with db.analytics_engine.begin() as conn:
            conn.execute(sa.text(f'INSERT INTO "{REAL}" SELECT region, units FROM "{REAL}"'))  # 6 rows
        r = SqlExecutor(db, 4, 5).run(f'SELECT * FROM "{REAL}"')  # bypass LIMIT to test the executor's own cap
        assert len(r.rows) == 4 and r.truncated

    def test_database_is_read_only_even_if_validation_were_bypassed(self, db):
        """Layer 2 on its own: raw writes sent straight to the executor must fail."""
        ex = SqlExecutor(db, 10, 5)
        for sql in [f'DELETE FROM "{REAL}"', f'DROP TABLE "{REAL}"', f'INSERT INTO "{REAL}" VALUES (\'x\', 9)',
                    f'UPDATE "{REAL}" SET units = 0', "CREATE TABLE evil (a INT)"]:  # fmt: skip
            with pytest.raises(QueryExecutionError):
                ex.run(sql)
        assert self.run(db, "SELECT COUNT(*) FROM data").rows == [[3]]  # nothing changed

    def test_pragma_cannot_make_it_writable(self, db):
        ex = SqlExecutor(db, 10, 5)
        for sql in ["PRAGMA query_only = OFF", f'DELETE FROM "{REAL}"']:
            try:
                ex.run(sql)
            except QueryExecutionError:
                pass
        with pytest.raises(QueryExecutionError):
            ex.run(f'DELETE FROM "{REAL}"')
        # and at the file level the connection itself is read-only:
        with pytest.raises(sqlite3.OperationalError):
            conn = sqlite3.connect(f"file:{db.analytics_engine.url.database}?mode=ro", uri=True)
            conn.execute(f'DELETE FROM "{REAL}"')

    def test_runaway_query_is_stopped_by_timeout(self, db):
        sql = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c"
        started = __import__("time").perf_counter()
        with pytest.raises(QueryExecutionError, match="longer than"):
            self.run(db, sql, timeout=0.5)
        assert __import__("time").perf_counter() - started < 5

    def test_cross_join_explosion_is_stopped(self, db):
        tables = ", ".join(f"data t{i}" for i in range(20))  # 3**20 rows: would run for hours
        with pytest.raises(QueryExecutionError, match="longer than"):
            self.run(db, f"SELECT COUNT(*) FROM {tables}", timeout=0.5)

    def test_sql_errors_are_friendly_and_do_not_leak_paths(self, db):
        with pytest.raises(QueryExecutionError) as exc:
            self.run(db, "SELECT nonexistent_column FROM data")
        assert "no such column" in exc.value.message and "/" not in exc.value.message

    def test_connection_usable_after_timeout(self, db):
        with pytest.raises(QueryExecutionError):
            self.run(
                db,
                "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c",
                timeout=0.3,
            )
        assert self.run(db, "SELECT COUNT(*) FROM data").rows == [[3]]
