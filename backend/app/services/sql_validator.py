"""SQL safety gate. Generated (or user-typed) SQL is NEVER trusted.

Defence in depth - this module is layer 1 of 3:

1. **Validate + rewrite** (here): parse with sqlglot; exactly one statement; it must be a SELECT
   (CTEs / UNION allowed); no DDL/DML/PRAGMA/ATTACH/INTO; only the dataset's table; no schema
   qualifiers; unknown functions rejected unless allow-listed; a row LIMIT is enforced. What is
   executed is the SQL *re-generated from the validated syntax tree*, not the original string.
2. **Read-only connection** (``sql_executor``): SQLite opened ``mode=ro`` + ``query_only``, or a
   PostgreSQL READ ONLY transaction / read-only role.
3. **Resource limits** (``sql_executor``): statement timeout and a hard row cap.

The model and the user only ever see the table as ``data``; it is rewritten to the real, internal
table name, so one dataset's query can never reach another dataset's table.
"""

from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from app.core.exceptions import SqlRejectedError

ALLOWED_TABLE = "data"
MAX_SQL_LENGTH = 8000

_FORBIDDEN_NAMES = (
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable", "TruncateTable", "Command", "Pragma",
    "Attach", "Detach", "Into", "Set", "Use", "Merge", "Copy", "Lock", "Transaction", "Commit", "Rollback",
    "Analyze", "Declare", "Execute", "Kill", "Show", "Describe", "Grant", "Revoke", "LoadData", "Export",
)  # fmt: skip
# Functions that reveal server/session information (version, user, database, role, ...). Date/time are fine.
_HARMLESS_CURRENT = {
    "CurrentDate",
    "CurrentTime",
    "CurrentTimestamp",
    "CurrentDatetime",
    "CurrentTimestampLTZ",
    "CurrentTimezone",
}
_SYSTEM_INFO_NAMES = tuple(n for n in dir(exp) if n.startswith("Current") and n not in _HARMLESS_CURRENT) + (
    "SessionUser",
    "Version",
)
FORBIDDEN_NODES = tuple(getattr(exp, n) for n in (*_FORBIDDEN_NAMES, *_SYSTEM_INFO_NAMES) if hasattr(exp, n))

# sqlglot maps well-known functions (SUM, ROUND, STRFTIME, ...) to typed nodes. Anything it does not
# recognise is ``exp.Anonymous`` and must be on this list, which blocks load_extension, readfile,
# pg_sleep, pg_read_file, pragma_*, randomblob, dblink, set_config, ... by construction.
SAFE_ANONYMOUS_FUNCTIONS = frozenset(
    """abs avg ceil ceiling coalesce concat concat_ws count date date_trunc datetime day extract floor greatest
    group_concat hour ifnull iif instr julianday least length lower ltrim max median min minute month nullif
    percentile_cont quarter replace round rtrim second sign sqrt stddev stddev_pop stddev_samp strftime substr
    substring sum time to_char total trim typeof upper var_pop var_samp variance week year age""".split()
)  # fmt: skip


@dataclass(frozen=True)
class ValidatedQuery:
    sql: str  # executable: real table name, enforced LIMIT
    display_sql: str  # the same query referring to ``data``; safe to show to users
    limit: int


def _reject(message: str) -> SqlRejectedError:
    return SqlRejectedError(message)


def validate_sql(sql: str, *, real_table: str, dialect: str, max_rows: int) -> ValidatedQuery:
    if not isinstance(sql, str) or not sql.strip():
        raise _reject("The query is empty.")
    if len(sql) > MAX_SQL_LENGTH:
        raise _reject(f"The query is too long (limit {MAX_SQL_LENGTH} characters).")
    if "\x00" in sql:
        raise _reject("The query contains invalid characters.")

    try:
        statements = [s for s in sqlglot.parse(sql, read=dialect) if s is not None]
    except SqlglotError as exc:
        first_line = str(exc).splitlines()[0][:200]
        raise _reject(f"The query could not be parsed: {first_line}") from exc
    if len(statements) != 1:
        raise _reject("Only a single SQL statement is allowed.")
    root = statements[0]

    if not isinstance(root, exp.Select | exp.SetOperation):
        raise _reject(f"Only SELECT queries are allowed (got {type(root).__name__.upper()}).")

    for node in root.walk():
        if isinstance(node, FORBIDDEN_NODES):
            kind = type(node).__name__
            if kind in _SYSTEM_INFO_NAMES:
                raise _reject("Functions that reveal server or session information are not allowed.")
            raise _reject(f"{kind.upper()} statements are not allowed; queries are read-only.")
        node.comments = None  # never forward comments to the database

    cte_names = {c.alias_or_name.lower() for c in root.find_all(exp.CTE)}
    if ALLOWED_TABLE in cte_names:
        raise _reject(f"A CTE may not be named '{ALLOWED_TABLE}'. Choose another name.")

    tables = []
    for table in root.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            raise _reject("Table-valued functions are not allowed.")
        if table.args.get("db") or table.args.get("catalog"):
            raise _reject("Schema-qualified table names are not allowed. Query the table 'data' only.")
        name = table.name.lower()
        if name in cte_names:
            continue
        if name != ALLOWED_TABLE:
            raise _reject(f"Only the table '{ALLOWED_TABLE}' can be queried (found '{table.name}').")
        tables.append(table)
    if not tables and not list(root.find_all(exp.Table)) and not cte_names:
        pass  # SELECT 1 and friends are harmless

    for func in root.find_all(exp.Anonymous):
        if func.name.lower() not in SAFE_ANONYMOUS_FUNCTIONS:
            raise _reject(f"The function '{func.name}' is not allowed.")

    display = _enforce_limit(root, max_rows)
    display_sql = display.sql(dialect=dialect, pretty=True)

    executable = display.copy()
    for table in executable.find_all(exp.Table):
        if table.name.lower() == ALLOWED_TABLE and table.name.lower() not in cte_names:
            if not table.alias:
                table.set("alias", exp.TableAlias(this=exp.to_identifier(ALLOWED_TABLE)))
            table.set("this", exp.to_identifier(real_table, quoted=True))
    return ValidatedQuery(sql=executable.sql(dialect=dialect), display_sql=display_sql, limit=max_rows)


def _enforce_limit(root: exp.Expression, max_rows: int) -> exp.Expression:
    if isinstance(root, exp.SetOperation):
        return exp.select("*").from_(root.subquery("q")).limit(max_rows)
    limit = root.args.get("limit")
    if limit is None:
        return root.limit(max_rows)
    value = limit.expression if hasattr(limit, "expression") else None
    if not (isinstance(value, exp.Literal) and value.is_int):
        raise _reject("LIMIT must be a plain number.")
    if int(value.name) > max_rows:
        return root.limit(max_rows)
    return root
