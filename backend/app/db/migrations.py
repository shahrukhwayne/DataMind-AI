"""Minimal, idempotent schema upgrade.

``create_all`` creates missing tables but never alters existing ones. This helper adds columns that
were introduced after a database was first created (e.g. ``datasets.owner_id`` from Module 1 -> 2+),
so upgrading never requires deleting data. New columns are always nullable. For larger changes,
introduce Alembic.
"""

import logging

from sqlalchemy import Engine, inspect, text
from sqlalchemy.schema import CreateColumn

from app.db.models import Base

logger = logging.getLogger(__name__)


def upgrade_schema(engine: Engine) -> None:
    Base.metadata.create_all(engine)
    inspector = inspect(engine)
    preparer = engine.dialect.identifier_preparer
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            existing = {c["name"] for c in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name in existing:
                    continue
                if not column.nullable and column.default is None and column.server_default is None:
                    raise RuntimeError(f"Cannot auto-add NOT NULL column {table.name}.{column.name}")
                ddl = CreateColumn(column).compile(dialect=engine.dialect)
                conn.execute(text(f"ALTER TABLE {preparer.quote(table.name)} ADD COLUMN {ddl}"))
                logger.info("Added column %s.%s", table.name, column.name)
