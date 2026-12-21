"""Dataset use-cases: upload, list, get, preview, delete.

This is the only place that coordinates the file system, the analytics database and the metadata
database for the dataset lifecycle. Writes across the three are not one atomic transaction, so every
step has an explicit compensating clean-up on failure. Every method is scoped to an ``owner_id``:
a dataset that belongs to someone else is indistinguishable from one that does not exist.
"""

import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO

import sqlalchemy as sa

from app.config import Settings
from app.core.exceptions import DatasetNotFoundError
from app.core.security import (
    FileType,
    detect_file_type,
    sanitize_filename,
    save_stream_with_limit,
    verify_content,
)
from app.db.models import CleaningRun, Dataset, DatasetColumn
from app.db.session import Database
from app.schemas.dataset import (
    DatasetDetail,
    DatasetSummary,
    PreviewColumn,
    PreviewResponse,
    UploadResponse,
)
from app.services.datastore import _SA_TYPES as SA_TYPES
from app.services.datastore import ROW_ID, DataStore, safe_table_name
from app.services.ingestion import ParsedDataset, parse_dataset

logger = logging.getLogger(__name__)


class DatasetService:
    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings = settings
        self.db = db
        self.store = DataStore(settings, db)

    # ------------------------------------------------------------------ upload
    def upload(self, stream: BinaryIO, raw_filename: str | None, owner_id: str) -> UploadResponse:
        started = time.perf_counter()
        filename = sanitize_filename(raw_filename)
        file_type = detect_file_type(filename)  # raises 415 before anything touches disk

        dataset_id = uuid.uuid4()
        table_name = f"ds_{dataset_id.hex[:12]}"
        stored_path = self.settings.upload_dir / f"{dataset_id}.{file_type.value}"  # server-chosen name only
        table_created = False

        try:
            size = save_stream_with_limit(stream, stored_path, self.settings.max_upload_bytes)
            verify_content(stored_path, file_type, self.settings.max_xlsx_uncompressed_bytes)
            parsed = parse_dataset(
                stored_path,
                file_type,
                max_rows=self.settings.max_rows,
                max_columns=self.settings.max_columns,
                ambiguous_dayfirst=self.settings.date_ambiguous_dayfirst,
            )
            self.store.write_table(parsed.df, table_name)
            table_created = True
            self._persist_metadata(dataset_id, owner_id, filename, stored_path, file_type, size, table_name, parsed)
            detail = self.get(str(dataset_id), owner_id)
        except Exception:
            stored_path.unlink(missing_ok=True)
            if table_created:
                self.store.drop_table(table_name)
            raise

        logger.info(
            "Uploaded dataset id=%s file=%r rows=%d cols=%d in %.2fs",
            dataset_id,
            filename,
            detail.row_count,
            detail.col_count,
            time.perf_counter() - started,
        )
        preview = self.preview(detail.id, owner_id, self.settings.preview_default_rows, 0, "original")
        return UploadResponse(dataset=detail, preview=preview, warnings=parsed.warnings)

    def _persist_metadata(
        self,
        dataset_id: uuid.UUID,
        owner_id: str,
        filename: str,
        stored_path: Path,
        file_type: FileType,
        size: int,
        table_name: str,
        parsed: ParsedDataset,
    ) -> None:
        dataset = Dataset(
            id=str(dataset_id),
            owner_id=owner_id,
            name=Path(filename).stem[:255] or filename,
            original_filename=filename,
            stored_path=str(stored_path),
            file_type=file_type.value,
            file_size=size,
            row_count=len(parsed.df),
            col_count=parsed.df.shape[1],
            analytics_table=table_name,
            source_sheet=parsed.source_sheet,
            columns=[
                DatasetColumn(
                    position=c.position,
                    name=c.name,
                    original_name=c.original_name,
                    detected_type=c.detected_type.value,
                    dtype=c.dtype,
                    n_missing=c.n_missing,
                    n_unique=c.n_unique,
                    sample_values=c.sample_values,
                )
                for c in parsed.columns
            ],
        )
        with self.db.session() as session:
            session.add(dataset)
            session.commit()

    # ------------------------------------------------------------------- reads
    def _owned(self, session, dataset_id: str, owner_id: str) -> Dataset:
        ds = session.get(Dataset, dataset_id)
        if ds is None or ds.owner_id != owner_id:
            raise DatasetNotFoundError(f"Dataset {dataset_id} was not found.")
        return ds

    def _cleaned_rows(self, session, ds: Dataset) -> int | None:
        if ds.cleaned_table and ds.cleaned_run_id:
            run = session.get(CleaningRun, ds.cleaned_run_id)
            return run.row_count if run else None
        return None

    def list(self, owner_id: str) -> list[DatasetSummary]:
        with self.db.session() as session:
            rows = session.scalars(
                sa.select(Dataset).where(Dataset.owner_id == owner_id).order_by(Dataset.created_at.desc())
            ).all()
            out = []
            for ds in rows:
                summary = DatasetSummary.model_validate(ds)
                cleaned = self._cleaned_rows(session, ds)
                out.append(
                    summary.model_copy(update={"has_cleaned": cleaned is not None, "cleaned_row_count": cleaned})
                )
            return out

    def get(self, dataset_id: str, owner_id: str) -> DatasetDetail:
        with self.db.session() as session:
            ds = self._owned(session, dataset_id, owner_id)
            detail = DatasetDetail.model_validate(ds)
            cleaned = self._cleaned_rows(session, ds)
            return detail.model_copy(update={"has_cleaned": cleaned is not None, "cleaned_row_count": cleaned})

    def preview(
        self, dataset_id: str, owner_id: str, limit: int | None, offset: int, source: str = "auto"
    ) -> PreviewResponse:
        ctx = self.store.context(dataset_id, owner_id, source)
        limit = min(limit or self.settings.preview_default_rows, self.settings.preview_max_rows)
        table = sa.table(
            safe_table_name(ctx.table),
            sa.column(ROW_ID),
            *[sa.column(c.name, SA_TYPES.get(c.detected_type)) for c in ctx.columns],
        )
        stmt = sa.select(*[table.c[c.name] for c in ctx.columns]).order_by(table.c[ROW_ID]).limit(limit).offset(offset)
        with self.db.analytics_engine.connect() as conn:
            rows = [list(r) for r in conn.execute(stmt)]
        return PreviewResponse(
            dataset_id=dataset_id,
            source=ctx.source,
            columns=[
                PreviewColumn(name=c.name, original_name=c.original_name, detected_type=c.detected_type)
                for c in ctx.columns
            ],
            rows=rows,
            total_rows=ctx.row_count,
            limit=limit,
            offset=offset,
        )

    # ------------------------------------------------------------------ delete
    def delete(self, dataset_id: str, owner_id: str) -> None:
        with self.db.session() as session:
            ds = self._owned(session, dataset_id, owner_id)
            tables = [t for t in (ds.analytics_table, ds.cleaned_table) if t]
            stored_path = Path(ds.stored_path)
            session.delete(ds)  # metadata first: an orphan table is harmless, an orphan record is not
            session.commit()
        for table in tables:
            self.store.drop_table(table)
        self._delete_stored_file(stored_path)
        shutil.rmtree(self.settings.artifact_dir / dataset_id, ignore_errors=True)

    def _delete_stored_file(self, path: Path) -> None:
        upload_root = self.settings.upload_dir.resolve()
        if path.resolve().parent == upload_root:  # never delete anything outside the upload directory
            path.unlink(missing_ok=True)
        else:  # pragma: no cover - defensive
            logger.error("Refusing to delete file outside upload directory: %s", path)
