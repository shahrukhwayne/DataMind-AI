"""Runs ML jobs against a dataset version, persists the run and a downloadable predictions CSV."""

import logging
import uuid
from pathlib import Path

import sqlalchemy as sa

from app.config import Settings
from app.core.exceptions import DatasetNotFoundError
from app.db.models import MlRun
from app.db.session import Database
from app.services import ml
from app.services.datastore import DataStore, json_safe
from app.services.export_utils import neutralize_formulas

logger = logging.getLogger(__name__)


class MlService:
    def __init__(self, settings: Settings, db: Database) -> None:
        self.settings, self.db = settings, db
        self.store = DataStore(settings, db)

    def recommendations(self, dataset_id: str, owner_id: str, source: str) -> dict:
        ctx = self.store.context(dataset_id, owner_id, source)
        rows, nums = ctx.row_count, ctx.names("numeric")
        enough = rows >= ml.MIN_ROWS
        why_not_rows = f"needs at least {ml.MIN_ROWS} rows (has {rows})"
        reg_targets = [
            c.name
            for c in ctx.columns
            if c.detected_type == "numeric"
            and (c.n_unique or 0) > 2
            and not (c.dtype == "integer" and (c.n_unique or 0) / max(rows, 1) >= 0.999)  # sequential ids
        ]
        clf_targets = [
            c.name
            for c in ctx.columns
            if c.detected_type in ("categorical", "boolean") and 2 <= (c.n_unique or 0) <= ml.MAX_CLASSES
        ]
        return {
            "source": ctx.source, "rows": rows,
            "anomaly": {"available": enough and len(nums) >= 1, "reason": None if enough and nums else why_not_rows if not enough else "needs a numeric column"},
            "clustering": {"available": enough and len(nums) >= 2, "reason": None if enough and len(nums) >= 2 else why_not_rows if not enough else "needs two numeric columns"},
            "regression": {"available": enough and bool(reg_targets) and len(ctx.columns) >= 2, "targets": reg_targets},
            "classification": {"available": enough and bool(clf_targets) and len(ctx.columns) >= 2, "targets": clf_targets},
        }  # fmt: skip

    def run(self, dataset_id: str, owner_id: str, kind: str, req) -> dict:
        ctx = self.store.context(dataset_id, owner_id, req.source)
        df = self.store.load_frame(ctx)
        if kind == "anomaly":
            result, frame = ml.run_anomaly(df, ctx, req.columns, req.contamination)
        elif kind == "clustering":
            result, frame = ml.run_clustering(df, ctx, req.columns, req.k, req.max_k)
        else:
            result, frame = ml.run_supervised(df, ctx, req.target, req.features, kind, req.model, req.test_size)
        result["source"] = ctx.source
        run_id = str(uuid.uuid4())
        path = self.settings.artifact_dir / dataset_id / f"ml_{run_id}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        neutralize_formulas(frame).to_csv(path, index=False)
        with self.db.session() as session:
            session.add(
                MlRun(
                    id=run_id,
                    dataset_id=dataset_id,
                    kind=kind,
                    source=ctx.source,
                    params=json_safe_params(req),
                    result=result,
                    artifact_path=str(path),
                )
            )
            session.commit()
        logger.info("ML run %s kind=%s dataset=%s rows=%d", run_id, kind, dataset_id, len(frame))
        return {"run_id": run_id, **result}

    def _owned_run(self, dataset_id: str, run_id: str, owner_id: str) -> MlRun:
        self.store.context(dataset_id, owner_id, "original")  # ownership of the dataset
        with self.db.session() as session:
            run = session.get(MlRun, run_id)
            if run is None or run.dataset_id != dataset_id:
                raise DatasetNotFoundError("Run not found.")
            return run

    def list_runs(self, dataset_id: str, owner_id: str) -> list[dict]:
        self.store.context(dataset_id, owner_id, "original")
        with self.db.session() as session:
            runs = session.scalars(
                sa.select(MlRun).where(MlRun.dataset_id == dataset_id).order_by(MlRun.created_at.desc())
            ).all()
            return [{"run_id": r.id, "kind": r.kind, "source": r.source, "params": r.params, "created_at": json_safe(r.created_at),
                     "headline": _headline(r)} for r in runs]  # fmt: skip

    def get_run(self, dataset_id: str, run_id: str, owner_id: str) -> dict:
        r = self._owned_run(dataset_id, run_id, owner_id)
        return {"run_id": r.id, "params": r.params, "created_at": json_safe(r.created_at), **r.result}

    def predictions_path(self, dataset_id: str, run_id: str, owner_id: str) -> Path:
        r = self._owned_run(dataset_id, run_id, owner_id)
        path = Path(r.artifact_path or "")
        root = (self.settings.artifact_dir / dataset_id).resolve()
        if not path.is_file() or path.resolve().parent != root:
            raise DatasetNotFoundError("The results file for this run is no longer available.")
        return path


def json_safe_params(req) -> dict:
    return req.model_dump(mode="json")


def _headline(r: MlRun) -> str:
    res = r.result
    if r.kind == "anomaly":
        return f"{res['n_anomalies']} anomalies in {res['rows_analysed']:,} rows"
    if r.kind == "clustering":
        return f"{res['k']} clusters (silhouette {res['silhouette']})"
    m = res["metrics"]
    return f"{res['target']}: R² {m['r2']}" if r.kind == "regression" else f"{res['target']}: accuracy {m['accuracy']}"
