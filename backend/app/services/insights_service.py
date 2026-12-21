import logging
import uuid

import sqlalchemy as sa

from app.config import Settings
from app.core.exceptions import DatasetNotFoundError
from app.db.models import InsightRun
from app.db.session import Database
from app.llm.base import LLMClient
from app.services import insights
from app.services.datastore import DataStore, json_safe

logger = logging.getLogger(__name__)


class InsightService:
    def __init__(self, settings: Settings, db: Database, llm: LLMClient | None) -> None:
        self.settings, self.db, self.llm = settings, db, llm
        self.store = DataStore(settings, db)

    def generate(self, dataset_id: str, owner_id: str, source: str, use_ai: bool, measure, date, dims) -> dict:
        ctx = self.store.context(dataset_id, owner_id, source)
        df = self.store.load_frame(ctx)
        result = insights.generate(df, ctx, self.llm, use_ai, measure, date, dims)
        result["source"] = ctx.source
        run_id = str(uuid.uuid4())
        with self.db.session() as session:
            session.add(
                InsightRun(
                    id=run_id, dataset_id=dataset_id, source=ctx.source, generator=result["generator"], result=result
                )
            )
            session.commit()
        logger.info(
            "Insights run=%s dataset=%s generator=%s facts=%d",
            run_id,
            dataset_id,
            result["generator"],
            len(result["facts"]),
        )
        return {"run_id": run_id, **result}

    def list(self, dataset_id: str, owner_id: str) -> list[dict]:
        self.store.context(dataset_id, owner_id, "original")
        with self.db.session() as session:
            rows = session.scalars(
                sa.select(InsightRun).where(InsightRun.dataset_id == dataset_id).order_by(InsightRun.created_at.desc())
            ).all()
            return [{"run_id": r.id, "generator": r.generator, "source": r.source, "created_at": json_safe(r.created_at),
                     "summary": r.result.get("executive_summary", "")[:200]} for r in rows]  # fmt: skip

    def get(self, dataset_id: str, run_id: str, owner_id: str) -> dict:
        self.store.context(dataset_id, owner_id, "original")
        with self.db.session() as session:
            r = session.get(InsightRun, run_id)
            if r is None or r.dataset_id != dataset_id:
                raise DatasetNotFoundError("Insight run not found.")
            return {"run_id": r.id, "created_at": json_safe(r.created_at), **r.result}

    def markdown(self, dataset_id: str, run_id: str, owner_id: str) -> tuple[str, str]:
        result = self.get(dataset_id, run_id, owner_id)
        ctx = self.store.context(dataset_id, owner_id, "original")
        return insights.to_markdown(result, ctx.name), ctx.name
