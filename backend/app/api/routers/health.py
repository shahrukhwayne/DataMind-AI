import sqlalchemy as sa
from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import get_db, get_settings_dep
from app.config import Settings
from app.db.session import Database
from app.schemas.dataset import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(settings: Settings = Depends(get_settings_dep), db: Database = Depends(get_db)) -> HealthResponse:
    try:
        with db.metadata_engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
        db_status, status = "ok", "ok"
    except Exception:
        db_status, status = "unreachable", "degraded"
    return HealthResponse(
        status=status, version=__version__, environment=settings.app_env, database=db_status, dialect=db.dialect
    )
