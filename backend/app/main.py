"""Application factory and entry point.

Run with:  uvicorn app.main:app --app-dir backend --reload
"""

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api.routers import ai, analysis, auth, cleaning, datasets, exports, health, insights, ml
from app.config import Settings, get_settings
from app.core.exceptions import AppError
from app.core.ratelimit import RateLimiter
from app.db.migrations import upgrade_schema
from app.db.session import Database
from app.llm.base import LLMClient
from app.llm.factory import build_llm
from app.logging_config import setup_logging

logger = logging.getLogger(__name__)

UPLOAD_PATH = "/api/v1/datasets"
MULTIPART_OVERHEAD_BYTES = 1024 * 1024  # headers and boundaries around the file itself


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(settings: Settings | None = None, llm: LLMClient | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings.ensure_directories()
        db = Database(settings)
        upgrade_schema(db.metadata_engine)
        app.state.db = db
        logger.info("DataMind AI %s started (env=%s)", __version__, settings.app_env)
        yield
        db.dispose()

    app = FastAPI(
        docs_url="/docs" if settings.enable_docs else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.enable_docs else None,
        title="DataMind AI",
        version=__version__,
        description="Upload datasets, analyse them, and ask questions in natural language.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.secret_key = settings.effective_secret_key()  # fails fast if production is misconfigured
    app.state.limiter = RateLimiter()
    app.state.llm = llm if llm is not None else build_llm(settings)  # None => basic (non-AI) mode

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]

        # Reject oversized uploads from the header alone, before the body is read.
        if request.method == "POST" and request.url.path == UPLOAD_PATH:
            declared = request.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES:
                return _error(
                    413, "file_too_large", f"File is larger than the {settings.max_upload_mb} MB upload limit."
                )

        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        if settings.is_production:
            response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        logger.info(
            "%s %s -> %d (%.0f ms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
            request_id,
        )
        return response

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, exc: AppError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("Application error: %s", exc.message)
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(Exception)
    async def handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error")
        return _error(500, "internal_error", "An unexpected error occurred. Please try again.")

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(datasets.router)
    app.include_router(cleaning.router)
    app.include_router(analysis.router)
    app.include_router(ai.router)
    app.include_router(ml.router)
    app.include_router(insights.router)
    app.include_router(exports.router)
    return app


app = create_app()
