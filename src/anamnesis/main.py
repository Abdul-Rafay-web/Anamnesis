"""FastAPI application factory with POSIX graceful drain, dual pools, and Phase 1 routers."""

from __future__ import annotations

import os
import signal
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import FrameType
from typing import Any

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from anamnesis import __version__
from anamnesis.api.middleware import RequestContextMiddleware, VercelRewritePathMiddleware
from anamnesis.api.problem import register_problem_handlers
from anamnesis.api.routers import (
    auth,
    billing,
    clinic,
    codes,
    health,
    review,
    sessions,
    suggestions,
)
from anamnesis.config import Settings, get_settings
from anamnesis.db.redis import AsyncRedisLike, create_redis_client
from anamnesis.db.session import create_job_engine, create_oltp_engine
from anamnesis.gateway import server as gateway_server
from anamnesis.observability.logging import configure_logging
from anamnesis.security.auth import PasswordService, TokenService
from anamnesis.security.crypto import EnvelopeCipher

logger = structlog.get_logger(__name__)


@contextmanager
def _posix_drain_hooks(app: FastAPI) -> Iterator[None]:
    """Mark app.state.draining on SIGTERM/SIGINT before chaining to server handlers."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    previous_handlers: dict[signal.Signals, Any] = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        prev = signal.getsignal(sig)
        previous_handlers[sig] = prev

        def _make_handler(
            bound_sig: signal.Signals,
            prior: Any,
        ) -> Any:
            def _handle(signum: int, frame: FrameType | None) -> None:
                app.state.draining = True
                if callable(prior):
                    prior(signum, frame)

            return _handle

        signal.signal(sig, _make_handler(sig, prev))

    try:
        yield
    finally:
        for sig, prev in previous_handlers.items():
            signal.signal(sig, prev)


def create_app(
    *,
    settings: Settings | None = None,
    oltp_engine: AsyncEngine | None = None,
    job_engine: AsyncEngine | None = None,
    redis_client: AsyncRedisLike | None = None,
) -> FastAPI:
    """Build the Anamnesis FastAPI application with optional injected test pools."""
    resolved_settings = settings or get_settings()
    configure_logging(
        level=resolved_settings.log_level,
        json_output=resolved_settings.log_json,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = resolved_settings
        app.state.draining = False

        owns_oltp = oltp_engine is None
        owns_job = job_engine is None
        owns_redis = redis_client is None

        active_oltp = (
            oltp_engine if oltp_engine is not None else create_oltp_engine(resolved_settings)
        )
        active_job = job_engine if job_engine is not None else create_job_engine(resolved_settings)
        active_redis = (
            redis_client if redis_client is not None else create_redis_client(resolved_settings)
        )

        app.state.oltp_engine = active_oltp
        app.state.engine = active_oltp  # Backward-compatible alias
        app.state.job_engine = active_job
        app.state.redis = active_redis
        app.state.oltp_session_factory = async_sessionmaker(
            active_oltp,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        app.state.job_session_factory = async_sessionmaker(
            active_job,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        app.state.password_service = PasswordService()
        app.state.token_service = TokenService(resolved_settings.security)
        app.state.envelope_cipher = EnvelopeCipher.from_base64(
            resolved_settings.security.master_kek_b64.get_secret_value().strip()
        )

        logger.info("anamnesis.startup", env=resolved_settings.env, version=__version__)
        with _posix_drain_hooks(app):
            try:
                yield
            finally:
                app.state.draining = True
                logger.info("anamnesis.shutdown.draining_pools")
                if owns_redis:
                    await active_redis.aclose()
                if owns_job:
                    await active_job.dispose()
                if owns_oltp:
                    await active_oltp.dispose()
                logger.info("anamnesis.shutdown.complete")

    app = FastAPI(title="Anamnesis", version=__version__, lifespan=lifespan)
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        eager_oltp = oltp_engine or create_oltp_engine(resolved_settings)
        eager_job = job_engine or create_job_engine(resolved_settings)
        app.state.settings = resolved_settings
        app.state.draining = False
        app.state.oltp_engine = eager_oltp
        app.state.engine = eager_oltp
        app.state.job_engine = eager_job
        app.state.redis = redis_client
        app.state.oltp_session_factory = async_sessionmaker(
            eager_oltp,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        app.state.job_session_factory = async_sessionmaker(
            eager_job,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        app.state.password_service = PasswordService()
        app.state.token_service = TokenService(resolved_settings.security)
        app.state.envelope_cipher = EnvelopeCipher.from_base64(
            resolved_settings.security.master_kek_b64.get_secret_value().strip()
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(VercelRewritePathMiddleware)
    register_problem_handlers(app)
    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(clinic.router)
    app.include_router(sessions.router)
    app.include_router(suggestions.router)
    app.include_router(billing.router)
    app.include_router(review.router)
    app.include_router(codes.router)
    app.include_router(gateway_server.router)

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon_no_content() -> Response:
        return Response(status_code=204)

    here = Path(__file__).resolve()
    web_candidates = [
        here.parents[2] / "web",
        Path("/var/task/web"),
        Path.cwd() / "web",
        *(ancestor / "web" for ancestor in here.parents),
    ]
    web_root = next(
        (cand for cand in web_candidates if (cand / "landing.html").exists()),
        web_candidates[0],
    )
    if web_root.exists():
        app.mount("/web", StaticFiles(directory=str(web_root)), name="web")

        no_cache = {"Cache-Control": "no-store, must-revalidate"}

        @app.get("/", include_in_schema=False)
        async def landing_showcase_ui() -> FileResponse:
            return FileResponse(web_root / "landing.html", headers=no_cache)

        @app.get("/app", include_in_schema=False)
        @app.get("/workspace", include_in_schema=False)
        async def clinician_workspace_ui() -> FileResponse:
            target = web_root / "app.html"
            return FileResponse(
                target if target.exists() else web_root / "index.html",
                headers=no_cache,
            )

    return app


app = create_app()
