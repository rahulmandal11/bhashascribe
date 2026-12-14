import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.api.v1 import api_router
from app.core.config import Settings, get_settings
from app.core.errors import install_error_handlers
from app.core.logging import configure_logging, request_context
from app.core.rate_limit import limiter
from app.services.feedback import FeedbackStore
from app.services.inference import WhisperTranscriber
from app.streaming.manager import SessionManager
from app.streaming.vad import SileroScorer

log = structlog.get_logger("app")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    app.state.jobs = asyncio.Semaphore(settings.max_concurrent_jobs)
    app.state.live_sessions = SessionManager(settings.max_live_sessions)
    app.state.benchmarks = None
    app.state.feedback = FeedbackStore(
        settings.feedback_dir,
        repo_id=settings.feedback_repo,
        every_minutes=settings.feedback_sync_minutes,
    )
    app.state.transcriber = None
    if settings.load_model:
        log.info("loading model", model_id=settings.model_id, device=settings.device)
        app.state.transcriber = await run_in_threadpool(
            WhisperTranscriber,
            settings.model_id,
            device=settings.device,
            compute_type=settings.compute_type,
            cpu_threads=settings.cpu_threads,
            beam_size=settings.beam_size,
        )
        # Load the VAD now rather than on the first live session.
        await run_in_threadpool(SileroScorer)
        log.info("model loaded")
    try:
        yield
    finally:
        app.state.feedback.close()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    app = FastAPI(title=settings.app_name, version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.limiter = limiter
    app.state.frame_scorer = SileroScorer
    install_error_handlers(app)
    app.middleware("http")(request_context)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )
    app.include_router(api_router)
    return app


app = create_app()
