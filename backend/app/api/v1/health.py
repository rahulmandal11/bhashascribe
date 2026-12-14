from fastapi import APIRouter, Request

from app import __version__
from app.schemas.health import HealthResponse

router = APIRouter(tags=["system"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    return HealthResponse(
        version=__version__,
        model_loaded=getattr(request.app.state, "transcriber", None) is not None,
        model_version=request.app.state.settings.model_version,
        live_sessions=request.app.state.live_sessions.active,
        live_sessions_limit=request.app.state.live_sessions.limit,
    )
