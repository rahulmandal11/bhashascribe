from typing import Any

from fastapi import APIRouter, Request

from app.core.errors import ApiError
from app.services.benchmarks import load_benchmarks

router = APIRouter(tags=["system"])


@router.get("/benchmarks")
async def benchmarks(request: Request) -> dict[str, Any]:
    state = request.app.state
    if getattr(state, "benchmarks", None) is None:
        state.benchmarks = load_benchmarks(state.settings.benchmarks_dir)
    if not state.benchmarks:
        raise ApiError(404, "no_benchmarks", "No evaluation results are available.")
    result: dict[str, Any] = state.benchmarks
    return result
