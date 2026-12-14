from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    model_loaded: bool
    model_version: str
    live_sessions: int
    live_sessions_limit: int
