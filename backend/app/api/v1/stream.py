from fastapi import APIRouter, WebSocket

from app.streaming.connection import CLOSE_POLICY, CLOSE_TRY_LATER, LiveConnection, reject
from app.streaming.manager import SessionManager

router = APIRouter(tags=["live"])


@router.websocket("/stream")
async def stream(websocket: WebSocket) -> None:
    """Live transcription; see `app.schemas.streaming` for the message protocol."""
    app = websocket.app
    settings = app.state.settings
    # Browsers do not apply CORS to WebSockets, so check the origin here.
    origin = websocket.headers.get("origin")
    if origin and "*" not in settings.cors_origins and origin not in settings.cors_origins:
        await websocket.close(code=CLOSE_POLICY)
        return

    await websocket.accept()
    transcriber = getattr(app.state, "transcriber", None)
    if transcriber is None:
        await reject(
            websocket,
            "model_loading",
            "The model is still loading; try again shortly.",
            CLOSE_TRY_LATER,
        )
        return
    manager: SessionManager = app.state.live_sessions
    if not manager.try_acquire():
        await reject(
            websocket,
            "busy",
            "All live slots are in use. Try again in a minute, or upload a file instead.",
            CLOSE_TRY_LATER,
        )
        return
    try:
        await LiveConnection(websocket, transcriber, app.state.frame_scorer, settings).run()
    finally:
        manager.release()
