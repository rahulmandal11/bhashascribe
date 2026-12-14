from typing import Annotated

from fastapi import APIRouter, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse, Response

from app.core.config import get_settings
from app.core.errors import ApiError
from app.core.languages import LANGUAGES
from app.core.rate_limit import limiter
from app.schemas.errors import ErrorResponse
from app.schemas.transcription import OutputFormat, Task, TranscriptionResponse
from app.services import exporters
from app.services.audio import load_audio, save_upload
from app.services.inference import run_transcription

router = APIRouter(tags=["transcription"])

_ERRORS: dict[int | str, dict[str, object]] = {
    code: {"model": ErrorResponse} for code in (400, 413, 415, 422, 429, 503)
}


@router.post("/transcribe", response_model=TranscriptionResponse, responses=_ERRORS)
@limiter.limit(lambda: get_settings().transcribe_rate_limit)
async def transcribe(
    request: Request,
    file: Annotated[UploadFile, File(description="Audio or video file")],
    task: Annotated[Task, Form()] = "transcribe",
    language: Annotated[str, Form(description="'auto' or a language code")] = "auto",
    output: Annotated[OutputFormat, Form()] = "json",
) -> Response | TranscriptionResponse:
    settings = request.app.state.settings
    if language != "auto" and language not in LANGUAGES:
        supported = ", ".join(LANGUAGES)
        raise ApiError(422, "unsupported_language", f"Use 'auto' or one of: {supported}.")
    transcriber = getattr(request.app.state, "transcriber", None)
    if transcriber is None:
        raise ApiError(503, "model_loading", "The model is still loading; try again shortly.")

    path = await save_upload(file, max_bytes=int(settings.max_video_mb * 2**20))
    try:
        audio = await run_in_threadpool(
            load_audio,
            path,
            size_bytes=path.stat().st_size,
            max_audio_bytes=int(settings.max_audio_mb * 2**20),
            max_duration_sec=settings.max_duration_sec,
        )
    finally:
        # User audio is never kept: the decoded samples live only in memory.
        path.unlink(missing_ok=True)

    async with request.app.state.jobs:
        result = await run_in_threadpool(
            run_transcription,
            transcriber,
            audio.samples,
            duration_sec=audio.duration_sec,
            task=task,
            language=None if language == "auto" else language,
            model_version=settings.model_version,
        )

    if output == "srt":
        segments = result.segments or result.translation_segments or []
        return PlainTextResponse(exporters.to_srt(segments), media_type="application/x-subrip")
    if output == "txt":
        return PlainTextResponse(exporters.to_txt(result))
    return result
