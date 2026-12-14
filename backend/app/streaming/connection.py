"""Drives one live session over a WebSocket.

Two tasks share the connection: one receives audio and control messages, the
other hands the accumulated audio to the session in a worker thread and sends
back what it produces. Audio that arrives while a decode is running simply
waits in the buffer, so a slow decode never blocks the socket.
"""

import asyncio
import json
import time
from collections.abc import Callable, Mapping

import structlog
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from pydantic import ValidationError

from app.core.config import Settings
from app.core.languages import LANGUAGES
from app.schemas.streaming import (
    STREAM_SAMPLE_RATE,
    DoneMessage,
    ErrorMessage,
    PongMessage,
    ReadyMessage,
    ServerMessage,
    StartMessage,
)
from app.services.inference import Transcriber
from app.streaming.session import StreamConfig, StreamSession
from app.streaming.vad import FrameScorer

log = structlog.get_logger("stream")

# Close codes (RFC 6455).
CLOSE_NORMAL = 1000
CLOSE_POLICY = 1008
CLOSE_TOO_BIG = 1009
CLOSE_ERROR = 1011
CLOSE_TRY_LATER = 1013

START_TIMEOUT_SEC = 10.0
# 2 s of 16 kHz PCM16; clients send ~250 ms per frame.
MAX_FRAME_BYTES = 64_000
_BYTES_PER_SEC = STREAM_SAMPLE_RATE * 2


class StreamError(Exception):
    def __init__(self, code: str, message: str, close_code: int = CLOSE_POLICY) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.close_code = close_code


async def reject(websocket: WebSocket, code: str, message: str, close_code: int) -> None:
    try:
        await websocket.send_json(ErrorMessage(code=code, message=message).model_dump())
        await websocket.close(code=close_code)
    except (WebSocketDisconnect, RuntimeError):
        pass  # the client has already gone


class LiveConnection:
    def __init__(
        self,
        websocket: WebSocket,
        transcriber: Transcriber,
        scorer_factory: Callable[[], FrameScorer],
        settings: Settings,
    ) -> None:
        self._ws = websocket
        self._asr = transcriber
        self._scorer_factory = scorer_factory
        self._settings = settings
        self._buffer = bytearray()
        self._audio_bytes = 0
        self._stopping = False
        self._wake = asyncio.Event()
        self._send_lock = asyncio.Lock()

    async def run(self) -> None:
        started = time.perf_counter()
        try:
            session = await self._start()
            await self._send(ReadyMessage(max_session_sec=self._settings.live_max_session_sec))
            receiver = asyncio.create_task(self._receive())
            worker = asyncio.create_task(self._decode(session))
            try:
                done, _ = await asyncio.wait(
                    {receiver, worker}, return_when=asyncio.FIRST_COMPLETED
                )
                if worker in done:
                    worker.result()  # the worker only ends early by failing
                receiver.result()
                await worker
            finally:
                for task in (receiver, worker):
                    task.cancel()
            await self._send(DoneMessage())
            await self._ws.close(code=CLOSE_NORMAL)
        except WebSocketDisconnect:
            pass
        except StreamError as exc:
            await reject(self._ws, exc.code, exc.message, exc.close_code)
        except Exception:
            log.exception("live session failed")
            await reject(self._ws, "internal_error", "Live transcription failed.", CLOSE_ERROR)
        finally:
            log.info(
                "live session ended",
                audio_sec=round(self._audio_bytes / _BYTES_PER_SEC, 1),
                wall_sec=round(time.perf_counter() - started, 1),
            )

    async def _start(self) -> StreamSession:
        try:
            message = await asyncio.wait_for(self._ws.receive(), START_TIMEOUT_SEC)
        except TimeoutError as exc:
            raise StreamError("invalid_start", "Send a start message first.") from exc
        _raise_if_disconnect(message)
        try:
            start = StartMessage.model_validate_json(message.get("text") or "")
        except ValidationError as exc:
            raise StreamError(
                "invalid_start", 'Expected {"type": "start", "language": ..., ...}.'
            ) from exc
        if start.language != "auto" and start.language not in LANGUAGES:
            supported = ", ".join(LANGUAGES)
            raise StreamError("unsupported_language", f"Use 'auto' or one of: {supported}.")
        if start.sample_rate != STREAM_SAMPLE_RATE:
            raise StreamError(
                "unsupported_sample_rate", f"Send 16-bit mono PCM at {STREAM_SAMPLE_RATE} Hz."
            )
        s = self._settings
        config = StreamConfig(
            decode_interval_sec=s.live_decode_interval_sec,
            endpoint_silence_sec=s.live_endpoint_silence_sec,
            max_utterance_sec=s.live_max_utterance_sec,
            final_beam_size=s.live_final_beam_size,
        )
        log.info("live session started", language=start.language, translate=start.translate)
        return StreamSession(
            self._asr,
            self._scorer_factory(),
            language=None if start.language == "auto" else start.language,
            translate=start.translate,
            config=config,
        )

    async def _receive(self) -> None:
        """Buffer audio until the client stops, idles out or hits the session limit."""
        max_bytes = int(self._settings.live_max_session_sec * _BYTES_PER_SEC)
        last_audio = time.monotonic()
        while True:
            remaining = self._settings.live_idle_timeout_sec - (time.monotonic() - last_audio)
            try:
                message = await asyncio.wait_for(self._ws.receive(), max(remaining, 0.0))
            except TimeoutError as exc:
                raise StreamError(
                    "idle_timeout", "No audio received for a while; session closed.", CLOSE_NORMAL
                ) from exc
            _raise_if_disconnect(message)

            if (data := message.get("bytes")) is not None:
                if len(data) > MAX_FRAME_BYTES:
                    raise StreamError(
                        "frame_too_large", "Send audio in chunks of about 250 ms.", CLOSE_TOO_BIG
                    )
                self._buffer += data
                self._audio_bytes += len(data)
                last_audio = time.monotonic()
                self._wake.set()
                if self._audio_bytes >= max_bytes:
                    minutes = self._settings.live_max_session_sec / 60
                    await self._send(
                        ErrorMessage(
                            code="session_limit",
                            message=f"Live sessions are limited to {minutes:g} minutes; "
                            "finishing what was said so far.",
                        )
                    )
                    break
                continue

            kind = _message_type(message.get("text"))
            if kind == "stop":
                break
            if kind == "ping":
                await self._send(PongMessage())
                continue
            raise StreamError("invalid_message", "Expected audio bytes, ping or stop.")
        self._stopping = True
        self._wake.set()

    async def _decode(self, session: StreamSession) -> None:
        while True:
            await self._wake.wait()
            self._wake.clear()
            data, stopping = bytes(self._buffer), self._stopping
            self._buffer.clear()
            for message in await run_in_threadpool(session.process, data, final=stopping):
                await self._send(message)
            if session.has_pending_translations:
                for message in await run_in_threadpool(session.translate_pending):
                    await self._send(message)
            if stopping:
                return

    async def _send(self, message: ServerMessage) -> None:
        async with self._send_lock:
            await self._ws.send_json(message.model_dump())


def _raise_if_disconnect(message: Mapping[str, object]) -> None:
    if message["type"] == "websocket.disconnect":
        code = message.get("code")
        raise WebSocketDisconnect(code if isinstance(code, int) else CLOSE_NORMAL)


def _message_type(text: object) -> str | None:
    if not isinstance(text, str):
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    kind = payload.get("type") if isinstance(payload, dict) else None
    return kind if isinstance(kind, str) else None
