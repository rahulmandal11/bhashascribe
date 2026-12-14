"""Live mode (section 6.9): stream test clips through the backend's WebSocket.

Each FLEURS test clip is sent as 16 kHz PCM16 in 250 ms frames at real-time
pace, followed by a little silence and `stop`, exactly as the browser client
does. The same clip is posted to `/transcribe` for the offline transcript, so
both modes are scored on the same server, model and audio.

The backend must already be running, e.g. from `backend/`:

    BHASHASCRIBE_MODEL_ID=../data/models/bhashascribe-whisper-small/ct2 \\
    BHASHASCRIBE_CPU_THREADS=2 BHASHASCRIBE_MAX_LIVE_SESSIONS=4 \\
    BHASHASCRIBE_TRANSCRIBE_RATE_LIMIT=1000/minute \\
    uv run uvicorn app.main:app --port 7860

Latency is measured on the stream's own clock (audio time sent so far), which
equals wall time at real-time pace:

- first-word latency: speech onset (Silero VAD on the clip) to the first text shown;
- finalisation latency: the clip's last speech (Silero VAD) to the arrival of
  the final that completes it, including the pause the server waits for before
  deciding the speaker has stopped;
- flicker: share of already-shown partial text rewritten by the next partial.
"""

import asyncio
import io
import json
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
import numpy as np
import numpy.typing as npt
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from websockets.asyncio.client import connect

from bhashascribe_eval.asr_metrics import score_utterances, summarize
from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import Utterance, iter_utterances
from bhashascribe_eval.predictions import Record, run_cached
from bhashascribe_train.data.schema import SAMPLING_RATE

_TERMINAL = {"done"}


@dataclass(frozen=True)
class Event:
    at: float
    message: dict[str, Any]


class SessionRefused(RuntimeError):
    pass


def to_pcm(audio: npt.NDArray[np.float32]) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


async def stream_clip(
    url: str,
    audio: npt.NDArray[np.float32],
    language: str,
    *,
    chunk_ms: int,
    tail_sec: float,
    realtime: bool,
) -> list[Event]:
    """Stream one clip and return every server message with its arrival time."""
    padded = np.concatenate([audio, np.zeros(int(tail_sec * SAMPLING_RATE), np.float32)])
    pcm = to_pcm(padded)
    step = SAMPLING_RATE * chunk_ms // 1000 * 2
    async with connect(url, max_size=2**22, open_timeout=30) as ws:
        await ws.send(json.dumps({"type": "start", "language": language, "translate": False}))
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise SessionRefused(ready.get("code", "refused"))
        t0 = time.perf_counter()

        async def send() -> None:
            for i in range(0, len(pcm), step):
                await ws.send(pcm[i : i + step])
                if realtime:
                    ahead = (i + step) / (2 * SAMPLING_RATE) - (time.perf_counter() - t0)
                    if ahead > 0:
                        await asyncio.sleep(ahead)
            await ws.send(json.dumps({"type": "stop"}))

        sender = asyncio.create_task(send())
        events: list[Event] = []
        try:
            async for raw in ws:
                message = json.loads(raw)
                events.append(Event(time.perf_counter() - t0, message))
                if message["type"] in _TERMINAL:
                    break
                if message["type"] == "error" and message.get("code") != "session_limit":
                    raise RuntimeError(f"stream failed: {message}")
            await sender
        finally:
            sender.cancel()
    return events


def speech_span(audio: npt.NDArray[np.float32]) -> tuple[float, float]:
    """Seconds where speech starts and ends in a clip."""
    from faster_whisper.vad import get_speech_timestamps

    # No padding: the span should be the speech itself, not 400 ms either side.
    spans = get_speech_timestamps(audio, speech_pad_ms=0)
    if not spans:
        return 0.0, len(audio) / SAMPLING_RATE
    return spans[0]["start"] / SAMPLING_RATE, spans[-1]["end"] / SAMPLING_RATE


def rewrite_rate(previous: str, current: str) -> float:
    """Share of `previous` changed in `current`; text appended at the end is free."""
    if not previous:
        return 0.0
    return Levenshtein.distance(previous, current[: len(previous)]) / len(previous)


def clip_metrics(events: list[Event], onset: float, speech_end: float) -> dict[str, Any]:
    finals = [e for e in events if e.message["type"] == "final"]
    shown: dict[int, str] = {}
    rewrites: list[float] = []
    first_text: float | None = None
    partials = 0
    for event in events:
        msg = event.message
        if msg["type"] == "partial":
            text = f"{msg['committed']} {msg['text']}".strip()
            if not text:
                continue
            partials += 1
            if msg["id"] in shown:
                rewrites.append(rewrite_rate(shown[msg["id"]], text))
            shown[msg["id"]] = text
        elif msg["type"] != "final" or not msg["text"]:
            continue
        if first_text is None:
            first_text = event.at
    return {
        "hyp_stream": " ".join(e.message["text"] for e in finals).strip(),
        "first_word_latency": round(first_text - onset, 3) if first_text is not None else None,
        "finalisation_latency": round(finals[-1].at - speech_end, 3) if finals else None,
        "rewrites": [round(r, 4) for r in rewrites],
        "partials": partials,
        "finals": len(finals),
    }


def offline_transcript(client: httpx.Client, audio: npt.NDArray[np.float32], language: str) -> str:
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLING_RATE, format="WAV", subtype="PCM_16")
    for _ in range(20):
        response = client.post(
            "/api/v1/transcribe",
            files={"file": ("clip.wav", buffer.getvalue(), "audio/wav")},
            data={"language": language, "task": "transcribe"},
        )
        if response.status_code != 429:
            response.raise_for_status()
            return str(response.json()["text"])
        time.sleep(6)  # rate limited; start the server with a higher limit to avoid this
    response.raise_for_status()
    return ""


def http_base(ws_url: str) -> str:
    parts = urlsplit(ws_url)
    scheme = "https" if parts.scheme == "wss" else "http"
    return urlunsplit((scheme, parts.netloc, "", "", ""))


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "n": 0}
    return {
        "p50": round(float(np.percentile(values, 50)), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
        "n": len(values),
    }


def summarise_latency(records: list[Record]) -> dict[str, Any]:
    first = [r["first_word_latency"] for r in records if r["first_word_latency"] is not None]
    final = [r["finalisation_latency"] for r in records if r["finalisation_latency"] is not None]
    rewrites = [x for r in records for x in r["rewrites"]]
    return {
        "first_word_latency_sec": _percentiles(first),
        "finalisation_latency_sec": _percentiles(final),
        "flicker": round(float(np.mean(rewrites)), 4) if rewrites else 0.0,
        "partials_per_clip": round(float(np.mean([r["partials"] for r in records])), 2),
    }


async def _capacity_level(
    url: str,
    clips: list[tuple[Utterance, tuple[float, float]]],
    sessions: int,
    chunk_ms: int,
    tail: float,
) -> dict[str, Any]:
    async def one_session(offset: int) -> list[Record]:
        out = []
        for utt, (onset, end) in clips[offset:] + clips[:offset]:
            events = await stream_clip(
                url, utt.audio, utt.language, chunk_ms=chunk_ms, tail_sec=tail, realtime=True
            )
            out.append(clip_metrics(events, onset, end))
        return out

    results = await asyncio.gather(
        *(one_session(i) for i in range(sessions)), return_exceptions=True
    )
    records = [r for res in results if isinstance(res, list) for r in res]
    refused = sum(isinstance(res, SessionRefused) for res in results)
    failed = [repr(res) for res in results if isinstance(res, BaseException)]
    latency = summarise_latency(records) if records else {}
    return {"sessions": sessions, "refused": refused, "errors": failed, **latency}


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config.streaming
    base = http_base(cfg.url)
    with httpx.Client(base_url=base, timeout=300) as client:
        try:
            health = client.get("/api/v1/health").json()
        except httpx.HTTPError as err:
            raise RuntimeError(
                f"no backend at {base}; start it first (see streaming_eval docstring)"
            ) from err
        if not health.get("model_loaded"):
            raise RuntimeError("the backend has not finished loading its model")

        per_language: dict[str, Any] = {}
        all_records: list[Record] = []
        capacity_clips: list[tuple[Utterance, tuple[float, float]]] = []
        for language in ctx.config.languages:
            ds = ctx.test_set("fleurs_test", language, cfg.clips_per_language)

            def predict(utt: Utterance) -> Record:
                onset, speech_end = speech_span(utt.audio)
                events = asyncio.run(
                    stream_clip(
                        cfg.url,
                        utt.audio,
                        utt.language,
                        chunk_ms=cfg.chunk_ms,
                        tail_sec=cfg.tail_sec,
                        realtime=cfg.realtime,
                    )
                )
                return {
                    "language": utt.language,
                    "ref": utt.text,
                    "duration": round(utt.duration, 3),
                    "onset": round(onset, 3),
                    "speech_end": round(speech_end, 3),
                    "hyp_offline": offline_transcript(client, utt.audio, utt.language),
                    **clip_metrics(events, onset, speech_end),
                }

            records = run_cached(
                ctx.predictions_path("bhashascribe", "streaming", f"fleurs_test-{language}"),
                iter_utterances(ds),
                predict,
                total=len(ds),
                desc=f"streaming {language}",
            )
            refs = [r["ref"] for r in records]
            streaming = summarize(
                score_utterances(refs, [r["hyp_stream"] for r in records], language)
            )
            offline = summarize(
                score_utterances(refs, [r["hyp_offline"] for r in records], language)
            )
            per_language[language] = {
                "streaming": streaming,
                "offline": offline,
                "wer_gap": round(streaming["wer"] - offline["wer"], 4),
                **(summarise_latency(records) if cfg.realtime else {}),
            }
            all_records += records
            for utt in iter_utterances(ds.select(range(min(cfg.capacity_clips, len(ds))))):
                capacity_clips.append((utt, speech_span(utt.audio)))

    def macro(key: str) -> float:
        return round(float(np.mean([v[key]["wer"] for v in per_language.values()])), 4)

    out: dict[str, Any] = {
        "meta": ctx.meta(),
        "server": {"url": cfg.url, "health": health, "note": cfg.server_note},
        "settings": {
            "chunk_ms": cfg.chunk_ms,
            "realtime": cfg.realtime,
            "tail_sec": cfg.tail_sec,
            "clips_per_language": cfg.clips_per_language,
            "language": "given (auto adds the language-lock wait)",
        },
        "languages": per_language,
        "macro": {
            "streaming_wer": macro("streaming"),
            "offline_wer": macro("offline"),
            "wer_gap": round(macro("streaming") - macro("offline"), 4),
        },
    }
    if not cfg.realtime:
        out["latency"] = None
        return out

    out["latency"] = summarise_latency(all_records)
    levels = []
    for sessions in cfg.capacity_levels:
        level = asyncio.run(
            _capacity_level(cfg.url, capacity_clips, sessions, cfg.chunk_ms, cfg.tail_sec)
        )
        levels.append(level)
    within = [
        lv["sessions"]
        for lv in levels
        if not lv["refused"]
        and not lv["errors"]
        and (lv.get("finalisation_latency_sec") or {}).get("p95") is not None
        and lv["finalisation_latency_sec"]["p95"] <= cfg.latency_budget_sec
    ]
    out["capacity"] = {
        "budget_sec": cfg.latency_budget_sec,
        "metric": "p95 finalisation latency",
        "max_sessions_within_budget": max(within) if within else 0,
        "levels": levels,
    }
    return out
