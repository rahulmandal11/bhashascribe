"""Upload handling: size limits, container probing and decoding to 16 kHz mono.

Decoding goes through PyAV (FFmpeg's libraries, bundled with faster-whisper), so
the same path reads browser recordings, voice notes and the audio track of videos.
User audio is only ever held in a temporary file that the caller deletes.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import numpy.typing as npt
from fastapi import UploadFile
from faster_whisper.audio import decode_audio

from app.core.errors import ApiError

SAMPLING_RATE = 16_000
AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".oga", ".opus", ".flac", ".aac"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov"})
# WebM is what browsers record, with or without a video track; probing decides.
EITHER_EXTENSIONS = frozenset({".webm"})
SUPPORTED_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS | EITHER_EXTENSIONS
_CHUNK = 1 << 20


@dataclass(frozen=True)
class DecodedAudio:
    samples: npt.NDArray[np.float32]
    duration_sec: float
    has_video: bool


def extension_of(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(ext.lstrip(".") for ext in SUPPORTED_EXTENSIONS))
        raise ApiError(
            415, "unsupported_media_type", f"Unsupported file type; use one of: {allowed}."
        )
    return suffix


async def save_upload(upload: UploadFile, max_bytes: int) -> Path:
    """Stream the upload to a temporary file, refusing anything over `max_bytes`."""
    suffix = extension_of(upload.filename)
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        path = Path(tmp.name)
        written = 0
        try:
            while chunk := await upload.read(_CHUNK):
                written += len(chunk)
                if written > max_bytes:
                    raise ApiError(
                        413, "file_too_large", f"File is larger than {max_bytes / 2**20:.0f} MB."
                    )
                tmp.write(chunk)
        except BaseException:
            tmp.close()
            path.unlink(missing_ok=True)
            raise
    if written == 0:
        path.unlink(missing_ok=True)
        raise ApiError(400, "empty_file", "The uploaded file is empty.")
    return path


def probe(path: Path) -> tuple[bool, bool, float | None]:
    """(has_audio, has_video, container duration in seconds if known)."""
    try:
        with av.open(str(path)) as container:
            has_audio = any(s.type == "audio" for s in container.streams)
            has_video = any(s.type == "video" for s in container.streams)
            duration = container.duration / 1_000_000 if container.duration else None
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise ApiError(422, "decode_failed", "Could not read the file as audio or video.") from exc
    return has_audio, has_video, duration


def load_audio(
    path: Path, *, size_bytes: int, max_audio_bytes: int, max_duration_sec: float
) -> DecodedAudio:
    has_audio, has_video, duration = probe(path)
    if not has_audio:
        raise ApiError(422, "no_audio_track", "The file has no audio track.")
    if not has_video and size_bytes > max_audio_bytes:
        raise ApiError(
            413, "file_too_large", f"Audio files are limited to {max_audio_bytes / 2**20:.0f} MB."
        )
    too_long = ApiError(
        413, "audio_too_long", f"Audio is limited to {max_duration_sec / 60:g} minutes."
    )
    if duration is not None and duration > max_duration_sec + 1:
        raise too_long
    try:
        samples = decode_audio(str(path), sampling_rate=SAMPLING_RATE)
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise ApiError(422, "decode_failed", "Could not decode the audio track.") from exc
    seconds = len(samples) / SAMPLING_RATE
    if seconds == 0:
        raise ApiError(422, "decode_failed", "The audio track is empty.")
    if seconds > max_duration_sec + 1:
        raise too_long
    return DecodedAudio(samples.astype(np.float32, copy=False), round(seconds, 3), has_video)
