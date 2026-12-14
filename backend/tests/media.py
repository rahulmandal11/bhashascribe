"""Synthetic media for tests: tones written in the formats users upload.

Nothing here is recorded speech, so fixtures carry no copyright or privacy concerns.
"""

import wave
from pathlib import Path

import av
import numpy as np

RATE = 16_000


def tone(seconds: float, rate: int = RATE, freq: float = 440.0) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def write_wav(path: Path, seconds: float, rate: int = RATE) -> Path:
    pcm = (tone(seconds, rate) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(pcm.tobytes())
    return path


def _audio_stream(container: av.container.OutputContainer, codec: str) -> av.audio.AudioStream:
    stream = container.add_stream(codec, rate=48_000)
    assert isinstance(stream, av.audio.AudioStream)
    return stream


def _encode_audio(
    container: av.container.OutputContainer, stream: av.audio.AudioStream, seconds: float
) -> None:
    rate = stream.codec_context.sample_rate
    samples = tone(seconds, rate)
    size = stream.codec_context.frame_size or 1024
    # PyAV converts to the encoder's sample format; AAC only takes planar input.
    sample_format = "fltp" if stream.codec_context.name == "aac" else "flt"
    for i in range(0, len(samples), size):
        frame = av.AudioFrame.from_ndarray(
            samples[np.newaxis, i : i + size], format=sample_format, layout="mono"
        )
        frame.sample_rate = rate
        frame.pts = i
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)


def write_audio(path: Path, codec: str, seconds: float) -> Path:
    """Encode a tone with `codec` into the container implied by `path`'s suffix."""
    with av.open(str(path), "w") as container:
        _encode_audio(container, _audio_stream(container, codec), seconds)
    return path


def write_video(path: Path, seconds: float, *, with_audio: bool = True) -> Path:
    """A tiny MPEG-4 video, optionally with an AAC audio track."""
    with av.open(str(path), "w") as container:
        video = container.add_stream("mpeg4", rate=10)
        assert isinstance(video, av.video.VideoStream)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        # Every stream must exist before the first packet is muxed.
        audio = _audio_stream(container, "aac") if with_audio else None
        for i in range(int(seconds * 10)):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), (i * 20) % 255, dtype=np.uint8), format="rgb24"
            )
            frame.pts = i
            for packet in video.encode(frame):
                container.mux(packet)
        for packet in video.encode(None):
            container.mux(packet)
        if audio is not None:
            _encode_audio(container, audio, seconds)
    return path
