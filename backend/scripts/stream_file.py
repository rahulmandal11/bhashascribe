"""Stream an audio file to the live endpoint as a browser would, and print the replies.

    uv run python scripts/stream_file.py clip.wav --language auto --translate
    uv run python scripts/stream_file.py clip.wav --url wss://<space>.hf.space/api/v1/stream

Audio is sent as 16 kHz mono PCM16 in 250 ms frames at real-time pace
(`--fast` sends it as quickly as the server takes it).
"""

import argparse
import asyncio
import json
import time

import numpy as np
from faster_whisper.audio import decode_audio
from websockets.asyncio.client import connect

SAMPLE_RATE = 16_000


async def stream(args: argparse.Namespace) -> None:
    audio = decode_audio(args.path, sampling_rate=SAMPLE_RATE)
    # Trailing silence lets the server detect the end of the last sentence.
    audio = np.concatenate([audio, np.zeros(int(SAMPLE_RATE * args.tail), np.float32)])
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    step = int(SAMPLE_RATE * args.chunk_ms / 1000) * 2

    async with connect(args.url, max_size=2**22) as ws:
        start = {"type": "start", "language": args.language, "translate": args.translate}
        await ws.send(json.dumps(start))
        t0 = time.perf_counter()

        async def send() -> None:
            for i in range(0, len(pcm), step):
                await ws.send(pcm[i : i + step])
                if not args.fast:
                    # Pace against the clock so slow sends do not drift.
                    ahead = (i + step) / (2 * SAMPLE_RATE) - (time.perf_counter() - t0)
                    if ahead > 0:
                        await asyncio.sleep(ahead)
            await ws.send(json.dumps({"type": "stop"}))

        sender = asyncio.create_task(send())
        finals: dict[int, str] = {}
        async for raw in ws:
            msg = json.loads(raw)
            at = f"{time.perf_counter() - t0:6.2f}s"
            if msg["type"] == "partial":
                print(f"{at} partial  [{msg['committed']}] {msg['text']}")
            elif msg["type"] == "final":
                finals[msg["id"]] = msg["text"]
                print(f"{at} final {msg['id']} {msg['start']:.2f}-{msg['end']:.2f} {msg['text']}")
            else:
                print(f"{at} {json.dumps(msg, ensure_ascii=False)}")
            if msg["type"] == "done":
                break
        await sender
    print("\n" + " ".join(finals[k] for k in sorted(finals)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path")
    parser.add_argument("--url", default="ws://127.0.0.1:7860/api/v1/stream")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--translate", action="store_true")
    parser.add_argument("--chunk-ms", type=int, default=250)
    parser.add_argument("--tail", type=float, default=1.5, help="seconds of silence appended")
    parser.add_argument("--fast", action="store_true", help="send faster than real time")
    asyncio.run(stream(parser.parse_args()))


if __name__ == "__main__":
    main()
