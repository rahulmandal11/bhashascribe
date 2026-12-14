# Live transcription protocol

`WS /api/v1/stream` turns microphone audio into text while the speaker is talking.

## Session

1. Open the WebSocket. Browsers must connect from an allowed origin
   (`BHASHASCRIBE_CORS_ORIGINS`); other origins are refused.
2. Send a start message within 10 s:

   ```json
   {"type": "start", "language": "auto", "translate": true, "sample_rate": 16000}
   ```

   `language` is `auto` or one of `hi`, `bn`, `mr`, `gu`, `ta`.
3. Send audio as binary frames of 16 kHz mono 16-bit little-endian PCM, about
   250 ms each (8000 bytes). Frames over 2 s are rejected.
4. Send `{"type": "stop"}`. The server finishes the sentence in progress, sends
   `done` and closes the connection.

The client may send `{"type": "ping"}` at any time and gets `{"type": "pong"}`.
The server also sends WebSocket-level pings.

## Server messages

| Message | Meaning |
|---|---|
| `{"type": "ready", "sample_rate": 16000, "max_session_sec": 300}` | Start accepted; send audio |
| `{"type": "language", "code": "mr", "confidence": 0.99}` | Language fixed for the session (only with `auto`) |
| `{"type": "partial", "id": 3, "committed": "...", "text": "..."}` | Sentence in progress. `committed` will not change; `text` may |
| `{"type": "final", "id": 3, "start": 12.4, "end": 16.9, "text": "...", "text_roman": "...", "words": [...]}` | Finished segment; never changes. Replaces the partial with the same `id` |
| `{"type": "translation", "id": 3, "text": "..."}` | English for final segment `id` (when `translate` is on) |
| `{"type": "error", "code": "...", "message": "..."}` | See below |
| `{"type": "done"}` | Everything said before `stop` has been finalised |

Times are seconds from the start of the stream. `words` holds
`{"word", "start", "end", "probability"}`. One sentence may produce several
finals (ids `3`, `4`, ...), and an empty partial clears tentative text that
turned out to be noise.

A client can render the transcript as all finals in id order, followed by the
current partial: its `committed` part in normal text and its `text` part dimmed.

## Errors

| Code | When | Connection |
|---|---|---|
| `model_loading` | The server is still starting | Closed (1013) |
| `busy` | All live slots are taken; retry later or upload a file | Closed (1013) |
| `invalid_start`, `unsupported_language`, `unsupported_sample_rate` | Bad start message | Closed (1008) |
| `invalid_message` | A text frame that is not `ping` or `stop` | Closed (1008) |
| `frame_too_large` | An audio frame over 2 s | Closed (1009) |
| `idle_timeout` | No audio for 30 s | Closed (1000) |
| `session_limit` | 5 minutes of audio reached | Stays open until `done` |
| `internal_error` | Unexpected failure | Closed (1011) |

`GET /api/v1/health` reports `live_sessions` and `live_sessions_limit`, so the
client can show that live mode is busy before connecting.

## How it works

- **Voice activity.** Silero VAD (the model bundled with faster-whisper) scores
  every 32 ms frame. Speech starts an utterance, and 0.7 s of silence ends it.
- **Partials.** About once a second the utterance so far is decoded greedily.
  The committed words are forced as a prefix, and LocalAgreement-2 commits the
  words that two consecutive decodes agree on. The interval stretches when
  decoding falls behind.
- **Finals.** When the utterance ends, it is decoded once more and
  force-aligned for word timings, then translated if requested. The committed
  words are forced as a prefix here too, so only the rest of the sentence is
  generated. That matters because Indic scripts take 12-31 tokens per second of
  speech. Finals use greedy decoding by default: on ten FLEURS clips each, beam
  search (5) was 2.6 WER points better for Hindi and 1.3 worse for Bengali,
  and took two to three times as long on a CPU.
  Set `BHASHASCRIBE_LIVE_FINAL_BEAM_SIZE=5` on a GPU server.
- **Long sentences.** An utterance longer than 12 s is committed up to its last
  complete word, so memory and decode time stay bounded. 12 s fits Whisper's
  448-token limit even for Gujarati, which uses about 31 tokens per second.
- **Short encoder window.** Whisper pads every input to 30 s, which costs a
  full encoder pass on a CPU however short the audio. Live decodes pad the
  utterance to 8 s instead, since much shorter windows often decode to nothing.
  This is 2-4x faster. File uploads keep the full window.
- **Language.** With `auto`, a few seconds of audio are not enough to tell, say,
  Marathi from Hindi. So the language is fixed from the first sentence of at
  least 2 s, or after 6 s of continuous speech, and partials start after that.
  Choosing the language gives text from the first second.
- **Privacy.** Audio is processed in memory and never stored.

## Measured performance

From `evaluation/results/streaming.json`: 10 FLEURS test clips per language,
streamed in 250 ms frames at real-time pace to a backend limited to 2 CPU
threads (a laptop i5-12450HX standing in for a 2-vCPU cloud instance such as a
Hugging Face Space), with the language given and default live settings. The
same clips were posted to `/transcribe` on the same server for the file-mode
comparison.

| | Hindi | Bengali | Marathi | Gujarati | Tamil | All |
|---|---|---|---|---|---|---|
| WER, live | 27.7% | 54.6% | 31.8% | 37.4% | 37.1% | 37.7% |
| WER, file | 24.2% | 36.8% | 28.6% | 35.1% | 34.0% | 31.7% |
| First text, p50 | 1.2 s | 1.3 s | 1.2 s | 1.3 s | 1.2 s | 1.2 s |
| Final after speech ends, p50 | 1.8 s | 2.4 s | 2.0 s | 3.9 s | 1.4 s | 2.2 s |
| Final after speech ends, p95 | 3.2 s | 5.1 s | 2.9 s | 4.5 s | 3.9 s | 4.4 s |

- **Accuracy.** Live mode loses 6 WER points against file mode overall; with 10
  clips per language a single run moves each figure by a point or two. Most of
  the gap is Bengali, where the text is complete but more words are misspelled.
  Decoding the same clips once in the short live window with greedy search costs
  only about 2 points, so the rest comes from streaming itself: sentences are
  split at pauses and each piece is decoded without the words that follow it.
- **Latency.** Text first appears about 1.2 s after speech starts. A sentence is
  final about 2.2 s after the speaker stops (median), which includes the 0.7 s
  pause the server waits for. Gujarati is slowest because its script takes the
  most tokens per second of speech.
- **Flicker.** About 21% of tentative text is rewritten by the next update, as
  expected for words shown before they are settled.
- **Capacity.** With one session the 95th percentile final latency was 4.4 s
  (median 2.7 s); with two it was 9.8 s and with three 14.3 s. A 2-vCPU server
  therefore serves one live speaker comfortably and two with noticeable lag,
  which is why the default cap is two and a third user is sent to File mode.

Try it from the command line against a running backend:

```bash
cd backend
uv run python scripts/stream_file.py clip.wav --language mr --translate
```
