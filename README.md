# BhashaScribe

Speech recognition for five Indian languages: **Hindi, Bengali, Marathi, Gujarati and Tamil**.
Talk into the microphone and the words appear as you speak, or upload a recording and get a
timed transcript you can play back, correct and export. Every transcript can also be translated
to English and read in Roman script.

The model is Whisper small fine-tuned with LoRA on about 18 hours of speech per language. It
makes less than half the word errors of the original Whisper small, and fewer than Whisper
large-v3, a model ten times its size, while running on an ordinary CPU.

[![Demo video](docs/media/demo-preview.gif)](docs/media/demo.mp4)

▶ [Watch the full demo with narration](docs/media/demo.mp4) (5 minutes, every feature)

## Results

Word error rate (lower is better) on held-out test sets. Kathbath noisy is the Kathbath test set
recorded over real-world phone lines and in noisy rooms.

| Test set | Whisper small | Whisper large-v3 | **BhashaScribe** |
|---|---|---|---|
| FLEURS | 90.0% | 58.5% | **40.0%** |
| Kathbath | 92.0% | 56.6% | **33.9%** |
| Kathbath noisy | 92.6% | 59.3% | **37.4%** |

Per language on FLEURS:

| | Hindi | Bengali | Marathi | Gujarati | Tamil |
|---|---|---|---|---|---|
| Whisper small | 53.3% | 111.4% | 105.5% | 110.3% | 69.3% |
| Whisper large-v3 | 27.4% | 76.1% | 74.9% | 68.0% | 45.9% |
| **BhashaScribe** | **22.7%** | **46.5%** | **34.7%** | **56.3%** | **39.8%** |

- **Language detection** is right 99.3% of the time across the five languages, against 87.4%
  for Whisper small and 88.7% for large-v3. The base models mostly confuse Marathi with Hindi.
- **Live mode** shows the first words about 1.2 s after speech starts and settles a sentence
  about 2.2 s after the speaker stops (median, on two CPU threads). It loses about 6 word error
  points against file mode, which sees each sentence whole.
- Word error rates above 100% mean the base model wrote more wrong words than the reference
  has, usually by answering in the wrong script or repeating itself.

The app's Benchmarks page charts all of this, including accuracy in noise and the language
confusion matrix. The raw numbers are in [`evaluation/results`](evaluation/results).

## Features

**Live transcription**
- Streams microphone audio and shows tentative words (grey) that settle into final text.
- Detects the language on its own, or you can fix it in advance.
- Optional English translation under each sentence.
- Caption mode: full screen, large text, for presentations and calls.
- Keyboard shortcuts: <kbd>Space</kbd> to start and stop, <kbd>Ctrl</kbd>+<kbd>C</kbd> to copy.

**File transcription**
- Upload audio or video (MP3, WAV, M4A, OGG, OPUS, FLAC, WebM, MP4, MKV, MOV), record in the
  browser, or try one of the included sample clips.
- A waveform player highlights the sentence being spoken; click a timestamp to jump to it.
- Transcript and English translation side by side.

**Every transcript**
- Click any word to correct it.
- Roman script view (ISO 15919), for readers who do not know the script.
- Words the model is unsure of can be underlined.
- Copy, or download as TXT, SRT subtitles or JSON.
- Thumbs up or down, with an optional correction, to collect feedback.

**Also**
- History of past sessions, kept only in your browser (IndexedDB), with rename and delete.
- English and Hindi interface, light and dark themes, works on phones.

## How it works

```mermaid
flowchart LR
    subgraph Browser["Web app (Next.js)"]
        Mic["Microphone<br/>AudioWorklet, 16 kHz PCM"]
        Upload["File upload<br/>or recording"]
        UI["Transcript view<br/>edit, export, history"]
    end
    subgraph API["Backend (FastAPI)"]
        WS["/api/v1/stream<br/>WebSocket"]
        REST["/api/v1/transcribe<br/>REST"]
        VAD["Silero VAD"]
        Model["Whisper small + LoRA<br/>CTranslate2, int8"]
        Roman["Romanisation"]
    end
    Mic -- "250 ms frames" --> WS
    Upload --> REST
    WS --> VAD
    REST --> VAD
    VAD --> Model
    Model --> Roman
    Roman -- "partials, finals" --> UI
    Roman -- "segments, words" --> UI
```

**Training** ([`training/`](training), [`notebooks/kaggle_train.ipynb`](notebooks/kaggle_train.ipynb))
- Data: FLEURS (read speech, about 10 h per language) and Kathbath (crowd-sourced speech, about
  8 h per language), streamed from the Hugging Face Hub. Smaller languages are up-weighted so
  each one gets a fair share.
- Augmentation makes the model robust to real recordings: background noise from MUSAN at 0 to
  20 dB, a phone-line band-pass, low-bitrate MP3 and Opus round trips, gain and speed changes.
- About 18% of FLEURS clips are also used as speech-to-English examples, so the same model
  translates.
- LoRA (rank 32) on all attention and feed-forward layers of Whisper small, 2.5 epochs on a
  free Kaggle T4. The adapter is merged and converted to CTranslate2 with 8-bit weights
  (238 MB), published at
  [huggingface.co/rahulmandal11/bhashascribe-whisper-small-ct2](https://huggingface.co/rahulmandal11/bhashascribe-whisper-small-ct2).

**File mode** ([`backend/app/services/inference.py`](backend/app/services/inference.py))
- Silero VAD finds the speech, which is grouped into clips of up to 28 seconds at natural pauses.
- Each clip is decoded with beam search. If a decode stops early, the rest of the clip is
  decoded again from the last aligned word, so long monologues are not cut short.
- Word timings come from cross-attention alignment; repetition loops are detected and trimmed.

**Live mode** ([`docs/live-protocol.md`](docs/live-protocol.md))
- The browser sends 16 kHz PCM in 250 ms frames over a WebSocket.
- About once a second the current sentence is decoded again; words that two decodes in a row
  agree on are shown as settled (LocalAgreement-2), the rest stay tentative.
- When VAD hears 0.7 s of silence, the sentence is decoded once more and sent as final, with its
  translation if requested.
- A server serves a fixed number of live sessions; when they are all taken, the app offers
  File mode instead.

**Web app** ([`frontend/`](frontend))
- Next.js 15, React 19, TypeScript, Tailwind CSS and shadcn/ui; next-intl for the English and
  Hindi interface; wavesurfer.js for the player; Recharts for the benchmarks.

## Running it locally

You need [uv](https://docs.astral.sh/uv/), GNU Make and Node.js 20 or newer. The first start
downloads the model (238 MB) from the Hugging Face Hub.

```bash
git clone https://github.com/rahulmandal11/bhashascribe.git
cd bhashascribe
make setup        # Python dependencies and git hooks
make dev          # backend on http://localhost:7860
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev       # web app on http://localhost:3000
```

Open [http://localhost:3000](http://localhost:3000) and allow the microphone. The green dot in
the header shows the backend is reachable.

**With Docker** instead, one command builds and starts both:

```bash
docker compose up --build    # http://localhost:3000
```

### Configuration

The backend reads `BHASHASCRIBE_*` environment variables (see
[`backend/app/core/config.py`](backend/app/core/config.py)); the useful ones:

| Variable | Default | Purpose |
|---|---|---|
| `BHASHASCRIBE_MODEL_ID` | `rahulmandal11/bhashascribe-whisper-small-ct2` | Hub id or local path of the CTranslate2 model |
| `BHASHASCRIBE_DEVICE` | `cpu` | `cuda` to decode on a GPU |
| `BHASHASCRIBE_CPU_THREADS` | `0` (all cores) | Threads for decoding |
| `BHASHASCRIBE_MAX_LIVE_SESSIONS` | `2` | Live sessions served at once |
| `BHASHASCRIBE_CORS_ORIGINS` | `["http://localhost:3000"]` | Origins allowed to call the API |

The web app reads `NEXT_PUBLIC_API_URL` (default `http://localhost:7860`).

## Reproducing the results

```bash
make data         # download and prepare the training and test sets
make train        # LoRA fine-tuning (a 16 GB GPU, or the Kaggle notebook)
make eval         # all evaluation suites, written to evaluation/results
```

`make data-smoke`, `make train-smoke` and `make eval-smoke` run tiny versions of each step in a
few minutes on a CPU. `make lint` and `make test` run ruff, mypy and pytest across all packages;
CI runs them, plus the web app's lint, type check and build, on every push.

## Repository layout

| Path | Contents |
|---|---|
| [`training/`](training) | Data pipeline, augmentation, LoRA fine-tuning, model export |
| [`notebooks/`](notebooks) | Kaggle notebook that ran the training |
| [`evaluation/`](evaluation) | Evaluation harness and the committed results |
| [`backend/`](backend) | FastAPI service: REST transcription and WebSocket live streaming |
| [`frontend/`](frontend) | Next.js web app |
| [`docs/`](docs) | Live protocol reference and demo media |
| [`scripts/`](scripts) | Records the narrated demo video from the running app |

## Limitations

- Gujarati and Bengali are still the weakest languages, at 56% and 47% word error rate on FLEURS.
- English translation is rough (5 BLEU, like the base model): the training mix has few
  translation examples, so treat it as a gist.
- Live mode needs a reasonably fast CPU: on two threads, one speaker is smooth and two lag
  noticeably.

## Credits

Training and test data from [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0)
and [Kathbath](https://github.com/AI4Bharat/IndicSUPERB) by AI4Bharat; noise from
[MUSAN](https://www.openslr.org/17/). The sample clips in the web app are from the FLEURS test
set.

## Licence

MIT, see [LICENSE](LICENSE).
