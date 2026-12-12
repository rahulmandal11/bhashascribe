# BhashaScribe

Live and file-based speech recognition for Hindi, Bengali, Marathi, Gujarati and Tamil, with
automatic language detection and English translation. Built on Whisper-small fine-tuned with LoRA
for noisy, real-world Indian audio.

> Work in progress. Results, demo link and full documentation will land here as the project
> develops.

## Repository layout

| Path | Contents |
|---|---|
| `training/` | Data pipeline, augmentation, LoRA fine-tuning, model export |
| `evaluation/` | Evaluation harness and committed results |
| `backend/` | FastAPI service (REST + WebSocket live streaming) |
| `frontend/` | Next.js web app |
| `notebooks/` | Kaggle training notebook |

## Development

Requires [uv](https://docs.astral.sh/uv/) and GNU Make.

```bash
make setup   # install dependencies and git hooks
make lint    # ruff + mypy
make test    # pytest across all packages
make dev     # backend on http://localhost:7860
```

Copy `.env.example` to `.env` and fill in tokens as needed.

## Licence

MIT, see [LICENSE](LICENSE).
