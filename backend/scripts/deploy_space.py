"""Publish the backend to a Hugging Face Space (Docker SDK).

The Space gets the same layout as this repository's root build context, so
backend/Dockerfile works there unchanged:

    Dockerfile, README.md (Space card), backend/{pyproject.toml,uv.lock,app/},
    evaluation/results/*.json

Usage (from backend/):
    uv run python scripts/deploy_space.py --space <user>/bhashascribe-api \
        --cors-origin https://bhashascribe.vercel.app --var BHASHASCRIBE_CPU_THREADS=2

The token comes from HF_TOKEN or a saved `hf auth login`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[2]

CARD = """---
title: BhashaScribe API
sdk: docker
app_port: 7860
license: mit
short_description: Speech recognition for five Indian languages
---

# BhashaScribe API

FastAPI service behind the BhashaScribe web app: file transcription and live
streaming over a WebSocket for Hindi, Bengali, Marathi, Gujarati and Tamil, with
English translation.

- `GET /api/v1/health`
- `POST /api/v1/transcribe`
- `WS /api/v1/stream`
- `GET /docs` for the OpenAPI reference

Source: {repo}
"""


def stage(target: Path, repo_url: str) -> None:
    shutil.copy(ROOT / "backend" / "Dockerfile", target / "Dockerfile")
    (target / "README.md").write_text(CARD.format(repo=repo_url), encoding="utf-8")
    backend = target / "backend"
    backend.mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(ROOT / "backend" / name, backend / name)
    shutil.copytree(
        ROOT / "backend" / "app",
        backend / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    results = target / "evaluation" / "results"
    results.mkdir(parents=True)
    for path in sorted((ROOT / "evaluation" / "results").glob("*.json")):
        shutil.copy(path, results / path.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", required=True, help="<user>/<name> of the Space")
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        help="Origin allowed to call the API; repeat for several. Kept as is if omitted.",
    )
    parser.add_argument(
        "--var",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="Space variable to set, e.g. BHASHASCRIBE_CPU_THREADS=2; repeat for several.",
    )
    parser.add_argument("--repo-url", default="https://github.com/rahulmandal11/bhashascribe")
    parser.add_argument("--message", default="Deploy backend")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    variables = dict(item.split("=", 1) for item in args.var)
    if args.cors_origin:
        variables["BHASHASCRIBE_CORS_ORIGINS"] = json.dumps(args.cors_origin)
    for name, value in variables.items():
        # Setting a variable restarts the Space with it.
        api.add_space_variable(args.space, name, value)

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        stage(target, args.repo_url)
        api.upload_folder(
            repo_id=args.space,
            repo_type="space",
            folder_path=target,
            commit_message=args.message,
            # Drop files that no longer exist here, such as deleted modules.
            delete_patterns=["backend/**", "evaluation/**"],
        )
    print(f"https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
