.DEFAULT_GOAL := help

.PHONY: help setup install lint format typecheck test data data-smoke train train-smoke eval eval-smoke dev clean

help:
	@echo "setup      install all dependencies and git hooks"
	@echo "install    install dependencies only (used by CI; CPU PyTorch)"
	@echo "lint       ruff lint + format check, mypy"
	@echo "format     apply ruff fixes and formatting"
	@echo "test       run all Python test suites"
	@echo "data       build the processed training/dev sets (training/configs/data.yaml)"
	@echo "data-smoke tiny data build for a quick end-to-end check"
	@echo "train      LoRA fine-tuning (training/configs/train_small_lora.yaml; meant for a GPU)"
	@echo "train-smoke four CPU training steps on tiny data"
	@echo "eval       run every evaluation suite and render plots (evaluation/configs/eval.yaml)"
	@echo "eval-smoke evaluation on 8 utterances per set"
	@echo "dev        run the backend with auto-reload on :7860"
	@echo "clean      remove tool caches"

setup: install
	uv run pre-commit install

install:
	uv sync --all-packages --all-extras --locked
	cd backend && uv sync --locked

lint: typecheck
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	cd training && uv run mypy src tests
	cd evaluation && uv run mypy src tests
	cd backend && uv run mypy app tests scripts

test:
	cd training && uv run pytest
	cd evaluation && uv run pytest
	cd backend && uv run pytest

data:
	cd training && uv run python -m bhashascribe_train.data.build --config configs/data.yaml --output ../data/processed --data-root ../data

data-smoke:
	cd training && uv run python -m bhashascribe_train.data.build --config configs/data.yaml --smoke --output ../data/smoke --data-root ../data

train:
	cd training && uv run python -m bhashascribe_train.train --config configs/train_small_lora.yaml

train-smoke:
	cd training && uv run python -m bhashascribe_train.train --config configs/train_small_lora.yaml --smoke --report_to none

eval:
	cd evaluation && uv run python -m bhashascribe_eval.run_all --config configs/eval.yaml

eval-smoke:
	cd evaluation && uv run python -m bhashascribe_eval.run_all --config configs/eval.yaml --max-samples 8 --systems whisper-small --no-prepare

dev:
	cd backend && uv run uvicorn app.main:app --reload --port 7860

clean:
	uv run python -c "import pathlib, shutil; [shutil.rmtree(p) for n in ('.mypy_cache', '.pytest_cache', '.ruff_cache', '__pycache__') for p in pathlib.Path('.').rglob(n) if p.is_dir() and '.venv' not in p.parts]"
