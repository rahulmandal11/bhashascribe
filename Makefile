.DEFAULT_GOAL := help

.PHONY: help setup install lint format typecheck test dev clean

help:
	@echo "setup      install all dependencies and git hooks"
	@echo "install    install dependencies only (used by CI)"
	@echo "lint       ruff lint + format check, mypy"
	@echo "format     apply ruff fixes and formatting"
	@echo "test       run all Python test suites"
	@echo "dev        run the backend with auto-reload on :7860"
	@echo "clean      remove tool caches"

setup: install
	uv run pre-commit install

install:
	uv sync --all-packages --locked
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
	cd backend && uv run mypy app tests

test:
	cd training && uv run pytest
	cd evaluation && uv run pytest
	cd backend && uv run pytest

dev:
	cd backend && uv run uvicorn app.main:app --reload --port 7860

clean:
	uv run python -c "import pathlib, shutil; [shutil.rmtree(p) for n in ('.mypy_cache', '.pytest_cache', '.ruff_cache', '__pycache__') for p in pathlib.Path('.').rglob(n) if p.is_dir() and '.venv' not in p.parts]"
