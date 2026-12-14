"""Evaluation results served to the frontend; the committed JSON is the single source."""

import json
from pathlib import Path
from typing import Any

SUITES = ("asr", "noise", "lid", "translation", "latency", "fairness", "streaming")


def load_benchmarks(folder: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for suite in SUITES:
        path = folder / f"{suite}.json"
        if path.is_file():
            results[suite] = json.loads(path.read_text(encoding="utf-8"))
    return results
