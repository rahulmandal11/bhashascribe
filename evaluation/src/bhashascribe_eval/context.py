import json
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from datasets import Dataset

from bhashascribe_eval.config import EvalConfig
from bhashascribe_eval.eval_sets import TestSetName, load_test_set
from bhashascribe_eval.systems import WhisperSystem

NORMALISER_NOTE = (
    "References and hypotheses are scored after the same normalisation: Unicode NFC, "
    "zero-width characters removed, indic-nlp-library script normaliser, native digits "
    "mapped to ASCII, punctuation removed, Latin case-folded, whitespace collapsed. "
    "CER ignores spaces."
)


@dataclass
class EvalContext:
    """Shared state for one evaluation run: config, paths, loaded models and test sets."""

    config: EvalConfig
    root: Path
    results_name: str = "results"
    _systems: dict[str, WhisperSystem] = field(default_factory=dict)
    _sets: dict[tuple[str, str], Dataset] = field(default_factory=dict)

    @property
    def results_dir(self) -> Path:
        return self.root / self.results_name

    def predictions_path(self, system: str, suite: str, name: str) -> Path:
        return self.results_dir / "predictions" / system / suite / f"{name}.jsonl"

    def system(self, name: str) -> WhisperSystem:
        if name not in self._systems:
            # Keep one model resident: a 6 GB GPU cannot hold small and large-v3 together.
            self._systems.clear()
            spec = self.config.systems[name]
            self._systems[name] = WhisperSystem(
                name,
                spec.model,
                device=self.config.device,
                compute_type=spec.compute_type,
                beam_size=self.config.beam_size,
            )
        return self._systems[name]

    def test_set(self, name: TestSetName, language: str, limit: int | None = None) -> Dataset:
        key = (name, language)
        if key not in self._sets:
            self._sets[key] = load_test_set(
                name,
                language,
                data_root=self.config.data_root,
                cache_dir=self.config.cache_dir,
                max_samples=self.config.max_samples_per_set,
                seed=self.config.seed,
            )
        ds = self._sets[key]
        return ds if limit is None or limit >= len(ds) else ds.select(range(limit))

    def available_sets(self) -> list[TestSetName]:
        return [name for name in self.config.test_sets if self._set_ready(name)]

    def _set_ready(self, name: TestSetName) -> bool:
        if name == "fleurs_test":
            return True
        variant = "clean" if name == "kathbath_clean" else "noisy"
        return (self.config.data_root / "kathbath" / variant).is_dir()

    def meta(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": _git_commit(self.root),
            "systems": {n: self.system_info(n) for n in self.config.systems},
            "languages": list(self.config.languages),
            "max_samples_per_set": self.config.max_samples_per_set,
            "seed": self.config.seed,
            "normaliser": NORMALISER_NOTE,
        }

    def system_info(self, name: str) -> dict[str, Any]:
        spec = self.config.systems[name]
        return {
            "model": spec.model,
            "max_samples": spec.max_samples,
            "beam_size": self.config.beam_size,
        }

    def write_json(self, filename: str, payload: dict[str, Any]) -> Path:
        path = self.results_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def read_json(self, filename: str) -> dict[str, Any]:
        path = self.results_dir / filename
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True
        )
    except OSError:
        return None
    return out.stdout.strip() or None
