"""Per-utterance prediction files (JSONL), appended as they are produced.

A long run that is interrupted resumes from the last written line instead of
starting over, and metrics can be recomputed later without re-decoding.
"""

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from tqdm import tqdm

from bhashascribe_eval.eval_sets import Utterance

Record = dict[str, Any]


def read_records(path: Path) -> list[Record]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_cached(
    path: Path,
    utterances: Iterable[Utterance],
    predict: Callable[[Utterance], Record],
    *,
    total: int | None = None,
    desc: str = "",
) -> list[Record]:
    """Return one record per utterance, predicting only those not already in `path`."""
    cached = {r["id"]: r for r in read_records(path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []
    with path.open("a", encoding="utf-8") as out:
        for utt in tqdm(utterances, total=total, desc=desc, leave=False):
            record = cached.get(utt.id)
            if record is None:
                record = {"id": utt.id, **predict(utt)}
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            records.append(record)
    return records
