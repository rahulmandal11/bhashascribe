"""Opt-in feedback: text only, appended to JSONL and optionally synced to the Hub.

Free Spaces have no persistent disk, so with `feedback_repo` set a CommitScheduler
pushes the folder to a private dataset repo every few minutes.
"""

import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.schemas.feedback import FeedbackRequest


class FeedbackStore:
    def __init__(self, folder: Path, *, repo_id: str | None = None, every_minutes: float = 10):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        # One file per process so concurrent replicas never write the same file.
        self.path = folder / f"feedback-{uuid.uuid4().hex[:12]}.jsonl"
        self._scheduler: Any = None
        self._lock: Any = threading.Lock()
        if repo_id:
            from huggingface_hub import CommitScheduler

            self._scheduler = CommitScheduler(
                repo_id=repo_id,
                repo_type="dataset",
                folder_path=folder,
                every=every_minutes,
                private=True,
                allow_patterns=["*.jsonl"],
            )
            self._lock = self._scheduler.lock

    def add(self, item: FeedbackRequest) -> None:
        record = {
            "id": uuid.uuid4().hex,
            "received_at": datetime.now(UTC).isoformat(timespec="seconds"),
            **item.model_dump(),
        }
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def close(self) -> None:
        if self._scheduler is not None:
            self._scheduler.stop()
