"""Google FLEURS loader.

FLEURS rows carry a sentence `id` shared across all languages (n-way parallel),
which gives English references for translation without any extra alignment.
"""

import csv
import io
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import pyarrow.parquet as pq
from datasets import Audio, load_dataset
from huggingface_hub import hf_hub_download, snapshot_download

from bhashascribe_train.data.parquet_io import small_row_groups
from bhashascribe_train.data.schema import (
    PARQUET_READ_ROWS,
    RAW_FEATURES,
    STREAMING_SCAN,
    AnyDataset,
)
from bhashascribe_train.data.text import normalize_transcript
from bhashascribe_train.languages import get_language

REPO_ID = "google/fleurs"
SOURCE = "fleurs"

FleursSplit = Literal["train", "validation", "test"]

_GENDERS = ("male", "female", "other")
# The raw TSVs are headerless; column order is fixed by the FLEURS release.
_TSV_ID, _TSV_FILE, _TSV_RAW_TEXT = 0, 1, 2
_TSV_SPLIT_FILES: dict[str, str] = {"train": "train", "validation": "dev", "test": "test"}


def _gender(value: Any) -> str:
    if isinstance(value, int) and 0 <= value < len(_GENDERS):
        return _GENDERS[value]
    return "unknown"


def unescape_csv_quotes(text: str) -> str:
    """Undo CSV quoting left in some FLEURS transcripts: '"a ""b"" c"' -> 'a "b" c'."""
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] == '"' and '""' in text:
        return text[1:-1].replace('""', '"')
    return text


def standardize_fleurs_row(row: dict[str, Any], language: str, split: str) -> dict[str, Any]:
    audio = row.get("audio") or {}
    stem = PurePosixPath(audio.get("path") or row.get("path") or "").stem
    sentence_id = str(row["id"])
    return {
        "id": f"{sentence_id}-{stem}" if stem else sentence_id,
        "group_id": sentence_id,
        "source": SOURCE,
        "split": split,
        "language": language,
        "task": "transcribe",
        "text": normalize_transcript(unescape_csv_quotes(row["raw_transcription"]), language),
        # FLEURS does not publish speaker ids.
        "speaker_id": "",
        "gender": _gender(row.get("gender")),
        "audio_bytes": audio.get("bytes"),
        "audio_path": audio.get("path"),
    }


def local_parquet_files(fleurs_config: str, split: FleursSplit) -> list[str]:
    """Paths of a split's parquet shards in the local HF cache, downloading if needed.

    Hub streaming reads each file over a single connection, which some networks
    throttle badly; `snapshot_download` fetches in parallel, then we stream from disk.
    """
    pattern = f"parquet-data/{fleurs_config}/{split}-*.parquet"
    root = Path(snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=[pattern]))
    files = sorted(str(p) for p in root.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no FLEURS parquet files for {fleurs_config}/{split}")
    return files


def split_num_rows(fleurs_config: str, split: FleursSplit) -> int:
    return sum(
        pq.ParquetFile(f).metadata.num_rows for f in local_parquet_files(fleurs_config, split)
    )


def load_fleurs(
    language: str,
    split: FleursSplit,
    *,
    streaming: bool = True,
    max_samples: int | None = None,
) -> AnyDataset:
    config = get_language(language).fleurs_config
    files = local_parquet_files(config, split)
    if streaming:
        files = [small_row_groups(f) for f in files]
    ds = load_dataset(
        "parquet",
        data_files=files,
        split="train",
        streaming=streaming,
        batch_size=PARQUET_READ_ROWS,
        fragment_scan_options=STREAMING_SCAN,
    )
    ds = ds.cast_column("audio", Audio(decode=False))
    if max_samples is not None:
        ds = ds.take(max_samples) if streaming else ds.select(range(min(max_samples, len(ds))))
    return ds.map(
        standardize_fleurs_row,
        fn_kwargs={"language": language, "split": split},
        remove_columns=list(ds.column_names or []),
        features=RAW_FEATURES,
    )


def _tsv_rows(content: str) -> list[list[str]]:
    rows = csv.reader(io.StringIO(content), delimiter="\t", quoting=csv.QUOTE_NONE)
    return [row for row in rows if len(row) > _TSV_RAW_TEXT]


def parse_fleurs_tsv(content: str) -> dict[str, str]:
    """Map sentence id -> raw transcription. Several recordings share one sentence."""
    references: dict[str, str] = {}
    for row in _tsv_rows(content):
        references.setdefault(row[_TSV_ID], unescape_csv_quotes(row[_TSV_RAW_TEXT]))
    return references


def _download_tsv(fleurs_config: str, split: FleursSplit) -> str:
    filename = f"data/{fleurs_config}/{_TSV_SPLIT_FILES[split]}.tsv"
    path = hf_hub_download(REPO_ID, filename, repo_type="dataset")
    return Path(path).read_text(encoding="utf-8")


def load_english_references(split: FleursSplit) -> dict[str, str]:
    """English text per FLEURS sentence id, read from the text-only TSV (no audio download)."""
    raw = parse_fleurs_tsv(_download_tsv("en_us", split))
    return {sid: normalize_transcript(text, "en") for sid, text in raw.items()}


def split_metadata_from_tsv(content: str, language: str, split: str) -> list[dict[str, str]]:
    return [
        {
            "id": f"{row[_TSV_ID]}-{PurePosixPath(row[_TSV_FILE]).stem}",
            "group_id": row[_TSV_ID],
            "source": SOURCE,
            "split": split,
            "language": language,
            "task": "transcribe",
            "speaker_id": "",
        }
        for row in _tsv_rows(content)
    ]


def load_split_metadata(language: str, split: FleursSplit) -> list[dict[str, str]]:
    """Metadata for every utterance in a full FLEURS split, without downloading audio."""
    content = _download_tsv(get_language(language).fleurs_config, split)
    return split_metadata_from_tsv(content, language, split)
