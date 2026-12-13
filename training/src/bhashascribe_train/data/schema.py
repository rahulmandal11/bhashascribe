"""Unified sample schema that every source loader maps into."""

from typing import Literal, TypeAlias

from datasets import Dataset, Features, IterableDataset, List, Value
from pyarrow.dataset import ParquetFragmentScanOptions

AnyDataset: TypeAlias = Dataset | IterableDataset

Task = Literal["transcribe", "translate"]
Gender = Literal["male", "female", "other", "unknown"]

SAMPLING_RATE = 16_000

# Rows per parquet read. The readers otherwise take a whole row group at once, and a
# FLEURS row group is ~1000 clips (~750 MB); with one stream per language, source and
# task in flight that alone exhausts host RAM.
PARQUET_READ_ROWS = 64
# Arrow pre-buffers every row group of a file when a scan starts, so one open stream
# would hold its whole file (~1.5 GB for a FLEURS language) in RAM.
STREAMING_SCAN = ParquetFragmentScanOptions(pre_buffer=False)

# Raw audio is kept undecoded as bytes/path so the pipeline never depends on the
# datasets audio backend (torchcodec); decoding happens in `audio.decode_audio`.
RAW_FEATURES = Features(
    {
        "id": Value("string"),
        # Utterances recorded from the same text share a group (FLEURS sentence id);
        # leakage checks run on groups, not just utterance ids.
        "group_id": Value("string"),
        "source": Value("string"),
        "split": Value("string"),
        "language": Value("string"),
        "task": Value("string"),
        "text": Value("string"),
        "speaker_id": Value("string"),
        "gender": Value("string"),
        "audio_bytes": Value("binary"),
        "audio_path": Value("string"),
    }
)

_METADATA_COLUMNS = [name for name in RAW_FEATURES if not name.startswith("audio_")]

DECODED_FEATURES = Features(
    {
        **{name: RAW_FEATURES[name] for name in _METADATA_COLUMNS},
        "audio": List(Value("float32")),
        "duration": Value("float32"),
    }
)

LABELLED_FEATURES = Features({**DECODED_FEATURES, "labels": List(Value("int32"))})

METADATA_COLUMNS: tuple[str, ...] = tuple(_METADATA_COLUMNS)
