"""AI4Bharat Kathbath loaders.

Train/valid come from the gated Hugging Face mirror (`ai4bharat/Kathbath`, needs
HF_TOKEN after accepting the terms). The clean and noisy *test* sets are only
published as tar archives by AI4Bharat, so `prepare_test_set` downloads them
(in parallel ranges) and extracts just the languages we need.

Only the "test unknown" split is used for evaluation: "test known" reuses
training speakers by design and would leak speaker identity.
"""

import re
import tarfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from datasets import Audio, Dataset, load_dataset

from bhashascribe_train.data.schema import (
    PARQUET_READ_ROWS,
    RAW_FEATURES,
    STREAMING_SCAN,
    AnyDataset,
)
from bhashascribe_train.data.text import normalize_transcript
from bhashascribe_train.download import download
from bhashascribe_train.languages import get_language

REPO_ID = "ai4bharat/Kathbath"
SOURCE = "kathbath"
ARCHIVE_URL = "https://objectstore.e2enetworks.net/indic-superb/kathbath/{variant}/{name}"

KathbathSplit = Literal["train", "valid"]
TestVariant = Literal["clean", "noisy"]

_FILENAME = re.compile(r"^(?P<utt>\d+)-(?P<speaker>\d+)-(?P<gender>[mf])$")
_GENDERS = {"m": "male", "f": "female"}
_TEXT_COLUMNS = ("text", "transcript", "transcription", "sentence")
_NAME_COLUMNS = ("fname", "file_name", "filename", "audio_filepath", "path", "id")


@dataclass(frozen=True, slots=True)
class KathbathName:
    utterance_id: str
    speaker_id: str
    gender: str


def parse_filename(name: str) -> KathbathName:
    """Parse `<utterance>-<speaker>-<m|f>.m4a`, the naming used across all Kathbath splits."""
    match = _FILENAME.match(PurePosixPath(name).stem)
    if match is None:
        raise ValueError(f"unexpected Kathbath file name: {name!r}")
    return KathbathName(match["utt"], match["speaker"], _GENDERS[match["gender"]])


def _hf_language_config(language: str) -> str:
    return get_language(language).name.lower()


def _pick(columns: Iterable[str], candidates: tuple[str, ...], kind: str) -> str:
    available = list(columns)
    for name in candidates:
        if name in available:
            return name
    raise KeyError(f"no {kind} column among {available}; expected one of {candidates}")


def _audio_column(features: Any) -> str:
    for name, feature in features.items():
        if isinstance(feature, Audio):
            return str(name)
    raise KeyError(f"no audio column in Kathbath features {list(features)}")


def standardize_kathbath_row(
    row: dict[str, Any],
    *,
    language: str,
    split: str,
    audio_column: str,
    text_column: str,
    name_column: str,
) -> dict[str, Any]:
    audio = row.get(audio_column) or {}
    name_value = row.get(name_column)
    if isinstance(name_value, dict):
        name_value = name_value.get("path")
    parsed = parse_filename(str(name_value or audio.get("path") or ""))
    return {
        "id": parsed.utterance_id,
        "group_id": parsed.utterance_id,
        "source": SOURCE,
        "split": split,
        "language": language,
        "task": "transcribe",
        "text": normalize_transcript(row[text_column], language),
        "speaker_id": parsed.speaker_id,
        "gender": parsed.gender,
        "audio_bytes": audio.get("bytes"),
        "audio_path": audio.get("path"),
    }


def local_file(root: Path, language: str, split: KathbathSplit) -> Path:
    """Where `kathbath_subset` writes (and `load_kathbath` reads) an exported split."""
    return root / _hf_language_config(language) / f"{split}.parquet"


def load_kathbath(
    language: str,
    split: KathbathSplit,
    *,
    streaming: bool = True,
    max_samples: int | None = None,
    seed: int = 0,
    local_dir: Path | None = None,
) -> AnyDataset:
    """Gated Hub mirror by default; `local_dir` reads a `kathbath_subset` export instead."""
    if local_dir is not None:
        ds = load_dataset(
            "parquet",
            data_files=str(local_file(local_dir, language, split)),
            split="train",
            streaming=streaming,
            batch_size=PARQUET_READ_ROWS,
            fragment_scan_options=STREAMING_SCAN,
        )
    else:
        ds = load_dataset(
            REPO_ID,
            _hf_language_config(language),
            split=split,
            streaming=streaming,
            batch_size=PARQUET_READ_ROWS,
            fragment_scan_options=STREAMING_SCAN,
        )
    audio_column = _audio_column(ds.features)
    ds = ds.cast_column(audio_column, Audio(decode=False))
    if max_samples is not None:
        # Shards are ordered by speaker, so sample after shuffling to spread speakers.
        if streaming and local_dir is not None:
            # An export is already a shuffled sample; a buffer would only hold clips in RAM.
            ds = ds.take(max_samples)
        elif streaming:
            ds = ds.shuffle(seed=seed, buffer_size=10_000).take(max_samples)
        else:
            ds = ds.shuffle(seed=seed).select(range(min(max_samples, len(ds))))
    columns = list(ds.column_names or ds.features)
    return ds.map(
        standardize_kathbath_row,
        fn_kwargs={
            "language": language,
            "split": split,
            "audio_column": audio_column,
            "text_column": _pick(columns, _TEXT_COLUMNS, "transcript"),
            "name_column": _pick(columns, (*_NAME_COLUMNS, audio_column), "file name"),
        },
        remove_columns=columns,
        features=RAW_FEATURES,
    )


def parse_manifest(content: str) -> list[tuple[str, str]]:
    """Parse `transcription_n2w.txt`: one `<file>\\t<text>` per line."""
    entries = []
    for line in content.splitlines():
        if not line.strip():
            continue
        name, _, text = line.partition("\t")
        entries.append((name.strip(), text.strip()))
    return entries


def _test_dir(root: Path, variant: TestVariant, language: str) -> Path:
    return root / "kathbath" / variant / _hf_language_config(language)


def load_test_set(
    root: Path, language: str, variant: TestVariant, *, max_samples: int | None = None
) -> Dataset:
    """Load a prepared Kathbath test-unknown set (see `prepare_test_set`)."""
    directory = _test_dir(root, variant, language)
    manifest = directory / "transcription_n2w.txt"
    if not manifest.exists():
        raise FileNotFoundError(
            f"{manifest} not found; run `python -m bhashascribe_train.data.kathbath "
            f"--variant {variant} --output {root}` first"
        )
    entries = parse_manifest(manifest.read_text(encoding="utf-8"))[:max_samples]
    rows: dict[str, list[Any]] = {name: [] for name in RAW_FEATURES}
    for filename, text in entries:
        parsed = parse_filename(filename)
        row = {
            "id": parsed.utterance_id,
            "group_id": parsed.utterance_id,
            "source": SOURCE,
            "split": f"test_{variant}",
            "language": language,
            "task": "transcribe",
            "text": normalize_transcript(text, language),
            "speaker_id": parsed.speaker_id,
            "gender": parsed.gender,
            "audio_bytes": None,
            "audio_path": str(directory / "audio" / filename),
        }
        for key, value in row.items():
            rows[key].append(value)
    return Dataset.from_dict(rows, features=RAW_FEATURES)


def _extract_members(
    archive: Path, wanted: dict[str, Path], member_dir: str, split_dir: str
) -> int:
    """Extract only the members for the wanted languages from a local tar archive."""
    count = 0
    with tarfile.open(archive, mode="r|*") as tar:
        for member in tar:
            parts = PurePosixPath(member.name).parts
            # <root>/<language>/<split>/[audio/]<file>
            if len(parts) < 4 or parts[1] not in wanted or parts[2] != split_dir:
                continue
            if not member.isfile() or (member_dir and member_dir not in parts):
                continue
            if ".." in parts or PurePosixPath(member.name).is_absolute():
                raise ValueError(f"refusing unsafe archive member {member.name!r}")
            target = wanted[parts[1]] / PurePosixPath(*parts[3:])
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                continue
            target.write_bytes(source.read())
            count += 1
    return count


def prepare_test_set(
    root: Path, variant: TestVariant, languages: Iterable[str], *, keep_archives: bool = False
) -> dict[str, int]:
    """Download the test-unknown audio + transcripts for `languages` into `root`.

    Archives cover all 12 Kathbath languages; only the requested ones are kept.
    """
    languages = list(languages)
    wanted = {_hf_language_config(lang): _test_dir(root, variant, lang) for lang in languages}
    for name, member_dir in (("transcripts_n2w.tar", ""), ("testunk_audio.tar", "audio")):
        archive = download(
            ARCHIVE_URL.format(variant=variant, name=name),
            root / "downloads" / "kathbath" / variant / name,
        )
        _extract_members(archive, wanted, member_dir, "test")
        if not keep_archives:
            archive.unlink()
    return {
        lang: len(list((_test_dir(root, variant, lang) / "audio").glob("*.m4a")))
        for lang in languages
    }


def main() -> None:
    import argparse

    from bhashascribe_train.languages import LANGUAGE_CODES

    parser = argparse.ArgumentParser(description="Download Kathbath test-unknown sets")
    parser.add_argument("--variant", choices=["clean", "noisy"], required=True)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--languages", nargs="+", default=list(LANGUAGE_CODES))
    args = parser.parse_args()
    counts = prepare_test_set(args.output, args.variant, args.languages)
    for lang, n in counts.items():
        print(f"{lang}: {n} files")


if __name__ == "__main__":
    main()
