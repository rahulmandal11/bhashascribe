"""Build the mixed multilingual training set (and a dev set) from the data config.

python -m bhashascribe_train.data.build --config configs/data.yaml --smoke
"""

import argparse
import json
import logging
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from datasets import Dataset, IterableDataset, concatenate_datasets, load_dataset_builder
from huggingface_hub import get_token
from transformers import AutoTokenizer

from bhashascribe_train.config import DataConfig, load_config
from bhashascribe_train.data import fleurs, kathbath
from bhashascribe_train.data.labels import TokenizerLike
from bhashascribe_train.data.leakage import SplitKeys, assert_no_leakage, collect_keys
from bhashascribe_train.data.mixing import sampling_probabilities
from bhashascribe_train.data.pipeline import SourceStream, mix, process, with_translation
from bhashascribe_train.data.schema import (
    LABELLED_FEATURES,
    METADATA_COLUMNS,
    RAW_FEATURES,
    AnyDataset,
)
from bhashascribe_train.languages import get_language

log = logging.getLogger("bhashascribe_train.data.build")

SMOKE_SAMPLES_PER_SOURCE = 8
SMOKE_DEV_SAMPLES = 4


def split_size(repo_id: str, config_name: str, split: str) -> int | None:
    try:
        splits = load_dataset_builder(repo_id, config_name).info.splits
    except Exception as err:  # metadata is best-effort; caps still bound the size
        log.warning("could not read split sizes for %s/%s: %s", repo_id, config_name, err)
        return None
    if not splits or split not in splits:
        return None
    return int(splits[split].num_examples)


def _expected_size(total: int | None, cap: int | None) -> int:
    if total is None and cap is None:
        raise ValueError("split size unknown and no max_samples_per_language cap set")
    if total is None:
        return int(cap)  # type: ignore[arg-type]
    return min(total, cap) if cap is not None else total


def kathbath_available(local_dir: Path | None = None) -> bool:
    """Exported subset on disk, or a Hugging Face token for the gated mirror."""
    return local_dir is not None or get_token() is not None


def kathbath_local_rows(local_dir: Path, language: str, split: kathbath.KathbathSplit) -> int:
    path = kathbath.local_file(local_dir, language, split)
    return int(pq.ParquetFile(path).metadata.num_rows)


def _source(ds: AnyDataset, size: int, cfg: DataConfig) -> SourceStream:
    if cfg.materialize_sources and isinstance(ds, IterableDataset):
        # Mixing cycles small sources; re-streaming them would refetch remote
        # parquet row groups on every cycle, so pull small capped sources once.
        ds = Dataset.from_list(list(ds), features=RAW_FEATURES)
        size = len(ds)
    return SourceStream(ds, size)


def build_train_streams(
    cfg: DataConfig, english: Mapping[str, str]
) -> dict[str, dict[str, SourceStream]]:
    streams: dict[str, dict[str, SourceStream]] = defaultdict(dict)
    for lang in cfg.languages:
        if cfg.fleurs.enabled:
            cap = cfg.fleurs.max_samples_per_language
            total = fleurs.split_num_rows(get_language(lang).fleurs_config, "train")
            ds = fleurs.load_fleurs(lang, "train", streaming=cfg.streaming, max_samples=cap)
            streams[lang]["fleurs"] = with_translation(
                _source(ds, _expected_size(total, cap), cfg),
                english,
                fraction=cfg.translation_fraction,
                seed=cfg.seed,
            )
        if cfg.kathbath.enabled:
            cap = cfg.kathbath.max_samples_per_language
            local = cfg.kathbath.local_dir
            kb_total = (
                kathbath_local_rows(local, lang, "train")
                if local
                else split_size(kathbath.REPO_ID, get_language(lang).name.lower(), "train")
            )
            ds = kathbath.load_kathbath(
                lang,
                "train",
                streaming=cfg.streaming,
                max_samples=cap,
                seed=cfg.seed,
                local_dir=local,
            )
            streams[lang]["kathbath"] = _source(ds, _expected_size(kb_total, cap), cfg)
    return dict(streams)


def build_train(
    cfg: DataConfig, tokenizer: TokenizerLike, english: Mapping[str, str]
) -> tuple[AnyDataset, dict[str, int]]:
    mixed, sizes = mix(
        build_train_streams(cfg, english), language_alpha=cfg.language_alpha, seed=cfg.seed
    )
    if isinstance(mixed, IterableDataset):
        mixed = mixed.shuffle(seed=cfg.seed, buffer_size=cfg.shuffle_buffer)
    else:
        mixed = mixed.shuffle(seed=cfg.seed)
    return process(mixed, tokenizer, cfg.filters.to_filter_config()), sizes


def build_dev(cfg: DataConfig, tokenizer: TokenizerLike) -> Dataset:
    """Small fixed dev set per language for WER tracking during training."""
    n = cfg.dev_samples_per_language
    parts: list[Dataset] = []
    for lang in cfg.languages:
        sources = []
        if cfg.fleurs.enabled:
            sources.append(fleurs.load_fleurs(lang, "validation", streaming=True, max_samples=n))
        if cfg.kathbath.enabled:
            sources.append(
                kathbath.load_kathbath(
                    lang,
                    "valid",
                    streaming=True,
                    max_samples=n,
                    seed=cfg.seed,
                    local_dir=cfg.kathbath.local_dir,
                )
            )
        for raw in sources:
            processed = process(raw, tokenizer, cfg.filters.to_filter_config())
            parts.append(materialize(processed))
    return concatenate_datasets(parts)


def materialize(ds: AnyDataset, limit: int | None = None) -> Dataset:
    rows: Iterable[dict[str, Any]] = ds.take(limit) if limit is not None else ds
    return Dataset.from_list(list(rows), features=LABELLED_FEATURES)


def summarize(ds: Dataset, sizes: Mapping[str, int], cfg: DataConfig) -> dict[str, Any]:
    meta = ds.select_columns(["language", "source", "task", "duration"])
    counts: Counter[tuple[str, str, str]] = Counter()
    seconds: Counter[str] = Counter()
    for row in meta:
        counts[(row["language"], row["source"], row["task"])] += 1
        seconds[row["language"]] += row["duration"]
    return {
        "samples": len(ds),
        "hours": round(sum(seconds.values()) / 3600, 3),
        "hours_per_language": {k: round(v / 3600, 3) for k, v in sorted(seconds.items())},
        "counts": {"/".join(k): v for k, v in sorted(counts.items())},
        "language_sizes": dict(sizes),
        "language_probabilities": {
            k: round(v, 4) for k, v in sampling_probabilities(sizes, cfg.language_alpha).items()
        },
    }


def fleurs_split_keys(languages: Iterable[str], split: fleurs.FleursSplit) -> SplitKeys:
    """Keys for complete FLEURS splits from the text-only TSVs (no audio download)."""
    keys = SplitKeys()
    for lang in languages:
        keys.update(fleurs.load_split_metadata(lang, split))
    return keys


def check_official_fleurs_splits(cfg: DataConfig) -> None:
    """Full official FLEURS train vs validation/test, across all languages so that
    cross-lingual reuse of a sentence is caught too."""
    fleurs_train = fleurs_split_keys(cfg.languages, "train")
    for split in ("validation", "test"):
        held_out = fleurs_split_keys(cfg.languages, split)
        assert_no_leakage(fleurs_train, held_out, name=f"fleurs/{split}")


def check_leakage(
    cfg: DataConfig,
    rows: Iterable[dict[str, Any]],
    data_root: Path,
    held_out_fleurs: tuple[fleurs.FleursSplit, ...],
) -> SplitKeys:
    """The rows actually built vs every held-out set they must not overlap."""
    built = collect_keys(rows)
    if cfg.fleurs.enabled:
        for split in held_out_fleurs:
            held_out = fleurs_split_keys(cfg.languages, split)
            assert_no_leakage(built, held_out, name=f"fleurs/{split}")
    for variant in ("clean", "noisy"):
        test = SplitKeys()
        for lang in cfg.languages:
            try:
                test.update(kathbath.load_test_set(data_root, lang, variant))
            except FileNotFoundError:
                continue
        if test.utterances:
            assert_no_leakage(built, test, name=f"kathbath/test_{variant}")
        else:
            log.info("kathbath %s test set not prepared; skipping its leakage check", variant)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--smoke", action="store_true", help="tiny run for a laptop CPU")
    parser.add_argument("--max_samples", type=int, help="cap samples per language per source")
    parser.add_argument("--no-kathbath", action="store_true")
    parser.add_argument("--kathbath-dir", type=Path, help="exported Kathbath subset to read")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "datasets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config(args.config) if args.config.exists() else DataConfig()
    cap = args.max_samples or (SMOKE_SAMPLES_PER_SOURCE if args.smoke else None)
    if cap is not None:
        cfg = cfg.with_overrides(
            fleurs={"enabled": cfg.fleurs.enabled, "max_samples_per_language": cap},
            kathbath={**cfg.kathbath.model_dump(), "max_samples_per_language": cap},
            dev_samples_per_language=min(cfg.dev_samples_per_language, cap),
            streaming=True,
            materialize_sources=True,
        )
    if args.smoke:
        cfg = cfg.with_overrides(dev_samples_per_language=SMOKE_DEV_SAMPLES)
    if args.kathbath_dir:
        cfg = cfg.with_overrides(
            kathbath={**cfg.kathbath.model_dump(), "local_dir": args.kathbath_dir}
        )
    if cfg.kathbath.enabled and (
        args.no_kathbath or not kathbath_available(cfg.kathbath.local_dir)
    ):
        if not args.no_kathbath:
            log.warning("no Hugging Face token found; skipping gated Kathbath (set HF_TOKEN)")
        cfg = cfg.with_overrides(kathbath={"enabled": False})

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer)
    english = fleurs.load_english_references("train") if cfg.fleurs.enabled else {}

    train_stream, sizes = build_train(cfg, tokenizer, english)
    # The mixed stream cycles small sources; one pass over the expected sizes is enough here.
    train = materialize(train_stream, limit=sum(sizes.values()))
    dev = build_dev(cfg, tokenizer)

    if cfg.fleurs.enabled:
        check_official_fleurs_splits(cfg)
    meta = list(METADATA_COLUMNS)
    train_keys = check_leakage(
        cfg, train.select_columns(meta), args.data_root, ("validation", "test")
    )
    # Dev is drawn from FLEURS validation, so it is only checked against test and train.
    dev_keys = check_leakage(cfg, dev.select_columns(meta), args.data_root, ("test",))
    assert_no_leakage(train_keys, dev_keys, name="dev")

    args.output.mkdir(parents=True, exist_ok=True)
    train.save_to_disk(str(args.output / "train"))
    dev.save_to_disk(str(args.output / "dev"))
    stats = {"train": summarize(train, sizes, cfg), "dev": {"samples": len(dev)}}
    stats["config"] = cfg.model_dump()
    (args.output / "stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    log.info("wrote %s", args.output)
    print(json.dumps(stats["train"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
