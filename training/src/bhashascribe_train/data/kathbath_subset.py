"""Export the Kathbath rows a training run uses to local parquet files.

The Hugging Face mirror is gated, so a GPU host without a Hugging Face token
(a Kaggle batch run, say) cannot read it. Exporting a fixed random subset once,
from a machine that is logged in, lets that host train from an attached copy.

    python -m bhashascribe_train.data.kathbath_subset --output data/kathbath-subset

Rows are drawn from shards spread evenly across each language's split, because
shards are ordered by speaker and a few adjacent shards would cover few speakers.
"""

import argparse
import json
import logging
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

from bhashascribe_train.data.kathbath import REPO_ID, KathbathSplit, local_file
from bhashascribe_train.languages import LANGUAGE_CODES, get_language

log = logging.getLogger(__name__)

# Download this many times the needed rows so the sample is not just whole shards.
OVERSAMPLE = 1.5
# Streaming readers load a row group at a time; small groups keep that to a few MB.
ROW_GROUP_ROWS = 256


def spread_indices(n_shards: int, k: int) -> list[int]:
    """`k` shard indices spread evenly over `range(n_shards)`."""
    k = max(1, min(k, n_shards))
    return sorted({round(x) for x in np.linspace(0, n_shards - 1, k)})


def _shards(language_config: str, split: KathbathSplit) -> list[str]:
    files = HfApi().list_repo_files(REPO_ID, repo_type="dataset")
    return sorted(f for f in files if f.startswith(f"{language_config}/{split}-"))


def _rows_per_shard(root: Path, shard: str) -> int:
    return int(pq.ParquetFile(root / shard).metadata.num_rows)


def export_split(language: str, split: KathbathSplit, samples: int, output: Path, seed: int) -> int:
    config = get_language(language).name.lower()
    shards = _shards(config, split)
    if not shards:
        raise FileNotFoundError(f"no Kathbath {split} shards for {config}")
    # Size one shard first to decide how many more to fetch.
    first = Path(
        snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=[shards[0]], max_workers=8)
    )
    per_shard = max(1, _rows_per_shard(first, shards[0]))
    chosen = [
        shards[i] for i in spread_indices(len(shards), math.ceil(OVERSAMPLE * samples / per_shard))
    ]
    root = Path(
        snapshot_download(REPO_ID, repo_type="dataset", allow_patterns=chosen, max_workers=8)
    )
    table = pa.concat_tables(pq.read_table(root / shard) for shard in chosen)
    order = np.random.default_rng(seed).permutation(table.num_rows)[:samples]
    subset = table.take(pa.array(order))
    target = local_file(output, language, split)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(subset, target, row_group_size=ROW_GROUP_ROWS)
    log.info(
        "%s/%s: %d rows from %d of %d shards",
        config,
        split,
        subset.num_rows,
        len(chosen),
        len(shards),
    )
    return int(subset.num_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=Path("data/kathbath-subset"))
    parser.add_argument("--languages", nargs="+", default=list(LANGUAGE_CODES))
    parser.add_argument("--train_samples", type=int, default=5000)
    parser.add_argument("--valid_samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    counts: dict[str, dict[str, int]] = {}
    for lang in args.languages:
        counts[lang] = {
            "train": export_split(lang, "train", args.train_samples, args.output, args.seed),
            "valid": export_split(lang, "valid", args.valid_samples, args.output, args.seed),
        }
    manifest = {
        "source": f"https://huggingface.co/datasets/{REPO_ID}",
        "license": "CC-BY-4.0",
        "seed": args.seed,
        "rows": counts,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
