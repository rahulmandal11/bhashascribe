"""Parquet files laid out for low-memory streaming."""

import hashlib
from pathlib import Path

import pyarrow.parquet as pq
from datasets import config

from bhashascribe_train.data.schema import PARQUET_READ_ROWS

# A reader decodes a whole row group before slicing it into batches, so row groups
# far larger than a batch keep that much audio in RAM per open stream.
MAX_ROW_GROUP_ROWS = 4 * PARQUET_READ_ROWS


def small_row_groups(path: str, cache_dir: Path | None = None) -> str:
    """`path`, or a cached copy of it rewritten into row groups of PARQUET_READ_ROWS rows."""
    meta = pq.read_metadata(path)
    if all(meta.row_group(i).num_rows <= MAX_ROW_GROUP_ROWS for i in range(meta.num_row_groups)):
        return path
    root = cache_dir or Path(config.HF_DATASETS_CACHE) / "small-row-groups"
    digest = hashlib.blake2b(str(Path(path).resolve()).encode(), digest_size=8).hexdigest()
    target = root / f"{Path(path).stem}-{digest}.parquet"
    if target.exists():
        return str(target)
    root.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    source = pq.ParquetFile(path)
    with pq.ParquetWriter(partial, source.schema_arrow) as writer:
        for group in range(source.num_row_groups):
            table = source.read_row_group(group)
            writer.write_table(table, row_group_size=PARQUET_READ_ROWS)
            del table
    partial.replace(target)
    return str(target)
