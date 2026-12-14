from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from bhashascribe_train.data.parquet_io import MAX_ROW_GROUP_ROWS, small_row_groups
from bhashascribe_train.data.schema import PARQUET_READ_ROWS


def _write(path: Path, rows: int, row_group_size: int) -> None:
    pq.write_table(pa.table({"x": list(range(rows))}), path, row_group_size=row_group_size)


def test_small_files_are_used_as_is(tmp_path: Path) -> None:
    source = tmp_path / "small.parquet"
    _write(source, 100, MAX_ROW_GROUP_ROWS)
    assert small_row_groups(str(source), tmp_path / "cache") == str(source)


def test_large_row_groups_are_rewritten_once(tmp_path: Path) -> None:
    source = tmp_path / "big.parquet"
    rows = 3 * MAX_ROW_GROUP_ROWS
    _write(source, rows, rows)
    copy = small_row_groups(str(source), tmp_path / "cache")
    meta = pq.read_metadata(copy)
    assert copy != str(source)
    assert meta.num_rows == rows
    assert max(meta.row_group(i).num_rows for i in range(meta.num_row_groups)) == PARQUET_READ_ROWS
    assert pq.read_table(copy)["x"].to_pylist() == list(range(rows))
    assert small_row_groups(str(source), tmp_path / "cache") == copy
