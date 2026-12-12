"""Parallel HTTP range downloads for large single-file archives.

Some hosts throttle each connection; splitting a file into ranged requests
fetched concurrently recovers most of the available bandwidth.
"""

import logging
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger(__name__)

CHUNK = 32 * 2**20
_READ = 2**20


def remote_size(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request) as response:
        length = response.headers.get("Content-Length")
        ranges = response.headers.get("Accept-Ranges", "")
    return int(length) if length and "bytes" in ranges else None


def _fetch_range(url: str, dest: Path, start: int, end: int) -> None:
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request) as response, dest.open("r+b") as out:
        out.seek(start)
        while block := response.read(_READ):
            out.write(block)


def download(url: str, dest: Path, *, workers: int = 8) -> Path:
    """Download `url` to `dest`, skipping the work if a complete file is already there."""
    size = remote_size(url)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    if size is None:
        urllib.request.urlretrieve(url, partial)
    else:
        with partial.open("wb") as f:
            f.truncate(size)
        ranges = [(s, min(s + CHUNK, size) - 1) for s in range(0, size, CHUNK)]
        log.info("downloading %s (%.0f MB) in %d parts", url, size / 2**20, len(ranges))
        with ThreadPoolExecutor(workers) as pool:
            for future in [pool.submit(_fetch_range, url, partial, s, e) for s, e in ranges]:
                future.result()
    partial.replace(dest)
    return dest
