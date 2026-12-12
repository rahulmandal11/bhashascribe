import http.server
import threading
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from bhashascribe_train import download as dl


class _RangeHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def send_head(self):  # type: ignore[no-untyped-def]
        header = self.headers.get("Range")
        if not header:
            return super().send_head()
        path = Path(self.translate_path(self.path))
        data = path.read_bytes()
        start, end = (int(x) for x in header.removeprefix("bytes=").split("-"))
        body = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        return None


@pytest.fixture
def server(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    root = tmp_path / "srv"
    root.mkdir()
    httpd = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(_RangeHandler, directory=str(root))
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", root
    httpd.shutdown()


def test_parallel_download_reassembles_file(
    server: tuple[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base, root = server
    payload = np.random.default_rng(0).bytes(1_000_003)
    (root / "blob.bin").write_bytes(payload)
    monkeypatch.setattr(dl, "CHUNK", 100_000)
    dest = dl.download(f"{base}/blob.bin", tmp_path / "out" / "blob.bin", workers=4)
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".bin.part").exists()
    # A complete file is not fetched again.
    mtime = dest.stat().st_mtime_ns
    dl.download(f"{base}/blob.bin", dest)
    assert dest.stat().st_mtime_ns == mtime
