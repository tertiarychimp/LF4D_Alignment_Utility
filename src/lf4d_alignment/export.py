"""Final-export metadata shared by container jobs and the Windows publisher."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter


def czi_export_record(path: Path, shape_zyx: tuple[int, int, int], timings: dict[str, float | int]) -> dict:
    """Return a portable integrity record for one completely written CZI."""
    started = perf_counter()
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": digest.hexdigest(),
        "shape_zyx": list(shape_zyx),
        "timings": timings,
        "integrity_seconds": perf_counter() - started,
    }
