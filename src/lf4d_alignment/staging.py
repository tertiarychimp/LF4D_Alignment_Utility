"""NVMe staging policy for memory-bounded LF4D jobs."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from shutil import copy2, disk_usage


def _digest(path: Path) -> str:
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def prepare_nvme_stage(source: Path, stage_root: Path, minimum_free_bytes: int = 0) -> tuple[Path, dict]:
    """Validate a writable stage and make one verified immutable source copy.

    Container filesystems cannot identify the host drive's media type.  The
    host launcher must mount a verified NVMe path as ``stage_root``; this
    function enforces the remaining in-container policy and records it in job
    provenance.  A source already beneath the stage root is used directly.
    """
    source, stage_root = source.resolve(), stage_root.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    stage_root.mkdir(parents=True, exist_ok=True)
    free = disk_usage(stage_root).free
    required = source.stat().st_size + minimum_free_bytes
    if free < required:
        raise OSError(f"NVME_STAGE_ROOT has {free} bytes free; {required} are required.")
    try:
        source.relative_to(stage_root)
        return source, {"stage_root": str(stage_root), "source_staged": False, "source": str(source),
                        "free_bytes_before": free}
    except ValueError:
        pass
    staged = stage_root / "source" / source.name
    staged.parent.mkdir(parents=True, exist_ok=True)
    source_digest = _digest(source)
    if not staged.exists() or staged.stat().st_size != source.stat().st_size or _digest(staged) != source_digest:
        copy2(source, staged)
    if _digest(staged) != source_digest:
        raise OSError("Verified source staging failed checksum validation.")
    return staged, {"stage_root": str(stage_root), "source_staged": True, "source": str(source),
                    "staged_source": str(staged), "sha256": source_digest, "free_bytes_before": free}
