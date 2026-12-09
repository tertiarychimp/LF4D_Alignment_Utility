"""Atomic, file-backed progress records consumable by the host viewer."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from time import time


def timestamp_fields(prefix: str) -> dict[str, object]:
    """Return matching machine-readable and human-readable UTC timestamps."""
    moment = datetime.now(timezone.utc)
    return {
        f"{prefix}_at_epoch": moment.timestamp(),
        f"{prefix}_at_utc": moment.isoformat(),
    }


def _existing_record(target: Path) -> dict[str, object]:
    """Retain lifecycle fields while replacing a progress record atomically."""
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError, json.JSONDecodeError):
        return {}


def write_progress(directory: Path, column: int, **record: object) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"column_{column:03d}.json"
    payload = {
        **_existing_record(target),
        "column_id": column,
        "updated_at_epoch": time(),
        **record,
    }
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(target)


def write_overview(directory: Path, **record: object) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "overview.json"; temporary = target.with_suffix(".tmp")
    payload = {**_existing_record(target), "updated_at_epoch": time(), **record}
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(target)
