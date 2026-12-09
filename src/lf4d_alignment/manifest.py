"""Read and write versioned, auditable job manifests."""

from __future__ import annotations

import json
from pathlib import Path

from .models import JobManifest


def load_manifest(path: Path) -> JobManifest:
    return JobManifest.model_validate_json(path.read_text(encoding="utf-8"))


def save_manifest(manifest: JobManifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")


def save_result(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

