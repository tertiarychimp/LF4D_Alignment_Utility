"""Stable data contracts for the ZEN-to-container processing boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class VolumeMetadata(BaseModel):
    path: Path
    axes: tuple[str, ...]
    shape: tuple[int, ...]
    voxel_size_um: tuple[float, float, float] | None = None
    pyramid_levels: int | None = None


class AffineTransform(BaseModel):
    """Homogeneous source-to-output transform in physical XYZ coordinates."""

    matrix: list[list[float]] = Field(
        default_factory=lambda: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                                 [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    )

    @field_validator("matrix")
    @classmethod
    def is_homogeneous_4x4(cls, matrix: list[list[float]]) -> list[list[float]]:
        if len(matrix) != 4 or any(len(row) != 4 for row in matrix):
            raise ValueError("Transform matrix must be 4 by 4.")
        if matrix[3] != [0.0, 0.0, 0.0, 1.0]:
            raise ValueError("Transform bottom row must be [0, 0, 0, 1].")
        return matrix


class JobManifest(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    job_id: str
    inputs: list[Path] = Field(min_length=2)
    output_dir: Path
    quality_mode: Literal["fast", "balanced", "high-quality"] = "balanced"
    expected_overlap_fraction: float | None = Field(default=None, ge=0, le=1)

