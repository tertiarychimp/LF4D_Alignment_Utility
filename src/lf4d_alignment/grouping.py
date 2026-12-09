"""Metadata grouping for multi-scene CZI Z-series."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from aicspylibczi import CziFile

from .czi import scene_absolute_positions_um


@dataclass(frozen=True)
class SceneRecord:
    scene: int
    x_um: float
    y_um: float
    z_um: float


def group_scenes(path: Path, tolerance_um: float = 0.01) -> list[list[SceneRecord]]:
    # aicspylibczi returns one dimensions mapping per scene for irregular or
    # independently-addressed scene data.  `inspect_czi()` intentionally
    # reports only the first mapping, so it cannot establish scene count here.
    dimensions = CziFile(str(path)).get_dims_shape()
    if isinstance(dimensions, list):
        # CZI files can expose either one mapping per irregular scene or a
        # single regular mapping with an S range. Support both layouts.
        low, high = dimensions[0].get("S", (0, 1))
        scene_count = max(len(dimensions), int(high - low))
    else:
        low, high = dimensions.get("S", (0, 1))
        scene_count = int(high - low)
    buckets: dict[tuple[int, int], list[SceneRecord]] = defaultdict(list)
    for scene, (x_um, y_um, z_um) in enumerate(scene_absolute_positions_um(path, scene_count)):
        key = (round(x_um / tolerance_um), round(y_um / tolerance_um))
        buckets[key].append(SceneRecord(scene, x_um, y_um, z_um))
    return [sorted(records, key=lambda item: item.z_um) for _, records in sorted(buckets.items())]
