"""Metadata-only, adjacent-scene CZI overlay renderers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .czi import inspect_czi, read_scene_stack, scene_absolute_position_um
from .registration import overlap_slices


@dataclass(frozen=True)
class OverlayPair:
    """A lower-to-upper, adjacent pair selected from one metadata Z column."""

    lower_scene: int
    upper_scene: int

    @property
    def filename_stem(self) -> str:
        return f"scenes_{self.lower_scene:02d}_to_{self.upper_scene:02d}_metadata_overlay"


SELECTED_PAIRS = (
    OverlayPair(0, 3), OverlayPair(3, 1), OverlayPair(6, 8), OverlayPair(14, 12),
)


def metadata_shift_zyx(
    lower_position_xyz_um: tuple[float, float, float],
    upper_position_xyz_um: tuple[float, float, float],
    voxel_size_um_xyz: tuple[float, float, float],
) -> tuple[int, int, int]:
    """Convert an upper-minus-lower stage displacement to an integer ZYX shift."""
    delta_xyz = np.asarray(upper_position_xyz_um) - np.asarray(lower_position_xyz_um)
    spacing_xyz = np.asarray(voxel_size_um_xyz)
    if np.any(spacing_xyz <= 0):
        raise ValueError("Metadata overlays require positive XYZ voxel calibration.")
    return tuple(int(round(value)) for value in (delta_xyz / spacing_xyz)[::-1])


def overlap_from_metadata(
    lower: np.ndarray, upper: np.ndarray, shift_zyx: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[slice, ...], tuple[slice, ...]]]:
    """Crop equal-shaped source stacks to their common metadata-only region."""
    if lower.shape != upper.shape or lower.ndim != 3:
        raise ValueError("Metadata overlay requires equally shaped ZYX scene stacks.")
    lower_slice, upper_slice = overlap_slices(lower.shape, shift_zyx)
    lower_overlap, upper_overlap = lower[lower_slice], upper[upper_slice]
    if not lower_overlap.size or lower_overlap.shape != upper_overlap.shape:
        raise ValueError("Selected scenes have no usable metadata-derived overlap.")
    return lower_overlap, upper_overlap, (lower_slice, upper_slice)


def rgb_overlay(lower: np.ndarray, upper: np.ndarray, ceiling: float | None = None) -> tuple[np.ndarray, float]:
    """Render lower as green and upper as red with one shared robust ceiling."""
    ceiling = ceiling or max(
        float(np.percentile(np.concatenate((lower.ravel(), upper.ravel())), 99.8)), 1.0
    )
    ceiling = max(float(ceiling), 1.0)
    green = np.clip(lower / ceiling * 255, 0, 255).astype(np.uint8)
    red = np.clip(upper / ceiling * 255, 0, 255).astype(np.uint8)
    return np.dstack((red, green, np.zeros_like(red))), ceiling


def _resize_physical(panel: np.ndarray, vertical_um: float, horizontal_um: float) -> np.ndarray:
    """Resize only the vertical dimension so pixels retain physical aspect ratio."""
    height, width = panel.shape[:2]
    target_height = max(1, int(round(height * vertical_um / horizontal_um)))
    if target_height == height:
        return panel
    return np.asarray(
        Image.fromarray(panel).resize((width, target_height), Image.Resampling.NEAREST)
    )


def render_triptych(
    path: Path,
    lower: np.ndarray,
    upper: np.ndarray,
    voxel_size_um_xyz: tuple[float, float, float],
    title: str,
) -> dict[str, object]:
    """Write central XY, ZY, ZX literal cross-sections of an overlap volume."""
    z, y, x = (size // 2 for size in lower.shape)
    views = (
        ("XY", lower[z], upper[z], voxel_size_um_xyz[1], voxel_size_um_xyz[0]),
        ("ZY", lower[:, :, x], upper[:, :, x], voxel_size_um_xyz[2], voxel_size_um_xyz[1]),
        ("ZX", lower[:, y, :], upper[:, y, :], voxel_size_um_xyz[2], voxel_size_um_xyz[0]),
    )
    panels: list[tuple[str, np.ndarray]] = []
    # Render every view with the same pair-level ceiling, not a per-panel scale.
    pair_ceiling = max(
        float(np.percentile(np.concatenate((lower.ravel(), upper.ravel())), 99.8)), 1.0
    )
    for label, lower_view, upper_view, vertical_um, horizontal_um in views:
        panel, _ = rgb_overlay(lower_view, upper_view, ceiling=pair_ceiling)
        panels.append((label, _resize_physical(panel, vertical_um, horizontal_um)))
    header, label_height, gap = 34, 20, 4
    width = sum(panel.shape[1] for _, panel in panels) + gap * (len(panels) - 1)
    height = header + label_height + max(panel.shape[0] for _, panel in panels)
    canvas = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((4, 4), title, fill="white", font=font)
    offset = 0
    for label, panel in panels:
        draw.text((offset + 4, header), label, fill="white", font=font)
        canvas.paste(Image.fromarray(panel), (offset, header + label_height))
        offset += panel.shape[1] + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, format="PNG")
    return {
        "cut_plane_indices_zyx": {"z": z, "y": y, "x": x},
        "intensity_ceiling_p99_8": pair_ceiling,
        "panel_order": [label for label, _ in panels],
        "output_size_px": list(canvas.size),
    }


def render_selected_metadata_overlays(input_czi: Path, output_dir: Path) -> dict[str, object]:
    """Create the four agreed metadata-only adjacent-stack overlay PNGs."""
    metadata = inspect_czi(input_czi)
    if metadata.voxel_size_um is None:
        raise ValueError("Metadata overlays require XYZ voxel calibration in the CZI.")
    records: list[dict[str, object]] = []
    for pair in SELECTED_PAIRS:
        records.append(render_metadata_overlay_pair(input_czi, output_dir, pair, metadata.voxel_size_um))
    result = {"source": str(input_czi), "placement": "stage metadata only; no pixel registration or refinement",
              "voxel_size_um_xyz": list(metadata.voxel_size_um),
              "color_mapping": {"lower": "green", "upper": "red"}, "pairs": records}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metadata_overlay_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def render_metadata_overlay_pair(
    input_czi: Path,
    output_dir: Path,
    pair: OverlayPair,
    voxel_size_um_xyz: tuple[float, float, float] | None = None,
) -> dict[str, object]:
    """Render one low-to-high adjacent pair and return its audit record."""
    if voxel_size_um_xyz is None:
        voxel_size_um_xyz = inspect_czi(input_czi).voxel_size_um
    if voxel_size_um_xyz is None:
        raise ValueError("Metadata overlays require XYZ voxel calibration in the CZI.")
    lower_position = scene_absolute_position_um(input_czi, pair.lower_scene)
    upper_position = scene_absolute_position_um(input_czi, pair.upper_scene)
    shift = metadata_shift_zyx(lower_position, upper_position, voxel_size_um_xyz)
    if shift[0] <= 0:
        raise ValueError(f"Pair {pair.lower_scene}->{pair.upper_scene} is not ordered low-to-high in metadata.")
    lower, upper, slices = overlap_from_metadata(
        read_scene_stack(input_czi, pair.lower_scene),
        read_scene_stack(input_czi, pair.upper_scene),
        shift,
    )
    image_path = output_dir / f"{pair.filename_stem}.png"
    rendering = render_triptych(
        image_path,
        lower,
        upper,
        voxel_size_um_xyz,
        f"Scenes {pair.lower_scene} (lower, green) and {pair.upper_scene} "
        "(upper, red) | metadata only",
    )
    return {
        "lower_scene": pair.lower_scene,
        "upper_scene": pair.upper_scene,
        "lower_stage_position_um_xyz": lower_position,
        "upper_stage_position_um_xyz": upper_position,
        "metadata_shift_zyx_pixels": shift,
        "overlap_shape_zyx": list(lower.shape),
        "lower_overlap_slices_zyx": [[item.start, item.stop] for item in slices[0]],
        "upper_overlap_slices_zyx": [[item.start, item.stop] for item in slices[1]],
        "image": image_path.name,
        "rendering": rendering,
    }
