"""Sequential Z fusion for metadata-grouped CZI scenes."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from aicspylibczi import CziFile

from .czi import write_single_stack_czi
from .fusion import blend_z_edge_weighted


def _paste(canvas: np.ndarray, volume: np.ndarray, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a common ZYX canvas and support mask with ``volume`` placed at origin."""
    lower = np.minimum(0, origin)
    upper = np.maximum(np.asarray(canvas.shape), origin + np.asarray(volume.shape))
    shape = tuple((upper - lower).tolist())
    expanded = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    old_start = -lower
    old_slice = tuple(slice(int(s), int(s + n)) for s, n in zip(old_start, canvas.shape))
    expanded[old_slice] = canvas
    mask[old_slice] = True
    new_start = origin - lower
    new_slice = tuple(slice(int(s), int(s + n)) for s, n in zip(new_start, volume.shape))
    moving = np.zeros(shape, dtype=np.float32)
    moving_mask = np.zeros(shape, dtype=bool)
    moving[new_slice] = volume
    moving_mask[new_slice] = True
    return expanded, mask, moving, moving_mask


def fuse_group(path: Path, group: dict, alignment: dict, spacing: tuple[float, float, float], output: Path) -> dict:
    """Fuse a single same-XY group using sequential, metadata-constrained FFT placements.

    Affine stages are QC/refinement measurements today; the image placement remains
    the bounded FFT translation, the only transform whose full-volume convention is
    validated for CZI output. This avoids extrapolating a locally fitted affine into
    unobserved stack regions.
    """
    czi = CziFile(str(path))
    scene_ids = group["scenes_low_to_high_z"]
    volumes = {scene: np.squeeze(czi.read_image(S=scene)[0]).astype(np.float32) for scene in scene_ids}
    origins: dict[int, np.ndarray] = {scene_ids[0]: np.zeros(3, dtype=int)}
    pair_results = alignment["pairs"]
    for pair in pair_results:
        left, right = pair["left_scene"], pair["right_scene"]
        baseline = np.asarray(pair.get("metadata_shift_zyx", [int(round(pair["z_delta_um"] / spacing[2])), 0, 0]), dtype=int)
        refinement = np.asarray(pair.get("fft_shift_zyx", [0, 0, 0]), dtype=int)
        origins[right] = origins[left] + baseline + refinement

    fused = volumes[scene_ids[0]]
    fusion_steps = []
    current_origin = origins[scene_ids[0]].copy()
    for scene in scene_ids[1:]:
        relative_origin = origins[scene] - current_origin
        existing, existing_mask, moving, moving_mask = _paste(fused, volumes[scene], relative_origin)
        fused = blend_z_edge_weighted(existing, moving, existing_mask, moving_mask, gamma=2.0)
        # `_paste` shifts both arrays by -min(0, relative_origin); retain world origin.
        current_origin = current_origin + np.minimum(0, relative_origin)
        fusion_steps.append({"scene": scene, "origin_zyx_pixels": origins[scene].tolist()})

    czi_path = output / f"group_{group['group_id'] + 1}_fused_zblend.czi"
    write_single_stack_czi(czi_path, fused, spacing)
    return {
        "group_id": group["group_id"],
        "xy_um": group["xy_um"],
        "scenes_low_to_high_z": scene_ids,
        "scene_origins_zyx_pixels": {str(k): v.tolist() for k, v in origins.items()},
        "fusion": "Z-only quadratic edge-distance blend (gamma=2)",
        "output_czi": czi_path.name,
        "output_shape_zyx": list(fused.shape),
        "steps": fusion_steps,
    }


def write_ncc_czt(path: Path, alignment: dict) -> None:
    """Write a ZEN-readable SpreadsheetML table with NCC values from every stage."""
    ns = "urn:schemas-microsoft-com:office:spreadsheet"
    ss = "{urn:schemas-microsoft-com:office:spreadsheet}"
    ET.register_namespace("", ns)
    ET.register_namespace("ss", ns)
    ET.register_namespace("x", "urn:schemas-microsoft-com:office:excel")
    workbook = ET.Element(f"{ss}Workbook")
    worksheet = ET.SubElement(workbook, f"{ss}Worksheet", {f"{ss}Name": "Alignment NCC"})
    rows = sum(len(group["pairs"]) for group in alignment["groups"]) + 1
    table = ET.SubElement(workbook.find(f"{ss}Worksheet"), f"{ss}Table", {
        f"{ss}ExpandedColumnCount": "6", f"{ss}ExpandedRowCount": str(rows),
    })
    headers = ["Stage Position Group", "Stack Pairing", "FFT NCC", "2D Linear NCC", "2D Affine NCC", "3D Affine NCC"]
    def append_row(values: list[tuple[str, str]]) -> None:
        row = ET.SubElement(table, f"{ss}Row")
        for kind, value in values:
            cell = ET.SubElement(row, f"{ss}Cell")
            data = ET.SubElement(cell, f"{ss}Data", {f"{ss}Type": kind})
            data.text = value
    append_row([("String", value) for value in headers])
    for group in alignment["groups"]:
        label = f"{chr(65 + group['group_id'])} ({group['xy_um'][0]:.3f}, {group['xy_um'][1]:.3f} um)"
        for pair in group["pairs"]:
            pairing = f"{pair['left_scene']} -> {pair['right_scene']}"
            if pair["status"] != "aligned":
                append_row([("String", label), ("String", pairing + " (no metadata overlap)")] + [("String", "N/A")] * 4)
                continue
            stages = ("fft", "rigid2d", "affine2d", "affine3d")
            append_row([("String", label), ("String", pairing)] + [("Number", f"{pair[stage]['ncc']:.6f}") for stage in stages])
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(workbook).write(path, encoding="utf-8", xml_declaration=True)
