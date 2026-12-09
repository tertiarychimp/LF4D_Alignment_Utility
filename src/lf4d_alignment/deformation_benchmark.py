"""Create a deterministic real-image deformation benchmark corpus.

Every output remains on the source ZYX pixel grid.  Displacement values in the
manifest are pixels (including Z pixels), deliberately avoiding a dependence on
the physical calibration of a particular CZI acquisition.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform, map_coordinates, rotate, shift

from .czi import inspect_czi, read_single_stack, write_single_stack_czi


@dataclass(frozen=True)
class Case:
    family: str
    name: str
    description: str
    parameters: dict[str, object]


def cases() -> list[Case]:
    result: list[Case] = [Case("identity", "identity", "Unmodified identity control.", {})]
    for name, vector in (("t_xyz_002_002_001", (2, 2, 1)), ("t_xyz_002_002_005", (2, 2, 5)),
                         ("t_xyz_010_010_001", (10, 10, 1)), ("t_xyz_025_025_003", (25, 25, 3)),
                         ("t_xyz_050_050_005", (50, 50, 5))):
        result.append(Case("translation", name, f"Fixed positive XYZ translation of {vector} pixels.", {"xyz_pixels": vector}))
    for degrees in (0.25, 1.0, 3.0):
        result.append(Case("out_of_plane_rotation", f"rot_y_{str(degrees).replace('.', 'p')}deg", f"Positive {degrees} degree rotation about the Y axis.", {"axis": "Y", "degrees": degrees}))
    for severity, params in (("mild", (0.5, 1.005, 1.005, 1.01)), ("moderate", (1.0, 1.015, 0.99, 1.03)), ("severe", (2.0, 1.03, 0.98, 1.06))):
        result.append(Case("full_affine", f"affine_{severity}", f"{severity.title()} full affine: Y-axis rotation, XY scale, and Z scale.", {"rotation_y_degrees": params[0], "x_scale": params[1], "y_scale": params[2], "z_scale": params[3]}))
    for kind in ("linear", "quadratic"):
        for maximum in (2, 10, 20):
            result.append(Case(f"{kind}_z_drift", f"{kind}_z_drift_{maximum:03d}px", f"Fixed-direction {kind} Z-dependent XY drift with {maximum} pixel maximum.", {"maximum_xy_pixels": maximum}))
    for maximum in (1, 6, 12):
        result.append(Case("smooth_global_deformation", f"global_deform_{maximum:03d}px", f"Smooth global sinusoidal deformation with {maximum} pixel peak displacement.", {"peak_pixels": maximum}))
    for maximum in (1, 3, 6):
        result.append(Case("local_deformation", f"local_deform_{maximum:03d}px", f"Localized Gaussian XY deformation with {maximum} pixel peak displacement.", {"peak_pixels": maximum}))
    for maximum in (1, 3, 6):
        result.append(Case("differential_axial_deformation", f"differential_z_{maximum:03d}px", f"Spatially varying Z displacement with {maximum} pixel peak.", {"peak_z_pixels": maximum}))
    for percent in (5, 15):
        result.append(Case("upper_z_axial_distortion", f"upper_z_{percent:02d}pct", f"Upper-Z-localized axial compression/expansion at {percent} percent.", {"peak_percent": percent}))
    for overlap in (90, 50, 15):
        result.append(Case("partial_overlap", f"overlap_{overlap:02d}pct", f"Centered retained field producing {overlap} percent XY overlap.", {"overlap_percent": overlap}))
    result.extend((
        Case("composite", "routine", "Routine composite: modest translation, rotation, affine scale, and linear drift.", {}),
        Case("composite", "challenging_global", "Challenging global composite: large translation, rotation, affine scale, and quadratic drift.", {}),
        Case("composite", "deformable", "Deformable composite: affine, smooth/local deformation, differential Z, and upper-Z distortion.", {}),
    ))
    return result


def _affine(volume: np.ndarray, rotation_degrees: float, x_scale: float, y_scale: float, z_scale: float) -> np.ndarray:
    # scipy's coordinate order is Z, Y, X. Matrix maps output coordinates to input coordinates.
    theta = np.deg2rad(rotation_degrees)
    rotation_y = np.array(((np.cos(theta), 0, np.sin(theta)), (0, 1, 0), (-np.sin(theta), 0, np.cos(theta))))
    scale = np.diag((z_scale, y_scale, x_scale))
    matrix = np.linalg.inv(rotation_y @ scale)
    center = (np.asarray(volume.shape) - 1) / 2
    offset = center - matrix @ center
    return affine_transform(volume, matrix, offset=offset, order=1, mode="constant", cval=0.0, prefilter=False)


def _xy_warp(volume: np.ndarray, dx: np.ndarray, dy: np.ndarray, dz: np.ndarray | None = None) -> np.ndarray:
    z_size, y_size, x_size = volume.shape
    yy, xx = np.indices((y_size, x_size), dtype=np.float32)
    output = np.empty_like(volume)
    for z in range(z_size):
        dx_plane = np.broadcast_to(dx[z], yy.shape)
        dy_plane = np.broadcast_to(dy[z], yy.shape)
        z_input = np.full_like(xx, z, dtype=np.float32) if dz is None else z + np.broadcast_to(dz[z], yy.shape)
        output[z] = map_coordinates(volume, (z_input, yy - dy_plane, xx - dx_plane), order=1, mode="constant", cval=0.0)
    return output


def _drift(volume: np.ndarray, maximum: int, quadratic: bool) -> np.ndarray:
    z = np.linspace(0, 1, volume.shape[0], dtype=np.float32)
    amount = maximum * (z * z if quadratic else z)
    return _xy_warp(volume, amount[:, None, None], 0.6 * amount[:, None, None])


def _global_deform(volume: np.ndarray, maximum: int) -> np.ndarray:
    z, y, x = np.indices(volume.shape, dtype=np.float32)
    dx = maximum * np.sin(2 * np.pi * z / max(volume.shape[0] - 1, 1)) * np.sin(np.pi * y / max(volume.shape[1] - 1, 1))
    dy = 0.6 * maximum * np.sin(2 * np.pi * x / max(volume.shape[2] - 1, 1))
    return _xy_warp(volume, dx, dy)


def _local_deform(volume: np.ndarray, maximum: int) -> np.ndarray:
    z, y, x = np.indices(volume.shape, dtype=np.float32)
    cy, cx, cz = (volume.shape[1] - 1) * .58, (volume.shape[2] - 1) * .42, (volume.shape[0] - 1) * .65
    field = np.exp(-(((x - cx) / (volume.shape[2] * .16)) ** 2 + ((y - cy) / (volume.shape[1] * .16)) ** 2 + ((z - cz) / max(volume.shape[0] * .25, 1)) ** 2))
    return _xy_warp(volume, maximum * field, 0.5 * maximum * field)


def _differential_z(volume: np.ndarray, maximum: int) -> np.ndarray:
    z, y, x = np.indices(volume.shape, dtype=np.float32)
    dz = maximum * np.sin(np.pi * x / max(volume.shape[2] - 1, 1)) * np.sin(np.pi * y / max(volume.shape[1] - 1, 1))
    return _xy_warp(volume, np.zeros_like(dz), np.zeros_like(dz), dz)


def _upper_z(volume: np.ndarray, percent: int) -> np.ndarray:
    z, y, x = np.indices(volume.shape, dtype=np.float32)
    normalized = z / max(volume.shape[0] - 1, 1)
    dz = percent / 100 * (volume.shape[0] - 1) * np.maximum(0, normalized - .45) ** 2 / (.55 ** 2)
    return _xy_warp(volume, np.zeros_like(dz), np.zeros_like(dz), dz)


def _partial_overlap(volume: np.ndarray, percent: int) -> np.ndarray:
    result = np.zeros_like(volume)
    retained = max(1, int(round(volume.shape[2] * percent / 100)))
    start = (volume.shape[2] - retained) // 2
    result[:, :, start:start + retained] = volume[:, :, start:start + retained]
    return result


def apply_case(volume: np.ndarray, case: Case) -> np.ndarray:
    p = case.parameters
    if case.family == "identity": return volume.copy()
    if case.family == "translation":
        x, y, z = p["xyz_pixels"]
        return shift(volume, (z, y, x), order=1, mode="constant", cval=0.0, prefilter=False)
    if case.family == "out_of_plane_rotation": return rotate(volume, p["degrees"], axes=(0, 2), reshape=False, order=1, mode="constant", cval=0.0, prefilter=False)
    if case.family == "full_affine": return _affine(volume, p["rotation_y_degrees"], p["x_scale"], p["y_scale"], p["z_scale"])
    if case.family == "linear_z_drift": return _drift(volume, p["maximum_xy_pixels"], False)
    if case.family == "quadratic_z_drift": return _drift(volume, p["maximum_xy_pixels"], True)
    if case.family == "smooth_global_deformation": return _global_deform(volume, p["peak_pixels"])
    if case.family == "local_deformation": return _local_deform(volume, p["peak_pixels"])
    if case.family == "differential_axial_deformation": return _differential_z(volume, p["peak_z_pixels"])
    if case.family == "upper_z_axial_distortion": return _upper_z(volume, p["peak_percent"])
    if case.family == "partial_overlap": return _partial_overlap(volume, p["overlap_percent"])
    if case.name == "routine": return _drift(_affine(shift(volume, (1, 10, 10), order=1, mode="constant"), .25, 1.005, 1.0, 1.01), 2, False)
    if case.name == "challenging_global": return _drift(_affine(shift(volume, (5, 50, 50), order=1, mode="constant"), 3.0, 1.03, .98, 1.06), 20, True)
    if case.name == "deformable": return _upper_z(_differential_z(_local_deform(_global_deform(_affine(volume, 1.0, 1.015, .99, 1.03), 6), 3), 3), 15)
    raise ValueError(f"Unsupported case: {case}")


def build(source_dir: Path, output_dir: Path) -> list[dict[str, object]]:
    sources = sorted(source_dir.glob("*pcFill.czi"))
    expected = {"25pcFill.czi", "50pcFill.czi", "90pcFill.czi"}
    if {item.name for item in sources} != expected:
        raise ValueError(f"Expected exactly {sorted(expected)}, found {[item.name for item in sources]}")
    output_dir.mkdir(parents=True, exist_ok=True)
    all_cases = cases()
    rows: list[dict[str, object]] = []
    for source in sources:
        metadata = inspect_czi(source)
        volume = read_single_stack(source)
        for case in all_cases:
            family_dir = output_dir / case.family
            filename = f"{source.stem}__{case.name}.czi"
            destination = family_dir / filename
            generated = apply_case(volume, case)
            write_single_stack_czi(destination, generated, metadata.voxel_size_um)
            rows.append({"source_image": source.name, "distortion_family": case.family, "distortion_name": case.name, "output_file": str(destination.relative_to(output_dir)).replace("\\", "/"), "description": case.description, "parameters": json.dumps(case.parameters, separators=(",", ":"))})
    _write_tables(output_dir, rows)
    return rows


def _write_tables(output_dir: Path, rows: list[dict[str, object]]) -> None:
    columns = ["source_image", "distortion_family", "distortion_name", "output_file", "description", "parameters"]
    with (output_dir / "distortion_reference.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
    lines = ["# Artificial Distortion Reference Table", "", "One output image per row. All displacement values are pixels, including Z pixels.", "", "| Source | Family | Distortion image | Description |", "|---|---|---|---|"]
    lines.extend(f"| {row['source_image']} | {row['distortion_family']} | `{row['output_file']}` | {row['description']} |" for row in rows)
    (output_dir / "distortion_reference.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "distortion_reference.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Create LF4D artificial distortion benchmark images.")
    parser.add_argument("source_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    arguments = parser.parse_args()
    made = build(arguments.source_dir, arguments.output_dir)
    print(f"Created {len(made)} CZI files in {arguments.output_dir}")
