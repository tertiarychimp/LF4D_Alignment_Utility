"""Single-worker benchmark runner for artificial CZI deformations."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .czi import read_single_stack
from .fusion import r_squared
from .registration import overlap_slices, phase_correlation_shift


def _aligned_on_reference_grid(moving: np.ndarray, shift: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Place the integer-shifted moving data and its support on reference grid."""
    aligned = np.zeros_like(moving)
    support = np.zeros_like(moving, dtype=bool)
    ref_slice, moving_slice = overlap_slices(moving.shape, shift)
    aligned[ref_slice] = moving[moving_slice]
    support[ref_slice] = True
    return aligned, support


def _ncc(reference: np.ndarray, aligned: np.ndarray, support: np.ndarray) -> float:
    a, b = reference[support].astype(np.float64), aligned[support].astype(np.float64)
    if not len(a) or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _rgb_overlay(reference: np.ndarray, aligned: np.ndarray) -> np.ndarray:
    ceiling = max(float(np.percentile(reference, 99.8)), float(np.percentile(aligned, 99.8)), 1.0)
    green = np.clip(reference / ceiling * 255, 0, 255).astype(np.uint8)
    red = np.clip(aligned / ceiling * 255, 0, 255).astype(np.uint8)
    return np.dstack((red, green, np.zeros_like(red)))


def _write_triptych(path: Path, reference: np.ndarray, aligned: np.ndarray, labels: list[str]) -> None:
    # Left-to-right: XY at center Z, XZ at center Y, YZ at center X.
    z, y, x = (size // 2 for size in reference.shape)
    views = [(reference[z, :, :], aligned[z, :, :]), (reference[:, y, :], aligned[:, y, :]),
             (reference[:, :, x], aligned[:, :, x])]
    panels = [_rgb_overlay(a, b) for a, b in views]
    panel_width, panel_height = max(p.shape[1] for p in panels), max(p.shape[0] for p in panels)
    header = 48
    canvas = Image.new("RGB", (panel_width * 3, panel_height + header), "black")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for index, panel in enumerate(panels):
        image = Image.fromarray(panel).resize((panel_width, panel_height))
        canvas.paste(image, (index * panel_width, header))
        draw.text((index * panel_width + 4, 4), labels[index], fill="white", font=font)
    canvas.save(path, format="JPEG", quality=95)


def run_translation_benchmark(reference_path: Path, benchmark_dir: Path, output_dir: Path) -> list[dict[str, object]]:
    """Run the matching translation cases once, serially, against one reference."""
    source_name = reference_path.name
    rows = [row for row in csv.DictReader((benchmark_dir / "distortion_reference.csv").open(encoding="utf-8"))
            if row["source_image"] == source_name and row["distortion_family"] == "translation"]
    if not rows:
        raise ValueError(f"No translation cases match reference {source_name}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    read_started = perf_counter()
    reference = read_single_stack(reference_path)
    reference_read_seconds = perf_counter() - read_started
    results: list[dict[str, object]] = []
    for row in rows:
        moving_path = benchmark_dir / row["output_file"]
        case_dir = output_dir / Path(row["output_file"]).stem
        case_dir.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        moving = read_single_stack(moving_path)
        moving_read_seconds = perf_counter() - started
        if moving.shape != reference.shape:
            raise ValueError(f"Shape mismatch for {moving_path.name}: {moving.shape} != {reference.shape}")
        started = perf_counter()
        shift = phase_correlation_shift(reference, moving)
        registration_seconds = perf_counter() - started
        started = perf_counter()
        aligned, support = _aligned_on_reference_grid(moving, shift)
        resample_seconds = perf_counter() - started
        ncc = _ncc(reference, aligned, support)
        rmse = float(np.sqrt(np.mean((reference[support] - aligned[support]) ** 2)))
        r2 = r_squared(reference, moving, shift)
        overlap_fraction = float(support.mean())
        label_metrics = f"NCC={ncc:.4f} R2={r2:.4f} RMSE={rmse:.2f} time={registration_seconds:.3f}s"
        started = perf_counter()
        _write_triptych(case_dir / "central_orthogonal_views.jpg", reference, aligned, [
            f"Central XY (z={reference.shape[0] // 2})\\n{label_metrics}",
            f"Central XZ (y={reference.shape[1] // 2})\\n{label_metrics}",
            f"Central YZ (x={reference.shape[2] // 2})\\n{label_metrics}",
        ])
        jpeg_seconds = perf_counter() - started
        result = {
            "reference_image": str(reference_path), "moving_image": str(moving_path),
            "pairing_rule": "same source-image stem only", "distortion_family": row["distortion_family"],
            "distortion_name": row["distortion_name"], "estimated_shift_zyx_pixels": list(shift),
            "ncc_overlap": ncc, "r_squared_overlap": r2, "rmse_overlap": rmse,
            "overlap_fraction": overlap_fraction,
            "timing_seconds": {"reference_read": reference_read_seconds, "moving_read": moving_read_seconds,
                               "registration": registration_seconds, "resample": resample_seconds,
                               "jpeg": jpeg_seconds,
                               "case_total": moving_read_seconds + registration_seconds + resample_seconds + jpeg_seconds},
            "outputs": {"central_views_jpg": "central_orthogonal_views.jpg"},
        }
        (case_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results.append(result)
    columns = ["distortion_name", "estimated_shift_zyx_pixels", "ncc_overlap", "r_squared_overlap", "rmse_overlap", "overlap_fraction", "timing_seconds"]
    with (output_dir / "case_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for result in results:
            writer.writerow({key: json.dumps(result[key]) if isinstance(result[key], (dict, list)) else result[key] for key in columns})
    (output_dir / "benchmark_manifest.json").write_text(json.dumps({
        "reference_image": str(reference_path), "benchmark_directory": str(benchmark_dir), "worker_count": 1,
        "repetitions_per_case": 1, "pairing_rule": "only distorted images whose source_image equals reference filename",
        "cases": results,
    }, indent=2) + "\n", encoding="utf-8")
    return results
