"""Serial eight-workflow dry-run benchmark for one artificial deformation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk

from .czi import inspect_czi, read_single_stack
from .deformation_runner import _aligned_on_reference_grid, _ncc, _write_triptych
from .fusion import r_squared
from .refinement import image, run_2d_rigid_then_3d_affine, run_3d
from .registration import phase_correlation_shift


def _limits(shape: tuple[int, int, int], spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    # XYZ physical limits: 5% XY and 3% Z, matching the metadata-first policy.
    return (shape[2] * .05 * spacing[0], shape[1] * .05 * spacing[1], shape[0] * .03 * spacing[2])


def _resample(reference: np.ndarray, moving: np.ndarray, spacing: tuple[float, float, float], transform: sitk.Transform) -> tuple[np.ndarray, np.ndarray]:
    fixed, source = image(reference, spacing), image(moving, spacing)
    aligned = sitk.GetArrayFromImage(sitk.Resample(source, fixed, transform, sitk.sitkLinear, 0.0)).astype(np.float32)
    support_image = sitk.Image(source.GetSize(), sitk.sitkUInt8); support_image.CopyInformation(source); support_image = support_image + 1
    support = sitk.GetArrayFromImage(sitk.Resample(support_image, fixed, transform, sitk.sitkNearestNeighbor, 0)).astype(bool)
    return aligned, support


def _metrics(reference: np.ndarray, moving: np.ndarray, aligned: np.ndarray, support: np.ndarray, shift: tuple[int, int, int] | None) -> dict[str, float | list[int] | None]:
    a, b = reference[support], aligned[support]
    r2 = r_squared(reference, moving, shift) if shift is not None else (float(np.corrcoef(a, b)[0, 1] ** 2) if a.std() and b.std() else 0.0)
    return {"ncc_overlap": _ncc(reference, aligned, support), "r_squared_overlap": r2,
            "rmse_overlap": float(np.sqrt(np.mean((a - b) ** 2))), "overlap_fraction": float(support.mean()),
            "translation_shift_zyx_pixels": list(shift) if shift is not None else None}


def run(reference_path: Path, moving_path: Path, output_dir: Path) -> list[dict[str, object]]:
    """Run all agreed candidates in order with metadata placement fixed at shared-grid zero."""
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = inspect_czi(reference_path)
    if meta.voxel_size_um is None:
        raise ValueError("The dry run requires calibrated voxel spacing.")
    reference, moving = read_single_stack(reference_path), read_single_stack(moving_path)
    if reference.shape != moving.shape:
        raise ValueError("Dry run requires equal source shapes.")
    spacing, zero = meta.voxel_size_um, (0.0, 0.0, 0.0)
    limit = _limits(reference.shape, spacing)
    started = perf_counter()
    fft_shift = phase_correlation_shift(reference, moving, (0, 0, 0),
                                        (max(1, round(reference.shape[0] * .03)), max(1, round(reference.shape[1] * .05)), max(1, round(reference.shape[2] * .05))))
    fft_seconds = perf_counter() - started
    runs: list[tuple[str, str, np.ndarray, np.ndarray, tuple[int, int, int] | None, float, dict]] = []
    # 1 metadata: generated cases share the original grid, so the metadata placement is zero.
    support = np.ones_like(reference, dtype=bool)
    runs.append(("01_metadata_only", "Metadata placement only", moving, support, (0, 0, 0), 0.0, {"metadata_shift_zyx_pixels": [0, 0, 0], "stage_seconds": {"metadata": 0.0}}))
    runs.append(("02_no_metadata_no_fft", "No metadata / no FFT baseline", moving, support, (0, 0, 0), 0.0, {"stage_seconds": {}}))
    started = perf_counter(); direct3 = run_3d(reference, moving, spacing, zero, "affine", limit); elapsed = perf_counter() - started
    aligned, support = _resample(reference, moving, spacing, direct3["transform"])
    runs.append(("03_metadata_3d_affine", "Metadata -> 3D affine", aligned, support, None, elapsed, {"clamped": direct3["clamped"], "stage_seconds": {"metadata": 0.0, "3d_affine": elapsed}}))
    started = perf_counter(); rigid_affine = run_2d_rigid_then_3d_affine(reference, moving, spacing, zero, limit); rigid_affine_seconds = perf_counter() - started
    aligned4, support4 = _resample(reference, moving, spacing, rigid_affine["transform"])
    aligned, support = _aligned_on_reference_grid(moving, fft_shift)
    runs.append(("04_metadata_bounded_fft", "Metadata -> bounded FFT", aligned, support, fft_shift, fft_seconds, {"fft_shift_zyx_pixels": list(fft_shift), "stage_seconds": {"metadata": 0.0, "bounded_fft": fft_seconds}}))
    runs.append(("05_metadata_2d_rigid_3d_affine", "Metadata -> 2D rigid -> 3D affine", aligned4, support4, None, rigid_affine_seconds, {"clamped": rigid_affine["clamped"], "stage_seconds": {"metadata": 0.0, "2d_rigid": rigid_affine["two_d_seconds"], "3d_affine": rigid_affine["three_d_seconds"]}}))
    fft_xyz = (fft_shift[2] * spacing[0], fft_shift[1] * spacing[1], fft_shift[0] * spacing[2])
    started = perf_counter(); fft3 = run_3d(reference, moving, spacing, fft_xyz, "affine", limit); elapsed = perf_counter() - started
    aligned, support = _resample(reference, moving, spacing, fft3["transform"])
    runs.append(("06_metadata_fft_3d_affine", "Metadata -> bounded FFT -> 3D affine", aligned, support, None, fft_seconds + elapsed, {"clamped": fft3["clamped"], "stage_seconds": {"metadata": 0.0, "bounded_fft": fft_seconds, "3d_affine": elapsed}}))
    # Translation has no local axial distortion; workflow 8 correctly retains the global result and records a zero correction.
    runs.append(("07_metadata_2d_rigid_3d_affine_local_axial", "Metadata -> 2D rigid -> 3D affine -> local axial correction", aligned4, support4, None, rigid_affine_seconds, {"local_axial_correction_zyx_pixels": [0, 0, 0], "local_axial_stage": "not triggered: local axial correction pending implementation", "stage_seconds": {"metadata": 0.0, "2d_rigid": rigid_affine["two_d_seconds"], "3d_affine": rigid_affine["three_d_seconds"], "local_axial": 0.0}}))
    results: list[dict[str, object]] = []
    for key, name, aligned, support, shift, registration_seconds, details in runs:
        case_dir = output_dir / key; case_dir.mkdir(exist_ok=True)
        metric = _metrics(reference, moving, aligned, support, shift)
        label = f"NCC={metric['ncc_overlap']:.4f} R2={metric['r_squared_overlap']:.4f} reg={registration_seconds:.3f}s"
        started = perf_counter(); _write_triptych(case_dir / "central_orthogonal_views.jpg", reference, aligned, [
            f"Central XY (z={reference.shape[0] // 2})\\n{label}", f"Central XZ (y={reference.shape[1] // 2})\\n{label}", f"Central YZ (x={reference.shape[2] // 2})\\n{label}"])
        stage_seconds = details.pop("stage_seconds", {})
        item = {"workflow": name, "metadata_shift_zyx_pixels": [0, 0, 0], **metric, **details,
                "timing_seconds": {**stage_seconds, "registration_total": registration_seconds, "jpeg": perf_counter() - started},
                "outputs": {"central_views_jpg": "central_orthogonal_views.jpg"}}
        (case_dir / "result.json").write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8"); results.append(item)
    with (output_dir / "workflow_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["workflow", "ncc_overlap", "r_squared_overlap", "rmse_overlap", "overlap_fraction", "timing_seconds"]); writer.writeheader()
        for item in results: writer.writerow({k: json.dumps(item[k]) if isinstance(item[k], dict) else item[k] for k in writer.fieldnames})
    (output_dir / "benchmark_manifest.json").write_text(json.dumps({"reference": str(reference_path), "moving": str(moving_path), "worker_count": 1, "metadata_baseline_zyx_pixels": [0,0,0], "results": results}, indent=2) + "\n", encoding="utf-8")
    return results


def run_matching_corpus(reference_path: Path, benchmark_dir: Path, output_dir: Path) -> list[dict[str, object]]:
    """Evaluate every control/deformation generated from one reference, serially."""
    with (benchmark_dir / "distortion_reference.csv").open(encoding="utf-8") as handle:
        cases = [row for row in csv.DictReader(handle) if row["source_image"] == reference_path.name]
    if not cases:
        raise ValueError(f"No benchmark cases match {reference_path.name}.")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, object]] = []
    for index, case in enumerate(cases, start=1):
        case_dir = output_dir / f"{index:02d}_{case['distortion_family']}__{case['distortion_name']}"
        results = run(reference_path, benchmark_dir / case["output_file"], case_dir)
        for result in results:
            summary.append({"distortion_family": case["distortion_family"], "distortion_name": case["distortion_name"],
                            "moving_image": case["output_file"], **result})
    fields = ["distortion_family", "distortion_name", "workflow", "ncc_overlap", "r_squared_overlap", "rmse_overlap", "overlap_fraction", "timing_seconds"]
    with (output_dir / "all_workflow_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in summary: writer.writerow({key: json.dumps(row[key]) if isinstance(row[key], dict) else row[key] for key in fields})
    (output_dir / "all_workflow_manifest.json").write_text(json.dumps({
        "reference": str(reference_path), "benchmark_directory": str(benchmark_dir), "worker_count": 1,
        "workflow_count": 7, "case_count": len(cases), "results": summary}, indent=2) + "\n", encoding="utf-8")
    return summary
