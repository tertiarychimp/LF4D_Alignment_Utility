"""Gated metadata/FFT/affine/B-spline benchmark evaluation."""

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
from .refinement import image
from .registration import phase_correlation_shift

FINAL_NCC = 0.95
LOCAL_NCC = 0.50


def _limits(shape: tuple[int, int, int], spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    return (shape[2] * .10 * spacing[0], shape[1] * .10 * spacing[1], shape[0] * .08 * spacing[2])


def _resample(fixed_array: np.ndarray, moving_array: np.ndarray, spacing: tuple[float, float, float], transform: sitk.Transform) -> tuple[np.ndarray, np.ndarray]:
    fixed, moving = image(fixed_array, spacing), image(moving_array, spacing)
    aligned = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0)).astype(np.float32)
    support = sitk.Image(moving.GetSize(), sitk.sitkUInt8); support.CopyInformation(moving); support = support + 1
    valid = sitk.GetArrayFromImage(sitk.Resample(support, fixed, transform, sitk.sitkNearestNeighbor, 0)).astype(bool)
    return aligned, valid


def _mask(array: np.ndarray, spacing: tuple[float, float, float]) -> sitk.Image:
    """Create a registration mask with the same physical geometry as an image."""
    result = sitk.GetImageFromArray(array.astype(np.uint8, copy=False))
    result.SetSpacing(spacing)
    return result


def _metric(reference: np.ndarray, original_moving: np.ndarray, aligned: np.ndarray, support: np.ndarray, shift: tuple[int, int, int] | None = None) -> dict[str, float]:
    a, b = reference[support].astype(np.float64), aligned[support].astype(np.float64)
    ncc = _ncc(reference, aligned, support)
    r2 = r_squared(reference, original_moving, shift) if shift is not None else ncc * ncc
    return {"ncc": ncc, "r_squared": r2, "rmse": float(np.sqrt(np.mean((a - b) ** 2))), "overlap_fraction": float(support.mean())}


def _affine_ants(reference: np.ndarray, moving: np.ndarray, spacing: tuple[float, float, float], fft_shift: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, float, dict]:
    fixed, source = image(reference, spacing), image(moving, spacing)
    transform = sitk.AffineTransform(3); transform.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint([(size - 1) / 2 for size in fixed.GetSize()]))
    transform.SetTranslation(tuple(-value for value in (fft_shift[2] * spacing[0], fft_shift[1] * spacing[1], fft_shift[0] * spacing[2])))
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsANTSNeighborhoodCorrelation(4)
    # A full moving-domain mask makes samples transformed beyond the source
    # volume invalid instead of treating resampling background as image data.
    method.SetMetricFixedMask(_mask(np.ones_like(reference, dtype=np.uint8), spacing))
    method.SetMetricMovingMask(_mask(np.ones_like(moving, dtype=np.uint8), spacing))
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 0.001, 80, 0.0)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([4, 2, 1]); method.SetSmoothingSigmasPerLevel([2, 1, 0])
    method.SetInitialTransform(transform, inPlace=False)
    started = perf_counter(); result = method.Execute(fixed, source); seconds = perf_counter() - started
    aligned, support = _resample(reference, moving, spacing, result)
    return aligned, support, seconds, {"optimizer_stop": method.GetOptimizerStopConditionDescription(), "metric_value": method.GetMetricValue()}


def _bspline(reference: np.ndarray, globally_aligned: np.ndarray, moving_support: np.ndarray, spacing: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, float, dict]:
    fixed, moving = image(reference, spacing), image(globally_aligned, spacing)
    transform = sitk.BSplineTransformInitializer(fixed, [4, 4, 3])
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsMattesMutualInformation(50)
    # Retain only real voxels from the selected initializer.  Its zero-filled
    # out-of-bounds region must not influence the local deformation estimate.
    method.SetMetricFixedMask(_mask(np.ones_like(reference, dtype=np.uint8), spacing))
    method.SetMetricMovingMask(_mask(moving_support, spacing))
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsGradientDescentLineSearch(2.0, 10, convergenceMinimumValue=1e-4, convergenceWindowSize=5)
    method.SetOptimizerScalesFromPhysicalShift()
    # Keep this residual correction coarse; final full-resolution resampling occurs once.
    method.SetShrinkFactorsPerLevel([4]); method.SetSmoothingSigmasPerLevel([2])
    method.SetInitialTransform(transform, inPlace=False)
    started = perf_counter(); result = method.Execute(fixed, moving); seconds = perf_counter() - started
    aligned, support = _resample(reference, globally_aligned, spacing, result)
    return aligned, support, seconds, {"optimizer_stop": method.GetOptimizerStopConditionDescription(), "metric_value": method.GetMetricValue(), "mesh_size": [4, 4, 3]}


def _write_case(reference: np.ndarray, moving: np.ndarray, spacing: tuple[float, float, float], case: dict[str, str], directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    # Metadata-relative FFT refinement: ±6% Z and ±10% XY.
    limit = (max(1, round(reference.shape[0] * .06)), max(1, round(reference.shape[1] * .10)), max(1, round(reference.shape[2] * .10)))
    started = perf_counter(); fft_shift = phase_correlation_shift(reference, moving, (0, 0, 0), limit); fft_seconds = perf_counter() - started
    fft_aligned, fft_support = _aligned_on_reference_grid(moving, fft_shift)
    stages = [{"name": "metadata", "seconds": 0.0, "metrics": _metric(reference, moving, moving, np.ones_like(reference, dtype=bool), (0, 0, 0))},
              {"name": "bounded_fft", "seconds": fft_seconds, "shift_zyx_pixels": list(fft_shift), "metrics": _metric(reference, moving, fft_aligned, fft_support, fft_shift)}]
    selected, support, final_name = fft_aligned, fft_support, "bounded_fft"
    final_metrics = stages[-1]["metrics"]
    metadata_metrics = stages[0]["metrics"]
    if final_metrics["ncc"] < FINAL_NCC:
        if final_metrics["ncc"] < LOCAL_NCC:
            # Do not pass an FFT estimate that failed to improve metadata into
            # the affine optimizer.  This preserves the specified initializer.
            if final_metrics["ncc"] <= metadata_metrics["ncc"]:
                affine_shift = (0, 0, 0)
                affine_initializer = "metadata"
                affine_initializer_metrics = metadata_metrics
            else:
                affine_shift = fft_shift
                affine_initializer = "bounded_fft"
                affine_initializer_metrics = final_metrics
            affine, affine_support, affine_seconds, detail = _affine_ants(reference, moving, spacing, affine_shift)
            affine_metrics = _metric(reference, moving, affine, affine_support)
            stages.append({
                "name": "global_3d_affine_ants_ncc", "seconds": affine_seconds,
                "metrics": affine_metrics, "initializer": affine_initializer,
                "initializer_ncc": affine_initializer_metrics["ncc"], **detail,
            })
            if affine_metrics["ncc"] >= affine_initializer_metrics["ncc"]:
                selected, support, final_name, final_metrics = affine, affine_support, "global_3d_affine_ants_ncc", affine_metrics
            else:
                selected, support, final_name, final_metrics = (
                    (moving, np.ones_like(reference, dtype=bool), "metadata", metadata_metrics)
                    if affine_initializer == "metadata"
                    else (fft_aligned, fft_support, "bounded_fft", stages[1]["metrics"])
                )
        # The direct FFT-to-local branch and every non-final global-affine
        # branch use the last accepted result as their B-spline initializer.
        if final_metrics["ncc"] < FINAL_NCC:
            local, local_support, local_seconds, detail = _bspline(reference, selected, support, spacing)
            local_metrics = _metric(reference, moving, local, local_support)
            stages.append({"name": "local_bspline_mattes_mi", "seconds": local_seconds, "metrics": local_metrics,
                           "initializer": final_name, "initializer_ncc": final_metrics["ncc"], **detail})
            if local_metrics["ncc"] > final_metrics["ncc"]:
                selected, support, final_name, final_metrics = local, local_support, "local_bspline_mattes_mi", local_metrics
    labels = [f"Central XY (z={reference.shape[0] // 2})\\nFinal NCC={final_metrics['ncc']:.4f}", f"Central XZ (y={reference.shape[1] // 2})\\nFinal NCC={final_metrics['ncc']:.4f}", f"Central YZ (x={reference.shape[2] // 2})\\nFinal NCC={final_metrics['ncc']:.4f}"]
    started = perf_counter(); _write_triptych(directory / "final_orthogonal_views.jpg", reference, selected, labels); jpeg_seconds = perf_counter() - started
    title = " -> ".join(stage["name"] for stage in stages)
    payload = {"case": case, "workflow_steps_performed": [stage["name"] for stage in stages], "workflow_title": title,
               "final_transform": final_name, "final_metrics": final_metrics, "stages": stages,
               "timing_seconds": {"jpeg": jpeg_seconds, "pipeline_total": sum(stage["seconds"] for stage in stages) + jpeg_seconds},
               "outputs": {"final_orthogonal_views_jpg": "final_orthogonal_views.jpg"}}
    (directory / "result.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"case": case["output_file"], "final_transform": final_name, "final_ncc": final_metrics["ncc"], "final_r_squared": final_metrics["r_squared"], "workflow_title": title, "case_directory": directory.name}


def run(reference_path: Path, benchmark_dir: Path, output_dir: Path) -> list[dict]:
    metadata = inspect_czi(reference_path)
    if metadata.voxel_size_um is None: raise ValueError("Calibrated voxel spacing is required.")
    reference = read_single_stack(reference_path)
    with (benchmark_dir / "distortion_reference.csv").open(encoding="utf-8") as handle:
        cases = [row for row in csv.DictReader(handle) if row["source_image"] == reference_path.name]
    output_dir.mkdir(parents=True, exist_ok=True); results = []
    for index, case in enumerate(cases, 1):
        results.append(_write_case(reference, read_single_stack(benchmark_dir / case["output_file"]), metadata.voxel_size_um, case, output_dir / f"{index:02d}_{case['distortion_family']}__{case['distortion_name']}"))
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0])); writer.writeheader(); writer.writerows(results)
    (output_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results
