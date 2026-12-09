"""Bounded affine/rigid refinement helpers for full-resolution overlap tests."""

from __future__ import annotations

from time import perf_counter

import numpy as np
import SimpleITK as sitk


def image(volume: np.ndarray, spacing_xyz: tuple[float, float, float]) -> sitk.Image:
    result = sitk.GetImageFromArray(volume.astype(np.float32, copy=False))
    result.SetSpacing(spacing_xyz)
    return result


def center(img: sitk.Image) -> tuple[float, float, float]:
    return img.TransformContinuousIndexToPhysicalPoint([(size - 1) / 2 for size in img.GetSize()])


def _method(fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform) -> sitk.Transform:
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsCorrelation()
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(1.0, 0.001, 80, 0.0)
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetInitialTransform(transform, inPlace=False)
    return method.Execute(fixed, moving)


def _translation(transform: sitk.Transform) -> np.ndarray:
    while isinstance(transform, sitk.CompositeTransform):
        transform = transform.GetBackTransform()
    return np.asarray(transform.GetTranslation(), dtype=float)


def _clamp(transform: sitk.Transform, baseline: np.ndarray, limit: np.ndarray) -> tuple[sitk.Transform, bool]:
    while isinstance(transform, sitk.CompositeTransform):
        transform = transform.GetBackTransform()
    value = _translation(transform)
    constrained = baseline + np.clip(value - baseline, -limit, limit)
    changed = not np.allclose(value, constrained)
    if changed:
        transform.SetTranslation(tuple(constrained))
    return transform, changed


def _quality(fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform) -> float:
    # SimpleITK registration/resampling transforms map fixed-output coordinates to
    # moving-input coordinates. Use the returned transform directly in both paths.
    warped = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0))
    support = sitk.Image(moving.GetSize(), sitk.sitkUInt8)
    support.CopyInformation(moving)
    support = support + 1
    valid = sitk.GetArrayFromImage(
        sitk.Resample(support, fixed, transform, sitk.sitkNearestNeighbor, 0)
    ).astype(bool)
    a, b = sitk.GetArrayFromImage(fixed)[valid], warped[valid]
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def ncc(fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform) -> float:
    """Normalized cross-correlation over valid transformed moving support."""
    warped = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0))
    support = sitk.Image(moving.GetSize(), sitk.sitkUInt8); support.CopyInformation(moving); support = support + 1
    valid = sitk.GetArrayFromImage(sitk.Resample(support, fixed, transform, sitk.sitkNearestNeighbor, 0)).astype(bool)
    a, b = sitk.GetArrayFromImage(fixed)[valid], warped[valid]
    if len(a) < 2 or a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def run_3d(
    fixed_array: np.ndarray, moving_array: np.ndarray, spacing: tuple[float, float, float],
    initial_xyz: tuple[float, float, float], kind: str, limit_xyz: tuple[float, float, float],
) -> dict:
    fixed, moving = image(fixed_array, spacing), image(moving_array, spacing)
    transform: sitk.Transform = sitk.Euler3DTransform() if kind == "rigid" else sitk.AffineTransform(3)
    transform.SetCenter(center(fixed))
    # FFT shifts move moving coordinates into reference coordinates; SimpleITK's
    # transform has the inverse fixed-output-to-moving-input direction.
    sitk_baseline = -np.asarray(initial_xyz)
    transform.SetTranslation(tuple(sitk_baseline))
    started = perf_counter(); result = _method(fixed, moving, transform); seconds = perf_counter() - started
    result, clamped = _clamp(result, sitk_baseline, np.asarray(limit_xyz))
    return {"transform": result, "seconds": seconds, "r_squared": _quality(fixed, moving, result), "clamped": clamped}


def run_2d_then_3d(
    fixed_array: np.ndarray, moving_array: np.ndarray, spacing: tuple[float, float, float],
    initial_xyz: tuple[float, float, float], limit_xyz: tuple[float, float, float],
) -> dict:
    fixed2 = sitk.GetImageFromArray(fixed_array.max(axis=0)); fixed2.SetSpacing(spacing[:2])
    moving2 = sitk.GetImageFromArray(moving_array.max(axis=0)); moving2.SetSpacing(spacing[:2])
    affine2 = sitk.AffineTransform(2)
    affine2.SetCenter(fixed2.TransformContinuousIndexToPhysicalPoint([(size - 1) / 2 for size in fixed2.GetSize()]))
    affine2.SetTranslation(tuple(-value for value in initial_xyz[:2]))
    started = perf_counter(); result2 = _method(fixed2, moving2, affine2); seconds2 = perf_counter() - started
    while isinstance(result2, sitk.CompositeTransform):
        result2 = result2.GetBackTransform()
    affine3 = sitk.AffineTransform(3); affine3.SetCenter(center(image(fixed_array, spacing))); matrix2 = result2.GetMatrix()
    affine3.SetMatrix((matrix2[0], matrix2[1], 0.0, matrix2[2], matrix2[3], 0.0, 0.0, 0.0, 1.0))
    affine3.SetTranslation((*result2.GetTranslation(), -initial_xyz[2]))
    fixed3, moving3 = image(fixed_array, spacing), image(moving_array, spacing)
    started = perf_counter(); result3 = _method(fixed3, moving3, affine3); seconds3 = perf_counter() - started
    result3, clamped = _clamp(result3, -np.asarray(initial_xyz), np.asarray(limit_xyz))
    return {"transform": result3, "seconds": seconds2 + seconds3, "two_d_seconds": seconds2,
            "r_squared": _quality(fixed3, moving3, result3), "clamped": clamped}


def run_2d_rigid_then_3d_affine(
    fixed_array: np.ndarray, moving_array: np.ndarray, spacing: tuple[float, float, float],
    initial_xyz: tuple[float, float, float], limit_xyz: tuple[float, float, float],
) -> dict:
    """Constrained 2D rigid initialization followed by 3D affine refinement."""
    fixed3, moving3 = image(fixed_array, spacing), image(moving_array, spacing)
    fixed2 = sitk.GetImageFromArray(fixed_array.max(axis=0)); fixed2.SetSpacing(spacing[:2])
    moving2 = sitk.GetImageFromArray(moving_array.max(axis=0)); moving2.SetSpacing(spacing[:2])
    rigid2 = sitk.Euler2DTransform()
    rigid2.SetCenter(fixed2.TransformContinuousIndexToPhysicalPoint([(size - 1) / 2 for size in fixed2.GetSize()]))
    baseline2 = -np.asarray(initial_xyz[:2])
    rigid2.SetTranslation(tuple(baseline2))
    started = perf_counter(); result2 = _method(fixed2, moving2, rigid2); seconds2 = perf_counter() - started
    while isinstance(result2, sitk.CompositeTransform): result2 = result2.GetBackTransform()
    result2, clamp2 = _clamp(result2, baseline2, np.asarray(limit_xyz[:2]))
    affine3 = sitk.AffineTransform(3); affine3.SetCenter(center(fixed3)); matrix2 = result2.GetMatrix()
    affine3.SetMatrix((matrix2[0], matrix2[1], 0., matrix2[2], matrix2[3], 0., 0., 0., 1.))
    affine3.SetTranslation((*result2.GetTranslation(), -initial_xyz[2]))
    started = perf_counter(); result3 = _method(fixed3, moving3, affine3); seconds3 = perf_counter() - started
    while isinstance(result3, sitk.CompositeTransform): result3 = result3.GetBackTransform()
    result3, clamp3 = _clamp(result3, -np.asarray(initial_xyz), np.asarray(limit_xyz))
    return {"transform": result3, "seconds": seconds2 + seconds3, "two_d_seconds": seconds2, "three_d_seconds": seconds3,
            "r_squared": _quality(fixed3, moving3, result3), "clamped": {"2d_rigid": clamp2, "3d_affine": clamp3}}


def run_rigid2d_affine2d_affine3d(
    fixed_array: np.ndarray, moving_array: np.ndarray, spacing: tuple[float, float, float],
    initial_xyz: tuple[float, float, float], xy_limit: tuple[float, float], z_limit: float,
) -> dict:
    """Run constrained 2D rigid, 2D affine, then centered 3D affine stages."""
    fixed3, moving3 = image(fixed_array, spacing), image(moving_array, spacing)
    fixed2 = sitk.GetImageFromArray(fixed_array.max(axis=0)); fixed2.SetSpacing(spacing[:2])
    moving2 = sitk.GetImageFromArray(moving_array.max(axis=0)); moving2.SetSpacing(spacing[:2])
    center2 = fixed2.TransformContinuousIndexToPhysicalPoint([(size - 1) / 2 for size in fixed2.GetSize()])
    baseline2 = -np.asarray(initial_xyz[:2])
    rigid2 = sitk.Euler2DTransform(); rigid2.SetCenter(center2); rigid2.SetTranslation(tuple(baseline2))
    started = perf_counter(); rigid2_result = _method(fixed2, moving2, rigid2); rigid_seconds = perf_counter() - started
    while isinstance(rigid2_result, sitk.CompositeTransform): rigid2_result = rigid2_result.GetBackTransform()
    rigid2_result, rigid_clamped = _clamp(rigid2_result, baseline2, np.asarray(xy_limit))
    rigid3 = sitk.Euler3DTransform(); rigid3.SetCenter(center(fixed3)); rigid3.SetTranslation((*rigid2_result.GetTranslation(), -initial_xyz[2]))
    rigid_r2 = _quality(fixed3, moving3, rigid3)
    affine2 = sitk.AffineTransform(2); affine2.SetCenter(center2); affine2.SetMatrix(rigid2_result.GetMatrix()); affine2.SetTranslation(rigid2_result.GetTranslation())
    started = perf_counter(); affine2_result = _method(fixed2, moving2, affine2); affine2_seconds = perf_counter() - started
    while isinstance(affine2_result, sitk.CompositeTransform): affine2_result = affine2_result.GetBackTransform()
    affine2_result, affine2_clamped = _clamp(affine2_result, baseline2, np.asarray(xy_limit))
    affine3 = sitk.AffineTransform(3); affine3.SetCenter(center(fixed3)); m = affine2_result.GetMatrix()
    affine3.SetMatrix((m[0],m[1],0.,m[2],m[3],0.,0.,0.,1.)); affine3.SetTranslation((*affine2_result.GetTranslation(), -initial_xyz[2]))
    affine2_r2 = _quality(fixed3, moving3, affine3)
    started = perf_counter(); affine3_result = _method(fixed3, moving3, affine3); affine3_seconds = perf_counter() - started
    while isinstance(affine3_result, sitk.CompositeTransform): affine3_result = affine3_result.GetBackTransform()
    affine3_result, affine3_clamped = _clamp(affine3_result, np.asarray((*baseline2, -initial_xyz[2])), np.asarray((*xy_limit, z_limit)))
    return {"rigid2d_seconds":rigid_seconds,"affine2d_seconds":affine2_seconds,"affine3d_seconds":affine3_seconds,
            "rigid2d_r_squared":rigid_r2,"affine2d_r_squared":affine2_r2,"affine3d_r_squared":_quality(fixed3,moving3,affine3_result),
            "clamped": {"rigid2d":rigid_clamped,"affine2d":affine2_clamped,"affine3d":affine3_clamped},
            "transform": affine3_result, "rigid2d_transform": rigid3, "affine2d_transform": affine3}
