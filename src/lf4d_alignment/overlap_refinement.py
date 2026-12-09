"""Masked overlap-only transform refinement for full-volume fusion."""
from __future__ import annotations

from time import perf_counter
import numpy as np
import SimpleITK as sitk


def image(data: np.ndarray, spacing: tuple[float, float, float]) -> sitk.Image:
    result = sitk.GetImageFromArray(data.astype(np.float32, copy=False)); result.SetSpacing(spacing); return result


def mask(data: np.ndarray, spacing: tuple[float, float, float]) -> sitk.Image:
    result = sitk.GetImageFromArray(data.astype(np.uint8, copy=False)); result.SetSpacing(spacing); return result


def valid_ncc(fixed_data: np.ndarray, moving_data: np.ndarray, spacing: tuple[float, float, float], transform: sitk.Transform) -> float:
    """NCC after resampling, excluding transformed-out moving support."""
    fixed, moving = image(fixed_data, spacing), image(moving_data, spacing)
    aligned = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, 0.0))
    support = sitk.Image(moving.GetSize(), sitk.sitkUInt8); support.CopyInformation(moving); support += 1
    valid = sitk.GetArrayFromImage(sitk.Resample(support, fixed, transform, sitk.sitkNearestNeighbor, 0)).astype(bool)
    a, b = fixed_data[valid].astype(np.float64), aligned[valid].astype(np.float64)
    return 0.0 if a.size == 0 or a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])


def accept_candidate(initializer_ncc: float, candidate_ncc: float) -> bool:
    """The agreed QC gate: a candidate only replaces its initializer if better."""
    return bool(candidate_ncc > initializer_ncc)


def affine_plausible(
    transform: sitk.Transform, max_rotation_degrees: float = 5.0,
    min_scale: float = 0.90, max_scale: float = 1.10, max_shear: float = 0.10,
) -> tuple[bool, dict]:
    """Reject global fits that improve a metric by implausibly warping tissue.

    Translation is intentionally not bounded here: metadata and bounded FFT
    already determine placement, while the affine stage must be able to retain
    that complete initialization.  The affine linear component is limited to
    modest rotation, anisotropic scale and shear.
    """
    candidate = transform
    # ImageRegistrationMethod can return a one-element CompositeTransform when
    # initialized out-of-place.  Its back transform is the optimized affine.
    while candidate.GetName() == "CompositeTransform":
        candidate = sitk.CompositeTransform(candidate).GetBackTransform()
    affine = sitk.AffineTransform(candidate)
    matrix = np.asarray(affine.GetMatrix(), dtype=float).reshape(3, 3)
    u, singular, vt = np.linalg.svd(matrix)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    angle = float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))))
    stretch = rotation.T @ matrix
    shear = float(np.max(np.abs(stretch - np.diag(np.diag(stretch)))))
    values = {"rotation_degrees": angle, "scale_singular_values": singular.tolist(), "max_shear": shear,
              "limits": {"rotation_degrees": max_rotation_degrees, "scale": [min_scale, max_scale], "shear": max_shear}}
    return bool(angle <= max_rotation_degrees and singular.min() >= min_scale and singular.max() <= max_scale and shear <= max_shear), values


def overlap_taper(z_positions: np.ndarray, start: float, stop: float, margin: float) -> np.ndarray:
    """Cosine taper equal to one in overlap interior and zero outside support."""
    if margin <= 0:
        return ((z_positions >= start) & (z_positions <= stop)).astype(np.float32)
    weights = np.zeros_like(z_positions, dtype=np.float32)
    interior = (z_positions >= start) & (z_positions <= stop)
    weights[interior] = 1.0
    lower = (z_positions >= start - margin) & (z_positions < start)
    upper = (z_positions > stop) & (z_positions <= stop + margin)
    weights[lower] = .5 * (1 + np.cos(np.pi * (start - z_positions[lower]) / margin))
    weights[upper] = .5 * (1 + np.cos(np.pi * (z_positions[upper] - stop) / margin))
    return weights


def resample_volume_and_support(
    volume: np.ndarray, reference: sitk.Image, spacing: tuple[float, float, float], transform: sitk.Transform,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a full channel and its valid support with one shared transform."""
    source = image(volume, spacing)
    aligned = sitk.GetArrayFromImage(sitk.Resample(source, reference, transform, sitk.sitkLinear, 0.0)).astype(np.float32)
    support = sitk.Image(source.GetSize(), sitk.sitkUInt8); support.CopyInformation(source); support += 1
    valid = sitk.GetArrayFromImage(sitk.Resample(support, reference, transform, sitk.sitkNearestNeighbor, 0)).astype(bool)
    return aligned, valid


def compose(outer: sitk.Transform, inner: sitk.Transform) -> sitk.CompositeTransform:
    """Return the SimpleITK transform ``outer(inner(point))``.

    Registration transforms map an output location to an input location.  This
    ordering is consequently important when a pair transform is appended to
    the accumulated column-to-source mapping.
    """
    result = sitk.CompositeTransform(3)
    result.AddTransform(outer)
    result.AddTransform(inner)
    return result


def tapered_bspline_displacement(
    bspline: sitk.Transform,
    full_reference_data: np.ndarray,
    spacing: tuple[float, float, float],
    fixed_crop_origin_zyx: tuple[int, int, int],
    fixed_crop_depth: int,
    margin_z_planes: int,
) -> sitk.DisplacementFieldTransform:
    """Lift a crop B-spline into a full-volume, Z-tapered displacement.

    The B-spline is evaluated in its overlap-crop coordinate system.  Its
    displacement is then attached to the full left scene and smoothly fades
    to zero outside the supported overlap.  This is the local component only;
    callers compose it inside the accepted global pair transform.
    """
    full = image(full_reference_data, spacing)
    crop_xyz = np.asarray(fixed_crop_origin_zyx[::-1], dtype=float) * np.asarray(spacing)
    # Make a virtual full reference whose physical points are crop-relative.
    virtual = sitk.Image(full.GetSize(), sitk.sitkFloat32)
    virtual.SetSpacing(full.GetSpacing())
    virtual.SetDirection(full.GetDirection())
    virtual.SetOrigin(tuple(-crop_xyz))
    field = sitk.TransformToDisplacementField(
        bspline, sitk.sitkVectorFloat64, virtual.GetSize(), virtual.GetOrigin(), virtual.GetSpacing(), virtual.GetDirection()
    )
    values = sitk.GetArrayFromImage(field)
    start = fixed_crop_origin_zyx[0]
    stop = start + fixed_crop_depth - 1
    weights = overlap_taper(
        np.arange(full_reference_data.shape[0], dtype=float), start, stop, margin_z_planes
    )[:, None, None, None]
    values *= weights
    tapered = sitk.GetImageFromArray(values, isVector=True)
    tapered.CopyInformation(full)
    return sitk.DisplacementFieldTransform(tapered)


def crop_affine_to_volume_transform(
    crop_transform: sitk.Transform,
    fixed_crop_origin_zyx: tuple[int, int, int],
    moving_crop_origin_zyx: tuple[int, int, int],
    fixed_volume_origin_zyx: tuple[int, int, int],
    spacing_xyz: tuple[float, float, float],
) -> sitk.AffineTransform:
    """Lift a fixed-crop→moving-crop affine into global-output→moving-volume space.

    SimpleITK resampling transforms map an output physical point to the input
    physical point.  The conversion preserves the fitted affine matrix while
    accounting for crop and column-grid origins.
    """
    affine = sitk.AffineTransform(crop_transform)
    matrix = np.asarray(affine.GetMatrix(), dtype=float).reshape(3, 3)
    translation = np.asarray(affine.GetTranslation(), dtype=float)
    scale = np.asarray(spacing_xyz, dtype=float)
    fixed_crop_xyz = np.asarray(fixed_crop_origin_zyx[::-1], dtype=float) * scale
    moving_crop_xyz = np.asarray(moving_crop_origin_zyx[::-1], dtype=float) * scale
    fixed_volume_xyz = np.asarray(fixed_volume_origin_zyx[::-1], dtype=float) * scale
    result = sitk.AffineTransform(3)
    result.SetMatrix(tuple(matrix.ravel()))
    result.SetTranslation(tuple(translation + moving_crop_xyz - matrix @ (fixed_volume_xyz + fixed_crop_xyz)))
    return result


def affine_ncc(fixed_data: np.ndarray, moving_data: np.ndarray, spacing: tuple[float, float, float], initial_shift_zyx: tuple[int, int, int]) -> tuple[sitk.Transform, float, dict]:
    """Return a masked ANTS-NCC affine transform in the overlap-crop frame."""
    fixed, moving = image(fixed_data, spacing), image(moving_data, spacing)
    tx = sitk.AffineTransform(3)
    tx.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in fixed.GetSize()]))
    tx.SetTranslation(tuple(-v for v in (initial_shift_zyx[2] * spacing[0], initial_shift_zyx[1] * spacing[1], initial_shift_zyx[0] * spacing[2])))
    method = sitk.ImageRegistrationMethod(); method.SetMetricAsANTSNeighborhoodCorrelation(4)
    method.SetMetricFixedMask(mask(np.ones_like(fixed_data), spacing)); method.SetMetricMovingMask(mask(np.ones_like(moving_data), spacing))
    method.SetInterpolator(sitk.sitkLinear); method.SetOptimizerAsRegularStepGradientDescent(1.0, .001, 80, .0)
    method.SetOptimizerScalesFromPhysicalShift(); method.SetShrinkFactorsPerLevel([4,2,1]); method.SetSmoothingSigmasPerLevel([2,1,0]); method.SetInitialTransform(tx, inPlace=False)
    started=perf_counter(); result=method.Execute(fixed,moving)
    return result, perf_counter()-started, {"optimizer_stop": method.GetOptimizerStopConditionDescription(), "metric_value": method.GetMetricValue()}


def bspline_mi(fixed_data: np.ndarray, moving_data: np.ndarray, moving_support: np.ndarray, spacing: tuple[float, float, float]) -> tuple[sitk.Transform, float, dict]:
    """Return a coarse masked B-spline residual for later overlap tapering."""
    fixed, moving = image(fixed_data, spacing), image(moving_data, spacing)
    tx = sitk.BSplineTransformInitializer(fixed, [4, 4, 3])
    method = sitk.ImageRegistrationMethod(); method.SetMetricAsMattesMutualInformation(50)
    method.SetMetricFixedMask(mask(np.ones_like(fixed_data), spacing)); method.SetMetricMovingMask(mask(moving_support, spacing))
    method.SetInterpolator(sitk.sitkLinear); method.SetOptimizerAsGradientDescentLineSearch(2.0, 10, convergenceMinimumValue=1e-4, convergenceWindowSize=5)
    method.SetOptimizerScalesFromPhysicalShift(); method.SetShrinkFactorsPerLevel([4]); method.SetSmoothingSigmasPerLevel([2]); method.SetInitialTransform(tx, inPlace=False)
    started=perf_counter(); result=method.Execute(fixed,moving)
    return result, perf_counter()-started, {"optimizer_stop": method.GetOptimizerStopConditionDescription(), "metric_value": method.GetMetricValue(), "mesh_size": [4,4,3]}
