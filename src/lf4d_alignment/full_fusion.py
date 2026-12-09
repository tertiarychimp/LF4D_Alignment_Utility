"""Metadata-overlap, multi-channel Z-column fusion."""
from __future__ import annotations

import gzip
import json
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
import SimpleITK as sitk
import psutil

from .czi import (
    inspect_czi,
    channel_identities,
    read_scene_slab,
    read_scene_stack,
    scene_channels,
    scene_shape_zyx,
    source_pixel_dtype,
    write_multi_tile_czi,
    write_single_tile_slabs_czi,
)
from .grouping import group_scenes
from .registration import phase_correlation_peaks
from .progress import timestamp_fields, write_overview, write_progress
from .resources import choose_worker_allocation
from .overlap_qc import PreblendNcc, overlap_recorder, write_overlap_qc
from .overlap_review import review_writer
from .staging import prepare_nvme_stage
from .overlap_refinement import (
    affine_ncc, affine_plausible, bspline_mi, compose, image,
    resample_volume_and_support, tapered_bspline_displacement,
)


def _ncc(fixed: np.ndarray, moving: np.ndarray) -> float | None:
    a, b = fixed.astype(np.float64).ravel(), moving.astype(np.float64).ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return None
    score = float(np.corrcoef(a, b)[0, 1])
    return score if np.isfinite(score) else None


def _compare_on_shared_support(
    fixed: np.ndarray, incumbent: tuple[np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray],
) -> tuple[float | None, float | None, int]:
    """Compare alignments on the same fixed voxels, including valid zero intensities."""
    valid = incumbent[1] & candidate[1]
    fixed_valid = fixed[valid]
    return _ncc(fixed_valid, incumbent[0][valid]), _ncc(fixed_valid, candidate[0][valid]), fixed_valid.size


def _improves_ncc(initializer: float | None, candidate: float | None) -> bool:
    # Numerically equivalent transforms can differ slightly during resampling.
    return candidate is not None and (initializer is None or candidate > initializer + 1e-6)


def _translation_from_shift(shift_zyx: tuple[int, int, int], spacing: tuple[float, float, float]) -> sitk.TranslationTransform:
    """Map fixed-overlap output coordinates into moving source coordinates."""
    return sitk.TranslationTransform(3, tuple(-v for v in (
        shift_zyx[2] * spacing[0], shift_zyx[1] * spacing[1], shift_zyx[0] * spacing[2]
    )))


def _transform_record(transform: sitk.Transform) -> dict:
    """JSON-safe provenance for a fitted transform, without an image payload."""
    return {
        "type": transform.GetName(),
        "parameters": [float(value) for value in transform.GetParameters()],
        "fixed_parameters": [float(value) for value in transform.GetFixedParameters()],
    }


def _pair_shift(
    left: np.ndarray, right: np.ndarray, dz: int, spacing: tuple[float, float, float],
    *, capture_fallback=None,
) -> tuple[tuple[int, int, int], sitk.Transform, dict]:
    """FFT on metadata overlap only; dz is right origin relative to left."""
    if dz <= 0 or dz >= left.shape[0]:
        raise ValueError("Adjacent scenes have no metadata-derived Z overlap.")
    depth = min(left.shape[0] - dz, right.shape[0])
    if depth == 0:
        raise ValueError("Adjacent scenes have no shared Z planes.")
    fixed, moving = left[dz:dz + depth], right
    nominal_moving = moving[:depth]
    limits = (max(1, round(depth * .06)), max(1, round(fixed.shape[1] * .10)), max(1, round(fixed.shape[2] * .10)))
    started = perf_counter()
    fft_peaks = phase_correlation_peaks(fixed, nominal_moving, (0, 0, 0), limits)
    fft_seconds = perf_counter() - started
    reference = image(fixed, spacing)
    shifts = list(dict.fromkeys(
        shift for shift in [*fft_peaks, (0, 0, 0)]
        if all(abs(delta) < size for delta, size in zip(shift, fixed.shape))
    ))
    ranking_mask = np.ones(fixed.shape, dtype=bool)
    for shift in shifts:
        for axis, delta in enumerate(shift):
            if delta:
                bounds = [slice(None)] * 3
                stop = min(fixed.shape[axis], moving.shape[axis] + delta)
                start = max(0, delta)
                bounds[axis] = slice(0, start)
                ranking_mask[tuple(bounds)] = False
                bounds[axis] = slice(stop, None)
                ranking_mask[tuple(bounds)] = False
    ranked = []
    for shift in shifts:
        tx = _translation_from_shift(shift, spacing)
        aligned, support = resample_volume_and_support(moving, reference, spacing, tx)
        ranked.append((shift, _ncc(fixed[ranking_mask], aligned[ranking_mask]),
                       _ncc(fixed[support], aligned[support]), int(support.sum())))
    fft_shift, _, fft_ncc, fft_count = ranked[0]
    ranked.sort(key=lambda row: row[1] if row[1] is not None else -np.inf, reverse=True)
    residual, _, selected_ncc, _ = ranked[0]
    selected_transform = _translation_from_shift(residual, spacing)
    selected_arrays = resample_volume_and_support(moving, reference, spacing, selected_transform)
    selected_stage = "bounded_fft" if residual != (0, 0, 0) else "metadata_translation"
    details = {
        "metadata_ncc": _ncc(fixed, nominal_moving), "bounded_fft_ncc": fft_ncc,
        "overlap_shape_zyx": list(fixed.shape), "fft_limit_zyx": list(limits), "fft_seconds": fft_seconds,
        "bounded_fft_valid_voxels": fft_count,
        "bounded_fft_transform": _transform_record(_translation_from_shift(fft_shift, spacing)),
        "translation_ranking_voxels": int(ranking_mask.sum()),
        "translation_candidates": [{"shift_zyx": list(shift), "common_ncc": score,
                                    "own_support_ncc": own, "valid_voxels": count, "retained": i == 0}
                                   for i, (shift, score, own, count) in enumerate(ranked)],
    }
    enter_crop = _translation_from_shift((dz, 0, 0), spacing)
    local_displacement = None
    if selected_ncc is None or selected_ncc < 0.95:
        trials = []
        best = None
        for seed, *_ in ranked[:2]:
            trial = {"seed_shift_zyx": list(seed), "accepted": False}
            trials.append(trial)
            try:
                affine, seconds, info = affine_ncc(fixed, moving, spacing, seed)
                plausible, physical = affine_plausible(affine)
                arrays = resample_volume_and_support(moving, reference, spacing, affine)
                prior, score, count = _compare_on_shared_support(fixed, selected_arrays, arrays)
                coverage = count / max(1, int(selected_arrays[1].sum()))
                eligible = plausible and _accept_refinement(prior, score, coverage)
                trial.update(info, initializer_ncc=prior, ncc=score, comparison_valid_voxels=count,
                             retained_support_fraction=coverage, plausible=plausible, plausibility=physical,
                             seconds=seconds, transform=_transform_record(affine), eligible=eligible)
                gain = score - prior if score is not None and prior is not None else -np.inf
                if eligible and (best is None or gain > best[0]):
                    best = (gain, affine, arrays, trial)
            except RuntimeError as error:
                trial["error"] = str(error)
        details["affine_trials"] = trials
        if best is not None:
            _, selected_transform, selected_arrays, decision = best
            decision["accepted"] = True
            selected_ncc, selected_stage = decision["ncc"], "global_affine"
        else:
            decision = trials[0]
        details["global_affine"] = dict(decision)

    fallback_stage, fallback_ncc = selected_stage, selected_ncc
    if selected_ncc is None or selected_ncc < 0.95:
        prior, prior_support = selected_arrays
        trial = {"accepted": False, "valid_support_fraction": float(prior_support.mean())}
        details["local_bspline"] = trial
        if trial["valid_support_fraction"] <= .01:
            trial["skipped"] = "initializer has insufficient valid overlap"
        else:
            try:
                bspline, seconds, info = bspline_mi(fixed, prior, prior_support, spacing)
                margin = max(1, round(depth * .10))
                local = tapered_bspline_displacement(bspline, left, spacing, (dz, 0, 0), depth, margin)
                jacobian = sitk.DisplacementFieldJacobianDeterminant(local.GetDisplacementField())
                min_jacobian = float(sitk.GetArrayViewFromImage(jacobian).min())
                to_left = _translation_from_shift((-dz, 0, 0), spacing)
                tapered = compose(selected_transform, compose(enter_crop, compose(local, to_left)))
                arrays = resample_volume_and_support(moving, reference, spacing, tapered)
                prior_ncc, score, count = _compare_on_shared_support(fixed, selected_arrays, arrays)
                coverage = count / max(1, int(prior_support.sum()))
                accepted = _accept_refinement(prior_ncc, score, coverage, min_jacobian)
                trial.update(info, ncc=score, initializer_ncc=prior_ncc, comparison_valid_voxels=count,
                             retained_support_fraction=coverage, min_tapered_jacobian=min_jacobian,
                             accepted=accepted, seconds=seconds, transform=_transform_record(bspline),
                             taper={"support_z_start": dz, "support_z_stop": dz + depth - 1,
                                    "transition_margin_z_planes": margin})
                if accepted:
                    local_displacement, selected_ncc, selected_stage = local, score, "local_bspline"
            except RuntimeError as error:
                trial["error"] = str(error)
    details["selected_stage"] = selected_stage
    details["selected_ncc"] = selected_ncc
    pair_transform = compose(selected_transform, enter_crop)
    if local_displacement is not None:
        if capture_fallback is not None:
            capture_fallback(pair_transform, fallback_stage, fallback_ncc)
        pair_transform = compose(pair_transform, local_displacement)
    return (dz + residual[0], residual[1], residual[2]), pair_transform, details


def _accept_refinement(incumbent, candidate, coverage, min_jacobian=1.0) -> bool:
    return coverage >= .90 and min_jacobian > 0 and _improves_ncc(incumbent, candidate)


def _registration_overlap_slabs(
    path: Path, left_scene: int, right_scene: int, channel: int, metadata_dz: int,
    overlap_halo: int = 5, *, moving_tail_halo: int = 0,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Read only the metadata overlap and its bounded Z halo for registration."""
    left_depth, _, _ = scene_shape_zyx(path, left_scene, channel)
    right_depth, _, _ = scene_shape_zyx(path, right_scene, channel)
    overlap_stop = min(left_depth, metadata_dz + right_depth)
    if metadata_dz <= 0 or overlap_stop <= metadata_dz:
        raise ValueError("Adjacent scenes have no metadata-derived Z overlap.")
    left_start = max(0, metadata_dz - overlap_halo)
    left_stop = min(left_depth, overlap_stop + overlap_halo)
    right_start = max(0, left_start - metadata_dz)
    right_stop = min(right_depth, left_stop - metadata_dz + moving_tail_halo)
    # At the start of the right stack the leading halo is clipped, so the
    # two reads can have unequal lengths. Pair registration crops them after
    # removing their metadata offset, preserving the entire nominal overlap.
    return (
        read_scene_slab(path, left_scene, channel, left_start, left_stop),
        read_scene_slab(path, right_scene, channel, right_start, right_stop),
        left_start,
        right_start,
        metadata_dz + right_start - left_start,
    )


def _lift_crop_pair_transform(
    crop_transform: sitk.Transform, left_start: int, right_start: int,
    spacing: tuple[float, float, float],
) -> sitk.Transform:
    """Convert crop-local left→right coordinates back to complete source coordinates."""
    enter_left = sitk.TranslationTransform(3, (0.0, 0.0, -left_start * spacing[2]))
    leave_right = sitk.TranslationTransform(3, (0.0, 0.0, right_start * spacing[2]))
    return compose(leave_right, compose(crop_transform, enter_left))


def _reference_grid(volumes: list[np.ndarray], origins: list[np.ndarray], spacing: tuple[float, float, float], pad_xy: int = 2) -> sitk.Image:
    lower = np.min(np.stack([origin for origin in origins]), axis=0)
    upper = np.max(np.stack([origin + np.asarray(volume.shape) for origin, volume in zip(origins, volumes)]), axis=0)
    lower[1:] -= pad_xy; upper[1:] += pad_xy
    shape = tuple((upper - lower).astype(int))
    reference = sitk.Image([int(v) for v in shape[::-1]], sitk.sitkFloat32)
    reference.SetSpacing(spacing)
    reference.SetOrigin(tuple((lower[::-1] * np.asarray(spacing)).tolist()))
    return reference


def _fuse(
    volumes: list[np.ndarray], transforms: list[sitk.Transform], reference: sitk.Image, spacing: tuple[float, float, float],
) -> np.ndarray:
    """Resample all sources onto one column grid, blending valid support only."""
    total = np.zeros(tuple(reversed(reference.GetSize())), np.float32)
    weights = np.zeros_like(total)
    for volume, transform in zip(volumes, transforms):
        aligned, valid = resample_volume_and_support(volume, reference, spacing, transform)
        # Feather within valid source support. No zero-filled, out-of-volume
        # samples are allowed to affect the fused voxel value.
        z = np.arange(volume.shape[0], dtype=np.float32)
        source_weight = np.minimum(z + .5, volume.shape[0] - z - .5) ** 2
        source_weight = source_weight[:, None, None] * np.ones(volume.shape, np.float32)
        weight, _ = resample_volume_and_support(source_weight, reference, spacing, transform)
        weight *= valid
        total += aligned * weight; weights += weight
    fused = total / np.maximum(weights, np.finfo(np.float32).eps)
    # Preserve the acquisition bit depth.  Float arithmetic is needed for
    # interpolation and blending, but emitting every tile as float32 doubles
    # a typical uint16 CZI and needlessly changes its intensity contract.
    output_dtype = np.result_type(*(volume.dtype for volume in volumes))
    if np.issubdtype(output_dtype, np.integer):
        limits = np.iinfo(output_dtype)
        return np.clip(np.rint(fused), limits.min, limits.max).astype(output_dtype)
    return fused.astype(output_dtype, copy=False)


def _reference_grid_from_shapes(
    shapes_zyx: list[tuple[int, int, int]], origins: list[np.ndarray],
    spacing: tuple[float, float, float], pad_xy: int = 2,
) -> sitk.Image:
    """Build the shared output lattice without allocating source volumes."""
    lower = np.min(np.stack(origins), axis=0)
    upper = np.max(np.stack([origin + np.asarray(shape) for origin, shape in zip(origins, shapes_zyx)]), axis=0)
    lower[1:] -= pad_xy
    upper[1:] += pad_xy
    shape = tuple((upper - lower).astype(int))
    reference = sitk.Image([int(value) for value in shape[::-1]], sitk.sitkFloat32)
    reference.SetSpacing(spacing)
    reference.SetOrigin(tuple((lower[::-1] * np.asarray(spacing)).tolist()))
    return reference


def _reference_slab(reference: sitk.Image, start: int, stop: int) -> sitk.Image:
    """Return a Z subregion retaining the full grid's physical coordinates."""
    if not (0 <= start < stop <= reference.GetSize()[2]):
        raise ValueError("Invalid output slab bounds.")
    return sitk.RegionOfInterest(reference, [reference.GetSize()[0], reference.GetSize()[1], stop - start], [0, 0, start])


def _slab_displacement(transform: sitk.Transform, reference: sitk.Image) -> sitk.Image:
    return sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64, reference.GetSize(), reference.GetOrigin(),
        reference.GetSpacing(), reference.GetDirection(),
    )


def _source_z_bounds(field: sitk.Image, source_depth: int, source_z_spacing: float,
                     halo: int = 1) -> tuple[int, int]:
    """Bound every warped voxel in the output slab, including interior extrema."""
    sz = field.GetSpacing()[2]
    output_z = field.GetOrigin()[2] + np.arange(field.GetSize()[2]) * sz
    displacement_z = sitk.GetArrayViewFromImage(field)[..., 2]
    source_z = (output_z[:, None, None] + displacement_z) / source_z_spacing
    start = max(0, int(np.floor(source_z.min())) - halo)
    stop = min(source_depth, int(np.ceil(source_z.max())) + halo + 1)
    return (start, stop) if stop > start else (0, 0)


def _slab_source_image(volume: np.ndarray, z_start: int, spacing: tuple[float, float, float]) -> sitk.Image:
    """Create a cropped source image whose physical Z origin remains global."""
    source = image(volume, spacing)
    source.SetOrigin((0.0, 0.0, z_start * spacing[2]))
    return source


def _source_slab_geometry(
    source_shape_zyx: tuple[int, int, int], source_z_start: int, source_z_stop: int,
    reference: sitk.Image, spacing: tuple[float, float, float], transform: sitk.Transform,
    field: sitk.Image | None = None,
) -> tuple[sitk.Transform, np.ndarray, np.ndarray]:
    """Build shared output→source geometry, support, and Z-edge weights once.

    The displacement field is the reusable geometry product for every channel
    from this source.  Z-edge confidence is calculated from its mapped source
    Z component; no full 3-D source-weight volume is allocated or resampled.
    """
    depth, height, width = source_shape_zyx
    support_data = np.ones((source_z_stop - source_z_start, height, width), np.uint8)
    support = _slab_source_image(support_data, source_z_start, spacing)
    valid = sitk.GetArrayFromImage(
        sitk.Resample(support, reference, transform, sitk.sitkNearestNeighbor, 0)
    ).astype(bool)
    # SimpleITK's DisplacementFieldTransform currently accepts VectorFloat64
    # fields.  It remains one bounded slab field shared by all channels, and
    # we retain a float32 NumPy view only for the confidence calculation.
    if field is None:
        field = _slab_displacement(transform, reference)
    displacement = sitk.GetArrayFromImage(field).astype(np.float32, copy=False)
    output_z = reference.GetOrigin()[2] + np.arange(reference.GetSize()[2], dtype=np.float32) * spacing[2]
    mapped_source_z = (output_z[:, None, None] + displacement[..., 2]) / spacing[2]
    weights = np.maximum(0.0, np.minimum(mapped_source_z + .5, depth - mapped_source_z - .5)) ** 2
    weights = weights.astype(np.float32, copy=False)
    weights *= valid
    # This output-grid displacement transform is the single reusable mapping
    # for every channel from this source in this output slab.  Copy the field
    # before passing it to SimpleITK because DisplacementFieldTransform takes
    # ownership of its image argument.
    sampled_transform = sitk.DisplacementFieldTransform(sitk.Image(field))
    return sampled_transform, valid, weights


def _resample_source_slab(
    volume: np.ndarray, source_z_start: int, reference: sitk.Image,
    spacing: tuple[float, float, float], sampled_transform: sitk.Transform,
) -> np.ndarray:
    return sitk.GetArrayFromImage(
        sitk.Resample(_slab_source_image(volume, source_z_start, spacing), reference, sampled_transform, sitk.sitkLinear, 0.0)
    ).astype(np.float32)


def _resample_source_slab_cuda(
    volume: np.ndarray, source_z_start: int, reference: sitk.Image,
    spacing: tuple[float, float, float], transform: sitk.Transform,
) -> np.ndarray:
    """Linearly sample one bounded source slab on CUDA.

    Geometry is deliberately generated by the same SimpleITK transform path as
    the CPU production worker.  That keeps affine and accepted B-spline
    transforms bit-for-bit comparable at the coordinate-contract level while
    moving interpolation onto the GPU.  Importing CuPy lazily keeps the normal
    CPU image free of a CUDA dependency.
    """
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates

    sx, sy, sz = spacing
    shape = tuple(reversed(reference.GetSize()))
    field = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat32, reference.GetSize(), reference.GetOrigin(),
        reference.GetSpacing(), reference.GetDirection(),
    )
    displacement = cp.asarray(sitk.GetArrayFromImage(field))
    zz, yy, xx = cp.meshgrid(
        cp.arange(shape[0], dtype=cp.float32), cp.arange(shape[1], dtype=cp.float32),
        cp.arange(shape[2], dtype=cp.float32), indexing="ij",
    )
    origin = reference.GetOrigin()
    # The source slab retains the complete-source physical Z origin, therefore
    # convert the transformed global Z coordinate to its local slab index.
    zc = (origin[2] + zz * sz + displacement[..., 2]) / sz - source_z_start
    yc = (origin[1] + yy * sy + displacement[..., 1]) / sy
    xc = (origin[0] + xx * sx + displacement[..., 0]) / sx
    source = cp.asarray(volume.astype(np.float32, copy=False))
    sampled = map_coordinates(source, cp.stack((zc, yc, xc)), order=1, mode="constant", cval=0.0)
    result = cp.asnumpy(sampled).astype(np.float32, copy=False)
    del source, sampled, displacement, zz, yy, xx, zc, yc, xc, field
    return result


def _fuse_output_slab_cuda(
    input_czi: Path, ids: list[int], source_shapes: list[tuple[int, int, int]],
    transforms: list[sitk.Transform], channels_by_scene: dict[int, list[int]],
    available: list[int], source_dtype: np.dtype, slab_reference: sitk.Image,
    spacing: tuple[float, float, float], read_stats: dict, record_support=None,
    record_preblend=None, registration_channel: int | None = None,
) -> dict[int, np.ndarray]:
    """Fuse one output slab entirely on CUDA and download only final channels.

    The CPU retains CZI decompression and exact SimpleITK transform semantics.
    Once a source slab is read, however, coordinate fields, support/edge
    weights, sampled intensities and accumulators remain on the device until
    the finished fused slab is handed to the incremental CZI writer.
    """
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates

    shape = tuple(reversed(slab_reference.GetSize()))
    sx, sy, sz = spacing
    origin = slab_reference.GetOrigin()
    zz, yy, xx = cp.meshgrid(
        cp.arange(shape[0], dtype=cp.float32), cp.arange(shape[1], dtype=cp.float32),
        cp.arange(shape[2], dtype=cp.float32), indexing="ij",
    )
    totals = {channel: cp.zeros(shape, dtype=cp.float32) for channel in available}
    weights = {channel: cp.zeros(shape, dtype=cp.float32) for channel in available}
    try:
        for index, (scene, source_shape, transform) in enumerate(zip(ids, source_shapes, transforms)):
            field = _slab_displacement(transform, slab_reference)
            source_start, source_stop = _source_z_bounds(field, source_shape[0], sz)
            if source_stop <= source_start:
                continue
            # Retain the existing production support/weight contract.  Its
            # small output-grid array is uploaded once and reused for all
            # channels of this scene.
            _, valid, cpu_weight = _source_slab_geometry(
                source_shape, source_start, source_stop, slab_reference, spacing, transform, field
            )
            if record_support is not None:
                record_support(index, valid)
            weight = cp.asarray(cpu_weight)
            displacement = cp.asarray(sitk.GetArrayViewFromImage(field), dtype=cp.float32)
            zc = (origin[2] + zz * sz + displacement[..., 2]) / sz - source_start
            yc = (origin[1] + yy * sy + displacement[..., 1]) / sy
            xc = (origin[0] + xx * sx + displacement[..., 0]) / sx
            coordinates = cp.stack((zc, yc, xc))
            for channel in channels_by_scene[scene]:
                pixels = read_scene_slab(input_czi, scene, channel, source_start, source_stop)
                read_stats["calls"] += 1; read_stats["bytes"] += pixels.nbytes
                source = cp.asarray(pixels.astype(np.float32, copy=False))
                sampled = map_coordinates(source, coordinates, order=1, mode="constant", cval=0.0)
                if record_preblend is not None and channel == registration_channel:
                    record_preblend(index, cp.asnumpy(sampled), valid)
                totals[channel] += sampled * weight
                weights[channel] += weight
                del pixels, source, sampled
            del cpu_weight, valid, weight, field, displacement, zc, yc, xc, coordinates
        completed: dict[int, np.ndarray] = {}
        for channel in available:
            fused = cp.asnumpy(totals[channel] / cp.maximum(weights[channel], np.finfo(np.float32).eps))
            if np.issubdtype(source_dtype, np.integer):
                limits = np.iinfo(source_dtype)
                completed[channel] = np.clip(np.rint(fused), limits.min, limits.max).astype(source_dtype)
            else:
                completed[channel] = fused.astype(source_dtype, copy=False)
        return completed
    finally:
        del totals, weights, zz, yy, xx
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()


def _straighten_origins(origins: list[np.ndarray], threshold_pixels: float = 10.0) -> tuple[list[np.ndarray], float, bool]:
    """Remove lateral column lean only when endpoint midpoint drift exceeds threshold."""
    drift = float(np.linalg.norm(origins[-1][1:] - origins[0][1:]))
    if drift <= threshold_pixels:
        return origins, drift, False
    base = origins[0][1:].copy()
    corrected = [origin.copy() for origin in origins]
    for origin in corrected:
        origin[1:] = base
    return corrected, drift, True


def _lean_correction(origins: list[np.ndarray], spacing: tuple[float, float, float], threshold_pixels: float = 10.0) -> tuple[sitk.Transform, float, bool]:
    """Map a straight output grid into the original, laterally leaning grid."""
    drift_yx = origins[-1][1:] - origins[0][1:]
    drift = float(np.linalg.norm(drift_yx))
    z_extent = float(origins[-1][0] - origins[0][0])
    if drift <= threshold_pixels or z_extent <= 0:
        return sitk.Transform(3, sitk.sitkIdentity), drift, False
    # Physical x/y displacement per physical z. This single affine shear
    # makes every Z-plane center coincide with the lowest-plane center.
    matrix = np.eye(3)
    matrix[0, 2] = (drift_yx[1] * spacing[0]) / (z_extent * spacing[2])
    matrix[1, 2] = (drift_yx[0] * spacing[1]) / (z_extent * spacing[2])
    result = sitk.AffineTransform(3); result.SetMatrix(tuple(matrix.ravel()))
    return result, drift, True


def assign_mosaic_starts(records: list[dict], spacing_xyz_um: tuple[float, float, float]) -> dict:
    """Assign zero-based final XY mosaic positions from fused tile origins."""
    if not records:
        raise ValueError("At least one fused tile is required for mosaic placement.")
    global_xy_um = tuple(min(record["absolute_origin_xyz_um"][axis] for record in records) for axis in (0, 1))
    for record in records:
        origin = record["absolute_origin_xyz_um"]
        record["mosaic_start_xy_px"] = [
            int(round((origin[0] - global_xy_um[0]) / spacing_xyz_um[0])),
            int(round((origin[1] - global_xy_um[1]) / spacing_xyz_um[1])),
        ]
    return {"origin_xy_um": list(global_xy_um), "spacing_xyz_um": list(spacing_xyz_um),
            "tile_count": len(records)}


def run(input_czi: Path, registration_channel: int, output: Path) -> dict:
    meta = inspect_czi(input_czi)
    if meta.voxel_size_um is None: raise ValueError("CZI voxel calibration is required.")
    groups = group_scenes(input_czi, tolerance_um=50 * meta.voxel_size_um[0])
    tiles: list[dict[int, np.ndarray]] = []; positions = []; records = []
    started = perf_counter()
    for group_id, group in enumerate(groups):
        ids = [item.scene for item in group]
        channels_by_scene = {scene: scene_channels(input_czi, scene) for scene in ids}
        if any(registration_channel not in channels_by_scene[scene] for scene in ids):
            raise ValueError(f"Registration channel {registration_channel} is missing in Z-column {group_id}.")
        origins = [np.zeros(3, dtype=int)]; source_transforms: list[sitk.Transform] = [sitk.Transform(3, sitk.sitkIdentity)]; pair_records = []
        for left, right in zip(group, group[1:]):
            dz = int(round((right.z_um - left.z_um) / meta.voxel_size_um[2]))
            left_volume = read_scene_stack(input_czi, left.scene, registration_channel)
            shift, pair_transform, qc = _pair_shift(left_volume, read_scene_stack(input_czi, right.scene, registration_channel), dz, meta.voxel_size_um)
            origins.append(origins[-1] + np.asarray(shift)); source_transforms.append(compose(pair_transform, source_transforms[-1]))
            pair_records.append({"left": left.scene, "right": right.scene, "metadata_overlap_z_planes": left_volume.shape[0] - dz, "shift_zyx": list(shift), **qc})
        lean, drift, straightened = _lean_correction(origins, meta.voxel_size_um)
        if straightened:
            source_transforms = [compose(tx, lean) for tx in source_transforms]
        available = sorted(set().union(*(set(channels_by_scene[scene]) for scene in ids)))
        # All channels in a column must share one output lattice even when a
        # source omits a channel.  Derive it from every registration source,
        # not from the channel-specific subset being blended.
        registration_volumes = [read_scene_stack(input_czi, scene, registration_channel) for scene in ids]
        reference = _reference_grid(
            registration_volumes, origins, meta.voxel_size_um,
            pad_xy=max(2, int(np.ceil(drift)) + 2 if straightened else 2),
        )
        channel_tiles = {
            channel: _fuse(
                [read_scene_stack(input_czi, scene, channel) for scene in ids if channel in channels_by_scene[scene]],
                [tx for scene, tx in zip(ids, source_transforms) if channel in channels_by_scene[scene]],
                reference, meta.voxel_size_um,
            ) for channel in available
        }
        tiles.append(channel_tiles); positions.append((group[0].x_um, group[0].y_um, group[0].z_um))
        records.append({"tile": group_id, "scenes": ids, "pairs": pair_records, "straightened": straightened, "midpoint_drift_pixels": drift, "available_channels": available})
    output.mkdir(parents=True, exist_ok=True); result = output / "fused.czi"
    names = {channel: f"C{channel}" for tile in tiles for channel in tile}
    write_multi_tile_czi(result, tiles, meta.voxel_size_um, positions, names)
    payload = {"input": str(input_czi), "registration_channel": registration_channel, "output_czi": result.name, "tiles": records, "seconds": perf_counter() - started}
    (output / "job.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _configure_worker_threads(thread_count: int) -> None:
    """Prevent each native registration library from oversubscribing the host."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(thread_count)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(thread_count)


def _fuse_one_column(input_name: str, registration_channel: int, spacing: tuple[float, float, float],
                     group, group_id: int, tile_path: str, compression_options: str, thread_count: int,
                     progress_dir: str, debug_tile_path: str | None = None) -> dict:
    """Independent worker: fuse one Z-column and write one compressed tile CZI."""
    _configure_worker_threads(thread_count)
    input_czi = Path(input_name)
    ids = [item.scene for item in group]
    progress = Path(progress_dir)
    column_started = timestamp_fields("column_started")
    write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                   stage="reading metadata", scene_ids=ids, **column_started)
    try:
        channels_by_scene = {scene: scene_channels(input_czi, scene) for scene in ids}
        if any(registration_channel not in channels_by_scene[scene] for scene in ids):
            raise ValueError(f"Registration channel {registration_channel} is missing in Z-column {group_id}.")
        started = perf_counter(); origins = [np.zeros(3, dtype=int)]
        source_transforms: list[sitk.Transform] = [sitk.Transform(3, sitk.sitkIdentity)]
        pair_records = []
        write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                       stage="registration", scene_ids=ids)
        for left, right in zip(group, group[1:]):
            dz = int(round((right.z_um - left.z_um) / spacing[2]))
            left_volume = read_scene_stack(input_czi, left.scene, registration_channel)
            shift, pair_transform, qc = _pair_shift(left_volume, read_scene_stack(input_czi, right.scene, registration_channel), dz, spacing)
            origins.append(origins[-1] + np.asarray(shift)); source_transforms.append(compose(pair_transform, source_transforms[-1]))
            pair_records.append({"left": left.scene, "right": right.scene, "metadata_overlap_z_planes": left_volume.shape[0] - dz, "shift_zyx": list(shift), **qc})
        unstraightened_transforms = list(source_transforms)
        lean, drift, straightened = _lean_correction(origins, spacing)
        if straightened: source_transforms = [compose(tx, lean) for tx in source_transforms]
        available = sorted(set().union(*(set(channels_by_scene[scene]) for scene in ids)))
        identities = channel_identities(input_czi, available)
        registration_volumes = [read_scene_stack(input_czi, scene, registration_channel) for scene in ids]
        # The shear maps a straight output lattice into the original leaning
        # source coordinates.  Allocate that lattice from straight origins;
        # using the original origins here retained the lean as empty margins.
        output_origins = _straighten_origins(origins)[0] if straightened else origins
        reference = _reference_grid(registration_volumes, output_origins, spacing, pad_xy=2)
        write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                       stage="resampling and blending", scene_ids=ids)
        tile = {channel: _fuse([read_scene_stack(input_czi, scene, channel) for scene in ids if channel in channels_by_scene[scene]],
                           [tx for scene, tx in zip(ids, source_transforms) if channel in channels_by_scene[scene]], reference, spacing)
                for channel in available}
        debug_tile_file = None
        if debug_tile_path:
            write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                           stage="writing unstraightened diagnostic tile", scene_ids=ids)
            unstraightened_reference = _reference_grid(registration_volumes, origins, spacing, pad_xy=2)
            unstraightened_tile = {channel: _fuse(
                [read_scene_stack(input_czi, scene, channel) for scene in ids if channel in channels_by_scene[scene]],
                [tx for scene, tx in zip(ids, unstraightened_transforms) if channel in channels_by_scene[scene]],
                unstraightened_reference, spacing,
            ) for channel in available}
            debug_tile_file = debug_tile_path
            write_multi_tile_czi(Path(debug_tile_file), [unstraightened_tile], spacing,
                                 [(group[0].x_um, group[0].y_um, group[0].z_um)],
                                 {channel: f"C{channel}" for channel in available}, compression_options=compression_options)
        # ``reference`` is the coordinate system of the fused pixels.  Its origin
        # includes the lateral padding and any negative registration displacement.
        # Persist it so the final mosaic compositor can place this tile without
        # guessing from the source stage coordinate alone.
        fused_grid_origin_xyz_um = tuple(float(value) for value in reference.GetOrigin())
        source_anchor_xyz_um = (float(group[0].x_um), float(group[0].y_um), float(group[0].z_um))
        absolute_origin_xyz_um = tuple(anchor + local for anchor, local in zip(source_anchor_xyz_um, fused_grid_origin_xyz_um))
        write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                       stage="writing tile CZI", scene_ids=ids)
        write_started = perf_counter()
        write_multi_tile_czi(Path(tile_path), [tile], spacing, [(group[0].x_um, group[0].y_um, group[0].z_um)],
                             {channel: f"C{channel}" for channel in available}, compression_options=compression_options)
        result = {"tile": group_id, "tile_file": tile_path, "scenes": ids, "pairs": pair_records,
            "source_anchor_xyz_um": source_anchor_xyz_um,
            "fused_grid_origin_xyz_um": fused_grid_origin_xyz_um,
            "absolute_origin_xyz_um": absolute_origin_xyz_um,
            "fused_shape_zyx": [int(value) for value in next(iter(tile.values())).shape],
            "straightened": straightened, "midpoint_drift_pixels": drift, "available_channels": available,
            "fusion_seconds": write_started - started, "tile_write_seconds": perf_counter() - write_started,
                  "total_seconds": perf_counter() - started, "thread_count": thread_count}
        result["unstraightened_debug_tile_file"] = debug_tile_file
        write_progress(progress, group_id, status="completed", worker_id=os.getpid(), thread_count=thread_count,
                       stage="complete", scene_ids=ids, **timestamp_fields("column_finished"))
        return result
    except Exception as error:
        write_progress(progress, group_id, status="failed", worker_id=os.getpid(), thread_count=thread_count,
                       stage="failed", scene_ids=ids, error=str(error), **timestamp_fields("column_finished"))
        raise


def _validate_final_bspline(
    input_czi, registration_channel, pair_ids, shapes, transforms, reference, spacing, slab_depth,
):
    """Score the applied warp and its incumbent on the same preblend grid."""
    metrics = PreblendNcc(2)
    incumbent_count = 0
    for start in range(0, reference.GetSize()[2], slab_depth):
        slab = _reference_slab(reference, start, min(start + slab_depth, reference.GetSize()[2]))
        rendered = []
        for source, shape, transform in zip(
            (pair_ids[0], pair_ids[1], pair_ids[1]), (shapes[0], shapes[1], shapes[1]), transforms
        ):
            field = _slab_displacement(transform, slab)
            first, last = _source_z_bounds(field, shape[0], spacing[2])
            if last <= first:
                break
            sampled, valid, _ = _source_slab_geometry(shape, first, last, slab, spacing, transform, field)
            pixels = read_scene_slab(input_czi, source, registration_channel, first, last)
            rendered.append((_resample_source_slab(pixels, first, slab, spacing, sampled), valid))
        if len(rendered) >= 2:
            incumbent = rendered[0][1] & rendered[1][1]
            incumbent_count += int(incumbent.sum())
            if len(rendered) == 3:
                common = incumbent & rendered[2][1]
                metrics.add(0, rendered[0][0], rendered[1][0], common)
                metrics.add(1, rendered[0][0], rendered[2][0], common)
    (prior, count), (candidate, _) = metrics.results()
    coverage = count / max(1, incumbent_count)
    return {"initializer_ncc": prior, "candidate_ncc": candidate, "shared_voxels": count,
            "retained_support_fraction": coverage, "accepted": _accept_refinement(prior, candidate, coverage)}


def _fuse_one_column_slabbed(
    input_name: str, registration_channel: int, spacing: tuple[float, float, float], group, group_id: int,
    tile_path: str, compression_options: str, thread_count: int, progress_dir: str, slab_depth: int,
    cuda_enabled: bool = False, cuda_lock=None, qc_scratch: str | None = None,
    review_slab=None, review_path: str | None = None,
) -> dict:
    """Memory-bounded production worker: overlap registration then all-channel Z slabs."""
    _configure_worker_threads(thread_count)
    if (review_slab is not None or review_path is not None) and cuda_enabled:
        raise ValueError("Unfused review currently requires CPU slab resampling.")
    input_czi, progress = Path(input_name), Path(progress_dir)
    ids = [item.scene for item in group]
    column_started = timestamp_fields("column_started")
    write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                   stage="reading metadata", scene_ids=ids, **column_started)
    try:
        process = psutil.Process()
        rss_samples: list[dict] = []
        read_stats = {"calls": 0, "bytes": 0, "registration_calls": 0, "registration_bytes": 0}
        started = perf_counter()

        def sample_rss(stage: str) -> None:
            rss_samples.append({"stage": stage, "seconds": perf_counter() - started, "rss_bytes": process.memory_info().rss})

        channels_by_scene = {scene: scene_channels(input_czi, scene) for scene in ids}
        if any(registration_channel not in channels_by_scene[scene] for scene in ids):
            raise ValueError(f"Registration channel {registration_channel} is missing in Z-column {group_id}.")
        sample_rss("worker_started")
        origins = [np.zeros(3, dtype=int)]
        source_transforms: list[sitk.Transform] = [sitk.Transform(3, sitk.sitkIdentity)]
        pair_records: list[dict] = []
        pair_transforms = []
        fallbacks = []
        write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                       stage="overlap-only registration", scene_ids=ids)
        for left, right in zip(group, group[1:]):
            dz = round((right.z_um - left.z_um) / spacing[2])
            read_started = perf_counter()
            left_crop, right_crop, left_start, right_start, crop_dz = _registration_overlap_slabs(
                input_czi, left.scene, right.scene, registration_channel, dz,
                moving_tail_halo=5 if qc_scratch is not None and review_slab is None else 0,
            )
            read_stats["calls"] += 2; read_stats["registration_calls"] += 2
            read_stats["bytes"] += left_crop.nbytes + right_crop.nbytes
            read_stats["registration_bytes"] += left_crop.nbytes + right_crop.nbytes
            fallback = []

            def capture(transform, stage, ncc):
                fallback.append((_lift_crop_pair_transform(transform, left_start, right_start, spacing), stage, ncc))

            ranking_options = {"capture_fallback": capture} if qc_scratch is not None and review_slab is None else {}
            shift, crop_transform, qc = _pair_shift(left_crop, right_crop, crop_dz, spacing, **ranking_options)
            pair_transform = _lift_crop_pair_transform(crop_transform, left_start, right_start, spacing)
            origins.append(origins[-1] + np.asarray((dz + (shift[0] - crop_dz), shift[1], shift[2])))
            pair_transforms.append(pair_transform)
            fallbacks.append(fallback[0] if fallback else None)
            pair_records.append({
                "left": left.scene, "right": right.scene, "metadata_overlap_z_planes": qc["overlap_shape_zyx"][0],
                "registration_slab_left_zyx": [left_start, left_crop.shape[0], left_crop.shape[1], left_crop.shape[2]],
                "registration_slab_right_zyx": [right_start, right_crop.shape[0], right_crop.shape[1], right_crop.shape[2]],
                "registration_read_seconds": perf_counter() - read_started, "shift_zyx": list(shift), **qc,
            })
            del left_crop, right_crop
            sample_rss("registration_pair_released")
        lean, drift, straightened = _lean_correction(origins, spacing)
        source_shapes = [scene_shape_zyx(input_czi, scene, registration_channel) for scene in ids]
        output_dtype = source_pixel_dtype(input_czi)
        output_origins = _straighten_origins(origins)[0] if straightened else origins
        reference_started = perf_counter()
        reference = _reference_grid_from_shapes(source_shapes, output_origins, spacing, pad_xy=2)
        reference_seconds = perf_counter() - reference_started
        if straightened:
            source_transforms[0] = lean
        for index, (transform, fallback) in enumerate(zip(pair_transforms, fallbacks)):
            fixed_transform = source_transforms[-1]
            selected = compose(transform, fixed_transform)
            if fallback is not None:
                incumbent, stage, score = fallback
                incumbent = compose(incumbent, fixed_transform)
                gate = _validate_final_bspline(
                    input_czi, registration_channel, ids[index:index + 2], source_shapes[index:index + 2],
                    (fixed_transform, incumbent, selected), reference, spacing, slab_depth,
                )
                pair_records[index]["local_bspline"]["final_preblend_check"] = gate
                if not gate["accepted"]:
                    selected = incumbent
                    pair_records[index].update(selected_stage=stage, selected_ncc=score)
                    pair_records[index]["local_bspline"]["accepted"] = False
            source_transforms.append(selected)
        available = sorted(set().union(*(set(channels_by_scene[scene]) for scene in ids)))
        identities = channel_identities(input_czi, available)
        output_shape = tuple(reversed(reference.GetSize()))
        array_metrics: list[dict] = []
        pair_metrics = PreblendNcc(len(pair_records)) if qc_scratch is not None else None
        production_review = None

        def fused_slabs():
            stream_context = (
                gzip.open(Path(qc_scratch) / f"{group_id}.gz", "wb", compresslevel=1)
                if qc_scratch else nullcontext()
            )
            with stream_context as stream:
                for start in range(0, output_shape[0], slab_depth):
                    stop = min(output_shape[0], start + slab_depth)
                    record_support = overlap_recorder(stream, start) if stream else None
                    record_preblend = pair_metrics.new_slab() if pair_metrics is not None else None
                    slab_reference = _reference_slab(reference, start, stop)
                    slab_shape = (stop - start, output_shape[1], output_shape[2])
                    if cuda_enabled:
                        completed = _fuse_output_slab_cuda(
                            input_czi, ids, source_shapes, source_transforms, channels_by_scene, available,
                            output_dtype, slab_reference, spacing, read_stats, record_support,
                            record_preblend, registration_channel,
                        )
                        array_metrics.append({"kind": "cuda_output_slab", "z_start": start,
                                              "shape_zyx": list(slab_shape),
                                              "bytes": int(sum(item.nbytes for item in completed.values()))})
                        sample_rss("cuda_output_slab_ready")
                        del record_support
                        yield start, completed
                        continue
                    review_sources = {}
                    totals = {channel: np.zeros(slab_shape, dtype=np.float32) for channel in available}
                    weights = {channel: np.zeros(slab_shape, dtype=np.float32) for channel in available}
                    for index, (scene, shape, transform) in enumerate(zip(ids, source_shapes, source_transforms)):
                        field = _slab_displacement(transform, slab_reference)
                        source_start, source_stop = _source_z_bounds(field, shape[0], spacing[2])
                        if source_stop <= source_start:
                            continue
                        sampled_transform, valid, source_weight = _source_slab_geometry(
                            shape, source_start, source_stop, slab_reference, spacing, transform, field
                        )
                        if record_support is not None:
                            record_support(index, valid)
                        for channel in channels_by_scene[scene]:
                            pixels = read_scene_slab(input_czi, scene, channel, source_start, source_stop)
                            read_stats["calls"] += 1; read_stats["bytes"] += pixels.nbytes
                            aligned = (
                                _resample_source_slab_cuda(pixels, source_start, slab_reference, spacing, sampled_transform)
                                if cuda_enabled else
                                _resample_source_slab(pixels, source_start, slab_reference, spacing, sampled_transform)
                            )
                            if channel == registration_channel:
                                if record_preblend is not None:
                                    record_preblend(index, aligned, valid)
                                if review_slab is not None or production_review is not None:
                                    review_sources[index] = (aligned, valid, sampled_transform, source_start, source_stop)
                            totals[channel] += aligned * source_weight
                            weights[channel] += source_weight
                            array_metrics.append({"kind": "source_channel_slab", "scene": scene, "channel": channel,
                                                  "shape_zyx": list(pixels.shape), "bytes": int(pixels.nbytes)})
                            del pixels, aligned
                        del sampled_transform, valid, source_weight, field
                    del record_support
                    if review_slab is not None:
                        review_slab(start, slab_reference, review_sources)
                    if production_review is not None:
                        production_review(start, slab_shape, review_sources)
                    del review_sources
                    completed: dict[int, np.ndarray] = {}
                    for channel in available:
                        fused = totals[channel] / np.maximum(weights[channel], np.finfo(np.float32).eps)
                        if np.issubdtype(output_dtype, np.integer):
                            limits = np.iinfo(output_dtype)
                            completed[channel] = np.clip(np.rint(fused), limits.min, limits.max).astype(output_dtype)
                        else:
                            completed[channel] = fused.astype(output_dtype, copy=False)
                    array_metrics.append({"kind": "output_slab", "z_start": start, "shape_zyx": list(slab_shape),
                                          "bytes": int(sum(item.nbytes for item in completed.values()))})
                    del totals, weights
                    sample_rss("output_slab_ready")
                    yield start, completed

        fusion_stage = "CUDA slab-first fusion and incremental CZI write" if cuda_enabled else "slab-first fusion and incremental CZI write"
        write_progress(progress, group_id, status="processing", worker_id=os.getpid(), thread_count=thread_count,
                       stage=fusion_stage, scene_ids=ids)
        write_started = perf_counter()
        fused_grid_origin_xyz_um = tuple(float(value) for value in reference.GetOrigin())
        source_anchor_xyz_um = (float(group[0].x_um), float(group[0].y_um), float(group[0].z_um))
        absolute_origin = tuple(anchor + local for anchor, local in zip(source_anchor_xyz_um, fused_grid_origin_xyz_um))
        with ExitStack() as stack:
            if review_path is not None:
                production_review = stack.enter_context(review_writer(
                    Path(review_path), ids, spacing, absolute_origin, output_dtype, compression_options,
                ))
            if cuda_enabled and cuda_lock is not None:
                stack.enter_context(cuda_lock)
            writer = write_single_tile_slabs_czi(
                Path(tile_path), fused_slabs(), spacing, source_anchor_xyz_um,
                identities, output_shape, compression_options, output_dtype,
            )
        if pair_metrics is not None:
            for pair, (score, count) in zip(pair_records, pair_metrics.results()):
                pair["final_preblend_ncc"] = score
                pair["final_preblend_valid_voxels"] = count
        result = {
            "tile": group_id, "tile_file": tile_path, "scenes": ids, "pairs": pair_records,
            "source_anchor_xyz_um": source_anchor_xyz_um, "fused_grid_origin_xyz_um": fused_grid_origin_xyz_um,
            "absolute_origin_xyz_um": absolute_origin, "review_file": review_path,
            "fused_shape_zyx": list(output_shape), "straightened": straightened, "midpoint_drift_pixels": drift,
            "available_channels": available, "slab_depth": slab_depth, "reference_grid_seconds": reference_seconds,
            "tile_write_seconds": perf_counter() - write_started, "writer": writer, "major_arrays": array_metrics,
            "instrumentation": {"peak_rss_bytes": max(sample["rss_bytes"] for sample in rss_samples),
                                  "rss_samples": rss_samples, "czi_reads": read_stats,
                                  "registration_seconds": sum(pair["fft_seconds"] + pair["registration_read_seconds"] for pair in pair_records)},
            "total_seconds": perf_counter() - started, "thread_count": thread_count,
            "cuda_enabled": cuda_enabled,
            "unstraightened_debug_tile_file": None,
        }
        write_progress(progress, group_id, status="completed", worker_id=os.getpid(), thread_count=thread_count,
                       stage="complete", scene_ids=ids,
                       final_preblend_ncc=[pair.get("final_preblend_ncc") for pair in pair_records],
                       **timestamp_fields("column_finished"))
        return result
    except Exception as error:
        write_progress(progress, group_id, status="failed", worker_id=os.getpid(), thread_count=thread_count,
                       stage="failed", scene_ids=ids, error=str(error), **timestamp_fields("column_finished"))
        raise


def _estimated_worker_bytes(groups: list, meta) -> int:
    """Conservative RAM estimate: source, output, masks, interpolation and library overhead."""
    axes = {axis: size for axis, size in zip(meta.axes, meta.shape)}
    largest_voxels = int(axes.get("Z", 1)) * int(axes.get("Y", 1)) * int(axes.get("X", 1))
    largest_column_scenes = max((len(group) for group in groups), default=1)
    # Source stacks are expanded to float32 and coexist with resample, support,
    # blend, diagnostic-output, and writer buffers.  This allowance includes
    # observed native-library/allocator retention on full 30-column C4 runs.
    return max(512 * 1024**2, largest_voxels * largest_column_scenes * 2 * 36)


def _calibrate_one_column(input_name: str, registration_channel: int, spacing: tuple[float, float, float], group,
                          thread_count: int, include_unstraightened_debug: bool, result_queue) -> None:
    """Exercise fusion buffers for one column without creating any CZI output."""
    try:
        _configure_worker_threads(thread_count)
        input_czi = Path(input_name); ids = [item.scene for item in group]
        channels_by_scene = {scene: scene_channels(input_czi, scene) for scene in ids}
        origins = [np.zeros(3, dtype=int)]; transforms: list[sitk.Transform] = [sitk.Transform(3, sitk.sitkIdentity)]
        for left, right in zip(group, group[1:]):
            dz = int(round((right.z_um - left.z_um) / spacing[2]))
            left_volume = read_scene_stack(input_czi, left.scene, registration_channel)
            shift, pair_transform, _ = _pair_shift(left_volume, read_scene_stack(input_czi, right.scene, registration_channel), dz, spacing)
            origins.append(origins[-1] + np.asarray(shift)); transforms.append(compose(pair_transform, transforms[-1]))
        raw_transforms = list(transforms)
        lean, _, straightened = _lean_correction(origins, spacing)
        if straightened: transforms = [compose(tx, lean) for tx in transforms]
        available = sorted(set().union(*(set(channels_by_scene[scene]) for scene in ids)))
        registration_volumes = [read_scene_stack(input_czi, scene, registration_channel) for scene in ids]
        output_origins = _straighten_origins(origins)[0] if straightened else origins
        reference = _reference_grid(registration_volumes, output_origins, spacing, pad_xy=2)
        # Deliberately no CZI write: retain the same fusion/resample buffers only.
        tile = {channel: _fuse([read_scene_stack(input_czi, scene, channel) for scene in ids if channel in channels_by_scene[scene]],
                               [tx for scene, tx in zip(ids, transforms) if channel in channels_by_scene[scene]], reference, spacing)
                for channel in available}
        if include_unstraightened_debug:
            debug_reference = _reference_grid(registration_volumes, origins, spacing, pad_xy=2)
            _ = {channel: _fuse([read_scene_stack(input_czi, scene, channel) for scene in ids if channel in channels_by_scene[scene]],
                                [tx for scene, tx in zip(ids, raw_transforms) if channel in channels_by_scene[scene]], debug_reference, spacing)
                 for channel in available}
        result_queue.put({"ok": True, "shape_zyx": list(next(iter(tile.values())).shape), "straightened": straightened})
    except Exception as error:
        result_queue.put({"ok": False, "error": str(error)})


def _peak_rss_bytes(pid: int) -> int:
    """Linux worker RSS; Docker executes this code inside Linux even on Windows hosts."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return 0


def _calibrate_worker(input_czi: Path, registration_channel: int, spacing: tuple[float, float, float], groups: list,
                      output: Path, include_unstraightened_debug: bool) -> dict:
    """Measure an uncapped representative worker before choosing pool concurrency."""
    index, group = max(enumerate(groups), key=lambda item: len(item[1]))
    context = mp.get_context("fork")
    result_queue = context.Queue()
    process = context.Process(target=_calibrate_one_column, args=(str(input_czi), registration_channel, spacing, group,
                                                                    1, include_unstraightened_debug, result_queue))
    started = perf_counter(); process.start(); peak_rss = 0
    while process.is_alive():
        peak_rss = max(peak_rss, _peak_rss_bytes(process.pid)); sleep(0.25)
    process.join()
    if result_queue.empty():
        raise RuntimeError(f"Calibration worker exited {process.exitcode} without a result.")
    result = result_queue.get()
    if not result.get("ok"):
        raise RuntimeError("Calibration failed: " + str(result.get("error")))
    if process.exitcode != 0:
        raise RuntimeError(f"Calibration worker exited {process.exitcode}.")
    return {"column": index, "scene_ids": [item.scene for item in group], "peak_rss_bytes": peak_rss,
            "safety_factor": 1.25, "estimated_worker_bytes": int(peak_rss * 1.25),
            "seconds": perf_counter() - started, **result}


def run_parallel_tiles(input_czi: Path, registration_channel: int, output: Path,
                       compression_options: str = "zstd0:ExplicitLevel=1", write_unstraightened_debug: bool = False,
                       max_slab_depth: int = 16, max_workers: int | None = None,
                       native_threads_per_worker: int | None = None,
                       nvme_stage_root: Path | None = None, cuda_enabled: bool = False,
                       write_unfused_review: bool = False) -> dict:
    """Fuse columns using bounded output slabs and a memory-aware worker pool."""
    if write_unfused_review and cuda_enabled:
        raise ValueError("Unfused review currently requires CPU slab resampling.")
    if max_slab_depth < 1:
        raise ValueError("max_slab_depth must be positive.")
    if native_threads_per_worker is not None and native_threads_per_worker < 1:
        raise ValueError("native_threads_per_worker must be positive.")
    if write_unstraightened_debug:
        # This mode intentionally performs a second full fusion.  It remains
        # available for diagnosis only and is disabled in normal publishing.
        raise ValueError("Unstraightened diagnostic tiles are not supported by the slabbed production workflow.")
    if nvme_stage_root is None:
        raise ValueError("NVME_STAGE_ROOT is required for the slabbed production workflow.")
    # Leave room for both a verified working source and the temporary tile
    # set/final assembly.  The host publisher performs the same preflight;
    # retaining it here prevents a direct CLI invocation from silently using
    # an undersized stage volume.
    staged_input, staging = prepare_nvme_stage(
        input_czi, nvme_stage_root, minimum_free_bytes=input_czi.stat().st_size
    )
    output = output.resolve()
    stage_root = nvme_stage_root.resolve()
    try:
        output.relative_to(stage_root)
    except ValueError as error:
        raise ValueError("Output/provenance must be beneath NVME_STAGE_ROOT until final CZI validation.") from error
    input_czi = staged_input
    meta = inspect_czi(input_czi)
    if meta.voxel_size_um is None: raise ValueError("CZI voxel calibration is required.")
    groups = group_scenes(input_czi, tolerance_um=50 * meta.voxel_size_um[0])
    if not groups:
        raise ValueError("No Z-columns were found in the input CZI.")
    axes = dict(zip(meta.axes, meta.shape))
    estimated_slab_bytes = max(
        256 * 1024**2,
        max_slab_depth * int(axes.get("Y", 512)) * int(axes.get("X", 512)) * 4 * 20,
    )
    allocation = choose_worker_allocation(len(groups), estimated_slab_bytes, max_workers)
    if native_threads_per_worker is not None:
        allocation["threads_per_worker"] = native_threads_per_worker
    allocation.update({"policy": "automatic-slab-aware", "max_slab_depth": max_slab_depth,
                       "estimated_slab_worker_bytes": estimated_slab_bytes,
                       "requested_native_threads_per_worker": native_threads_per_worker})
    tile_dir = output / "tiles"; tile_dir.mkdir(parents=True, exist_ok=True)
    debug_tile_dir = output / "unstraightened_debug_tiles"
    if write_unstraightened_debug: debug_tile_dir.mkdir(parents=True, exist_ok=True)
    review_dir = output / "review"
    if write_unfused_review:
        review_dir.mkdir(exist_ok=True)
    progress_dir = output / "progress"
    write_overview(progress_dir, status="running", group_count=len(groups), resource_allocation=allocation,
                   **timestamp_fields("job_started"))
    for index, group in enumerate(groups):
        write_progress(progress_dir, index, status="queued", stage="queued", scene_ids=[item.scene for item in group],
                       location_xy_um=[float(group[0].x_um), float(group[0].y_um)])
    started = perf_counter(); records = []
    # A manager-backed lock is picklable for ProcessPoolExecutor workers and
    # gives the single physical GPU exactly one active fusion owner.
    manager = mp.Manager() if cuda_enabled else None
    cuda_lock = manager.Lock() if manager is not None else None
    try:
        with (
            TemporaryDirectory(dir=output, prefix=".qc-support-") as scratch,
            ProcessPoolExecutor(max_workers=allocation["worker_count"]) as pool,
        ):
            futures = {pool.submit(_fuse_one_column_slabbed, str(input_czi), registration_channel, meta.voxel_size_um,
                                   group, index, str(tile_dir / f"tile_{index:03d}.czi"), compression_options,
                                   allocation["threads_per_worker"], str(progress_dir), max_slab_depth,
                                   cuda_enabled, cuda_lock, scratch,
                                   review_path=str(review_dir / f"column_{index:03d}.czi") if write_unfused_review else None): index
                       for index, group in enumerate(groups)}
            for future in as_completed(futures):
                records.append(future.result())
            records.sort(key=lambda record: record["tile"])
            mosaic = assign_mosaic_starts(records, meta.voxel_size_um)
            qc = write_overlap_qc(output / "fused_ncc_qc.czi", Path(scratch), records, mosaic)
    except Exception:
        write_overview(progress_dir, status="failed", group_count=len(groups), resource_allocation=allocation,
                       **timestamp_fields("job_finished"))
        raise
    finally:
        if manager is not None:
            manager.shutdown()
    manifest = {"input": str(input_czi), "registration_channel": registration_channel, "worker_count": allocation["worker_count"],
                "resource_allocation": allocation, "cuda_enabled": cuda_enabled,
                "nvme_staging": staging,
                "compression_options": compression_options, "tile_files": [record["tile_file"] for record in records],
                "unstraightened_debug_tile_files": [record["unstraightened_debug_tile_file"] for record in records if record["unstraightened_debug_tile_file"]],
                "columns": records, "mosaic": mosaic, "overlap_qc": qc,
                "review_files": [record["review_file"] for record in records if record.get("review_file")], "seconds": perf_counter() - started,
                "output_czi": str(output / "fused.czi"), "result_json": str(output / "zen_assembly.json")}
    (output / "tile_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_overview(progress_dir, status="complete", group_count=len(groups), resource_allocation=allocation,
                   **timestamp_fields("job_finished"))
    return manifest


def run_non_slab_parallel_tiles(
    input_czi: Path, registration_channel: int, output: Path,
    compression_options: str = "zstd0:ExplicitLevel=1", max_workers: int | None = None,
    native_threads_per_worker: int | None = None, nvme_stage_root: Path | None = None,
    allow_unsafe_workers: bool = False,
) -> dict:
    """Benchmark-only whole-column counterpart to :func:`run_parallel_tiles`.

    This deliberately uses the legacy full-stack worker, but preserves the
    production registration/transform selection and temporary-tile CZI writer.
    It exists solely to make a controlled CPU memory-strategy comparison; it
    is not a production publishing path.
    """
    if native_threads_per_worker is not None and native_threads_per_worker < 1:
        raise ValueError("native_threads_per_worker must be positive.")
    if nvme_stage_root is None:
        raise ValueError("NVME_STAGE_ROOT is required for the benchmark workflow.")
    staged_input, staging = prepare_nvme_stage(
        input_czi, nvme_stage_root, minimum_free_bytes=input_czi.stat().st_size
    )
    output, stage_root = output.resolve(), nvme_stage_root.resolve()
    try:
        output.relative_to(stage_root)
    except ValueError as error:
        raise ValueError("Benchmark output/provenance must remain beneath NVME_STAGE_ROOT.") from error
    meta = inspect_czi(staged_input)
    if meta.voxel_size_um is None:
        raise ValueError("CZI voxel calibration is required.")
    groups = group_scenes(staged_input, tolerance_um=50 * meta.voxel_size_um[0])
    if not groups:
        raise ValueError("No Z-columns were found in the input CZI.")
    # Whole-column execution needs a deliberately pessimistic memory estimate,
    # so an explicit worker request cannot silently bypass the safety policy.
    whole_column_estimate = _estimated_worker_bytes(groups, meta)
    allocation = choose_worker_allocation(len(groups), whole_column_estimate, max_workers)
    if allow_unsafe_workers:
        if max_workers is None:
            raise ValueError("Unsafe benchmark override requires an explicit worker count.")
        # This opt-in is intentionally benchmark-only.  It enables the planned
        # nine-worker whole-column stress condition so an OOM is observed and
        # reported rather than being silently converted to a one-worker run.
        allocation["worker_count"] = min(len(groups), max_workers)
        allocation["unsafe_memory_override"] = True
    if native_threads_per_worker is not None:
        allocation["threads_per_worker"] = native_threads_per_worker
    allocation.update({"policy": "benchmark-whole-column", "memory_strategy": "whole-column",
                       "requested_native_threads_per_worker": native_threads_per_worker,
                       "whole_column_estimated_worker_bytes": whole_column_estimate})
    tile_dir, progress_dir = output / "tiles", output / "progress"
    tile_dir.mkdir(parents=True, exist_ok=True)
    write_overview(progress_dir, status="running", group_count=len(groups), resource_allocation=allocation,
                   **timestamp_fields("job_started"))
    for index, group in enumerate(groups):
        write_progress(progress_dir, index, status="queued", stage="queued", scene_ids=[item.scene for item in group],
                       location_xy_um=[float(group[0].x_um), float(group[0].y_um)])
    started, records = perf_counter(), []
    try:
        with ProcessPoolExecutor(max_workers=allocation["worker_count"]) as pool:
            futures = {
                pool.submit(_fuse_one_column, str(staged_input), registration_channel, meta.voxel_size_um,
                            group, index, str(tile_dir / f"tile_{index:03d}.czi"), compression_options,
                            allocation["threads_per_worker"], str(progress_dir)): index
                for index, group in enumerate(groups)
            }
            for future in as_completed(futures):
                records.append(future.result())
    except Exception:
        write_overview(progress_dir, status="failed", group_count=len(groups), resource_allocation=allocation,
                       **timestamp_fields("job_finished"))
        raise
    records.sort(key=lambda record: record["tile"])
    mosaic = assign_mosaic_starts(records, meta.voxel_size_um)
    manifest = {"input": str(staged_input), "registration_channel": registration_channel,
                "worker_count": allocation["worker_count"], "resource_allocation": allocation,
                "cuda_enabled": False, "nvme_staging": staging, "compression_options": compression_options,
                "memory_strategy": "whole-column", "tile_files": [record["tile_file"] for record in records],
                "columns": records, "mosaic": mosaic, "seconds": perf_counter() - started,
                "output_czi": str(output / "fused.czi"), "result_json": str(output / "zen_assembly.json")}
    (output / "tile_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_overview(progress_dir, status="complete", group_count=len(groups), resource_allocation=allocation,
                   **timestamp_fields("job_finished"))
    return manifest
