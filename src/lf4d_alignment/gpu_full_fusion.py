"""CUDA-backed, slabwise variant of the full parallel fusion workflow.

Registration and CZI I/O deliberately remain the validated CPU implementation.
Only the full-resolution resample/support/weight/blend operation is offloaded.
"""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import SimpleITK as sitk

from .czi import inspect_czi, read_scene_stack, scene_channels, write_multi_tile_czi
from .full_fusion import (_lean_correction, _pair_shift, _reference_grid, _straighten_origins, assign_mosaic_starts)
from .grouping import group_scenes
from .overlap_refinement import compose


def _slab_reference(reference: sitk.Image, z_start: int, depth: int) -> sitk.Image:
    size = list(reference.GetSize()); size[2] = depth
    result = sitk.Image(size, sitk.sitkFloat32)
    result.SetSpacing(reference.GetSpacing()); result.SetDirection(reference.GetDirection())
    origin = list(reference.GetOrigin()); origin[2] += z_start * reference.GetSpacing()[2]
    result.SetOrigin(origin)
    return result


def _gpu_fuse(volumes: list[np.ndarray], transforms: list[sitk.Transform], reference: sitk.Image,
              spacing: tuple[float, float, float], slab_depth: int) -> tuple[np.ndarray, dict]:
    """Fuse one output channel with CUDA interpolation while preserving SITK transforms."""
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates

    shape = tuple(reversed(reference.GetSize()))
    output = np.empty(shape, dtype=np.result_type(*(item.dtype for item in volumes)))
    sources = [cp.asarray(item.astype(np.float32, copy=False)) for item in volumes]
    coords_cache: dict[tuple[int, int], tuple[cp.ndarray, cp.ndarray, cp.ndarray, cp.ndarray]] = {}
    field_seconds = gpu_seconds = transfer_seconds = 0.0
    sx, sy, sz = spacing
    for z0 in range(0, shape[0], slab_depth):
        depth = min(slab_depth, shape[0] - z0); slab = _slab_reference(reference, z0, depth)
        total = cp.zeros((depth, shape[1], shape[2]), dtype=cp.float32)
        weights = cp.zeros_like(total)
        zz, yy, xx = cp.meshgrid(cp.arange(depth, dtype=cp.float32), cp.arange(shape[1], dtype=cp.float32),
                                  cp.arange(shape[2], dtype=cp.float32), indexing="ij")
        origin = slab.GetOrigin()
        # Physical output coordinates are shared by every source in this slab.
        px = origin[0] + xx * sx; py = origin[1] + yy * sy; pz = origin[2] + zz * sz
        for index, (volume, transform, source) in enumerate(zip(volumes, transforms, sources)):
            field_started = perf_counter()
            field = sitk.TransformToDisplacementField(transform, sitk.sitkVectorFloat32,
                slab.GetSize(), slab.GetOrigin(), slab.GetSpacing(), slab.GetDirection())
            displacement = cp.asarray(sitk.GetArrayFromImage(field))
            field_seconds += perf_counter() - field_started
            zc = (pz + displacement[..., 2]) / sz
            yc = (py + displacement[..., 1]) / sy
            xc = (px + displacement[..., 0]) / sx
            valid = ((zc >= 0) & (zc <= volume.shape[0] - 1) & (yc >= 0) & (yc <= volume.shape[1] - 1) &
                     (xc >= 0) & (xc <= volume.shape[2] - 1))
            started = perf_counter()
            sampled = map_coordinates(source, cp.stack((zc, yc, xc)), order=1, mode="constant", cval=0.0)
            source_weight = cp.minimum(zc + .5, volume.shape[0] - zc - .5) ** 2
            weight = cp.where(valid, source_weight, 0.0)
            total += sampled * weight; weights += weight
            cp.cuda.Stream.null.synchronize(); gpu_seconds += perf_counter() - started
        started = perf_counter()
        fused = cp.asnumpy(total / cp.maximum(weights, np.finfo(np.float32).eps))
        transfer_seconds += perf_counter() - started
        if np.issubdtype(output.dtype, np.integer):
            limits = np.iinfo(output.dtype); output[z0:z0 + depth] = np.clip(np.rint(fused), limits.min, limits.max)
        else: output[z0:z0 + depth] = fused
    return output, {"gpu_field_seconds": field_seconds, "gpu_resample_blend_seconds": gpu_seconds,
                    "gpu_download_seconds": transfer_seconds, "slab_depth": slab_depth}


def _gpu_fuse_channels(channel_sources: dict[int, list[tuple[int, np.ndarray]]], transforms: dict[int, sitk.Transform],
                       reference: sitk.Image, spacing: tuple[float, float, float], slab_depth: int) -> tuple[dict[int, np.ndarray], dict]:
    """Fuse every channel lockstep so each source/slab transform field is made once."""
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates
    shape = tuple(reversed(reference.GetSize())); sx, sy, sz = spacing
    outputs = {channel: np.empty(shape, dtype=np.result_type(*(volume.dtype for _, volume in items)))
               for channel, items in channel_sources.items()}
    device = {channel: [(scene, cp.asarray(volume.astype(np.float32, copy=False)), volume.shape)
                        for scene, volume in items] for channel, items in channel_sources.items()}
    field_seconds = gpu_seconds = download_seconds = 0.0
    for z0 in range(0, shape[0], slab_depth):
        depth = min(slab_depth, shape[0] - z0); slab = _slab_reference(reference, z0, depth)
        started = perf_counter(); fields = {
            scene: cp.asarray(sitk.GetArrayFromImage(sitk.TransformToDisplacementField(
                tx, sitk.sitkVectorFloat32, slab.GetSize(), slab.GetOrigin(), slab.GetSpacing(), slab.GetDirection())))
            for scene, tx in transforms.items()}
        field_seconds += perf_counter() - started
        zz, yy, xx = cp.meshgrid(cp.arange(depth, dtype=cp.float32), cp.arange(shape[1], dtype=cp.float32),
                                  cp.arange(shape[2], dtype=cp.float32), indexing="ij")
        origin = slab.GetOrigin(); px = origin[0] + xx * sx; py = origin[1] + yy * sy; pz = origin[2] + zz * sz
        for channel, sources in device.items():
            total = cp.zeros((depth, shape[1], shape[2]), dtype=cp.float32); weights = cp.zeros_like(total)
            started = perf_counter()
            for scene, source, source_shape in sources:
                displacement = fields[scene]; zc = (pz + displacement[..., 2]) / sz
                yc = (py + displacement[..., 1]) / sy; xc = (px + displacement[..., 0]) / sx
                valid = ((zc >= 0) & (zc <= source_shape[0] - 1) & (yc >= 0) & (yc <= source_shape[1] - 1) &
                         (xc >= 0) & (xc <= source_shape[2] - 1))
                sampled = map_coordinates(source, cp.stack((zc, yc, xc)), order=1, mode="constant", cval=0.0)
                source_weight = cp.minimum(zc + .5, source_shape[0] - zc - .5) ** 2
                weight = cp.where(valid, source_weight, 0.0); total += sampled * weight; weights += weight
            cp.cuda.Stream.null.synchronize(); gpu_seconds += perf_counter() - started
            started = perf_counter(); fused = cp.asnumpy(total / cp.maximum(weights, np.finfo(np.float32).eps)); download_seconds += perf_counter() - started
            destination = outputs[channel]
            if np.issubdtype(destination.dtype, np.integer):
                limits = np.iinfo(destination.dtype); destination[z0:z0 + depth] = np.clip(np.rint(fused), limits.min, limits.max)
            else: destination[z0:z0 + depth] = fused
        del fields
    return outputs, {"gpu_field_seconds": field_seconds, "gpu_resample_blend_seconds": gpu_seconds,
                     "gpu_download_seconds": download_seconds, "slab_depth": slab_depth}


def _fuse_one_column_gpu(input_name: str, registration_channel: int, spacing: tuple[float, float, float], group,
                         group_id: int, tile_path: str, compression_options: str, slab_depth: int,
                         debug_tile_path: str | None = None) -> dict:
    input_czi = Path(input_name); ids = [item.scene for item in group]; started = perf_counter()
    channels_by_scene = {scene: scene_channels(input_czi, scene) for scene in ids}
    origins = [np.zeros(3, dtype=int)]; transforms: list[sitk.Transform] = [sitk.Transform(3, sitk.sitkIdentity)]; pairs = []
    for left, right in zip(group, group[1:]):
        dz = int(round((right.z_um - left.z_um) / spacing[2]))
        left_volume = read_scene_stack(input_czi, left.scene, registration_channel)
        shift, pair_transform, qc = _pair_shift(left_volume, read_scene_stack(input_czi, right.scene, registration_channel), dz, spacing)
        origins.append(origins[-1] + np.asarray(shift)); transforms.append(compose(pair_transform, transforms[-1]))
        pairs.append({"left": left.scene, "right": right.scene, "shift_zyx": list(shift), **qc})
    unstraightened_transforms = list(transforms)
    lean, drift, straightened = _lean_correction(origins, spacing)
    if straightened: transforms = [compose(tx, lean) for tx in transforms]
    registration_volumes = [read_scene_stack(input_czi, scene, registration_channel) for scene in ids]
    output_origins = _straighten_origins(origins)[0] if straightened else origins
    reference = _reference_grid(registration_volumes, output_origins, spacing, pad_xy=2)
    available = sorted(set().union(*(set(channels_by_scene[scene]) for scene in ids)))
    channel_sources = {channel: [(scene, read_scene_stack(input_czi, scene, channel)) for scene in ids if channel in channels_by_scene[scene]]
                       for channel in available}
    tile, metrics = _gpu_fuse_channels(channel_sources, dict(zip(ids, transforms)), reference, spacing, slab_depth)
    debug_tile_file = None
    if debug_tile_path:
        unstraightened_reference = _reference_grid(registration_volumes, origins, spacing, pad_xy=2)
        unstraightened_tile, _ = _gpu_fuse_channels(
            channel_sources, dict(zip(ids, unstraightened_transforms)), unstraightened_reference, spacing, slab_depth
        )
        debug_tile_file = debug_tile_path
        write_multi_tile_czi(Path(debug_tile_file), [unstraightened_tile], spacing,
            [(group[0].x_um, group[0].y_um, group[0].z_um)], {channel: f"C{channel}" for channel in available}, compression_options=compression_options)
    gpu_metrics = [{"channels": available, **metrics}]
    write_started = perf_counter(); write_multi_tile_czi(Path(tile_path), [tile], spacing,
        [(group[0].x_um, group[0].y_um, group[0].z_um)], {channel: f"C{channel}" for channel in available}, compression_options=compression_options)
    local_origin = tuple(float(value) for value in reference.GetOrigin()); anchor = (float(group[0].x_um), float(group[0].y_um), float(group[0].z_um))
    return {"tile": group_id, "tile_file": tile_path, "scenes": ids, "pairs": pairs,
        "source_anchor_xyz_um": anchor, "fused_grid_origin_xyz_um": local_origin,
        "absolute_origin_xyz_um": tuple(a + b for a, b in zip(anchor, local_origin)), "fused_shape_zyx": list(next(iter(tile.values())).shape),
        "straightened": straightened, "midpoint_drift_pixels": drift, "available_channels": available,
        "gpu_metrics": gpu_metrics, "fusion_seconds": write_started - started,
        "tile_write_seconds": perf_counter() - write_started, "total_seconds": perf_counter() - started,
        "unstraightened_debug_tile_file": debug_tile_file}


def run_parallel_tiles_gpu(input_czi: Path, registration_channel: int, output: Path, slab_depth: int = 16,
                           compression_options: str = "zstd0:ExplicitLevel=1", write_unstraightened_debug: bool = False) -> dict:
    meta = inspect_czi(input_czi)
    if meta.voxel_size_um is None: raise ValueError("CZI voxel calibration is required.")
    groups = group_scenes(input_czi, tolerance_um=50 * meta.voxel_size_um[0]); tile_dir = output / "tiles"; tile_dir.mkdir(parents=True, exist_ok=True)
    debug_tile_dir = output / "unstraightened_debug_tiles"
    if write_unstraightened_debug: debug_tile_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter(); records = []
    # One CUDA owner is intentional: three processes would duplicate multi-GB device state and contend for one RTX A4000.
    for index, group in enumerate(groups):
        records.append(_fuse_one_column_gpu(str(input_czi), registration_channel, meta.voxel_size_um, group, index,
                       str(tile_dir / f"tile_{index:03d}.czi"), compression_options, slab_depth,
                       str(debug_tile_dir / f"tile_{index:03d}.czi") if write_unstraightened_debug else None))
    mosaic = assign_mosaic_starts(records, meta.voxel_size_um)
    result = {"input": str(input_czi), "registration_channel": registration_channel, "worker_count": 1,
        "gpu": True, "slab_depth": slab_depth, "compression_options": compression_options, "columns": records,
        "tile_files": [record["tile_file"] for record in records],
        "unstraightened_debug_tile_files": [record["unstraightened_debug_tile_file"] for record in records if record["unstraightened_debug_tile_file"]],
        "mosaic": mosaic, "seconds": perf_counter() - started,
        "output_czi": str(output / "fused.czi"), "result_json": str(output / "zen_assembly.json")}
    (output / "tile_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
