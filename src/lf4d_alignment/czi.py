"""CZI input adapter. Output is intentionally a separate, ZEN-verified adapter."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter
from typing import Iterator

import numpy as np

from .models import VolumeMetadata


def inspect_czi(path: Path) -> VolumeMetadata:
    """Return dimensions without loading the full image volume."""
    from aicspylibczi import CziFile

    czi = CziFile(str(path))
    dimensions = czi.get_dims_shape()
    # The library returns a list for scene-dependent CZI files. Initial scope has one scene.
    dimension_map = dimensions[0] if isinstance(dimensions, list) else dimensions
    axes = tuple(dimension_map.keys())
    shape = tuple(int(high - low) for low, high in dimension_map.values())
    return VolumeMetadata(
        path=path,
        axes=axes,
        shape=shape,
        voxel_size_um=_voxel_size_um(czi.meta),
    )


def read_single_stack(path: Path) -> np.ndarray:
    """Read the initial-release single-channel, single-position stack as ZYX."""
    return read_scene_stack(path, scene=0)


def read_scene_stack(path: Path, scene: int, channel: int = 0) -> np.ndarray:
    """Read one single-channel 3D scene as a ZYX float32 array."""
    from aicspylibczi import CziFile

    czi = CziFile(str(path))
    image, dimensions = czi.read_image(S=scene, C=channel)
    dims = tuple(dimensions)
    volume = np.squeeze(image)
    if volume.ndim != 3:
        raise ValueError(f"Initial release requires one 3D stack; got dimensions {dims!r}.")
    # CZI readers commonly expose ZYX after singleton dimensions are removed. The explicit
    # transpose keeps the convention testable when the reported dimensions are available.
    non_singleton_axes = [axis for axis, size in zip(dims, image.shape) if size > 1]
    if set(non_singleton_axes) == {"Z", "Y", "X"}:
        volume = np.transpose(volume, [non_singleton_axes.index(axis) for axis in ("Z", "Y", "X")])
    return np.asarray(volume, dtype=np.float32)


def scene_shape_zyx(path: Path, scene: int, channel: int = 0) -> tuple[int, int, int]:
    """Return a scene/channel's ZYX shape without loading its pixels."""
    from aicspylibczi import CziFile

    dimensions = CziFile(str(path)).get_dims_shape()
    item = dimensions[scene] if isinstance(dimensions, list) and len(dimensions) > 1 else (
        dimensions[0] if isinstance(dimensions, list) else dimensions
    )
    # Channel is deliberately accepted here: irregular CZI files can expose
    # channel-specific layouts in a later reader implementation.  The current
    # source contract has one shape per scene.
    del channel
    return tuple(int(item[axis][1] - item[axis][0]) for axis in ("Z", "Y", "X"))


def read_scene_slab(path: Path, scene: int, channel: int, z_start: int, z_stop: int) -> np.ndarray:
    """Read only ``[z_start, z_stop)`` from a source scene as a ZYX float32 slab.

    aicspylibczi accepts exact Z constraints but does not expose a portable
    contiguous-Z range API across the CZI variants used by this project.  Plane
    reads keep the I/O contract explicit and, critically, never materialize an
    entire source stack merely to service one output slab.
    """
    depth, height, width = scene_shape_zyx(path, scene, channel)
    if not (0 <= z_start < z_stop <= depth):
        raise ValueError(f"Invalid scene slab [{z_start}, {z_stop}) for depth {depth}.")
    from aicspylibczi import CziFile

    czi = CziFile(str(path))
    planes: list[np.ndarray] = []
    for z_index in range(z_start, z_stop):
        pixels, dimensions = czi.read_image(S=scene, C=channel, Z=z_index)
        plane = np.squeeze(pixels)
        if plane.shape != (height, width):
            axes = tuple(dimensions)
            non_singleton = [axis for axis, size in zip(axes, pixels.shape) if size > 1]
            if set(non_singleton) == {"Y", "X"}:
                plane = np.transpose(plane, [non_singleton.index(axis) for axis in ("Y", "X")])
        if plane.shape != (height, width):
            raise ValueError(f"Expected YX plane {(height, width)}, got {plane.shape!r}.")
        planes.append(np.asarray(plane, dtype=np.float32))
    return np.stack(planes, axis=0)


def scene_channels(path: Path, scene: int) -> list[int]:
    """Return channels present in one scene, including irregular CZI scenes."""
    from aicspylibczi import CziFile
    dims = CziFile(str(path)).get_dims_shape()
    # A regular CZI can return a one-element list whose sole mapping contains
    # the full S range; an irregular CZI returns one mapping per scene.
    item = dims[scene] if isinstance(dims, list) and len(dims) > 1 else (dims[0] if isinstance(dims, list) else dims)
    low, high = item.get("C", (0, 1))
    return list(range(int(low), int(high)))


def channel_identities(path: Path, channels: list[int]) -> dict[int, str]:
    """Return source channel display names, preserving identity where present."""
    from aicspylibczi import CziFile

    metadata = CziFile(str(path)).meta
    names: dict[int, str] = {}
    for index, channel in enumerate(metadata.findall(".//Channels/Channel")):
        name = channel.attrib.get("Name") or channel.findtext("Name")
        if name:
            names[index] = str(name)
    return {channel: names.get(channel, f"C{channel}") for channel in channels}


def source_pixel_dtype(path: Path) -> np.dtype:
    """Map the source CZI pixel type to the NumPy dtype used for final tiles."""
    from aicspylibczi import CziFile

    kind = str(CziFile(str(path)).pixel_type).lower()
    mapping = {"gray8": np.uint8, "gray16": np.uint16, "gray32": np.float32, "gray32float": np.float32}
    if kind not in mapping:
        raise ValueError(f"Unsupported source CZI pixel type {kind!r}.")
    return np.dtype(mapping[kind])


def scene_absolute_position_um(path: Path, scene: int) -> tuple[float, float, float]:
    """Return the first-plane absolute stage position as XYZ micrometres.

    Scene-local pixel coordinates are not reliable for inter-scene placement. CZI
    block metadata is the authoritative starting approximation for registration.
    """
    from aicspylibczi import CziFile

    czi = CziFile(str(path))
    return _scene_absolute_position_from_czi(czi, scene)


def scene_absolute_positions_um(path: Path, scene_count: int) -> list[tuple[float, float, float]]:
    """Read positions for many scenes while opening the CZI only once."""
    from aicspylibczi import CziFile

    czi = CziFile(str(path))
    return [_scene_absolute_position_from_czi(czi, scene) for scene in range(scene_count)]


def _scene_absolute_position_from_czi(czi: object, scene: int) -> tuple[float, float, float]:
    """Extract a scene position from an already-open aicspylibczi reader."""
    blocks = czi.read_subblock_metadata(S=scene, Z=0)
    metadata = ET.fromstring(blocks[0][1]) if blocks else None
    tags = metadata.find("Tags") if metadata is not None else None
    try:
        if tags is not None:
            return tuple(float(tags.findtext(tag)) for tag in ("StageXPosition", "StageYPosition", "FocusPosition"))
    except (TypeError, ValueError):
        pass
    scene_custom = tuple(czi.meta.findtext(f".//LF4DScene{scene}AbsolutePosition{axis}Um") for axis in ("X", "Y", "Z"))
    try:
        return tuple(float(value) for value in scene_custom)
    except (TypeError, ValueError):
        pass
    custom = tuple(czi.meta.findtext(f".//{key}") for key in (
        "LF4DSyntheticAbsolutePositionXUm", "LF4DSyntheticAbsolutePositionYUm", "LF4DSyntheticAbsolutePositionZUm"
    ))
    try:
        return tuple(float(value) for value in custom)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Scene {scene} has no usable absolute stage metadata.") from error


def tile_absolute_position_um(path: Path, tile: int) -> tuple[float, float, float]:
    """Return LF4D physical placement recorded for a fused M tile."""
    from aicspylibczi import CziFile
    metadata = CziFile(str(path)).meta
    values = tuple(metadata.findtext(f".//LF4DTile{tile}AbsolutePosition{axis}Um") for axis in ("X", "Y", "Z"))
    try:
        return tuple(float(value) for value in values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"M tile {tile} has no usable LF4D absolute metadata.") from error


def _voxel_size_um(metadata: ET.Element) -> tuple[float, float, float] | None:
    """Extract CZI scaling values, which are stored in metres, as XYZ micrometres."""
    scales: dict[str, float] = {}
    # CZI producers use either <Distance> or <Pixel> under Scaling/Items.
    for distance in metadata.findall(".//Scaling/Items/*"):
        axis = distance.attrib.get("Id")
        value = distance.findtext("Value")
        if axis in {"X", "Y", "Z"} and value:
            scales[axis] = float(value) * 1e6
    if set(scales) == {"X", "Y", "Z"}:
        return scales["X"], scales["Y"], scales["Z"]
    return None


def write_single_stack_czi(
    path: Path,
    volume: np.ndarray,
    voxel_size_um: tuple[float, float, float] | None = None,
    slab_depth: int = 16,
) -> dict[str, float | int]:
    """Write an initial-release ZYX single-channel CZI stack.

    CZI scaling is stored in metres. Synthetic inputs may omit physical scaling, in
    which case zero is written and the job manifest records that limitation.
    """
    from pylibCZIrw import czi as pyczi

    if volume.ndim != 3:
        raise ValueError("CZI writer requires a ZYX volume.")
    if slab_depth < 1:
        raise ValueError("CZI slab depth must be positive.")
    path.parent.mkdir(parents=True, exist_ok=True)
    scale_xyz_m = (0.0, 0.0, 0.0)
    if voxel_size_um:
        scale_xyz_m = tuple(value * 1e-6 for value in voxel_size_um)
    quantization_seconds = 0.0
    writer_seconds = 0.0
    started = perf_counter()
    with pyczi.create_czi(str(path), exist_ok=True) as writer:
        for slab_start in range(0, volume.shape[0], slab_depth):
            slab_end = min(slab_start + slab_depth, volume.shape[0])
            quantize_started = perf_counter()
            pixels = np.clip(
                np.rint(volume[slab_start:slab_end]), 0, np.iinfo(np.uint16).max
            ).astype(np.uint16)
            quantization_seconds += perf_counter() - quantize_started
            write_started = perf_counter()
            for z_offset, plane in enumerate(pixels):
                writer.write(plane, plane={"Z": slab_start + z_offset, "C": 0})
            writer_seconds += perf_counter() - write_started
        writer.write_metadata(
            document_name="LF4D fused volume",
            channel_names={0: "C0"},
            scale_x=scale_xyz_m[0],
            scale_y=scale_xyz_m[1],
            scale_z=scale_xyz_m[2],
            custom_attributes={"LF4DAlignmentSchema": "1.0"},
        )
    return {
        "quantization_seconds": quantization_seconds,
        "writer_seconds": writer_seconds,
        "total_seconds": perf_counter() - started,
        "slab_depth": slab_depth,
        "czi_bytes": path.stat().st_size,
    }


def write_two_channel_overlay_czi(
    path: Path,
    reference: np.ndarray,
    aligned_moving: np.ndarray,
    voxel_size_um: tuple[float, float, float] | None = None,
    slab_depth: int = 16,
) -> dict[str, float | int]:
    """Write reference/aligned-moving ZYX volumes as green/red display channels.

    Channel 0 is the reference (intended for green display) and channel 1 is
    the aligned moving image (intended for red display).  Channel names make
    the interpretation unambiguous in viewers that do not retain display LUTs.
    """
    from pylibCZIrw import czi as pyczi

    if reference.shape != aligned_moving.shape or reference.ndim != 3:
        raise ValueError("Overlay writer requires equally sized ZYX volumes.")
    if slab_depth < 1:
        raise ValueError("CZI slab depth must be positive.")
    path.parent.mkdir(parents=True, exist_ok=True)
    scale_xyz_m = tuple(value * 1e-6 for value in voxel_size_um) if voxel_size_um else (0.0, 0.0, 0.0)
    started = perf_counter()
    with pyczi.create_czi(str(path), exist_ok=True) as writer:
        for slab_start in range(0, reference.shape[0], slab_depth):
            slab_end = min(slab_start + slab_depth, reference.shape[0])
            for channel, volume in enumerate((reference, aligned_moving)):
                pixels = np.clip(np.rint(volume[slab_start:slab_end]), 0, np.iinfo(np.uint16).max).astype(np.uint16)
                for z_offset, plane in enumerate(pixels):
                    writer.write(plane, plane={"Z": slab_start + z_offset, "C": channel})
        writer.write_metadata(
            document_name="LF4D alignment overlay (reference green, aligned moving red)",
            channel_names={0: "Reference (green)", 1: "Aligned moving (red)"},
            scale_x=scale_xyz_m[0], scale_y=scale_xyz_m[1], scale_z=scale_xyz_m[2],
            custom_attributes={"LF4DAlignmentSchema": "1.0", "LF4DOverlayReferenceChannel": 0,
                               "LF4DOverlayAlignedMovingChannel": 1},
        )
    return {"total_seconds": perf_counter() - started, "czi_bytes": path.stat().st_size,
            "slab_depth": slab_depth}


def write_multi_scene_czi(
    path: Path,
    volumes: list[np.ndarray],
    voxel_size_um: tuple[float, float, float],
    scene_positions_xyz_um: list[tuple[float, float, float]],
    slab_depth: int = 16,
) -> None:
    """Write one CZI with independent fused volumes as scenes and retained XYZ positions.

    ``pylibCZIrw`` exposes scene indices but not per-subblock Zeiss stage tags.
    The source's absolute positions are consequently retained losslessly as
    scene-specific custom CZI metadata, which ``scene_absolute_position_um``
    recognizes when this output is ingested again.
    """
    from pylibCZIrw import czi as pyczi

    if len(volumes) != len(scene_positions_xyz_um) or not volumes:
        raise ValueError("Each output scene requires one volume and absolute XYZ position.")
    if slab_depth < 1:
        raise ValueError("CZI slab depth must be positive.")
    path.parent.mkdir(parents=True, exist_ok=True)
    scale_xyz_m = tuple(value * 1e-6 for value in voxel_size_um)
    attributes: dict[str, float | str] = {"LF4DAlignmentSchema": "1.1", "LF4DSceneCount": len(volumes)}
    for scene, position in enumerate(scene_positions_xyz_um):
        for axis, value in zip(("X", "Y", "Z"), position):
            attributes[f"LF4DScene{scene}AbsolutePosition{axis}Um"] = float(value)
    with pyczi.create_czi(str(path), exist_ok=True) as writer:
        for scene, volume in enumerate(volumes):
            if volume.ndim != 3:
                raise ValueError("CZI writer requires ZYX volumes.")
            for slab_start in range(0, volume.shape[0], slab_depth):
                slab_end = min(slab_start + slab_depth, volume.shape[0])
                pixels = np.clip(
                    np.rint(volume[slab_start:slab_end]), 0, np.iinfo(np.uint16).max
                ).astype(np.uint16)
                for z_offset, plane in enumerate(pixels):
                    writer.write(plane, plane={"Z": slab_start + z_offset, "C": 0}, scene=scene)
        writer.write_metadata(
            document_name="LF4D fused multi-scene volume",
            channel_names={0: "C0"},
            scale_x=scale_xyz_m[0], scale_y=scale_xyz_m[1], scale_z=scale_xyz_m[2],
            custom_attributes=attributes,
        )


def write_multi_tile_czi(
    path: Path,
    tiles: list[dict[int, np.ndarray]],
    voxel_size_um: tuple[float, float, float],
    tile_positions_xyz_um: list[tuple[float, float, float]],
    channel_names: dict[int, str],
    slab_depth: int = 16,
    compression_options: str | None = None,
) -> None:
    """Write fused columns as true CZI M tiles, each with C/Z planes."""
    from pylibCZIrw import czi as pyczi
    if not tiles or len(tiles) != len(tile_positions_xyz_um):
        raise ValueError("Each M tile requires an XYZ position.")
    scale = tuple(value * 1e-6 for value in voxel_size_um)
    attrs: dict[str, float | str] = {"LF4DAlignmentSchema": "2.0", "LF4DTileCount": len(tiles)}
    for tile, position in enumerate(tile_positions_xyz_um):
        for axis, value in zip(("X", "Y", "Z"), position):
            attrs[f"LF4DTile{tile}AbsolutePosition{axis}Um"] = float(value)
    with pyczi.create_czi(str(path), exist_ok=True, compression_options=compression_options) as writer:
        for tile, channels in enumerate(tiles):
            for channel, volume in channels.items():
                for start in range(0, volume.shape[0], slab_depth):
                    for offset, plane in enumerate(volume[start:start + slab_depth]):
                        writer.write(np.clip(np.rint(plane), 0, 65535).astype(np.uint16),
                                     plane={"M": tile, "C": channel, "Z": start + offset})
        writer.write_metadata(document_name="LF4D fused multi-tile volume", channel_names=channel_names,
                              scale_x=scale[0], scale_y=scale[1], scale_z=scale[2], custom_attributes=attrs)
    # Fail closed if the backend silently converted requested M coordinates to
    # another dimension.  M tiles are a required output contract.
    from aicspylibczi import CziFile
    dimensions = CziFile(str(path)).get_dims_shape()
    mapping = dimensions[0] if isinstance(dimensions, list) else dimensions
    low, high = mapping.get("M", (0, 0))
    # Zeiss omits a singleton M dimension entirely; that is still one output
    # tile, whereas a multi-column result must retain every explicit M tile.
    observed_tiles = high - low if "M" in mapping else 1
    if observed_tiles != len(tiles):
        raise RuntimeError(f"CZI export did not retain {len(tiles)} M tiles.")


def write_single_tile_slabs_czi(
    path: Path,
    slabs: Iterator[tuple[int, dict[int, np.ndarray]]],
    voxel_size_um: tuple[float, float, float],
    tile_position_xyz_um: tuple[float, float, float],
    channel_names: dict[int, str],
    expected_shape_zyx: tuple[int, int, int],
    compression_options: str | None = None,
    output_dtype: np.dtype = np.dtype(np.uint16),
) -> dict[str, float | int]:
    """Write one temporary M tile from ordered, bounded Z slabs.

    The iterator is consumed exactly once.  It must yield consecutive starts
    and every channel in every slab; therefore no completed C×Z×Y×X tile is
    retained by the writer or by the caller.  This is intentionally separate
    from the legacy multi-tile writer, which remains available for historical
    workflows and tests.
    """
    from pylibCZIrw import czi as pyczi

    depth, height, width = expected_shape_zyx
    if depth < 1 or height < 1 or width < 1 or not channel_names:
        raise ValueError("A positive ZYX shape and at least one channel are required.")
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = tuple(value * 1e-6 for value in voxel_size_um)
    attributes: dict[str, float | str] = {"LF4DAlignmentSchema": "2.1", "LF4DTileCount": 1}
    for axis, value in zip(("X", "Y", "Z"), tile_position_xyz_um):
        attributes[f"LF4DTile0AbsolutePosition{axis}Um"] = float(value)
    expected_start = 0
    largest_slab_depth = 0
    started = perf_counter()
    with pyczi.create_czi(str(path), exist_ok=True, compression_options=compression_options) as writer:
        for start, channels in slabs:
            if start != expected_start:
                raise ValueError(f"Slabs must be ordered and contiguous: expected {expected_start}, got {start}.")
            if set(channels) != set(channel_names):
                raise ValueError("Every output slab must provide every declared channel.")
            depths = {np.asarray(volume).shape[0] for volume in channels.values()}
            if len(depths) != 1:
                raise ValueError("All channel slabs must have the same Z depth.")
            slab_depth = depths.pop()
            if slab_depth < 1 or start + slab_depth > depth:
                raise ValueError("Slab is outside the declared output Z range.")
            largest_slab_depth = max(largest_slab_depth, slab_depth)
            for channel in sorted(channel_names):
                volume = np.asarray(channels[channel])
                if volume.shape != (slab_depth, height, width):
                    raise ValueError(f"Unexpected slab shape {volume.shape!r} for channel {channel}.")
                if np.issubdtype(output_dtype, np.integer):
                    limits = np.iinfo(output_dtype)
                    pixels = np.clip(np.rint(volume), limits.min, limits.max).astype(output_dtype)
                else:
                    pixels = volume.astype(output_dtype, copy=False)
                for offset, plane in enumerate(pixels):
                    writer.write(plane, plane={"M": 0, "C": channel, "Z": start + offset})
            expected_start += slab_depth
        if expected_start != depth:
            raise ValueError(f"Incomplete output tile: wrote {expected_start} of {depth} Z planes.")
        writer.write_metadata(
            document_name="LF4D fused temporary tile",
            channel_names=channel_names,
            scale_x=scale[0], scale_y=scale[1], scale_z=scale[2], custom_attributes=attributes,
        )
    return {"writer_seconds": perf_counter() - started, "czi_bytes": path.stat().st_size,
            "slab_depth": largest_slab_depth}

