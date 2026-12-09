"""Companion RGB volume for adjacent-pair registration quality."""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


_DOWNSAMPLE = 10
_HEADER = struct.Struct("<III")
_COLORS = np.array([[48, 48, 48], [255, 0, 0], [255, 128, 0],
                    [255, 255, 0], [0, 255, 0]], dtype=np.uint8)


def overlap_recorder(stream, start: int):
    """Retain only the previous source support for this slab."""
    previous_index, previous = -2, None

    def record(index: int, valid: np.ndarray) -> None:
        nonlocal previous_index, previous
        if stream is not None and index == previous_index + 1:
            overlap = previous & valid
            if overlap.any():
                stream.write(_HEADER.pack(index - 1, start, valid.shape[0]))
                stream.write(np.packbits(overlap).tobytes())
        previous_index, previous = index, valid

    return record


def _reduce_mask(mask: np.ndarray, offset, fused_shape, coarse_shape):
    """Mark a coarse voxel if any full-resolution overlap falls inside it."""
    bounds = []
    for axis, (start, length, size, coarse) in enumerate(
        zip(offset, mask.shape, fused_shape, coarse_shape)
    ):
        # Map voxel centers into uniformly spaced bins spanning the full field.
        bins = ((2 * np.arange(start, start + length) + 1) * coarse) // (2 * size)
        cuts = np.flatnonzero(np.diff(bins)) + 1
        bounds.append(slice(int(bins[0]), int(bins[-1]) + 1))
        mask = np.logical_or.reduceat(mask, np.r_[0, cuts], axis=axis)
    return tuple(bounds), mask


def _interpolated_colors(regions, shape, spacing_zyx):
    direct = np.full(shape, np.inf)
    nearest = np.full(shape, np.inf)
    second = np.full(shape, np.inf)
    first_score = np.zeros(shape)
    second_score = np.zeros(shape)
    for mask, score in regions:
        # An undefined score is red on its seam but is excluded as an anchor.
        if score is None:
            direct[mask] = -np.inf
            continue
        direct[mask] = np.minimum(direct[mask], score)
        distance = distance_transform_edt(~mask, sampling=spacing_zyx)
        better = distance < nearest
        runner_up = ~better & (distance < second)
        second[better], second_score[better] = nearest[better], first_score[better]
        second[runner_up], second_score[runner_up] = distance[runner_up], score
        nearest[better], first_score[better] = distance[better], score

    scores = direct.copy()
    outside = direct == np.inf
    one = outside & np.isfinite(nearest)
    scores[one] = first_score[one]
    two = outside & np.isfinite(second)
    fraction = nearest[two] / (nearest[two] + second[two])
    scores[two] = first_score[two] + fraction * (second_score[two] - first_score[two])
    indices = np.searchsorted([0.50, 0.70, 0.90], scores, side="right") + 1
    indices[scores == np.inf] = 0
    return _COLORS[indices]


def _regions(records, scratch: Path, fused_shape, shape):
    for record in records:
        _, height, width = record["fused_shape_zyx"]
        x, y = record["mosaic_start_xy_px"]
        masks = {}
        with gzip.open(scratch / f'{record["tile"]}.gz', "rb") as stream:
            while header := stream.read(_HEADER.size):
                pair, start, depth = _HEADER.unpack(header)
                count = depth * height * width
                bits = np.frombuffer(stream.read((count + 7) // 8), dtype=np.uint8)
                slab = np.unpackbits(bits, count=count).reshape(depth, height, width)
                bounds, reduced = _reduce_mask(slab, (start, y, x), fused_shape, shape)
                if pair not in masks:
                    masks[pair] = np.zeros(shape, dtype=bool)
                masks[pair][bounds] |= reduced
        for pair in sorted(masks):
            yield masks[pair], _qc_score(record["pairs"][pair])


def _qc_score(pair):
    return pair.get("final_preblend_ncc", pair.get("selected_ncc"))


def write_overlap_qc(path: Path, scratch: Path, records: list[dict], mosaic: dict) -> dict:
    """Write one calibrated Bgr24 CZI on the final mosaic's shared XYZ grid."""
    from pylibCZIrw import czi

    fused_shape = (
        max(r["fused_shape_zyx"][0] for r in records),
        max(r["mosaic_start_xy_px"][1] + r["fused_shape_zyx"][1] for r in records),
        max(r["mosaic_start_xy_px"][0] + r["fused_shape_zyx"][2] for r in records),
    )
    shape = tuple(max(1, size // _DOWNSAMPLE) for size in fused_shape)
    spacing = tuple(old * source / coarse for old, source, coarse in
                    zip(reversed(mosaic["spacing_xyz_um"]), fused_shape, shape))
    colors = _interpolated_colors(_regions(records, scratch, fused_shape, shape), shape, spacing)
    # As in the final CZI, Z is the tile-local stack index shared across M tiles.
    # CZI scaling stores pitch. Preserve the shared mosaic origin in provenance.
    origin = [*mosaic["origin_xy_um"], 0.0]
    temporary = path.with_suffix(".partial.czi")
    with czi.create_czi(str(temporary), exist_ok=True) as writer:
        for z, plane in enumerate(colors):
            writer.write(np.ascontiguousarray(plane[..., ::-1]), plane={"C": 0, "Z": z})
        sx, sy, sz = (value * 1e-6 for value in reversed(spacing))
        writer.write_metadata(
            document_name="LF4D overlap NCC quality control",
            channel_names={0: "Overlap NCC"},
            scale_x=sx, scale_y=sy, scale_z=sz,
            custom_attributes={f"LF4DQCOrigin{axis}Um": float(value)
                               for axis, value in zip("XYZ", origin)},
        )
    with czi.open_czi(str(temporary)) as reader:
        plane = reader.read(plane={"C": 0, "Z": shape[0] - 1})
        if not np.array_equal(plane[..., ::-1], colors[-1]):
            raise RuntimeError("NCC QC CZI failed RGB read-back validation.")
    temporary.replace(path)
    return {
        "path": str(path), "shape_zyx": list(shape), "spacing_xyz_um": list(reversed(spacing)),
        "origin_xyz_um": origin, "downsample_factor": _DOWNSAMPLE,
        "undefined_pairs": [[pair["left"], pair["right"]] for record in records
                            for pair in record["pairs"] if _qc_score(pair) is None],
    }


class PreblendNcc:
    """Accumulate Pearson statistics on adjacent, jointly supported samples."""

    def __init__(self, pairs: int):
        self.moments = np.zeros((pairs, 6), dtype=np.float64)

    def new_slab(self):
        previous = None

        def add(index: int, pixels: np.ndarray, valid: np.ndarray) -> None:
            nonlocal previous
            if previous is not None and previous[0] + 1 == index:
                common = previous[2] & valid
                self.add(index - 1, previous[1], pixels, common)
            previous = (index, pixels, valid)

        return add

    def add(self, pair: int, left: np.ndarray, right: np.ndarray, common: np.ndarray) -> None:
        a = left[common].astype(np.float64)
        b = right[common].astype(np.float64)
        self.moments[pair] += (
            a.size, a.sum(), b.sum(), np.sum(a * a), np.sum(b * b), np.sum(a * b),
        )

    def results(self):
        for n, a, b, aa, bb, ab in self.moments:
            score = None
            if n > 1:
                va, vb = aa - a * a / n, bb - b * b / n
                if va > 0 and vb > 0:
                    value = (ab - a * b / n) / np.sqrt(va * vb)
                    if np.isfinite(value):
                        score = float(np.clip(value, -1, 1))
            yield score, int(n)
