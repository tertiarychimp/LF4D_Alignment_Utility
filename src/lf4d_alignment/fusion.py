"""Initial feathered fusion for aligned equal-grid volumes."""

from __future__ import annotations

import numpy as np

from .registration import overlap_slices


def fuse_translation(reference: np.ndarray, moving: np.ndarray, shift: tuple[int, int, int]) -> np.ndarray:
    """Fuse two equal-shape ZYX arrays on the physical union of their extents."""
    if reference.shape != moving.shape:
        raise ValueError("Initial fusion requires equal source shapes.")
    reference_shape = np.asarray(reference.shape, dtype=int)
    moving_origin = np.asarray(shift, dtype=int)
    lower = np.minimum(0, moving_origin)
    upper = np.maximum(reference_shape, moving_origin + reference_shape)
    output_shape = tuple((upper - lower).tolist())
    accumulated = np.zeros(output_shape, dtype=np.float32)
    support = np.zeros(output_shape, dtype=np.float32)

    reference_origin = -lower
    moving_origin = moving_origin - lower
    reference_slice = tuple(slice(origin, origin + size) for origin, size in zip(reference_origin, reference_shape))
    moving_slice = tuple(slice(origin, origin + size) for origin, size in zip(moving_origin, reference_shape))
    accumulated[reference_slice] += reference
    support[reference_slice] += 1
    accumulated[moving_slice] += moving
    support[moving_slice] += 1
    return accumulated / np.maximum(support, 1)


def r_squared(reference: np.ndarray, moving: np.ndarray, shift: tuple[int, int, int]) -> float:
    ref_slice, moving_slice = overlap_slices(reference.shape, shift)
    a = reference[ref_slice].ravel().astype(np.float64)
    b = moving[moving_slice].ravel().astype(np.float64)
    if np.array_equal(a, b):
        return 1.0
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1] ** 2)


def blend_z_edge_weighted(
    reference: np.ndarray,
    moving: np.ndarray,
    reference_mask: np.ndarray,
    moving_mask: np.ndarray,
    gamma: float = 2.0,
) -> np.ndarray:
    """Fuse registered volumes using Z-only nonlinear distance-to-edge weights.

    XY masks determine valid samples but never influence blend weight. In a common
    Z region, each source is weighted by its distance from its nearest occupied Z
    boundary; `gamma=2` produces a quadratic, non-linear crossfade.
    """
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    ref_z = np.any(reference_mask > 0, axis=(1, 2))
    mov_z = np.any(moving_mask > 0, axis=(1, 2))
    def edge_distance(valid: np.ndarray) -> np.ndarray:
        indices = np.flatnonzero(valid)
        distance = np.zeros(valid.size, dtype=np.float32)
        if indices.size:
            first, last = indices[0], indices[-1]
            positions = np.arange(valid.size)
            inside = (positions >= first) & (positions <= last)
            distance[inside] = np.minimum(positions[inside] - first, last - positions[inside]) + 0.5
        return distance
    rw = edge_distance(ref_z)[:, None, None] ** gamma * (reference_mask > 0)
    mw = edge_distance(mov_z)[:, None, None] ** gamma * (moving_mask > 0)
    return (reference * rw + moving * mw) / np.maximum(rw + mw, np.finfo(np.float32).eps)

