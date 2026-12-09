"""Repeatable downsampling and FFT timing for metadata-predicted scene overlaps."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.ndimage import convolve1d


BINOMIAL_5 = np.asarray([1, 4, 6, 4, 1], dtype=np.float32) / 16


def binomial_downsample_xy(volume: np.ndarray, factor: int) -> np.ndarray:
    """Apply separable 5x5 binomial anti-aliasing then decimate only X/Y."""
    if factor < 1:
        raise ValueError("Downsample factor must be at least one.")
    if factor == 1:
        return volume.copy()
    filtered = convolve1d(volume, BINOMIAL_5, axis=1, mode="nearest")
    filtered = convolve1d(filtered, BINOMIAL_5, axis=2, mode="nearest")
    return np.ascontiguousarray(filtered[:, ::factor, ::factor])
