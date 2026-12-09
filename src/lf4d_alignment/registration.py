"""Deterministic initial alignment operations."""

from __future__ import annotations

import numpy as np


def phase_correlation_shift(
    reference: np.ndarray,
    moving: np.ndarray,
    initial_shift: tuple[int, int, int] | None = None,
    max_deviation: tuple[int, int, int] | None = None,
) -> tuple[int, int, int]:
    return phase_correlation_peaks(reference, moving, initial_shift, max_deviation, count=1)[0]


def phase_correlation_peaks(
    reference: np.ndarray, moving: np.ndarray,
    initial_shift: tuple[int, int, int] | None,
    max_deviation: tuple[int, int, int] | None, *, count: int = 3,
) -> list[tuple[int, int, int]]:
    """Estimate integer ZYX moving shifts, optionally bounded around metadata.

    When an initial shift is supplied, FFT correlation is only allowed to refine
    within `max_deviation`. This prevents correlation from displacing a scene far
    from its block-metadata stage position.
    """
    if reference.shape != moving.shape:
        raise ValueError("Phase correlation requires equally shaped working volumes.")
    if (initial_shift is None) != (max_deviation is None):
        raise ValueError("initial_shift and max_deviation must be supplied together.")
    reference_fft = np.fft.fftn(reference)
    moving_fft = np.fft.fftn(moving)
    cross_power = reference_fft * moving_fft.conj()
    cross_power /= np.maximum(np.abs(cross_power), np.finfo(np.float64).eps)
    correlation = np.fft.ifftn(cross_power)
    shape = np.asarray(reference.shape, dtype=int)
    if initial_shift is None:
        peak = np.unravel_index(np.argmax(np.abs(correlation)), reference.shape)
        shift = np.asarray(peak, dtype=int)
        shift[shift > shape // 2] -= shape[shift > shape // 2]
        return [tuple(int(value) for value in shift)]

    baseline = np.asarray(initial_shift, dtype=int)
    limits = np.asarray(max_deviation, dtype=int)
    if np.any(limits < 0):
        raise ValueError("max_deviation values must be non-negative.")
    candidates = np.array(
        np.meshgrid(
            *[np.arange(baseline[index] - limits[index], baseline[index] + limits[index] + 1)
              for index in range(3)],
            indexing="ij",
        )
    ).reshape(3, -1).T
    values = np.abs(correlation)[tuple((candidates % shape).T)]
    peaks = []
    for _ in range(count):
        index = int(np.argmax(values))
        if not np.isfinite(values[index]):
            break
        peak = candidates[index]
        peaks.append(tuple(int(value) for value in peak))
        values[np.all(np.abs(candidates - peak) <= 1, axis=1)] = -np.inf
    return peaks


def overlap_slices(shape: tuple[int, int, int], shift: tuple[int, int, int]) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    """Return reference/moving slices for their overlap after a ZYX moving shift."""
    reference_slices: list[slice] = []
    moving_slices: list[slice] = []
    for size, delta in zip(shape, shift):
        if abs(delta) >= size:
            raise ValueError("Volumes do not overlap after the proposed shift.")
        reference_slices.append(slice(max(delta, 0), min(size + delta, size)))
        moving_slices.append(slice(max(-delta, 0), min(size - delta, size)))
    return tuple(reference_slices), tuple(moving_slices)

