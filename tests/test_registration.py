import numpy as np

from lf4d_alignment.fusion import fuse_translation, r_squared
from lf4d_alignment.registration import phase_correlation_shift


def test_phase_correlation_recovers_known_zyx_shift() -> None:
    reference = np.zeros((16, 16, 16), dtype=np.float32)
    reference[4:8, 5:9, 6:10] = 1
    moving = np.roll(reference, shift=(2, -3, 4), axis=(0, 1, 2))
    assert phase_correlation_shift(reference, moving) == (-2, 3, -4)


def test_r_squared_is_one_for_aligned_identical_overlap() -> None:
    reference = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    assert r_squared(reference, reference, (0, 0, 0)) == 1.0


def test_fusion_uses_union_extent() -> None:
    reference = np.ones((3, 3, 3), dtype=np.float32)
    moving = np.full((3, 3, 3), 3, dtype=np.float32)
    fused = fuse_translation(reference, moving, (-1, 0, 0))
    assert fused.shape == (4, 3, 3)
    assert np.all(fused[0] == 3)
    assert np.all(fused[1:3] == 2)
    assert np.all(fused[3] == 1)

