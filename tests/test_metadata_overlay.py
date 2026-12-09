import numpy as np

from lf4d_alignment.metadata_overlay import metadata_shift_zyx, overlap_from_metadata, rgb_overlay


def test_metadata_shift_converts_xyz_stage_delta_to_zyx_pixels():
    assert metadata_shift_zyx((10.0, 20.0, 30.0), (12.0, 26.0, 42.0), (2.0, 3.0, 4.0)) == (3, 2, 1)


def test_overlap_is_metadata_crop_only_and_preserves_equal_shapes():
    lower = np.arange(5 * 4 * 3).reshape(5, 4, 3)
    upper = lower + 100
    lower_overlap, upper_overlap, slices = overlap_from_metadata(lower, upper, (2, 0, 0))
    assert lower_overlap.shape == (3, 4, 3)
    assert np.array_equal(lower_overlap, lower[2:])
    assert np.array_equal(upper_overlap, upper[:3])
    assert [(s.start, s.stop) for s in slices[0]] == [(2, 5), (0, 4), (0, 3)]


def test_rgb_overlay_maps_lower_exclusively_to_green_and_upper_to_red():
    overlay, ceiling = rgb_overlay(np.array([[5.0]]), np.array([[10.0]]))
    assert np.isclose(ceiling, 9.99)
    assert overlay[0, 0].tolist() == [255, 127, 0]
