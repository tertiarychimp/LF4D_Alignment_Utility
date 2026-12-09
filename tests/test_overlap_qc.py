import gzip

import numpy as np
import pytest

from lf4d_alignment.overlap_qc import (
    _interpolated_colors,
    _regions,
    overlap_recorder,
    write_overlap_qc,
)


def test_thresholds_and_undefined_overlaps():
    scores = [0.499, 0.50, 0.699, 0.70, 0.899, 0.90, None]
    regions = [(mask.reshape(1, 1, -1), score)
               for mask, score in zip(np.eye(len(scores), dtype=bool), scores)]
    rgb = _interpolated_colors(regions, (1, 1, len(scores)), (1, 1, 1))
    assert rgb[0, 0].tolist() == [
        [255, 0, 0], [255, 128, 0], [255, 128, 0], [255, 255, 0],
        [255, 255, 0], [0, 255, 0], [255, 0, 0],
    ]


def test_interpolation_uses_two_distinct_regions_and_physical_distance():
    shape = (3, 4, 2)
    first, second, distant = (np.zeros(shape, dtype=bool) for _ in range(3))
    first[1, 2, :] = True
    second[0, 0, :] = True
    distant[2, 0, :] = True
    rgb = _interpolated_colors(
        [(first, 0.2), (second, 1.0), (distant, 0.0)], shape, (2, 1, 1),
    )
    # At z=0, y=2 both nearest regions are 2 um away. Two nearby
    # voxels from the first pair still count as only one region.
    assert rgb[0, 2, 0].tolist() == [255, 128, 0]
    assert rgb[0, 1, 0].tolist() == [255, 255, 0]


def test_overlapping_anchors_worst_score_and_zero_or_one_anchor_fallback():
    shape = (1, 1, 3)
    seam = np.array([[[True, False, False]]])
    assert (_interpolated_colors([], shape, (1, 1, 1)) == 48).all()
    assert (_interpolated_colors([(seam, 0.95)], shape, (1, 1, 1)) == [0, 255, 0]).all()
    rgb = _interpolated_colors([(seam, 0.95), (seam, 0.35)], shape, (1, 1, 1))
    assert rgb[0, 0, 0].tolist() == [255, 0, 0]


def test_thin_overlap_is_mapped_to_the_final_mosaic_across_slabs(tmp_path):
    source = np.zeros((2, 23, 23), dtype=bool)
    source[0, 11, 11] = True
    with gzip.open(tmp_path / "0.gz", "wb") as stream:
        record = overlap_recorder(stream, 10)
        record(0, source)
        record(1, source)
        record(3, source)  # A missing source breaks adjacency.
    records = [{
        "tile": 0, "mosaic_start_xy_px": (3, 0), "fused_shape_zyx": (23, 23, 23),
        "pairs": [{"left": 4, "right": 6, "selected_ncc": 0.6}],
    }]
    [(mask, score)] = list(_regions(records, tmp_path, (23, 23, 26), (2, 2, 2)))
    assert np.argwhere(mask).tolist() == [[0, 1, 1]]
    assert score == 0.6

    czi = pytest.importorskip("pylibCZIrw.czi")
    path = tmp_path / "qc.czi"
    qc = write_overlap_qc(path, tmp_path, records, {
        "spacing_xyz_um": (1, 2, 3), "origin_xy_um": (20, 40),
    })
    assert qc["shape_zyx"] == [2, 2, 2]
    assert qc["spacing_xyz_um"] == [13, 23, 34.5]
    with czi.open_czi(str(path)) as reader:
        for z in range(2):
            assert (reader.read(plane={"C": 0, "Z": z}) == [0, 128, 255]).all()


def test_preblend_ncc_uses_shared_support_and_final_score_takes_priority():
    from lf4d_alignment.overlap_qc import PreblendNcc, _qc_score

    accumulator = PreblendNcc(2)
    slab = accumulator.new_slab()
    slab(0, np.array([0, 2, 9]), np.array([True, True, False]))
    slab(1, np.array([3, 1, 0]), np.array([True, True, True]))
    slab = accumulator.new_slab()
    slab(2, np.array([3, 1, 0]), np.array([True, True, True]))
    assert list(accumulator.results()) == [(-1.0, 2), (None, 0)]
    assert _qc_score({"selected_ncc": .9, "final_preblend_ncc": .1}) == .1
    assert _qc_score({"selected_ncc": .9, "final_preblend_ncc": None}) is None
