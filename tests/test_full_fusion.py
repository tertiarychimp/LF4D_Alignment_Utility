import numpy as np
import SimpleITK as sitk

from lf4d_alignment import full_fusion
from lf4d_alignment.full_fusion import (
    _compare_on_shared_support,
    _improves_ncc,
    _registration_overlap_slabs,
    _lean_correction,
    _pair_shift,
    _reference_grid,
    _reference_slab,
    _source_slab_geometry,
    _straighten_origins,
    assign_mosaic_starts,
)
from lf4d_alignment.overlap_refinement import image, resample_volume_and_support


def test_exactly_ten_pixel_drift_is_not_straightened():
    _, drift, straightened = _lean_correction(
        [np.array([0, 0, 0]), np.array([10, 6, 8])], (1.0, 1.0, 1.0)
    )
    assert drift == 10.0
    assert not straightened


def test_larger_drift_is_straightened_with_smooth_shear():
    tx, drift, straightened = _lean_correction(
        [np.array([0, 0, 0]), np.array([10, 6, 9])], (1.0, 1.0, 1.0)
    )
    assert drift > 10.0
    assert straightened
    # At the top plane the output-to-leaning map reaches the measured drift.
    assert np.allclose(tx.TransformPoint((0.0, 0.0, 10.0)), (9.0, 6.0, 10.0))


def test_straightened_grid_removes_xy_drift_but_keeps_small_padding():
    volumes = [np.zeros((20, 512, 512), np.uint16), np.zeros((20, 512, 512), np.uint16)]
    origins = [np.array([0, 0, 0]), np.array([10, 80, -60])]
    corrected, drift, straightened = _straighten_origins(origins)
    assert straightened and drift == 100.0
    grid = _reference_grid(volumes, corrected, (1.0, 1.0, 1.0), pad_xy=2)
    assert tuple(reversed(grid.GetSize())) == (30, 516, 516)


def test_pair_transform_applies_registration_to_complete_source_coordinates():
    left = np.zeros((20, 24, 24), np.float32)
    left[8:15, 8:15, 8:15] = 1
    right = np.zeros_like(left)
    right[3:10, 6:13, 10:17] = 1
    _, transform, _ = _pair_shift(left, right, dz=5, spacing=(1.0, 1.0, 1.0))
    aligned, support = resample_volume_and_support(right, image(left, (1.0, 1.0, 1.0)), (1.0, 1.0, 1.0), transform)
    assert support.any()
    assert np.corrcoef(left.ravel(), aligned.ravel())[0, 1] > 0.99


def test_mosaic_starts_preserve_relative_physical_xy_placement():
    records = [
        {"absolute_origin_xyz_um": (120.0, 250.0, 4.0)},
        {"absolute_origin_xyz_um": (100.0, 250.0, 4.0)},
        {"absolute_origin_xyz_um": (120.0, 230.0, 4.0)},
    ]
    mosaic = assign_mosaic_starts(records, (0.5, 0.5, 1.0))
    assert mosaic["origin_xy_um"] == [100.0, 230.0]
    assert [record["mosaic_start_xy_px"] for record in records] == [[40, 40], [0, 40], [40, 0]]


def test_reference_slab_keeps_global_physical_z_origin():
    reference = _reference_grid([np.zeros((10, 4, 4), np.uint16)], [np.zeros(3, dtype=int)], (1.0, 1.0, 2.0))
    slab = _reference_slab(reference, 3, 7)

    assert tuple(reversed(slab.GetSize())) == (4, 8, 8)
    assert slab.GetOrigin()[2] == reference.GetOrigin()[2] + 6.0


def test_shared_slab_geometry_derives_edge_weights_from_mapped_source_z():
    reference = _reference_grid([np.zeros((4, 2, 2), np.uint16)], [np.zeros(3, dtype=int)], (1.0, 1.0, 1.0), pad_xy=0)
    sampled_transform, valid, weights = _source_slab_geometry(
        (4, 2, 2), 0, 4, reference, (1.0, 1.0, 1.0), sitk.Transform(3, sitk.sitkIdentity)
    )

    assert sampled_transform.GetDimension() == 3
    assert valid.all()
    assert weights[0, 0, 0] == 0.25
    assert weights[1, 0, 0] == 2.25


def test_metadata_overlap_keeps_all_planes_when_leading_halo_is_clipped(monkeypatch):
    rng = np.random.default_rng(42)
    volume = rng.integers(0, 1024, (229, 12, 12), dtype=np.uint16)
    source = {0: volume[:121], 1: volume[108:]}
    monkeypatch.setattr(full_fusion, "scene_shape_zyx", lambda path, scene, channel: source[scene].shape)
    monkeypatch.setattr(
        full_fusion, "read_scene_slab", lambda path, scene, channel, start, stop: source[scene][start:stop],
    )
    left, right, left_start, right_start, dz = _registration_overlap_slabs(None, 0, 1, 2, 108)
    assert (left_start, right_start, dz) == (103, 0, 5)
    assert left.shape[0] == 18
    assert right.shape[0] == 13
    _, _, qc = _pair_shift(left, right, dz, (1.0, 1.0, 1.0))
    assert qc["overlap_shape_zyx"][0] == 13
    assert qc["bounded_fft_valid_voxels"] == 13 * 12 * 12
    assert np.isclose(qc["selected_ncc"], 1.0)


def test_compare_ncc_on_intersection_includes_valid_zeroes():
    fixed = np.array([100, 0, 1, 2, 3, 100])
    incumbent = (np.array([100, 2, 1, 2, 3, -90]), np.array([1, 1, 1, 1, 1, 0], dtype=bool))
    candidate = (np.array([-90, 0, 1, 2, 3, 100]), np.array([0, 1, 1, 1, 1, 1], dtype=bool))
    before, after, count = _compare_on_shared_support(fixed, incumbent, candidate)
    assert count == 4
    assert before < after
    assert np.isclose(after, 1.0)
    assert _improves_ncc(before, after)
    assert not _improves_ncc(after, after)


def test_affine_with_unchanged_fft_transform_is_not_accepted(monkeypatch):
    fixed = np.tile([4, 2, 0, 6], (5, 4, 1))
    moving = np.tile([1, 3, 0, 1], (5, 4, 1))
    left = np.concatenate((np.zeros((2, 4, 4)), fixed))
    monkeypatch.setattr(full_fusion, "phase_correlation_peaks", lambda *args: [(0, 0, 0)])
    monkeypatch.setattr(full_fusion, "affine_ncc", lambda *args: (sitk.AffineTransform(3), 0.0, {}))

    def unavailable_bspline(*args):
        raise RuntimeError("Test registration stops after affine.")

    monkeypatch.setattr(full_fusion, "bspline_mi", unavailable_bspline)
    _, _, qc = _pair_shift(left, moving, 2, (1.0, 1.0, 1.0))
    affine = qc["global_affine"]
    assert affine["comparison_valid_voxels"] == fixed.size
    assert affine["ncc"] == affine["initializer_ncc"] == qc["bounded_fft_ncc"]
    assert not affine["accepted"]
    assert qc["selected_stage"] == "metadata_translation"


def test_source_slab_bounds_include_interior_nonlinear_z_extrema():
    spacing = (1.0, 1.0, 2.0)
    reference = sitk.Image([5, 5, 4], sitk.sitkUInt8)
    reference.SetSpacing(spacing)
    reference.SetOrigin((0.0, 0.0, 20.0))
    displacement = np.zeros((4, 5, 5, 3), dtype=np.float64)
    displacement[1, 2, 2, 2] = -10.0
    displacement[2, 2, 2, 2] = 18.0
    field = sitk.GetImageFromArray(displacement, isVector=True)
    field.CopyInformation(reference)
    assert full_fusion._source_z_bounds(field, 40, spacing[2]) == (5, 23)
    assert full_fusion._source_z_bounds(field, 20, spacing[2]) == (5, 20)
    assert full_fusion._source_z_bounds(field, 4, spacing[2]) == (0, 0)


def test_affine_trial_projection_enforces_scale_rotation_and_shear():
    from lf4d_alignment.overlap_refinement import _bounded_affine_matrix, affine_plausible

    tx = sitk.AffineTransform(3)
    tx.SetMatrix(_bounded_affine_matrix(
        np.array([0.4, -0.1, 0.3]), np.array([[0.8, 0.45, 0.0], [0.45, 1.3, 0.2], [0.0, 0.2, 1.0]]),
    ).ravel().tolist())
    valid, values = affine_plausible(tx)
    assert valid
    assert min(values["scale_singular_values"]) >= 0.90
    assert max(values["scale_singular_values"]) <= 1.10
    assert values["rotation_degrees"] <= 5.0
    assert values["max_shear"] <= 0.10


def test_refinement_requires_ncc_gain_coverage_and_positive_jacobian():
    accept = full_fusion._accept_refinement
    assert accept(.4, .6, .90, .01)
    assert not accept(.4, .6, .899, .01)
    assert not accept(.4, .6, 1, 0)
    assert not accept(.4, .39, 1, 1)


def test_final_bspline_gate_rejects_decline_on_same_voxels(monkeypatch):
    reference = sitk.Image([4, 1, 1], sitk.sitkUInt8)
    monkeypatch.setattr(full_fusion, "_slab_displacement", lambda transform, slab: transform)
    monkeypatch.setattr(full_fusion, "_source_z_bounds", lambda *args: (0, 1))
    valid = np.ones((1, 1, 4), dtype=bool)
    monkeypatch.setattr(full_fusion, "_source_slab_geometry", lambda *args: (args[-2], valid, None))
    monkeypatch.setattr(full_fusion, "read_scene_slab", lambda *args: None)
    monkeypatch.setattr(full_fusion, "_resample_source_slab", lambda *args: np.array(args[-1]).reshape(1, 1, 4))
    report = full_fusion._validate_final_bspline(
        None, 0, [0, 1], [(1, 1, 4)] * 2,
        ([0, 1, 2, 3], [0, 1, 2, 3], [3, 2, 1, 0]), reference, (1, 1, 1), 1,
    )
    assert report == {"initializer_ncc": 1.0, "candidate_ncc": -1.0, "shared_voxels": 4,
                      "retained_support_fraction": 1.0, "accepted": False}
