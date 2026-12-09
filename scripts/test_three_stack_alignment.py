"""Run native-resolution LF4D experiments on one single-channel Z-column."""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import SimpleITK as sitk
from scipy.signal import correlate
from pylibCZIrw import czi

from lf4d_alignment import full_fusion as fusion
from lf4d_alignment.czi import inspect_czi, source_pixel_dtype
from lf4d_alignment.grouping import group_scenes
from lf4d_alignment.overlap_refinement import (
    affine_plausible, compose, image, mask, resample_volume_and_support,
    tapered_bspline_displacement,
)
from lf4d_alignment.registration import phase_correlation_shift


def training_blocks(shape):
    y, x = np.ogrid[:shape[-2], :shape[-1]]
    return ((y // 64 + x // 64) % 4) != 0


def evaluate(fixed, aligned, support, train):
    return {
        "ncc": fusion._ncc(fixed[support], aligned[support]),
        "valid_voxels": int(support.sum()),
        "held_out_ncc": fusion._ncc(fixed[support & ~train], aligned[support & ~train]),
    }


def candidate_translations(fixed, moving, train):
    ordinary = phase_correlation_shift(fixed, moving, (0, 0, 0), (1, 51, 51))
    wide = phase_correlation_shift(fixed, moving, (0, 0, 0), (4, 64, 64))
    candidates = {(0, 0, 0), ordinary, wide}
    for _, y, x in ((0, 0, 0), ordinary, wide):
        candidates.update((z, y + dy, x + dx) for z in range(-4, 5)
                          for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    # Fixed interior support for every proposal. Sample XY during search.
    region = (slice(4, -4), slice(65, -65, 4), slice(65, -65, 4))
    window = fixed[region]
    keep = np.broadcast_to(train[region[1:]], window.shape)
    result = []
    for z, y, x in sorted(candidates):
        moving_window = moving[4-z:fixed.shape[0]-4-z, 65-y:fixed.shape[1]-65-y:4,
                               65-x:fixed.shape[2]-65-x:4]
        score = fusion._ncc(window[keep], moving_window[keep])
        if score is not None:
            result.append((score, (z, y, x)))
    return sorted(result, reverse=True)


def dense_translation(fixed, moving, train, reference, spacing):
    """Seed from the conventional FFT, then test dense coarse NCC peaks."""
    step = 4
    border = 16
    z_margin = 4
    ref = fixed[z_margin:-z_margin, border*step:-border*step:step, border*step:-border*step:step]
    vol = moving[:, ::step, ::step].astype(np.float64)
    support = np.broadcast_to(train[border*step:-border*step:step, border*step:-border*step:step], ref.shape)
    count = int(support.sum())
    centered = np.where(support, ref - ref[support].mean(), 0)
    weights = support.astype(float)
    ncc_num = correlate(vol, centered, mode="valid", method="fft")
    total = correlate(vol, weights, mode="valid", method="fft")
    squared = correlate(vol**2, weights, mode="valid", method="fft")
    norm = np.sqrt(np.maximum(1e-12, squared - total**2 / count) * np.sum(centered**2))
    searchable = ncc_num / norm
    seed = phase_correlation_shift(fixed, moving, (0, 0, 0), (1, 51, 51))
    shifts = {seed, (0, 0, 0)}
    for _ in range(8):
        z, y, x = map(int, np.unravel_index(searchable.argmax(), searchable.shape))
        shifts.add((z_margin-z, (border-y)*step, (border-x)*step))
        searchable[max(0,z-1):z+2, max(0,y-2):y+3, max(0,x-2):x+3] = -np.inf
    base_pixels, base_support = resample_volume_and_support(
        moving, reference, spacing, fusion._translation_from_shift(seed, spacing),
    )
    results = []
    for shift in sorted(shifts):
        tx = fusion._translation_from_shift(shift, spacing)
        pixels, support = resample_volume_and_support(moving, reference, spacing, tx)
        common = support & base_support & train
        previous = fusion._ncc(fixed[common], base_pixels[common])
        score = fusion._ncc(fixed[common], pixels[common])
        if previous is not None and score is not None and (support & base_support).sum() >= .8 * base_support.sum():
            results.append((score - previous, shift))
    return sorted(results, reverse=True)


def optimize(fixed, moving, support, train, spacing, transform, nonlinear):
    ref, mov = image(fixed, spacing), image(moving, spacing)
    method = sitk.ImageRegistrationMethod()
    if nonlinear:
        method.SetMetricAsMattesMutualInformation(32)
    else:
        method.SetMetricAsCorrelation()
    method.SetMetricFixedMask(mask(np.broadcast_to(train, fixed.shape), spacing))
    method.SetMetricMovingMask(mask(support, spacing))
    method.SetInterpolator(sitk.sitkLinear)
    method.SetOptimizerAsRegularStepGradientDescent(
        0.15 if nonlinear else 0.4, 0.005, 30, gradientMagnitudeTolerance=1e-8,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel([2, 1])
    method.SetSmoothingSigmasPerLevel([1, 0])
    method.SetInitialTransform(transform, inPlace=False)
    registered = method.Execute(ref, mov)
    return registered, method.GetOptimizerStopConditionDescription()


def register_variant(mode, left, right, dz, spacing):
    started = perf_counter()
    depth = min(left.shape[0] - dz, right.shape[0])
    fixed, moving = left[dz:dz + depth], right[:depth]
    ref = image(fixed, spacing)
    train = training_blocks(fixed.shape)
    proposals = (dense_translation(fixed, moving, train, ref, spacing) if mode == "dense"
                 else candidate_translations(fixed, moving, train))
    _, shift = proposals[0]
    selected = fusion._translation_from_shift(shift, spacing)
    selected_pixels, selected_support = resample_volume_and_support(moving, ref, spacing, selected)
    stages = {"translation": evaluate(fixed, selected_pixels, selected_support, train)}
    local = None

    def compare(name, candidate, plausible=True):
        nonlocal selected_pixels, selected_support
        pixels, support = resample_volume_and_support(moving, ref, spacing, candidate)
        common = support & selected_support
        training = common & train
        old = fusion._ncc(fixed[training], selected_pixels[training])
        new = fusion._ncc(fixed[training], pixels[training])
        accepted = (plausible and common.sum() >= 0.9 * selected_support.sum()
                    and fusion._improves_ncc(old, new))
        stages[name] = {**evaluate(fixed, pixels, common, train), "accepted": bool(accepted),
                        "incumbent_training_ncc": old, "candidate_training_ncc": new}
        if accepted:
            selected_pixels, selected_support = pixels, support
        return accepted

    if mode in {"global", "bspline", "dense"}:
        center = ref.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2 for n in ref.GetSize()])
        for name in ("rigid", "affine"):
            if name == "rigid":
                tx = sitk.Euler3DTransform()
                tx.SetCenter(center)
                tx.SetTranslation(selected.TransformPoint((0., 0., 0.)))
            else:
                tx = sitk.AffineTransform(3)
                tx.SetCenter(center)
                anchor = np.array(selected.TransformPoint(center))
                matrix = np.column_stack([
                    np.array(selected.TransformPoint(tuple(np.array(center) + offset))) - anchor
                    for offset in np.eye(3)
                ])
                tx.SetMatrix(matrix.ravel().tolist())
                tx.SetTranslation((anchor - center).tolist())
            try:
                candidate, stop = optimize(fixed, moving, np.ones_like(moving, dtype=bool),
                                           train, spacing, tx, False)
                plausible = affine_plausible(candidate)[0] if name == "affine" else (
                    max(abs(v) for v in candidate.GetParameters()[:3]) < np.deg2rad(10)
                )
                if compare(name, candidate, plausible):
                    selected = candidate
                stages[name]["optimizer_stop"] = stop
            except RuntimeError as error:
                stages[name] = {"error": str(error)}
    if mode in {"bspline", "dense"}:
        try:
            tx = sitk.BSplineTransformInitializer(ref, [3, 3, 1])
            fitted, stop = optimize(fixed, selected_pixels, selected_support, train, spacing, tx, True)
            if compare("coarse_bspline", compose(selected, fitted)):
                local = tapered_bspline_displacement(fitted, left, spacing, (dz, 0, 0), depth, 1)
            stages["coarse_bspline"]["optimizer_stop"] = stop
        except RuntimeError as error:
            stages["coarse_bspline"] = {"error": str(error)}
    selected_metrics = evaluate(fixed, selected_pixels, selected_support, train)
    selected_stage = next((name for name, item in reversed(stages.items()) if item.get("accepted")), "translation")
    transform = compose(selected, fusion._translation_from_shift((dz, 0, 0), spacing))
    if local is not None:
        transform = compose(transform, local)
    return (dz + shift[0], shift[1], shift[2]), transform, {
        "overlap_shape_zyx": list(fixed.shape), "fft_seconds": perf_counter() - started,
        "selected_stage": selected_stage, "selected_ncc": selected_metrics["ncc"],
        "selected_metrics": selected_metrics, "stages": stages,
        "proposal_score": "gain_vs_fft" if mode == "dense" else "sampled_training_ncc",
        "translation_proposals": [{"score": ncc, "shift_zyx": shift} for ncc, shift in proposals[:8]],
    }


class Moments:
    """Streaming pairwise Pearson statistics on the final preblend grid."""
    def __init__(self):
        self.sums = np.zeros(6, dtype=np.float64)

    def add(self, a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        self.sums += [len(a), a.sum(), b.sum(), np.dot(a, a), np.dot(b, b), np.dot(a, b)]

    def report(self):
        n, a, b, aa, bb, ab = self.sums
        coefficient = None
        if n > 1:
            denominator = (aa - a*a/n) * (bb - b*b/n)
            if denominator > 0:
                coefficient = float((ab - a*b/n) / np.sqrt(denominator))
        return {"ncc": coefficient, "valid_voxels": int(n)}


def run_variant(input_czi, output, stage_root, prefix, mode):
    started = perf_counter()
    meta = inspect_czi(input_czi)
    spacing = meta.voxel_size_um
    groups = group_scenes(input_czi, tolerance_um=spacing[0] * 50)
    if len(groups) != 1 or [item.scene for item in groups[0]] != [1, 2, 0]:
        raise ValueError("Expected ZEN scenes 2, 3, 1 in one Z-column.")
    dtype = source_pixel_dtype(input_czi)
    with TemporaryDirectory(dir=stage_root, prefix="lf4d-three-stack-") as scratch:
        root = Path(scratch)
        fused, review, qc = [root / f"{prefix}_{name}.czi" for name in ("fused", "unfused_review", "ncc_qc")]
        names = {0: "Lower - ZEN scene 2", 1: "Middle - ZEN scene 3", 2: "Upper - ZEN scene 1"}
        display = {
            i: czi.ChannelDisplaySettingsDataClass(
                True, czi.TintingMode.Color, czi.Rgb8Color(*rgb), 0.0, 1.0,
            ) for i, rgb in enumerate(((255, 0, 0), (0, 255, 0), (255, 0, 0)))
        }
        moments = [(Moments(), Moments()) for _ in range(2)]
        with czi.create_czi(str(review), compression_options="zstd0:ExplicitLevel=1") as writer:
            def observe(start, reference, scenes):
                shape = tuple(reversed(reference.GetSize()))
                for i, (full, held_out) in enumerate(moments):
                    if i not in scenes or i + 1 not in scenes:
                        continue
                    a, sa, tx, src_start, src_stop = scenes[i]
                    b, sb, *_ = scenes[i + 1]
                    valid = sa & sb
                    full.add(a[valid], b[valid])
                    # Project the held-out blocks from the fixed source's XY
                    # coordinates using the very same transform as its pixels.
                    block_shape = (src_stop - src_start, 512, 512)
                    held_in_source = np.broadcast_to(~training_blocks(block_shape), block_shape)
                    source_mask = mask(held_in_source, spacing)
                    source_mask.SetOrigin((0.0, 0.0, src_start * spacing[2]))
                    held = sitk.GetArrayFromImage(sitk.Resample(
                        source_mask, reference, tx, sitk.sitkNearestNeighbor, 0,
                    )).astype(bool)
                    valid &= held
                    held_out.add(a[valid], b[valid])
                for index in names:
                    if index in scenes:
                        image, valid, *_ = scenes[index]
                        planes = np.where(valid, image, 0)
                        if np.issubdtype(dtype, np.integer):
                            limits = np.iinfo(dtype)
                            planes = np.clip(np.rint(planes), limits.min, limits.max)
                        planes = planes.astype(dtype)
                    else:
                        planes = np.zeros(shape, dtype=dtype)
                    for offset, plane in enumerate(planes):
                        writer.write(plane, plane={"C": index, "Z": start + offset})
            args = (str(input_czi), 0, spacing, groups[0], 0, str(fused),
                    "zstd0:ExplicitLevel=1", 4, str(root / "progress"), 8)
            if mode == "baseline":
                record = fusion._fuse_one_column_slabbed(*args, qc_scratch=scratch, review_slab=observe)
            else:
                with patch.object(fusion, "_pair_shift", lambda *args: register_variant(mode, *args)):
                    record = fusion._fuse_one_column_slabbed(*args, qc_scratch=scratch, review_slab=observe)
            writer.write_metadata(
                document_name="LF4D unfused alignment review", channel_names=names, display_settings=display,
                **{f"scale_{axis}": pitch * 1e-6 for axis, pitch in zip("xyz", spacing)},
                custom_attributes={f"LF4DOrigin{axis}Um": value for axis, value
                                   in zip("XYZ", record["absolute_origin_xyz_um"])},
            )
        seams = []
        for pair, (full, held_out) in zip(record["pairs"], moments):
            seams.append({"zen_pair": [pair["left"] + 1, pair["right"] + 1],
                          **full.report(), "held_out": held_out.report(), "registration": dict(pair)})
            pair["selected_ncc"] = full.report()["ncc"]
        mosaic = fusion.assign_mosaic_starts([record], spacing)
        qc_meta = fusion.write_overlap_qc(qc, root, [record], mosaic)
        shape = tuple(record["fused_shape_zyx"])
        for artifact, channels, expected_shape in ((fused, 1, shape), (review, 3, shape),
                                                    (qc, 1, tuple(qc_meta["shape_zyx"]))):
            with czi.open_czi(str(artifact)) as reader:
                bounds = reader.total_bounding_box
                assert tuple(bounds[axis][1] - bounds[axis][0] for axis in "ZYX") == expected_shape
                assert bounds["C"] == (0, channels)
                for channel in range(channels):
                    plane = reader.read(plane={"Z": expected_shape[0] // 2, "C": channel})
                    assert plane.shape[:2] == expected_shape[1:]
                    if artifact == qc:
                        assert plane.shape[-1] == 3
        result = {"test": prefix, "mode": mode, "fused_shape_zyx": shape,
                  "qc_shape_zyx": qc_meta["shape_zyx"], "seams": seams,
                  "elapsed_seconds": perf_counter() - started}
        report = json.dumps(result, indent=2, allow_nan=False) + "\n"
        output.mkdir(parents=True, exist_ok=True)
        for artifact in (fused, review, qc):
            with artifact.open("rb") as source, (output / artifact.name).open("xb") as destination:
                shutil.copyfileobj(source, destination)
        with (output / f"{prefix}_results.json").open("x", encoding="utf-8") as handle:
            handle.write(report)
        print(prefix, [(p["zen_pair"], p["ncc"], p["held_out"]["ncc"]) for p in seams], flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage-root", required=True, type=Path)
    parser.add_argument("--mode", choices=["baseline", "translation", "global", "bspline", "dense"], action="append")
    parser.add_argument("--start-number", type=int)
    args = parser.parse_args()
    numbers = [int(match[1]) for p in args.output.glob("test*")
               if (match := re.match(r"test(\d+)_", p.name))]
    number = args.start_number or max(numbers, default=0) + 1
    if number <= max(numbers, default=0):
        parser.error("Start number must exceed the existing test numbers.")
    source, _ = fusion.prepare_nvme_stage(args.source, args.stage_root)
    modes = args.mode or ["baseline", "translation", "global", "bspline"]
    results = []
    for index, mode in enumerate(modes, number):
        results.append(run_variant(source, args.output, args.stage_root, f"test{index}_{mode}", mode))
    if not args.mode:
        winner = max(results, key=lambda result: min(
            p["ncc"] if p["ncc"] is not None else -1 for p in result["seams"]
        ))
        run_variant(source, args.output, args.stage_root, f"test{number + len(modes)}_repeat_{winner['mode']}", winner["mode"])


if __name__ == "__main__":
    main()
