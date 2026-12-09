"""CLI used by Docker locally and, later, by the CZMAC bridge."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from time import perf_counter

import numpy as np
import typer

from .benchmark import binomial_downsample_xy
from .deformation_runner import run_translation_benchmark
from .workflow_dry_run import run as run_workflow_dry_run, run_matching_corpus
from .gated_evaluation import run as run_gated_evaluation
from .full_fusion import run_parallel_tiles
from .full_fusion import run_non_slab_parallel_tiles
from .czi import (
    inspect_czi,
    read_scene_stack,
    read_single_stack,
    scene_absolute_position_um,
    write_multi_scene_czi,
    write_single_stack_czi,
)
from .export import czi_export_record
from .fusion import fuse_translation, r_squared
from .group_fusion import fuse_group, write_ncc_czt
from .grouping import group_scenes
from .manifest import save_result
from .metadata_overlay import render_selected_metadata_overlays
from .models import JobManifest
from .parallel_groups import align_groups_parallel
from .registration import overlap_slices, phase_correlation_shift

app = typer.Typer(no_args_is_help=True)


@app.command("render-metadata-overlays")
def render_metadata_overlays(
    input_czi: Path,
    output: Path = typer.Option(..., "--output", help="Directory for metadata-only PNG overlays."),
) -> None:
    """Render the four agreed adjacent-stack metadata-only overlay triptychs."""
    result = render_selected_metadata_overlays(input_czi, output)
    typer.echo(f"Metadata overlays complete: {len(result['pairs'])} PNGs in {output}")


@app.command("fuse-czi-columns-gpu")
def fuse_czi_columns_gpu(
    input_czi: Path, registration_channel: int = typer.Option(..., min=0),
    output: Path = typer.Option(..., "--output"), slab_depth: int = typer.Option(16, min=1),
    compression_options: str = typer.Option("zstd0:ExplicitLevel=1"),
    write_unstraightened_debug: bool = typer.Option(False, "--write-unstraightened-debug/--no-unstraightened-debug"),
) -> None:
    """Reject the retired whole-volume GPU fusion path.

    The historical implementation allocates full columns and does not honor
    the required NVMe staging contract.  Keeping a visible command that can
    produce nonconforming output would undermine the bounded production path;
    GPU acceleration can be reintroduced only behind the same slab API.
    """
    del input_czi, registration_channel, output, slab_depth, compression_options, write_unstraightened_debug
    raise typer.BadParameter(
        "The legacy GPU full-volume workflow is disabled. Use "
        "'fuse-czi-columns --nvme-stage-root …' for bounded production fusion."
    )


@app.command("fuse-czi-columns")
def fuse_czi_columns(
    input_czi: Path, registration_channel: int = typer.Option(..., min=0),
    output: Path = typer.Option(..., "--output"), nvme_stage_root: Path = typer.Option(..., "--nvme-stage-root"),
    max_slab_depth: int = typer.Option(16, min=1), max_workers: int | None = typer.Option(None, min=1),
    native_threads_per_worker: int | None = typer.Option(None, min=1),
    cuda_enabled: bool = typer.Option(False, "--cuda-enabled/--no-cuda-enabled"),
    write_unfused_review: bool = typer.Option(False, "--write-unfused-review"),
) -> None:
    """Fuse CZI columns through the bounded slab production workflow."""
    result = run_parallel_tiles(
        input_czi, registration_channel, output, max_slab_depth=max_slab_depth, max_workers=max_workers,
        native_threads_per_worker=native_threads_per_worker, nvme_stage_root=nvme_stage_root,
        cuda_enabled=cuda_enabled, write_unfused_review=write_unfused_review,
    )
    typer.echo(json.dumps(result))


@app.command("fuse-czi-columns-parallel")
def fuse_czi_columns_parallel(input_czi: Path, registration_channel: int = typer.Option(..., min=0),
                              output: Path = typer.Option(..., "--output"),
                              compression_options: str = typer.Option("zstd0:ExplicitLevel=1"),
                              write_unstraightened_debug: bool = typer.Option(False, "--write-unstraightened-debug/--no-unstraightened-debug"),
                              max_slab_depth: int = typer.Option(16, min=1),
                              max_workers: int | None = typer.Option(None, min=1),
                              native_threads_per_worker: int | None = typer.Option(None, min=1),
                              nvme_stage_root: Path = typer.Option(..., "--nvme-stage-root"),
                              cuda_enabled: bool = typer.Option(False, "--cuda-enabled/--no-cuda-enabled"),
                              write_unfused_review: bool = typer.Option(False, "--write-unfused-review")) -> None:
    """Fuse corrected CZI tiles with bounded Z slabs and memory-aware scheduling."""
    result = run_parallel_tiles(
        input_czi, registration_channel, output, compression_options, write_unstraightened_debug,
        max_slab_depth, max_workers, native_threads_per_worker, nvme_stage_root, cuda_enabled,
        write_unfused_review=write_unfused_review,
    )
    typer.echo(json.dumps(result))


@app.command("benchmark-cpu-whole-column")
def benchmark_cpu_whole_column(
    input_czi: Path, registration_channel: int = typer.Option(..., min=0),
    output: Path = typer.Option(..., "--output"), nvme_stage_root: Path = typer.Option(..., "--nvme-stage-root"),
    max_workers: int | None = typer.Option(None, min=1),
    native_threads_per_worker: int | None = typer.Option(None, min=1),
    allow_unsafe_workers: bool = typer.Option(False, "--allow-unsafe-workers"),
) -> None:
    """Run the benchmark-only CPU whole-column path; GPU is never enabled."""
    result = run_non_slab_parallel_tiles(
        input_czi, registration_channel, output, max_workers=max_workers,
        native_threads_per_worker=native_threads_per_worker, nvme_stage_root=nvme_stage_root,
        allow_unsafe_workers=allow_unsafe_workers,
    )
    typer.echo(json.dumps(result))


@app.command("benchmark-translations")
def benchmark_translations(
    reference: Path,
    benchmark_dir: Path = typer.Option(..., "--benchmark-dir", help="Artificial deformation benchmark root."),
    output: Path = typer.Option(..., "--output", help="Directory for serial benchmark results."),
) -> None:
    """Align one reference against only its matching artificial translation cases."""
    results = run_translation_benchmark(reference, benchmark_dir, output)
    typer.echo(f"Translation benchmark complete: {len(results)} cases in {output}")


@app.command("dry-run-workflows")
def dry_run_workflows(reference: Path, moving: Path, output: Path = typer.Option(..., "--output")) -> None:
    """Run the agreed seven workflows serially for one reference/deformation pair."""
    results = run_workflow_dry_run(reference, moving, output)
    typer.echo(f"Eight-workflow dry run complete: {len(results)} workflows in {output}")


@app.command("evaluate-workflows")
def evaluate_workflows(
    reference: Path,
    benchmark_dir: Path = typer.Option(..., "--benchmark-dir"),
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Run all seven workflows against every matching artificial control/deformation case."""
    results = run_matching_corpus(reference, benchmark_dir, output)
    typer.echo(f"Workflow evaluation complete: {len(results)} case/workflow results in {output}")


@app.command("evaluate-gated-workflow")
def evaluate_gated_workflow(reference: Path, benchmark_dir: Path = typer.Option(..., "--benchmark-dir"), output: Path = typer.Option(..., "--output")) -> None:
    """Evaluate the metadata/FFT/ANTS-affine/B-spline gated workflow."""
    results = run_gated_evaluation(reference, benchmark_dir, output)
    typer.echo(f"Gated evaluation complete: {len(results)} cases in {output}")


@app.command()
def inspect(inputs: list[Path], output: Path | None = None) -> None:
    """Inspect CZI dimensions without processing the real LF4D data."""
    result = [inspect_czi(path).model_dump(mode="json") for path in inputs]
    if output:
        save_result({"volumes": result}, output)
    typer.echo(json.dumps(result, indent=2))


@app.command()
def register(
    reference: Path,
    moving: Path,
    output: Path = typer.Option(..., "--output", help="Directory for generated job artifacts."),
    quality_mode: str = "balanced",
    metadata_baseline_zyx: str | None = typer.Option(
        None, "--metadata-baseline-zyx", help="Required Z,Y,X placement when CZI block metadata is absent."
    ),
    write_intermediate: bool = typer.Option(False, "--write-intermediate", help="Write fused_intermediate.npy for debugging."),
) -> None:
    """Run the synthetic baseline: inspect, FFT-shift, fuse, and emit QC artifacts."""
    output.mkdir(parents=True, exist_ok=True)
    manifest = JobManifest(
        job_id=str(uuid.uuid4()), inputs=[reference, moving], output_dir=output, quality_mode=quality_mode
    )
    reference_metadata = inspect_czi(reference)
    moving_metadata = inspect_czi(moving)
    if reference_metadata.voxel_size_um != moving_metadata.voxel_size_um:
        raise typer.BadParameter("Input voxel scaling must match for the initial single-stack workflow.")
    reference_volume = read_single_stack(reference)
    moving_volume = read_single_stack(moving)
    if reference_volume.shape != moving_volume.shape:
        raise typer.BadParameter("Initial synthetic workflow requires equal volume shapes.")
    if metadata_baseline_zyx is None:
        try:
            reference_position = scene_absolute_position_um(reference, 0)
            moving_position = scene_absolute_position_um(moving, 0)
            if reference_metadata.voxel_size_um is None:
                raise ValueError("missing voxel scaling")
            baseline_shift = tuple(int(round(delta / scale)) for delta, scale in zip(
                (moving_position[2] - reference_position[2], moving_position[1] - reference_position[1],
                 moving_position[0] - reference_position[0]),
                (reference_metadata.voxel_size_um[2], reference_metadata.voxel_size_um[1],
                 reference_metadata.voxel_size_um[0]),
            ))
        except ValueError as error:
            raise typer.BadParameter(
                "Multi-file registration requires block or synthetic absolute metadata, or --metadata-baseline-zyx=Z,Y,X."
            ) from error
    else:
        try:
            baseline_shift = tuple(int(value) for value in metadata_baseline_zyx.split(","))
        except ValueError as error:
            raise typer.BadParameter("metadata baseline must be three comma-separated integer Z,Y,X values.") from error
        if len(baseline_shift) != 3:
            raise typer.BadParameter("metadata baseline must be three comma-separated integer Z,Y,X values.")
    limits = (
        max(1, int(round(reference_volume.shape[0] * 0.03))),
        max(1, int(round(reference_volume.shape[1] * 0.05))),
        max(1, int(round(reference_volume.shape[2] * 0.05))),
    )
    shift = phase_correlation_shift(reference_volume, moving_volume, baseline_shift, limits)
    fused = fuse_translation(reference_volume, moving_volume, shift)
    if write_intermediate:
        np.save(output / "fused_intermediate.npy", fused)
    fused_czi = output / "fused.czi"
    export_timings = write_single_stack_czi(fused_czi, fused, reference_metadata.voxel_size_um)
    save_result(
        {
            "manifest": manifest.model_dump(mode="json"),
            "stage": "fft-translation-baseline",
            "metadata_baseline_shift_zyx_pixels": baseline_shift,
            "fft_hard_limit_zyx_pixels": limits,
            "shift_zyx_pixels": shift,
            "fft_refinement_from_metadata_zyx_pixels": tuple(
                refined - baseline for refined, baseline in zip(shift, baseline_shift)
            ),
            "r_squared_overlap": r_squared(reference_volume, moving_volume, shift),
            "fused_intermediate": "fused_intermediate.npy" if write_intermediate else None,
            "czi_output": fused_czi.name,
            "czi_export": czi_export_record(fused_czi, fused.shape, export_timings),
            "czi_output_status": "written; verify ZEN display metadata during bridge integration",
        },
        output / "job.json",
    )
    typer.echo(f"Synthetic baseline complete: {output / 'job.json'}")


@app.command("register-scenes")
def register_scenes(
    input_czi: Path,
    output: Path = typer.Option(..., "--output", help="Directory for generated job artifacts."),
    reference_scene: int = typer.Option(0, min=0),
    moving_scene: int = typer.Option(1, min=0),
    write_intermediate: bool = typer.Option(False, "--write-intermediate", help="Write fused_intermediate.npy for debugging."),
) -> None:
    """Fuse two scenes from one single-channel CZI into a single-scene CZI."""
    if reference_scene == moving_scene:
        raise typer.BadParameter("Reference and moving scenes must differ.")
    output.mkdir(parents=True, exist_ok=True)
    metadata = inspect_czi(input_czi)
    reference_volume = read_scene_stack(input_czi, reference_scene)
    moving_volume = read_scene_stack(input_czi, moving_scene)
    if reference_volume.shape != moving_volume.shape:
        raise typer.BadParameter("Initial multi-scene workflow requires equal scene dimensions.")
    if metadata.voxel_size_um is None:
        raise typer.BadParameter("Scene alignment requires CZI physical voxel scaling metadata.")
    reference_position_xyz = scene_absolute_position_um(input_czi, reference_scene)
    moving_position_xyz = scene_absolute_position_um(input_czi, moving_scene)
    baseline_shift = tuple(
        int(round(delta / scale))
        for delta, scale in zip(
            (moving_position_xyz[2] - reference_position_xyz[2],
             moving_position_xyz[1] - reference_position_xyz[1],
             moving_position_xyz[0] - reference_position_xyz[0]),
            (metadata.voxel_size_um[2], metadata.voxel_size_um[1], metadata.voxel_size_um[0]),
        )
    )
    limits = (
        int(round(reference_volume.shape[0] * 0.03)),
        int(round(reference_volume.shape[1] * 0.05)),
        int(round(reference_volume.shape[2] * 0.05)),
    )
    shift = phase_correlation_shift(reference_volume, moving_volume, baseline_shift, limits)
    fused = fuse_translation(reference_volume, moving_volume, shift)
    fused_czi = output / "fused_single_scene.czi"
    export_timings = write_single_stack_czi(fused_czi, fused, metadata.voxel_size_um)
    if write_intermediate:
        np.save(output / "fused_intermediate.npy", fused)
    physical_shift_um = (
        tuple(float(pixel * scale) for pixel, scale in zip(shift[::-1], metadata.voxel_size_um))
        if metadata.voxel_size_um
        else None
    )
    save_result(
        {
            "source": input_czi,
            "source_scenes": {"reference": reference_scene, "moving": moving_scene},
            "stage": "two-scene-fft-translation-baseline",
            "source_shape_zyx": reference_volume.shape,
            "output_shape_zyx": fused.shape,
            "voxel_size_um_xyz": metadata.voxel_size_um,
            "absolute_stage_position_um_xyz": {
                "reference": reference_position_xyz,
                "moving": moving_position_xyz,
            },
            "metadata_baseline_shift_zyx_pixels": baseline_shift,
            "fft_hard_limit_zyx_pixels": limits,
            "shift_zyx_pixels": shift,
            "fft_refinement_from_metadata_zyx_pixels": tuple(
                int(refined - baseline) for refined, baseline in zip(shift, baseline_shift)
            ),
            "shift_xyz_um": physical_shift_um,
            "r_squared_overlap": r_squared(reference_volume, moving_volume, shift),
            "fused_intermediate": "fused_intermediate.npy" if write_intermediate else None,
            "czi_output": fused_czi.name,
            "czi_export": czi_export_record(fused_czi, fused.shape, export_timings),
            "czi_output_status": "single scene written; review in ZEN before production use",
        },
        output / "job.json",
    )
    typer.echo(f"Two-scene fusion complete: {fused_czi}")


@app.command("benchmark-overlap-downsampling")
def benchmark_overlap_downsampling(
    input_czi: Path,
    output: Path = typer.Option(..., "--output", help="Directory for benchmark artifacts."),
    reference_scene: int = typer.Option(0, min=0),
    moving_scene: int = typer.Option(1, min=0),
) -> None:
    """Create metadata-overlap datasets and time binomial downsampling plus FFT."""
    output.mkdir(parents=True, exist_ok=True)
    metadata = inspect_czi(input_czi)
    if metadata.voxel_size_um is None:
        raise typer.BadParameter("Benchmark requires CZI physical voxel scaling metadata.")
    reference = read_scene_stack(input_czi, reference_scene)
    moving = read_scene_stack(input_czi, moving_scene)
    reference_position = scene_absolute_position_um(input_czi, reference_scene)
    moving_position = scene_absolute_position_um(input_czi, moving_scene)
    baseline_shift = tuple(
        int(round(delta / scale))
        for delta, scale in zip(
            (moving_position[2] - reference_position[2],
             moving_position[1] - reference_position[1],
             moving_position[0] - reference_position[0]),
            (metadata.voxel_size_um[2], metadata.voxel_size_um[1], metadata.voxel_size_um[0]),
        )
    )
    reference_slice, moving_slice = overlap_slices(reference.shape, baseline_shift)
    reference_overlap = reference[reference_slice]
    moving_overlap = moving[moving_slice]
    results: list[dict] = []
    for factor in (1, 2, 3):
        started = perf_counter()
        reference_level = binomial_downsample_xy(reference_overlap, factor)
        moving_level = binomial_downsample_xy(moving_overlap, factor)
        resample_seconds = perf_counter() - started
        limits = (
            max(1, int(round(reference_level.shape[0] * 0.03))),
            max(1, int(round(reference_level.shape[1] * 0.05))),
            max(1, int(round(reference_level.shape[2] * 0.05))),
        )
        started = perf_counter()
        refinement = phase_correlation_shift(
            reference_level, moving_level, initial_shift=(0, 0, 0), max_deviation=limits
        )
        fft_seconds = perf_counter() - started
        level_dir = output / f"xy_{factor}x"
        level_dir.mkdir(exist_ok=True)
        started = perf_counter()
        np.save(level_dir / "reference_overlap.npy", reference_level)
        np.save(level_dir / "moving_overlap.npy", moving_level)
        write_seconds = perf_counter() - started
        results.append(
            {
                "xy_downsample_factor": factor,
                "binomial_kernel": "[1, 4, 6, 4, 1] / 16 applied separably in Y and X",
                "shape_zyx": reference_level.shape,
                "resample_seconds": resample_seconds,
                "artifact_write_seconds": write_seconds,
                "fft_seconds": fft_seconds,
                "fft_refinement_shift_zyx_pixels_at_level": refinement,
                "fft_hard_limit_zyx_pixels_at_level": limits,
            }
        )
    save_result(
        {
            "source": input_czi,
            "source_scenes": {"reference": reference_scene, "moving": moving_scene},
            "metadata_baseline_shift_zyx_pixels": baseline_shift,
            "metadata_overlap_shape_zyx": reference_overlap.shape,
            "voxel_size_um_xyz": metadata.voxel_size_um,
            "levels": results,
        },
        output / "benchmark.json",
    )
    typer.echo(f"Downsampling benchmark complete: {output / 'benchmark.json'}")


@app.command("plan-groups")
def plan_groups(input_czi: Path, output: Path = typer.Option(..., "--output")) -> None:
    """Create a metadata-derived parallel group manifest for a multi-scene CZI."""
    metadata = inspect_czi(input_czi)
    groups = group_scenes(input_czi)
    depth_um = (metadata.voxel_size_um or (0, 0, 0))[2] * dict(zip(metadata.axes, metadata.shape)).get("Z", 0)
    payload = {"source": input_czi, "scene_groups": []}
    for index, group in enumerate(groups):
        pairs = []
        for left, right in zip(group, group[1:]):
            delta = right.z_um - left.z_um
            pairs.append({"left_scene": left.scene, "right_scene": right.scene,
                          "z_delta_um": delta, "has_image_overlap": delta < depth_um})
        payload["scene_groups"].append({"group_id": index, "xy_um": [group[0].x_um, group[0].y_um],
                                        "scenes_low_to_high_z": [item.scene for item in group], "pairs": pairs})
    save_result(payload, output)
    typer.echo(f"Group manifest complete: {output}")


@app.command("align-groups")
def align_groups(input_czi: Path, manifest: Path, output: Path = typer.Option(..., "--output"), workers: int = 3) -> None:
    """Run independent XY groups in parallel and adjacent pairs sequentially per group."""
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    save_result({"source": input_czi, "workers": workers, "groups": align_groups_parallel(input_czi, payload, workers)}, output)
    typer.echo(f"Parallel group alignment complete: {output}")


@app.command("fuse-groups")
def fuse_groups(
    input_czi: Path,
    manifest: Path,
    output: Path = typer.Option(..., "--output"),
    workers: int = 3,
) -> None:
    """Align independent XY groups, emit NCC table, then fuse each group in Z."""
    output.mkdir(parents=True, exist_ok=True)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    metadata = inspect_czi(input_czi)
    if metadata.voxel_size_um is None:
        raise typer.BadParameter("Group fusion requires CZI physical voxel scaling metadata.")
    alignment = {"source": str(input_czi), "workers": workers, "groups": align_groups_parallel(input_czi, payload, workers)}
    save_result(alignment, output / "alignment.json")
    write_ncc_czt(output / "alignment-ncc.czt", alignment)
    groups_by_id = {item["group_id"]: item for item in payload["scene_groups"]}
    fused = [fuse_group(input_czi, groups_by_id[result["group_id"]], result, metadata.voxel_size_um, output)
             for result in alignment["groups"]]
    save_result({"source": str(input_czi), "alignment": "alignment.json", "ncc_table": "alignment-ncc.czt", "fused_groups": fused}, output / "fusion-job.json")
    typer.echo(f"Group fusion complete: {output / 'fusion-job.json'}")


@app.command("package-fused-scenes")
def package_fused_scenes(
    source_czi: Path,
    fusion_job: Path,
    output: Path = typer.Option(..., "--output"),
) -> None:
    """Package per-XY fused CZI files into one multi-scene CZI with retained XYZ metadata."""
    from aicspylibczi import CziFile

    job = json.loads(fusion_job.read_text(encoding="utf-8"))
    metadata = inspect_czi(source_czi)
    if metadata.voxel_size_um is None:
        raise typer.BadParameter("Packaging requires physical voxel scaling metadata.")
    volumes: list[np.ndarray] = []
    positions: list[tuple[float, float, float]] = []
    for group in sorted(job["fused_groups"], key=lambda item: item["group_id"]):
        fused_path = fusion_job.parent / group["output_czi"]
        volume = np.squeeze(CziFile(str(fused_path)).read_image(S=0)[0]).astype(np.float32)
        volumes.append(volume)
        first_source_scene = group["scenes_low_to_high_z"][0]
        positions.append(scene_absolute_position_um(source_czi, first_source_scene))
    write_multi_scene_czi(output, volumes, metadata.voxel_size_um, positions)
    save_result({"source": str(source_czi), "fusion_job": str(fusion_job), "output": str(output),
                 "scene_count": len(volumes), "scene_absolute_position_um_xyz": positions}, output.with_suffix(".json"))
    typer.echo(f"Three-scene CZI written: {output}")


if __name__ == "__main__":
    app()

