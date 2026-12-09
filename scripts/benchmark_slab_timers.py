"""Validate the slab timers and run one instrumented nine-tile condition."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

import benchmark_slab_depth as benchmark


STAGES = ("read_and_cache_seconds", "resample_blend_seconds", "compression_write_seconds")


def synthetic_measurement(delayed_stage=None, delay=0.0):
    def wait(stage):
        if stage == delayed_stage:
            sleep(delay)

    def read(*_args):
        wait(STAGES[0])
        return np.ones((1, 2, 2), dtype=np.uint16)

    def write(_path, slabs):
        for slab in slabs:
            wait(STAGES[2])
            np.testing.assert_array_equal(slab, np.ones((1, 2, 2), dtype=np.uint16))

    def worker():
        def slabs():
            slab = benchmark.full_fusion.read_scene_slab(None, 0, 0, 0, 1)
            wait(STAGES[1])
            yield slab

        started = perf_counter()
        benchmark.full_fusion.write_single_tile_slabs_czi(None, slabs())
        return {"tile_write_seconds": perf_counter() - started}

    fusion = benchmark.full_fusion
    with (
        patch.multiple(benchmark, original_worker=worker, original_read=read, original_writer=write),
        patch.multiple(fusion, read_scene_slab=fusion.read_scene_slab,
                       write_single_tile_slabs_czi=fusion.write_single_tile_slabs_czi),
    ):
        result = benchmark.instrumented_worker()
    times = {stage: result["slab_benchmark"][stage] for stage in STAGES}
    error = abs(sum(times.values()) - result["tile_write_seconds"])
    if error > 1e-9 or min(times.values()) < 0:
        raise RuntimeError(f"Synthetic timing did not reconcile: {times}, error={error}")
    return times, error


def validate_timers():
    delay, tolerance = 0.2, 0.05
    control, _ = synthetic_measurement()
    results = []
    for stage in STAGES:
        measured, error = synthetic_measurement(stage, delay)
        changes = {key: measured[key] - control[key] for key in STAGES}
        if any(abs(value - (delay if key == stage else 0.0)) > tolerance
               for key, value in changes.items()):
            raise RuntimeError(f"Synthetic delay was misattributed: {stage}, {changes}")
        results.append({"delayed_stage": stage, "injected_seconds": delay,
                        "changes_from_control_seconds": changes, "reconciliation_error_seconds": error})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("previous_summary", type=Path)
    args = parser.parse_args()

    args.output.mkdir()
    previous = json.loads(args.previous_summary.read_text())
    baseline = next(result["tile_signatures"] for result in previous
                    if result["name"] == "depth16-cache-off")
    synthetic = validate_timers()
    (args.output / "synthetic-timer-validation.json").write_text(json.dumps(synthetic, indent=2))
    print("All three synthetic timer checks passed.", flush=True)

    benchmark.full_fusion._fuse_one_column_slabbed = benchmark.instrumented_worker
    result = benchmark.run_condition(args.source, args.output, 16, False, [])
    normalized = json.loads(json.dumps(result["tile_signatures"]))
    result["tiles_matching_previous_baseline"] = sum(
        actual == expected for actual, expected in zip(normalized, baseline, strict=True)
    )
    condition = args.output / result["name"]
    manifest = json.loads((condition / "tile_manifest.json").read_text())
    completed = [json.loads(path.read_text())
                 for path in (condition / "progress").glob("column_*.json")]
    last = max(completed, key=lambda column: column["column_finished_at_epoch"])
    tile = next(column for column in manifest["columns"] if column["tile"] == last["column_id"])
    times = {stage: tile["slab_benchmark"][stage] for stage in STAGES}
    result["last_tile"] = tile["tile"]
    result["last_tile_streaming_seconds"] = tile["tile_write_seconds"]
    result["last_tile_timings"] = times
    result["last_tile_reconciliation_error_seconds"] = abs(sum(times.values()) - tile["tile_write_seconds"])
    (args.output / "timer-test-results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "tile_signatures"}))


if __name__ == "__main__":
    main()
