"""Run the nine-tile CPU slab-depth sweep in the Linux fusion container."""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Event, Process, Value
from pathlib import Path
from time import perf_counter

import numpy as np

from lf4d_alignment import full_fusion
from lf4d_alignment.czi import channel_identities, inspect_czi, tile_absolute_position_um


MIB = 1024**2
REUSE_THRESHOLD = 0.10
DEPTHS = (16, 32, 64)
original_worker = full_fusion._fuse_one_column_slabbed
original_read = full_fusion.read_scene_slab
original_writer = full_fusion.write_single_tile_slabs_czi
cache_enabled = False


def instrumented_worker(*args, **kwargs):
    cache = {}
    previous = {}
    reads = []
    slab_index = -1
    read_seconds = slab_seconds = 0.0

    def read(path, scene, channel, start, stop):
        nonlocal read_seconds
        if slab_index < 0:
            return original_read(path, scene, channel, start, stop)
        key = (scene, channel)
        prior = previous.get(key)
        overlap = 0
        if prior and prior[0] == slab_index - 1:
            overlap = max(0, min(stop, prior[2]) - max(start, prior[1]))
        previous[key] = (slab_index, start, stop)
        started = perf_counter()
        cached = cache.pop(key, None)
        fetched = []

        def fetch(first, last):
            fetched.append((first, last))
            return original_read(path, scene, channel, first, last)

        if cached is not None and overlap:
            old_start, old_stop, old_pixels = cached
            shared_start, shared_stop = max(start, old_start), min(stop, old_stop)
            parts = [old_pixels[shared_start - old_start:shared_stop - old_start]]
            if start < shared_start:
                parts.insert(0, fetch(start, shared_start))
            if shared_stop < stop:
                parts.append(fetch(shared_stop, stop))
            pixels = np.concatenate(parts) if len(parts) > 1 else parts[0].copy()
        else:
            pixels = fetch(start, stop)
        read_seconds += perf_counter() - started
        if cache_enabled and pixels.nbytes <= 128 * MIB:
            while cache and sum(value[2].nbytes for value in cache.values()) + pixels.nbytes > 128 * MIB:
                cache.pop(next(iter(cache)))
            cache[key] = (start, stop, pixels)
        reads.append({
            "slab": slab_index, "scene": int(scene), "channel": int(channel),
            "start": int(start), "stop": int(stop), "reusable_planes": int(overlap),
            "fetched": [(int(first), int(last)) for first, last in fetched],
            "plane_bytes": pixels[0].nbytes,
        })
        return pixels

    def writer(path, slabs, *writer_args):
        def timed_slabs():
            nonlocal slab_index, slab_seconds
            iterator = iter(slabs)
            while True:
                started = perf_counter()
                slab_index += 1
                try:
                    slab = next(iterator)
                except StopIteration:
                    slab_seconds += perf_counter() - started
                    return
                slab_seconds += perf_counter() - started
                yield slab

        return original_writer(path, timed_slabs(), *writer_args)

    full_fusion.read_scene_slab = read
    full_fusion.write_single_tile_slabs_czi = writer
    try:
        result = original_worker(*args, **kwargs)
    finally:
        full_fusion.read_scene_slab = original_read
        full_fusion.write_single_tile_slabs_czi = original_writer
    result["slab_benchmark"] = {
        "reads": reads,
        "read_and_cache_seconds": read_seconds,
        "resample_blend_seconds": slab_seconds - read_seconds,
        "compression_write_seconds": result["tile_write_seconds"] - slab_seconds,
    }
    return result


def sample_container_memory(stop, peak):
    counter = Path("/sys/fs/cgroup/memory.current")
    if not counter.exists():
        counter = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    while not stop.is_set():
        peak.value = max(peak.value, int(counter.read_text()))
        stop.wait(0.2)


def tile_signature(column):
    from pylibCZIrw import czi as pyczi

    path = Path(column["tile_file"])
    meta = inspect_czi(path)
    channels = column["available_channels"]
    digest = hashlib.sha256()
    with pyczi.open_czi(str(path)) as reader:
        for channel in channels:
            for z in range(column["fused_shape_zyx"][0]):
                plane = reader.read(plane={"C": channel, "Z": z})
                digest.update(np.ascontiguousarray(plane).tobytes())
    return {
        "decoded_sha256": digest.hexdigest(),
        "axes": meta.axes,
        "shape": meta.shape,
        "channel_names": channel_identities(path, channels),
        "voxel_size_um": meta.voxel_size_um,
        "tile_position_um": tile_absolute_position_um(path, 0),
        "mosaic_start_xy_px": column["mosaic_start_xy_px"],
    }


def run_condition(source, root, depth, cached, baseline):
    global cache_enabled
    cache_enabled = cached
    name = f"depth{depth}-cache-{'on' if cached else 'off'}"
    output = root / name
    output.mkdir()
    print(f"Starting {name}", flush=True)
    stop, peak = Event(), Value("Q", 0)
    sampler = Process(target=sample_container_memory, args=(stop, peak))
    sampler.start()
    try:
        manifest = full_fusion.run_parallel_tiles(
            source, 0, output, max_slab_depth=depth,
            max_workers=9, native_threads_per_worker=1, nvme_stage_root=root.parent,
        )
    finally:
        stop.set()
        sampler.join()
    if manifest["worker_count"] != 9 or len(manifest["columns"]) != 9:
        raise RuntimeError("The benchmark requires nine columns and nine workers.")
    columns = manifest["columns"]
    timings = [column["slab_benchmark"] for column in columns]
    reads = [read for timing in timings for read in timing["reads"]]
    requested = sum(read["stop"] - read["start"] for read in reads)
    fetched = sum(stop - start for read in reads for start, stop in read["fetched"])
    slowest = max(columns, key=lambda column: column["total_seconds"])
    summary = {
        "name": name, "seconds": manifest["seconds"],
        "requested_planes": requested, "fetched_planes": fetched,
        "reusable_fraction": sum(read["reusable_planes"] for read in reads) / requested,
        "fetched_bytes": sum((stop - start) * read["plane_bytes"]
                             for read in reads for start, stop in read["fetched"]),
        "read_calls": sum(len(read["fetched"]) for read in reads),
        "sampled_peak_container_bytes": peak.value or None,
        "slowest_tile": slowest["tile"],
        "slowest_tile_timings": {key: value for key, value in slowest["slab_benchmark"].items()
                                 if key != "reads"},
    }
    signatures = [tile_signature(column) for column in columns]
    if not baseline:
        baseline.extend(signatures)
    summary["tiles_matching_baseline"] = sum(
        actual == expected for actual, expected in zip(signatures, baseline)
    )
    summary["tile_signatures"] = signatures
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.source.resolve().is_relative_to(args.output.parent.resolve()):
        parser.error("source must already be under the output directory's staging parent")
    args.output.mkdir()
    full_fusion._fuse_one_column_slabbed = instrumented_worker
    summaries, baseline = [], []

    def record(depth, cached):
        summary = run_condition(args.source, args.output, depth, cached, baseline)
        baseline_seconds = summaries[0]["seconds"] if summaries else summary["seconds"]
        summary["percent_wall_time_change"] = 100 * (summary["seconds"] / baseline_seconds - 1)
        summaries.append(summary)
        (args.output / "benchmark-summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
        print(json.dumps({key: value for key, value in summary.items() if key != "tile_signatures"}),
              flush=True)

    for depth in DEPTHS:
        record(depth, False)
    if max(summary["reusable_fraction"] for summary in summaries) >= REUSE_THRESHOLD:
        for depth in DEPTHS:
            record(depth, True)


if __name__ == "__main__":
    main()
