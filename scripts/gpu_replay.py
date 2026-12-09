"""Standalone CPU/GPU interpolation replay; does not invoke LF4D fusion."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from aicspylibczi import CziFile
from scipy.ndimage import affine_transform as cpu_affine
from cupyx.scipy.ndimage import affine_transform as gpu_affine


def load_scene(path: Path, scene: int, channel: int) -> np.ndarray:
    data, _ = CziFile(str(path)).read_image(S=scene, C=channel)
    result = np.squeeze(data)
    if result.ndim != 3:
        raise ValueError(f"Expected ZYX data, got {result.shape}")
    return result.astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--shift-zyx", default="0,4,4")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    shift = tuple(float(value) for value in args.shift_zyx.split(","))
    volume = load_scene(args.input, args.scene, args.channel)
    matrix = np.eye(3, dtype=np.float32)
    # scipy/cupyx use output-to-input offsets in Z,Y,X order.
    cpu_times: list[float] = []
    for _ in range(args.repetitions):
        start = perf_counter()
        cpu = cpu_affine(volume, matrix, offset=shift, order=1, mode="constant", cval=0.0)
        cpu_times.append(perf_counter() - start)
    gpu = cp.asarray(volume)
    cp.cuda.Stream.null.synchronize()
    gpu_times: list[float] = []
    for _ in range(args.repetitions):
        start = perf_counter()
        rendered = gpu_affine(gpu, cp.asarray(matrix), offset=shift, order=1, mode="constant", cval=0.0)
        cp.cuda.Stream.null.synchronize()
        gpu_times.append(perf_counter() - start)
    replay = cp.asnumpy(rendered)
    transfer_times: list[float] = []
    for _ in range(args.repetitions):
        start = perf_counter()
        staged = cp.asarray(volume)
        staged_result = gpu_affine(staged, cp.asarray(matrix), offset=shift, order=1, mode="constant", cval=0.0)
        replay = cp.asnumpy(staged_result)
        cp.cuda.Stream.null.synchronize()
        transfer_times.append(perf_counter() - start)
    result = {
        "shape_zyx": list(volume.shape), "shift_zyx": list(shift),
        "cpu_seconds": cpu_times, "gpu_kernel_seconds": gpu_times,
        "gpu_end_to_end_seconds": transfer_times,
        "cpu_median_seconds": float(np.median(cpu_times)),
        "gpu_median_seconds": float(np.median(gpu_times)),
        "kernel_speedup": float(np.median(cpu_times) / np.median(gpu_times)),
        "end_to_end_speedup": float(np.median(cpu_times) / np.median(transfer_times)),
        "max_abs_difference": float(np.max(np.abs(cpu - replay))),
        "gpu_name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
