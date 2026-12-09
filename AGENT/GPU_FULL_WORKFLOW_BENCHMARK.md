# GPU Full-Workflow Benchmark

> Historical benchmark record. The benchmark validates the measured 2026-11-26
> GPU experiment, not availability of GPU fusion in the current public image.
> The current `fuse-czi-columns-gpu` CLI command is deliberately disabled;
> any GPU reintroduction requires the release gates in `CURRENT_RELEASE_PLAN.md`.

## Purpose

Benchmark a real 30-tile GPU-accelerated fusion workflow against the existing
CPU-only parallel workflow without altering its validated production path.

## Standing execution authority

The user has explicitly approved all Docker operations required for this
benchmark: build, run, inspect, logs, stats, stop, and removal. Do not request
additional Docker approval while working on this benchmark.

## CPU gold standard

Input: `C4 - 40x LF4D VolStack-02_processed.czi` (30 tiles, 4 channels,
six source stacks per tile).

| Metric | Recorded value |
|---|---:|
| GPU-independent parallel tile-fusion phase | 3,955.274 s |
| ZEN assembly/save | 118.464 s |
| Recorded phases total | 4,073.738 s (67.90 min) |
| Observed launcher-to-result wall time | about 72 min |
| Worker count | 3 |
| Temporary-tile compression | `zstd0:ExplicitLevel=1` |

The CPU manifest is retained at
`SourceDocs/TestData/ReaData/.lf4d-parallel-fusion-1ecb3f1907bc45b3b0f1fc8cc25a146b/tile_manifest.json`.

## GPU implementation

- `Dockerfile.gpu-full` creates an isolated `lf4d-alignment:gpu-full` image.
- `gpu_full_fusion.py` retains CPU grouping, registration, QC, transform
  selection, compressed CZI tile export, and final ZEN assembly contract.
- CUDA performs slabwise intensity interpolation, valid-support evaluation,
  Z-edge weighting, and blending.
- A single CUDA owner is intentional for the one RTX A4000. Running three
  independent CUDA fusion processes would duplicate multi-gigabyte device data
  and contend for the same 16 GB device.

## Correctness contract

- Same input, registration channel, grouping, transforms, CZI compression,
  tile metadata, M positions, and ZEN final assembly as the CPU run.
- Translation/affine/B-spline transforms are evaluated via the accepted
  SimpleITK transform; B-spline displacement is generated only for the current
  output slab and sampled on CUDA.
- A tile is accepted only after CZI read-back reports the expected M/C/Z/Y/X
  dimensions and metadata.

## First-run interruption and correction

The first full GPU run was stopped before producing a tile. It exposed an
implementation inefficiency: the same source/slab displacement field was
being regenerated for every channel. The correction is implemented as a
slab-first all-channel CUDA pass: one field is generated per source/slab and
reused across all four channel fusions. The stopped run did not modify source
data or CPU benchmark artifacts.

## Required final report

Report CPU versus GPU timing for registration/QC, field generation,
resample/blend, temporary-tile compression/write, ZEN assembly/save, and full
workflow wall time. Do not claim a GPU end-to-end speedup until the 30-tile
output passes CZI read-back and geometry validation.

## Completed benchmark (2026-11-26)

The isolated GPU job completed all 30 columns with exit code 0.  ZEN assembled
the resulting tiles into `artifacts/gpu_full_fusion_volstack02_20261125_retry3/
fused_gpu_full_30tile.czi` using Zstd compression.  Its post-save read-back
verified 30 M positions, `C(0,4)`, `Z(0,662)`, and bounds
`X(0,2984) Y(0,3223) M(0,30)`.

| Metric | CPU parallel (3 workers) | GPU single CUDA owner | GPU / CPU |
|---|---:|---:|---:|
| Tile fusion wall time | 3,955.274 s | 3,866.122 s | 1.023x |
| ZEN assembly/save | 118.464 s | 109.729 s | 1.080x |
| Recorded fusion plus assembly | 4,073.738 s | 3,975.851 s | 1.025x |
| GPU displacement-field creation | n/a | 532.139 s | n/a |
| GPU resample/blend kernels | n/a | 187.847 s | n/a |
| GPU result download | n/a | 41.380 s | n/a |

The GPU route is genuine CUDA processing for interpolation, valid-support
calculation, Z-edge weights, and blending.  It does **not** deliver a
significant whole-workflow speedup on this RTX A4000: CPU SimpleITK
displacement-field construction, CZI I/O, and one-device serialization leave
the measured end-to-end gain at only 2.5%.  The matching 30-column scene
membership and mosaic placement were checked against the CPU manifest.

The machine-readable comparison is
`artifacts/gpu_full_fusion_volstack02_20261125_retry3/cpu_parallel_vs_gpu_full.json`.

