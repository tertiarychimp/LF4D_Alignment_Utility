# LF4D Full-Fusion Memory Optimization Plan

> Design and validation record. The code now exposes the bounded-slab,
> memory-aware CPU path through `fuse-czi-columns-parallel`; the active
> completion/benchmark/release gates are maintained in
> `CURRENT_RELEASE_PLAN.md`. Do not infer that every historical benchmark
> configuration in this document has been rerun for every release.

## Status and purpose

This plan defines the changes required to make the LF4D full-fusion workflow
memory-bounded and to use the fixed hardware more effectively.  It preserves
the established registration, transform acceptance, fusion, CZI tile, and ZEN
assembly contracts.  The primary objective is to make peak worker memory scale
with a configured Z-slab depth rather than the height of an entire Z-column.

This is a memory-management plan.  Native CZI-pyramid use and downsampled
registration experiments are deliberately deferred until the changes below are
implemented, validated, and benchmarked.

## Default test image

Use the following as the default development, profiling, validation, and
benchmark input for this plan:

```text
D:\LF4D_Alignment_Utility\SourceDocs\TestData\ReaData\C4 - 40x LF4D VolStack-02_processed_9 tiles.czi
```

It has nine mosaic tiles/Z-columns, with six Z-stacks in each column.  Use it
for all phase gates unless a smaller synthetic fixture is required to isolate a
specific failure.  Do not advance to a larger production dataset until this
dataset passes the required output, geometry, CZI read-back, peak-memory, and
performance checks.

## Invariants that must not change

- Group scenes into columns from metadata XY proximity and order each column
  by physical Z.
- Use only the user-selected registration channel to estimate transforms.
- Apply a source scene's accepted composite transform identically to every
  available channel from that source scene.
- Register adjacent scenes using only their metadata-derived Z overlap.  The
  registration XY extent is always the whole 512 x 512 plane.
- For every adjacent pair, load the metadata overlap plus up to five Z planes
  on both lower and upper sides when those planes exist.
- Preserve the transform acceptance hierarchy: metadata initializer, bounded
  FFT residual, accepted global affine, then an accepted local B-spline
  residual when warranted by QC.
- Treat the final mapping as a full-volume base transform plus an optional
  local residual.  The last accepted global transform applies throughout the
  source volume.  Taper the local residual smoothly to zero at the boundary of
  its valid overlap support.  If the B-spline is rejected, there is no local
  residual to taper; retain the preceding accepted global transform.
- Blend valid source intensity data only.  Missing channels are no-data, not
  synthetic black voxels.
- Preserve the current CZI data type, calibration, channel identity, tile
  position metadata, M/C/Z/Y/X semantics, and ZEN zero-copy final assembly.

## Storage policy: NVMe before final CZI formalization

Before the final CZI is formalized and published, every required workflow
read/write must use NVMe-backed storage.  Introduce a configurable
`NVME_STAGE_ROOT` and validate that it is on an NVMe volume with adequate free
capacity before a job starts.

The policy applies to:

- the working source CZI copy when the selected input path is not NVMe-backed;
- registration-overlap reads and any cache files;
- transform/provenance records, progress files, and QC staging artifacts;
- intermediate slab/block buffers that require file backing;
- temporary per-column CZI tiles;
- incremental CZI writer staging files; and
- ZEN assembly staging and its final read-back validation.

The source input remains immutable.  If it is not on NVMe, make one verified,
read-only working copy in `NVME_STAGE_ROOT` before processing and use that copy
for all subsequent reads.  Only after final CZI validation may the output be
copied/published to the requested destination.

## Current behavior and memory problem

The current CPU worker performs whole-column work:

1. It reads complete registration-channel stacks repeatedly while registering
   adjacent pairs.
2. It reads complete registration stacks again to establish the reference grid.
3. It loads complete source stacks separately for each channel.
4. For every channel, it constructs complete-column blend accumulators and
   weights, then creates complete resampled intensity, valid-support, and
   feather-weight arrays for each source.
5. It retains all completed fused channels in memory until it writes the tile
   CZI.

This creates a high resident set size (RSS: physical RAM occupied by the
process) per worker.  The production path also currently fixes execution to
three workers with one native thread each, preventing available CPU capacity
from being used after memory pressure is reduced.

## Target architecture

```text
Metadata Z overlap
    -> registration slabs (512 x 512 x overlap+/-5 planes)
    -> accepted adjacent-pair transforms and QC only
    -> release registration arrays
    -> compose one base transform + optional local residual per source
    -> output slab
    -> source-region reads for that slab
    -> one geometry/support map per source/slab
    -> sample and blend every available channel
    -> incrementally write CZI blocks
    -> release all slab arrays
    -> next output slab
```

An output slab is a consecutive, bounded range of output Z planes.  It is not
an overlap-only region: final fusion must also read non-overlap source data so
that all valid source content appears in the fused column.  The slab depth is
chosen from a memory budget, with interpolation/deformation halo as required.

## Phase 1 -- Baseline instrumentation

Instrument the current workflow on the default nine-tile dataset before
changing behavior.  Record, per worker and per column:

- peak RSS and a time series of RSS where practical;
- dimensions, dtype, and estimated bytes of major arrays;
- CZI read count and bytes by scene/channel;
- registration-overlap read time and registration time;
- reference-grid time;
- resampling/blending time by channel;
- tile CZI write time, tile size, and final assembly/read-back time;
- worker count, configured native thread count, CPU use, and wall time.

Store these records on `NVME_STAGE_ROOT` beside the job provenance.  Capture
deterministic sampled output voxels, output metadata, and registration QC as
the correctness baseline.

**Gate:** establish a reproducible baseline on the default test image without
changing the accepted output contract.

## Phase 2 -- Overlap-only registration loading

Replace full-stack registration reads with metadata-directed slab reads.

For each adjacent pair in a column:

1. Calculate the metadata-derived overlapping Z interval.
2. Extend it by at most five actual Z planes before and after the interval;
   clamp to the source stack bounds.
3. Read that full-XY, 512 x 512 registration-channel slab from NVMe staging.
4. Perform bounded FFT, optional global affine, and optional local B-spline
   refinement with existing validity/QC rules.
5. Persist only compact transform, support-window, and QC provenance.
6. Explicitly release the pair's image and registration intermediate arrays.

After all pairs are processed, compose their accepted transforms into one
source-to-column mapping per source.  Never average unrelated rigid or affine
transforms.  Composition maintains each transform's spatial meaning.

**Gate:** transforms, candidate acceptance decisions, and QC agree with the
baseline within defined numerical tolerances; registration peak RSS is bounded
by overlap depth rather than source-column depth.

## Phase 3 -- Slab planner and memory budget

Create a slab-planning component that, for each output slab, determines:

- output Z start, stop, and usable depth;
- interpolation/deformation halo;
- transformed source Z intervals that can contribute to that output slab;
- channel availability per source;
- expected memory for source data, coordinates/displacement, support mask,
  accumulators, weights, output block, SimpleITK/native overhead, and writer
  buffers.

Expose a configurable maximum slab depth and choose a safe initial depth from
the memory budget.  Reserve headroom for native allocations and CZI encoding;
do not fill available RAM merely because a calculated array total fits.

**Gate:** smaller configured slabs predictably reduce peak RSS, and slab
boundaries introduce no missing planes, seams, interpolation discontinuities,
or geometry changes.

## Phase 4 -- Shared per-slab geometry and support

For each source scene and output slab:

1. Build output-to-source coordinates or an equivalent displacement map once.
2. Build the source-valid support mask once.
3. Derive Z-edge confidence weights directly from mapped source-Z coordinates.
4. Reuse those geometry products for every channel available in that source.

The transform is already estimated once from the registration channel; this
phase avoids redoing the geometry/support calculation during every channel
resample.  It does not require a giant, whole-column multichannel array.
Channels may be held as slab-sized `C x Z x Y x X` data or processed one at a
time while sharing the same coordinate map.

Do not construct a full 3-D source-weight image merely to resample it.  Compute
the weight in the current slab from the shared mapped Z coordinates.

**Gate:** each source/slab produces one geometry/support calculation regardless
of channel count, and channel values remain equivalent to the current accepted
transform and blending policy.

## Phase 5 -- Slab-first, all-channel fusion

For each planned output slab:

1. Read only the transformed source region needed for the slab from NVMe
   staging, for every available source/channel.
2. Allocate slab-sized intensity accumulators and weights.
3. Sample each channel using its source's shared geometry/support products.
4. Blend valid samples with the established Z-edge confidence policy.
5. Convert the completed slab to the established output dtype.
6. Send the slab directly to the incremental CZI tile writer.
7. Release source data, coordinates, displacement, mask, weights,
   accumulators, and encoded block buffers before advancing.

The worker must not retain complete source columns, complete output channels,
previous slabs, full-column masks/weights, or duplicate registration stacks.

**Gate:** peak RSS follows slab depth rather than final column height; all
channels, dimensions, calibrated metadata, and pixel-level acceptance checks
match the baseline.

## Phase 6 -- Incremental temporary-tile CZI writing

Refactor the CZI writer to accept ordered slab/block payloads rather than one
complete in-memory dictionary of `C x Z x Y x X` channel arrays.

The writer must:

- initialize tile metadata/channel structure once;
- accept legal ordered Z blocks per channel;
- use practical native subblock geometry within CZI limits;
- preserve the selected lossless compression;
- write temporary tile data only to `NVME_STAGE_ROOT`;
- finalize each complete tile once; and
- retain compatibility with the ZEN zero-copy subblock attachment workflow.

Do not repeatedly save a growing CZI document.  The temporary tile is emitted
through one incremental/block-aware write path, then ZEN attaches completed
tiles and saves the formal final CZI once.

**Gate:** CZI read-back verifies every expected C/Z/Y/X plane, dtype,
calibration, channel name, and tile position; ZEN assembles the tiles without a
full voxel copy.

## Phase 7 -- Worker and native-thread scheduling

Remove the unintended fixed `3 workers x 1 native thread` production policy.
Provide controls for maximum workers and native threads per worker, plus an
automatic recommendation based on measured slab-worker peak RSS and CPU
budget.

Coordinate thread settings for SimpleITK, OpenMP, BLAS, and NumExpr.  This is
not a per-worker one-thread limit: workers may use multiple native threads.  It
is a whole-machine scheduling control that prevents all concurrent workers from
each claiming every logical CPU.

After the slab workflow passes correctness validation, benchmark at least:

| Configuration | Objective |
| --- | --- |
| 3 workers x 2 threads | Verify immediate multi-thread gain |
| 4 workers x 1-2 threads | Test concurrency unlocked by lower RAM |
| 5 or more workers x 1 thread | Locate column-level concurrency limit |
| automatic selection | Validate scheduler recommendation |

Choose the production default using total elapsed time, peak RSS, stability,
and output correctness--not CPU percentage alone.  Reject configurations that
page, OOM, or display sustained allocator growth.

## Phase 8 -- Validation, benchmarking, and rollout

Validate progressively:

1. Existing synthetic translation, missing-channel, and transform tests.
2. One column from the default nine-tile test image.
3. All nine tiles of the default test image.
4. ZEN assembly and formal-CZI save from NVMe staging.
5. Only then, a larger production dataset.

Every comparison must include:

- adjacent-pair transform provenance and accepted/rejected QC;
- output dimensions, dtype, calibration, and channel identity;
- M index and mosaic placement;
- sampled-voxel checks and overlap-region comparison;
- CZI read-back in the project reader and ZEN;
- peak RSS, CZI read counts, NVMe staging use, CPU utilization, worker/thread
  configuration, and wall time.

Keep unstraightened diagnostic tiles disabled in normal publishing.  They are
an explicit diagnostic-only option because they cause a second full fusion and
tile write.

## Delivery order

1. Add instrumentation and capture the nine-tile baseline.
2. Implement and validate overlap-only registration loading.
3. Implement the slab planner and shared geometry/support representation.
4. Implement slab-first all-channel fusion with deterministic release points.
5. Implement incremental temporary-tile CZI writing on NVMe staging.
6. Remove the fixed worker/thread restriction and benchmark scheduler choices.
7. Complete end-to-end read-back, ZEN assembly, and performance comparison.

No phase may be declared complete solely because it reduces memory.  It must
also meet the specified output, transform, CZI, and ZEN validation gates.
