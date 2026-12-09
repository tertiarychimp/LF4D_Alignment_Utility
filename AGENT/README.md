# Full Fusion Agent Brief

This directory is the coordination home for the multi-channel CZI full-fusion
work. **Full_Fusion_Plan** remains the authoritative workflow contract.
**CURRENT_RELEASE_PLAN** is the authoritative implementation, validation, and
distribution roadmap. Read both before changing the production path.

## Plan index

| Document | Role | Current state |
|---|---|---|
| `CURRENT_RELEASE_PLAN.md` | Current roadmap, release gates, and known gaps | Authoritative for new work |
| `Full_Fusion_Plan.md` | Production workflow invariants and CZI/ZEN contract | Authoritative technical contract |
| `MEMORY_OPTIMIZATION_PLAN.md` | Bounded-memory slab architecture | Design record; implementation status is summarized in the current plan |
| `GPU_FULL_WORKFLOW_BENCHMARK.md` | Historical RTX A4000 benchmark | Evidence record; not a claim that the current public image enables GPU fusion |
| `WORKFLOW_EVALUATION.md` | Registration candidate/evaluation design | Reference design |
| `IMPLEMENTATION_PLAN.md` | Original first-release plan | Historical; superseded as a task list |
| `EXECUTION_LOG.md` | Chronological evidence | Append-only log |

## Objective

Fuse a multi-scene CZI into one CZI containing one **M tile** for each
metadata-grouped Z-column. Use only the user-selected channel to calculate
registration, then apply the identical accepted transform to every available
channel.

## Non-negotiable behavior

- Group scenes when their metadata XY positions are within 50 XY pixels; order
  each group by Z position.
- Register only adjacent pairs and only their metadata-derived overlap ROI.
- Start from metadata placement and attempt bounded FFT refinement. Run global
  affine and local B-spline refinement only when the gated decision path calls
  for them; retain a candidate only when it passes plausibility checks and
  strictly improves masked-overlap NCC. The accepted B-spline residual is
  tapered in Z outside its supported overlap.
- Straighten XY lean only when the lowest-to-highest transformed midpoint drift
  exceeds 10 pixels. Then apply a smooth Z-dependent XY correction so all
  output-plane centers align with the lowest-Z center.
- Use the same composite transform for every channel of a source scene.
- Treat unavailable source channels as no-data for that source contribution;
  do not synthesize black intensity data.
- Write true `M, C, Z, Y, X` output tiles, never substitute scenes for tiles.
  Each tile's XY metadata is that of its first, lowest-Z input scene.
- The ZEN launcher must prompt for the registration channel, start Docker in
  the background, and publish `<input-stem>_output_YYYYMMDDHHMM.czi` beside
  the saved active input CZI without overwriting an existing result.

## Required validation

- Verify overlap masks are used by registration metrics and final fusion.
- Verify a 10-pixel drift does not straighten and a larger drift does.
- Verify all source channels share one composite transform.
- Verify the representative C4 input emits three M tiles and survives CZI
  read-back validation with calibration and tile positions intact.

## Current implementation status

The Docker image, M-tile writer, channel-selection ZEN launcher, background
publisher, metadata-overlap FFT placement, multi-channel resampling, and
representative-CZI read-back are implemented. The representative C4 validation
produced three M tiles (`M=3`, `C=4`, `Z=661`, `X=Y=512`) and retained tile
placement metadata.

Global affine acceptance and Z-tapered B-spline displacement are now composed
into the full-volume resampling transform. Accepted B-spline residuals taper
to zero beyond their supported Z overlap; rejected candidates retain their
initializer. The representative C4 validation completed on the current image:
three M tiles, four channels per tile, 14 adjacent-pair provenance records,
calibration and tile-position metadata retained, and a 7.68 GB CZI read back
successfully with dimensions `X=649, Y=641, Z=661, C=4, M=3`.

The isolated GPU workflow has also completed CZI read-back and geometry
validation for a 30-tile, four-channel result (`M=30`, `C=4`, `Z=662`,
`X=2984`, `Y=3223`). CUDA performs interpolation, valid-support calculation,
Z-edge weighting, and blending, while retaining the same registration and ZEN
assembly contract as the CPU path. The measured end-to-end gain on the RTX
A4000 was only 2.5%, so this is validated functionality rather than a general
GPU-speed claim.
