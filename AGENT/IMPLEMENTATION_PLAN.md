# LF4D Alignment Utility — Implementation Plan

> Historical planning record. The initial milestones below were the foundation
> for the project and are no longer the current task list. Use
> `CURRENT_RELEASE_PLAN.md` with `Full_Fusion_Plan.md` for active work.

## Purpose

Build a Dockerized utility, invoked from ZEN through CZMAC, that accepts one or more CZI volumes and produces one fused 3D CZI with no visible stitching boundaries.

## Initial scope

- Input: one or more single-channel, single-position 3D Z-stack CZI files.
- Output: one fused CZI, consumable by ZEN.
- Coordinate convention: upper-left is `(X=0, Y=0)`; Z increases upward, so later source stack planes have larger Z coordinates.
- Internal processing may use a chunked intermediate format, but CZI is the required delivered format.
- The internal model must preserve room for later multichannel, multi-scene, multi-position, tiled, and time-series CZI support.

## Registration baseline

Use this progressive, coarse-to-fine pipeline:

1. Read CZI physical metadata, including voxel spacing, axis semantics, stage position, and native pyramid levels.
2. Derive each pair's initial transform from block-specific absolute stage/focus metadata.
3. Use FFT phase correlation only as a bounded refinement around that metadata transform: no more than 5% of a scene's XY size per axis and 3% of its Z size.
4. Refine XY alignment with 2D affine registration.
5. Refine the complete volume with 3D affine registration.
6. For more than two inputs, reconcile pairwise transforms using global pose optimization.
7. Where required, use overlapping local 3D patches for constrained deformable registration.
8. Fuse accepted volumes with intensity normalization, valid-data masks, and confidence/distance-weighted blending.
9. Write the final common-coordinate volume as CZI and retain transform/QC provenance.

Each stage initializes the next. Use native CZI pyramids at coarse resolutions when available; generate internal levels only when necessary.

### Metadata-first registration policy

For every multi-scene or multi-file alignment, extract the first-plane block metadata (`StageXPosition`, `StageYPosition`, and `FocusPosition`) for each source. Convert physical position differences to voxel shifts using the CZI scale metadata. This transform is the mandatory registration baseline. Correlation may refine it only within hard limits of 5% of the source width/height in X/Y and 3% of source depth in Z. Persist the baseline, limits, and refinement separately in job QC output.

## Deformation and optical distortion

- Treat Z spacing as physical space rather than image index.
- Estimate a Z-only scale or correction before enabling general local deformation when axial compression dominates.
- Start conventional deformable registration with SimpleITK and conservative smoothness/magnitude constraints.
- Check Jacobian determinants to detect folding or nonphysical warping.
- Treat VoxelMorph, TransMorph, and LapIRN as later benchmark candidates, not first-release dependencies.

## Fusion and quality control

Initial fusion uses background/gain normalization and feathered confidence-weighted blending. Add multiband fusion if it proves necessary to remove residual seams.

For every job, produce metrics and review assets:

- R-squared, normalized cross-correlation, and/or mutual information over overlaps.
- Registration residuals, transforms, overlap fraction, and transform plausibility checks.
- Before/after checkerboards or overlays at original resolution.
- Patch-boundary inspection artifacts where local registration runs.
- Jacobian maps for deformable runs.
- An outcome classification: accepted, review recommended, or failed.

An R-squared correlation comfortably above 0.90 is an initial investigation threshold for high-quality pure-intensity overlaps; acceptance thresholds will be calibrated from initial synthetic test runs and later real-data evaluation.

## Docker and ZEN contract

1. CZMAC creates a versioned job manifest identifying inputs, requested quality mode, output path, and optional expected overlap.
2. The Docker container validates inputs, processes the job, and writes structured status/progress, logs, QC artifacts, transforms, and the output CZI to a shared location.
3. CZMAC consumes the completion/error state and opens or imports the output CZI in ZEN.
4. Jobs use stable IDs and deterministic output locations to support retries and auditability.

## Performance approach

- Use CZI pyramids for coarse work and chunked/out-of-core processing for full-resolution volumes.
- Parallelize independent pairwise registrations and post-global-alignment patch work.
- Accelerate correlation, resampling, and selected registration operations with the available NVIDIA GPU only where benchmarks demonstrate a gain.
- Cache working pyramids, overlap crops, and early transforms.
- Offer `fast`, `balanced`, and `high-quality` modes.

## Test-data policy

### Initial workflow validation — approved

Use the synthetic pair in `SourceDocs/TestData/TestSet1_BeadStacks`:

- `BeadStack1.czi`
- `BeadStack2_bottom10_then_top.czi`

These overlap by more than 50%. They may lack reliable metadata, so early validation must support explicit or inferred working voxel/coordinate settings and distinguish metadata validation from image-registration validation.

### Deferred real-data testing — do not use initially

`SourceDocs/TestData/ReaData/C4 - 40x LF4D VolStack-01_processed.czi`

Do not include this file in initial automated tests, smoke tests, or baseline benchmarking. Introduce it only after the synthetic workflow has validated ingestion, transform direction, fusion, CZI output, and QC reporting.

## Delivery milestones

1. Repository, Docker, environment template, CZI metadata reader, and CZMAC manifest/status contract.
2. Synthetic-data CLI smoke path: load both bead stacks, apply a known/manual transform, fuse, and write a CZI.
3. FFT initial alignment plus original-resolution QC and CZI output validation.
4. 2D and 3D affine coarse-to-fine registration, including native-pyramid use.
5. Multi-input transform graph/global optimization and confidence-aware outcomes.
6. Patch-based local deformation, Z-distortion correction, and optional multiband fusion.
7. Controlled real-data evaluation using the deferred LF4D CZI.
8. Expanded CZI dimensionality support.

## Immediate next step

Inspect the ZEN library/bridge examples and the metadata structure of the synthetic CZI files without using the real LF4D data. Convert that inspection into a versioned interface specification and a first Docker smoke test.
