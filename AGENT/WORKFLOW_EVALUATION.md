# Seven-Workflow Alignment Evaluation

> Reference evaluation design. This document defines seven candidate workflows.
> The `dry-run-workflows` CLI help must continue to describe this as seven
> workflows; it must not claim an eighth candidate without a corresponding
> documented workflow and evaluation gate.

Every metadata-aware workflow begins by converting CZI block `StageXPosition`,
`StageYPosition`, and `FocusPosition` differences to a physical-space transform
using the CZI voxel calibration. This is the mandatory, near-zero-cost initial
placement. Artificially deformed images made from a single source grid use the
known shared-grid metadata placement of zero.

1. **Metadata placement only** — physical metadata transform, with no image-based refinement.
2. **No metadata / no FFT baseline** — no corrective transform; records baseline NCC and R-squared.
3. **Metadata → 3D affine** — direct, constrained whole-volume affine refinement.
4. **Metadata → bounded FFT** — phase-correlation translation constrained around the metadata transform.
5. **Metadata → 2D rigid → 3D affine** — 2D rigid alignment followed by constrained whole-volume affine refinement.
6. **Metadata → bounded FFT → 3D affine** — bounded FFT initialization followed by constrained whole-volume affine refinement.
7. **Metadata → 2D rigid → 3D affine → local axial correction** — workflow 5 followed by a smooth, bounded spatially local Z-displacement correction.

No workflow uses a maximum-intensity projection as the input to a 2D affine
optimizer. For each case/workflow, write an XY/XZ/YZ RGB overlay JPEG (reference
green, aligned moving red), a per-case JSON record, and a summary CSV/JSON.
Record wall time separately for metadata, FFT, 2D rigid, 3D affine, local axial
correction, image resampling, metrics, and JPEG generation.

## Proposed gated production workflow

The following is the proposed production decision path. All NCC values are
masked, valid-overlap NCC values calculated after resampling to the fixed grid.
Every stage writes its transform, timings, statistics, and overlay artifacts.

1. **Metadata placement** — apply available stage/focus metadata as the
   mandatory initial placement.
2. **Bounded FFT translation refinement** — initialize from metadata and
   estimate only the residual XYZ translation.
   - NCC >= 0.95: accept the FFT result as final; do not run global affine or
     local B-spline refinement.
   - 0.50 <= NCC < 0.95: proceed directly to local B-spline refinement.
   - NCC < 0.50: proceed to global 3D affine refinement. If FFT NCC is not
     improved over the metadata-initialized image, reject the FFT transform and
     use the metadata-aligned image as the initializer for global 3D affine;
     otherwise use the FFT-aligned image as that initializer.
3. **Global 3D affine refinement** — initialize from the FFT result only when
   it improved the metadata result; otherwise initialize from metadata. Use
   ANTS neighborhood correlation with fixed and moving validity masks.
   - NCC >= 0.95: accept the affine result as final; do not run local B-spline
     refinement.
   - NCC < 0.95: compare the affine output with its initializing image.
     - If affine NCC is lower, reject the affine candidate and retain its
       initializer.
     - Otherwise, retain the affine result.
     - Pass the selected result to local B-spline refinement.
4. **Local B-spline refinement** — initialize from the last accepted result
   and use Mattes mutual information with validity masks. Retain the B-spline
   result only when its final masked NCC is strictly greater than the NCC of
   its immediate initializer. Otherwise revert to that initializer.

Global affine and local B-spline candidates must also meet overlap and physical
plausibility checks. A rejected candidate never replaces the last accepted
transform.
