# LF4D Current Release and Maintenance Plan

**Status date:** 2026-12-08

## Scope and authority

This is the active roadmap for the shipped LF4D Fusion workflow. It complements
`Full_Fusion_Plan.md`, whose registration, fusion, CZI, and ZEN invariants are
non-negotiable. Historical benchmark and initial-design documents remain in
this folder as evidence, not as competing task lists.

## Verified current baseline

| Area | Verified state | Evidence |
|---|---|---|
| Public CPU image | `tertiarychimp/lf4d-alignment:0.1.0` is public, amd64, and imports `lf4d_alignment` after `docker pull`. | Docker Hub tag metadata and local pull/import verification on 2026-12-08. |
| ZEN resource bundle | `external_resources/LF4D_Fusion_ZEN.zip` contains `LF4D_FullFusion.py` and `ReadMe.txt`. | ZIP content/hash verification on 2026-12-01. |
| CPU fusion path | `fuse-czi-columns-parallel` implements bounded Z slabs, NVMe staging, memory-aware worker allocation, temporary tiles, and ZEN assembly. | `cli.py`, `full_fusion.py`, publisher scripts, and focused tests. |
| Core contract | Metadata grouping, selected-channel registration, shared per-source transforms, valid-support fusion, M-tile output, and read-back placement validation are implemented. | `Full_Fusion_Plan.md`, `full_fusion.py`, CZI/registration tests. |
| GPU experiment | A historical 30-tile CUDA benchmark passed its read-back gate, but the public 0.1.0 release does not expose a supported GPU fusion CLI. | `GPU_FULL_WORKFLOW_BENCHMARK.md`; disabled `fuse-czi-columns-gpu` command. |

## Release truth that must remain explicit

The public `0.1.0` image is a valid release of the workflow available at the
time of publication. It **predates** the current overlap-NCC QC volume output
documented in the root `README.md`. Do not claim the `_ncc_qc.czi` output is
available in 0.1.0. Users needing that output must use a subsequently released
image and set `LF4D_IMAGE` for ZEN, or pass `-Image` to the publisher.

## Active release track: 0.2.0 quality-control release

### Goal

Publish a CPU release that includes the overlap-NCC QC volume alongside the
existing full-fusion contract, without changing accepted transforms, CZI tile
semantics, or ZEN assembly behavior.

### Required implementation checks

1. Confirm `overlap_qc.py` is invoked by the bounded-slab production path and
   writes `fused_ncc_qc.czi` plus manifest metadata for defined and undefined
   overlap scores.
2. Keep the QC volume downsampled by at least 10x per eligible axis, calibrated
   to the fused field of view, and preserve the documented score bands.
3. Keep QC generation bounded-memory and NVMe-staged; it must not retain full
   source columns or alter fused intensity output.
4. Correct stale user-facing CLI/help text before release. In particular,
   `dry-run-workflows` must say seven workflows unless an eighth documented
   workflow, implementation, test, and evaluation gate are added together.

### Required validation gates

1. Run the focused unit suite for staging, resources, registration, progress,
   CZI export, full fusion, metadata overlay, and overlap QC in a Python 3.11
   environment with the declared dependencies installed.
2. Run a synthetic smoke job through the published-image command contract.
3. Run the representative multi-channel C4 validation: expected M-tile count,
   C/Z/Y/X dimensions, calibration, absolute tile metadata, and persisted
   mosaic starts must read back correctly.
4. Verify the QC CZI exists, has its expected calibration and reduced grid,
   and its manifest links every adjacent pair or explicitly marks undefined
   scores.
5. Verify ZEN assembles temporary tiles exactly once and publishes next to the
   source without overwriting an existing result.
6. Record image digest, test output, representative manifest, and release date
   in `EXECUTION_LOG.md` before declaring the tag public.

### Publication procedure

1. Update the package version and all user-facing image references from 0.1.0
   to 0.2.0 only after the gates pass.
2. Build, tag, and push `tertiarychimp/lf4d-alignment:0.2.0` with
   `scripts/Publish-ContainerImage.ps1`.
3. Independently `docker pull` the tag and run
   `python -c "import lf4d_alignment"` in the pulled image.
4. Confirm Docker Hub reports the tag and repository as public.
5. Rebuild `external_resources/LF4D_Fusion_ZEN.zip`, update its `ReadMe.txt`,
   and record the ZIP SHA-256. Never advertise an image tag before that pull
   verification succeeds.

## Deferred track: GPU productization

GPU fusion is not a current release feature. Before enabling it, create a
separate implementation/release plan that specifies the target hardware,
memory budget, supported CLI, image tag, exact CPU comparison, and a minimum
end-to-end improvement threshold. It must reproduce CZI read-back, geometry,
metadata, and QC gates on the same input before the public CPU default can be
changed.

## Plan coverage checklist

| Concern | Governing document |
|---|---|
| Registration/fusion/CZI/Zen invariants | `Full_Fusion_Plan.md` |
| Memory/slab architecture | `MEMORY_OPTIMIZATION_PLAN.md` |
| CPU versus GPU evidence | `GPU_FULL_WORKFLOW_BENCHMARK.md` |
| Candidate workflow evaluation | `WORKFLOW_EVALUATION.md` |
| Release, QC, documentation, and public-image gates | This document |
| Historical implementation decisions | `IMPLEMENTATION_PLAN.md`, `EXECUTION_LOG.md` |

No active work should proceed without a row in this checklist. Add a dedicated
plan before expanding scope into a new production capability.
