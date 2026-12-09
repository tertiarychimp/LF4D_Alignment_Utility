# Execution Log

## 2026-12-01 through 2026-12-08 — Distribution release and plan audit

- Published the CPU release image `tertiarychimp/lf4d-alignment:0.1.0` to
  Docker Hub. Docker Hub reports the repository as public; a pull and
  `import lf4d_alignment` verification passed on 2026-12-08.
- Packaged the ZEN launcher and installation/implementation guidance in
  `external_resources/LF4D_Fusion_ZEN.zip`. The archive contains
  `LF4D_FullFusion.py` and `ReadMe.txt`; its verified SHA-256 is
  `1F3128B648A6B8BD74EBFD54EC1C970591F4446D0A14D75022E077D59D5FC456`.
- Added `CURRENT_RELEASE_PLAN.md` as the authoritative active roadmap. It
  records that 0.1.0 predates the overlap-NCC QC volume and defines the 0.2.0
  quality-control release gates. Historical implementation, memory, GPU, and
  workflow-evaluation documents remain retained and are explicitly scoped in
  `AGENT/README.md`.

## 2026-11-20 — Foundation and synthetic baseline

Completed without reading or processing the deferred real LF4D dataset:

- Initialized the Git repository and created Docker, Compose, `.env`, and `.env.example` foundations.
- Added the `lf4d_alignment` Python package with manifest contracts, CZI inspection, FFT phase correlation, basic fusion, CZI writing, and a Docker CLI.
- Built the CUDA-capable Docker image with SimpleITK, `aicspylibczi`, and `pylibCZIrw`.
- Inspected only the two synthetic bead-stack CZI files. Each has `X=512`, `Y=512`, and `Z=30`.
- Ran registration on the synthetic pair. It estimated a ZYX shift of `(-10, 0, 0)` pixels with overlap R-squared `1.0`.
- Wrote and re-inspected the resulting fused CZI. It exposes `X=512`, `Y=512`, `Z=30`, `C=1`, `T=1`, `S=1`.

The translation-fusion canvas was then corrected to cover the union of input extents rather than only the reference grid. The next smoke run will therefore produce a `Z=40` CZI for the synthetic `-10` Z-shift pair.

Final Compose smoke run completed successfully: `fused.czi` was written and re-inspected as `X=512`, `Y=512`, `Z=40`, `C=1`, `T=1`, `S=1`.

## 2026-11-20 — Authorized two-scene subset baseline

Processed `SourceDocs/TestData/ReaData_TwoScenes/ReaData_TwoScenes_1ch.czi`, as explicitly authorized for this phase.

- Source: one channel, two scenes, each `Z=121`, `Y=512`, `X=512`, 16-bit.
- Source voxel scale: `X=0.7044025 µm`, `Y=0.7044025 µm`, `Z=0.9084595 µm`.
- Baseline 3D FFT translation: ZYX `(-36, +36, -54)` pixels.
- Independent max- and mean-projection phase-correlation checks confirm the XY component: YX `(+36, -54)` pixels.
- Output: `artifacts/two-scenes-fusion/fused_single_scene.czi`, one scene, one channel, `Z=157`, `Y=548`, `X=566`, with calibrated scaling retained.
- Overlap intensity R-squared was `0.01246`, so the artifact is a baseline alignment for review, not a production quality acceptance. The next refinement stage is 2D/3D affine registration and intensity normalization.

## 2026-11-20 — Metadata-first constrained refinement

Registration now uses per-scene first-plane block metadata as the mandatory baseline. For the two-scene source, absolute focus positions produce ZYX baseline `(+108, 0, 0)` pixels. FFT refinement is constrained to ±12 Z pixels (10% of 121) and ±26 X/Y pixels (5% of 512).

The constrained FFT result was ZYX `(+109, +6, +10)`: a refinement of `(+1, +6, +10)` pixels from the metadata baseline. The output `artifacts/two-scenes-metadata-constrained/fused_single_scene.czi` contains a single scene with `Z=230`, `Y=518`, `X=522`, retaining the original physical scale. Its overlap intensity R-squared is `0.13007`.

## 2026-11-20 — Metadata-overlap downsampling benchmark

Created paired overlap artifacts from the metadata baseline (`+108` Z planes): 13 Z planes per scene, not 12. A separable 5x5 binomial filter `[1, 4, 6, 4, 1] / 16` was applied in XY before 2x and 3x decimation.

| XY factor | Paired ZYX shape | Resample time | FFT time |
|---|---|---:|---:|
| 1x | 13 × 512 × 512 | 0.0082 s | 0.4236 s |
| 2x | 13 × 256 × 256 | 0.0703 s | 0.0637 s |
| 3x | 13 × 171 × 171 | 0.0677 s | 0.0287 s |

The 2x and 3x FFTs were 6.7x and 14.8x faster than the full-resolution overlap FFT. Detailed measurements and persisted input pairs are in `artifacts/two-scenes-downsample-benchmark/benchmark.json`.

## 2026-11-20 — Full-resolution refinement comparison

Changed the metadata-relative Z movement cap from 10% to 3% (±4 source Z planes); XY remains ±5% (±26 pixels). Defined 3D linear as 3D rigid registration: translation plus rotation, without scale or shear.

All tests used the 13-plane metadata-overlap crop and full-resolution data. Their measured registration times and R-squared results were:

| Method | Total time | R-squared |
|---|---:|---:|
| 2D affine then 3D affine | 0.686 s | 0.0136 |
| 3D affine only | 1.235 s | 0.0090 |
| 3D rigid only | 1.792 s | 0.0072 |
| 3D rigid then 1%-restricted 3D affine | 2.253 s | 0.0085 |

None improved the previously measured translation-only overlap R-squared (0.1301). These refinements are therefore diagnostic failures and must not replace the bounded FFT transform until their metric/transform convention and overlap suitability are reviewed.

## 2026-11-20 — Synthetic affine convention correction

Corrected the SimpleITK convention: FFT reports moving-to-reference displacement, while SimpleITK resampling expects fixed-output-to-moving-input displacement. Initial transforms are therefore negated and final quality resampling uses the returned transform directly with a transformed support mask.

On the metadata-predicted 20-plane synthetic overlap, bounded FFT R-squared was 0.00455. The 2D-affine then 3D-affine path improved it to 0.10224 in 1.303 seconds. Direct 3D affine (0.00756), 3D rigid (0.02630), and rigid then 1%-restricted affine (0.00824) did not match that improvement. Results are in `artifacts/affine-synthetic-refinement-benchmark/corrected-transform-convention.json`.

## 2026-11-20 — Constrained 2D rigid → 2D affine → 3D affine synthetic run

Ran the requested global staged workflow from the metadata-overlap crop. The 2D rigid stage used the same ±26-pixel XY translation limit as bounded FFT; no stage required translation clamping. R-squared improved stagewise: bounded FFT 0.00455, 2D rigid 0.00947, 2D affine 0.60487, 3D affine 0.83610. Stage times were 0.1380 s, 0.0295 s, and 0.6658 s after the 0.6488 s FFT. Full data is in `artifacts/affine-synthetic-refinement-benchmark/rigid2d-affine2d-affine3d.json`.

## 2026-11-20 — Real two-scene staged refinement test

Applied the validated staged workflow to the authorized real two-scene subset's metadata-predicted 13-plane overlap. Metadata baseline was ZYX `(+108, 0, 0)` and bounded FFT locally refined it by `(0, +4, +4)`. R-squared increased at every stage: FFT 0.09368 (0.4231 s), 2D rigid 0.18184 (0.0734 s), 2D affine 0.23993 (0.0735 s), 3D affine 0.27868 (0.5183 s). No stage required clamping. See `artifacts/two-scenes-real-staged-refinement/benchmark.json`.

Known limitations for the next increment:

- The synthetic source files do not expose physical voxel scaling in their metadata; the output records zero scaling in this case.
- Fusion currently covers equal-sized, translation-only volumes and is deliberately a baseline, not the planned affine/deformable production registration.
- ZEN display metadata and the CZMAC bridge cannot yet be finalized because the referenced ZenLibraryDocumentation project is not available in this workspace.

## 2026-11-20 — Multi-scene single-channel grouped fusion

Executed the complete grouped workflow on `C4 - 40x LF4D single channel.czi`. Metadata grouped 16 scenes into three same-XY positions: A and B each contain six sequential stacks; C contains four, including the known metadata gap between scenes 12 and 15. Independent groups were aligned concurrently. Every adjacent image pair has FFT, constrained 2D rigid, 2D affine, and 3D affine R-squared/NCC records in `artifacts/single-channel-full-workflow/alignment.json`; the corresponding ZEN table is `alignment-ncc.czt`.

Three one-scene fused CZIs were written because their stage XY positions are distinct and must remain separate for native ZEN XY stitching. They retain the input calibration of 0.7044025 × 0.7044025 × 0.9084595 µm:

| Group | Output XYZ dimensions | Output |
|---|---:|---|
| A | 529 × 547 × 661 | `group_1_fused_zblend.czi` |
| B | 526 × 534 × 652 | `group_2_fused_zblend.czi` |
| C | 545 × 518 × 553 | `group_3_fused_zblend.czi` |

Fusion uses the metadata position plus bounded full-resolution FFT refinement and a Z-only quadratic edge-distance blend (gamma 2). The later rigid/affine stages were measured and recorded for QC, but are intentionally not applied to the full output volume: their transforms are locally fitted to overlap crops and have not yet been validated for safe full-volume CZI resampling.

## 2026-11-20 — Consolidated three-scene CZI

Repackaged the three fused group volumes into `artifacts/single-channel-full-workflow/fused_three_scene_zblend.czi`. It contains exactly three scenes, one per XY position, with independent dimensions: Scene 0 `529 × 547 × 661`, Scene 1 `526 × 534 × 652`, and Scene 2 `545 × 518 × 553` (XYZ). CZI scale calibration is retained for every scene.

The writer's supported API has a scene index but cannot write per-subblock Zeiss `Tags/StageXPosition` data. To preserve source positions losslessly and make them available on re-ingestion, the final CZI contains custom per-scene metadata: `LF4DScene{0,1,2}AbsolutePosition{X,Y,Z}Um`. The reader now recognizes these keys. Their verified XYZ positions (µm) are: Scene 0 `(72396.823, 41290.545, 6315.5634)`, Scene 1 `(72721.412, 41290.545, 6315.5634)`, Scene 2 `(73046.001, 41290.545, 6413.6634)`.
