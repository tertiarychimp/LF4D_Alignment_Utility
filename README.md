# LF4D Alignment Utility

Dockerized CZI registration and fusion utility for ZEN/CZMAC workflows. 

## Distribution

The public release image is `tertiarychimp/lf4d-alignment:0.2.1`.

```powershell
docker pull tertiarychimp/lf4d-alignment:0.2.1
```

The installable ZEN macro and its workflow guide are packaged together at
`external_resources/LF4D_Fusion_ZEN.zip`. See its `ReadMe.txt` for ZEN TCP
Macro setup, NVMe staging requirements, macro installation, and use of the
`LF4D_IMAGE` override for a later compatible image.

## Release 0.2.1

The progress window now shows the lowest, median, and highest final preblend
seam NCC for each completed Z-column. Hover over a cell to see its score and
color threshold. **Cancel fusion** stops the displayed run and removes its
temporary files once Docker and ZEN release them. Update the Windows publisher
and progress scripts from this release alongside the Docker image.

## Release 0.2.0

This release adds constrained affine fitting, stricter B-spline acceptance,
corrected overlap and slab reads, and final preblend NCC provenance. The ZEN
launcher supports registration-channel selection, a remembered output folder,
unfused seam review, and opening the published results in ZEN. The progress
window reports Docker connectivity and completed durations.

## Synthetic smoke test

Do not use the real LF4D data during initial validation. The compose command uses only the bead-stack pair mounted read-only at `/input`.

```powershell
Copy-Item .env.example .env -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force artifacts
docker compose build
docker compose run --rm alignment
```

Inspect, register, and create an intermediate NumPy result and QC report:

```powershell
docker compose run --rm alignment register /input/BeadStack1.czi /input/BeadStack2_bottom10_then_top.czi --output /output/synthetic-job
```

The resulting `job.json` records all input paths, generated transforms, metrics, and output artifact paths. It also writes `fused.czi` plus a NumPy intermediate for technical inspection.

## Fast Windows publication

Writing a CZI incrementally through a Docker Desktop bind mount is slow. Use the host-side
publisher for a single-scene CZI: it writes locally in the container, bulk-copies the completed
job once, verifies checksum and dimensions, then publishes beside the input as
`<input-name>_processed.czi`. The final JSON manifest is named `<input-name>_processed.json`.

```powershell
.\scripts\Publish-LF4DAlignment.ps1 -InputCzi "C:\data\sample.czi"
```

The publisher refuses to overwrite an existing processed CZI or manifest. It publishes the
manifest last, so it is the completion marker ZEN/CZMAC should observe. Add
`-WriteIntermediate` only when the diagnostic NumPy intermediate is needed.

## Adaptive full-volume fusion

The ZEN **LF4D Fusion Utility** macro and `Publish-FullFusion.ps1` use the adaptive
parallel workflow. It uses at most 80% of Docker-visible logical CPUs and 75%
of Docker-visible available RAM, then allocates native registration threads per
worker to avoid CPU oversubscription. `-Workers N` can lower this automatic
allocation but cannot exceed the safety budget. A detached host progress window
shows per-column state plus CPU, GPU, memory, and disk activity; closing it does
not interrupt the fusion job. The NCC cells show the lowest, median, and highest
final preblend seam scores for each completed Z-column. Scores above 50% are
green, scores from 20% through 50% are yellow, and lower scores are red.
Columns without valid seam scores show N/A. Images that report scores only
in the tile manifest show the NCC cells after the manifest is written.

Use **Cancel fusion** in the progress window to stop that run and remove its
temporary staging files. If ZEN is assembling the result, cancellation
waits for assembly to stop before cleaning its files. The publisher turns
off cancellation when completed copies are ready to publish. Closing the
progress window leaves the run active.


### Overlap NCC volume

The slab fusion commands write `fused_ncc_qc.czi` beside the tile manifest.
The standalone Windows publisher can save it beside the final image with an
`_ncc_qc.czi` suffix. ZEN uses unfused seam review as its QC image. The CZI contains one true-color volume with at least
10× fewer samples per axis wherever the fused axis is at least 10 voxels long.
Its voxel spacing preserves the final mosaic's physical field of view.

Each adjacent registration pair supplies its selected NCC to the overlap of
its transformed supports. A QC voxel touched by multiple overlaps uses the
lowest score. Elsewhere, the two closest distinct scored overlaps supply a
distance-weighted linear interpolation in physical units. One scored region
supplies its score throughout, and dark grey indicates that no scored region
is available. An undefined score is red on its overlap and is excluded from
interpolation. The `overlap_qc` manifest entry records calibration and undefined
pairs.

The bands are red below 50%, orange from 50% to below 70%, yellow from 70% to
below 90%, and green at 90% and above.

### Unfused seam review

Pass `--write-unfused-review` to either CPU slab-fusion command or
`-WriteUnfusedReview` to the Windows publisher. Each registered column gets
its own calibrated CZI. Source stacks in Z order are separate channels from
the registration channel, colored alternately red and green. Toggle two
adjacent channels at a time in ZEN to inspect a seam.

The RGB QC volume uses Pearson NCC on jointly supported, final preblend
registration-channel voxels. The manifest records these scores and counts
alongside registration scores, candidate decisions, and any review paths.
An undefined final score is recorded explicitly. These features require
a Docker image built from the updated source.

### Launch fusion from ZEN

Open `zen_macros/LF4D_FullFusion.czmac` in ZEN and run it with a saved CZI
active. Select the registration channel, output folder, and worker limit.
The launcher requests one native thread per worker. The progress window opens automatically. The output folder defaults to the last folder used. Enable **Open Fusion results when completed** to open the fused CZI and any unfused review CZIs in ZEN. The review checkbox
exports only the selected source channel, with a separate red or green
display channel for each aligned stack.

ZEN uses `tertiarychimp/lf4d-alignment:0.2.1` by default. Set `LF4D_IMAGE`
in ZEN's environment to select another image. The PowerShell publisher also
takes `-OutputDirectory` directly. When omitted, it publishes beside the input.
