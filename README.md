# LF4D Alignment Utility

Dockerized CZI registration and fusion utility for ZEN/CZMAC workflows. The initial release targets multiple single-channel, single-position 3D CZI stacks and emits a fused CZI.

## Distribution

The public release image is `tertiarychimp/lf4d-alignment:0.1.0`.

```powershell
docker pull tertiarychimp/lf4d-alignment:0.1.0
```

The installable ZEN macro and its workflow guide are packaged together at
`external_resources/LF4D_Fusion_ZEN.zip`. See its `ReadMe.txt` for ZEN TCP
Macro setup, NVMe staging requirements, macro installation, and use of the
`LF4D_IMAGE` override for a later compatible image.

## Current milestone

The repository contains the first vertical slice: versioned job manifests, CZI inspection, FFT translation estimation, array fusion, QC metrics, CZI writing, and a synthetic-data smoke workflow. The output adapter writes a valid initial single-channel Z-stack CZI; the exact ZEN display-metadata contract remains to be verified during bridge integration.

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

The ZEN **LF4D Full Fusion** macro and `Publish-FullFusion.ps1` use the adaptive
parallel workflow. It uses at most 80% of Docker-visible logical CPUs and 75%
of Docker-visible available RAM, then allocates native registration threads per
worker to avoid CPU oversubscription. `-Workers N` can lower this automatic
allocation but cannot exceed the safety budget. A detached host progress window
shows per-column state plus CPU, GPU, memory, and disk activity; closing it does
not interrupt the fusion job.


### Overlap NCC volume

The slab fusion commands write `fused_ncc_qc.czi` beside the tile manifest.
The Windows publisher saves it beside the final image with the same stem and
an `_ncc_qc.czi` suffix. The CZI contains one true-color volume with at least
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
below 90%, and green at 90% and above. The public 0.1.0 image predates this
output. For the ZEN launcher, build an updated image and set `LF4D_IMAGE` in
the environment ZEN inherits, or pass `-Image` to the PowerShell publisher.
