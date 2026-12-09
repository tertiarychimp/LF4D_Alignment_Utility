# Full_Fusion_Plan

## Input and grouping

- Read a multi-scene CZI and group scenes whose XY metadata lies within 50
  pixels.  Each group is one Z-column, ordered by physical Z.
- The user chooses one registration channel in ZEN.  It alone supplies the
  registration metric; the accepted composite transform is applied unchanged
  to every available channel from that source scene.
- Only the physical, metadata-derived intersection of adjacent scenes is used
  for registration scoring and optimization.  Non-overlap is valid source
  data for fusion, never registration data.

## Pairwise registration and acceptance

1. Initialize from physical metadata at essentially zero compute cost.
2. Run bounded FFT residual translation within the metadata overlap.
3. If the FFT result is not sufficiently good, attempt global 3-D affine with
   ANTS neighborhood correlation, using fixed and moving overlap masks.
   Its linear component is restricted to at most 5 degrees of rotation,
   0.90--1.10 singular-value scale, and 0.10 shear; translation remains
   initialized by metadata/FFT rather than being independently clipped.
4. Use a candidate only if valid-overlap NCC strictly improves over its
   initializer.  A rejected candidate leaves the prior transform in place.
5. Where required, run Mattes-MI B-spline local refinement from the last
   accepted result.  Reject it if it does not improve valid-overlap NCC or if
   its initialized valid support is insufficient.

The global affine component is extrapolated through the complete source
volume.  The B-spline is converted to a full-volume displacement field but
uses a cosine taper to zero immediately outside its overlap support, so a
local fit cannot distort unsupported data.

## Column geometry and fusion

- Compose each accepted adjacent-pair transform into a mapping from the final
  column grid to each complete source volume.
- If transformed lowest-to-highest column midpoint drift exceeds 10 pixels,
  apply a smooth Z-dependent XY shear to straighten the column; do nothing at
  or below 10 pixels.
- Resample all channels with their scene's identical composite transform,
  retain source-validity masks, and blend only valid samples with Z-edge
  confidence weighting.
- Missing channels contribute no samples; they are not fabricated as black
  voxels.

## Output and launch contract

- Write one true CZI `M` tile per Z-column, each with `C, Z, Y, X` planes.
- Use the first (lowest-Z) source scene's XY metadata for that tile.
- The CZMAC dialog lists active-image channels; it launches Docker in the
  background and asks the publisher to write
  `<input-stem>_output_YYYYMMDDHHMM.czi` beside the original CZI without
  overwriting an existing file.
- Preserve the Docker staging directory on failure; copy the CZI and its JSON
  provenance manifest when successful.

## Optimized parallel assembly and export

- Treat each Z-column as an independent producer job.  Use a bounded,
  configurable worker pool (initial benchmark: one worker per column, capped
  by available RAM and NVMe throughput) so registration and fusion overlap
  across columns without exhausting host resources.
- Each worker writes one completed multi-channel tile CZI to local NVMe
  staging.  The temporary-tile writer must be benchmarked with the available
  lossless CZI compression modes and the largest practical native subblock
  geometry; the existing plane-at-a-time uncompressed writer is the baseline,
  not the target implementation.
- A single ZEN compositor consumes completed tile CZIs from a bounded queue.
  It obtains their final-resolution `ImageSubBlock` objects, clears scene
  (`S`) bounds, assigns the final `M` index, translates each block's `StartX`
  and `StartY` by the manifest's normalized final mosaic offset, and attaches
  the existing blocks to the destination using
  `destination.Core.SubBlocks.Add(...)`.
- Each worker records its source-stage anchor, fused reference-grid origin,
  absolute fused origin, fused shape, and derived final mosaic pixel start.
  This prevents placement from being guessed after registration/resampling.
- ZEN reopens the saved final CZI and verifies every M tile's persisted X/Y
  directory bounds before the host publishes the output.  The final metadata
  retains absolute XYZ and final mosaic starts for all tiles.
- The synthetic validation proved that these are the same subblock objects,
  rather than a voxel copy.  Validate each attached tile's block count,
  bounds, position metadata, and sampled pixels before accepting it.
- Do not save the growing destination after individual tiles are attached.
  Once all tiles are present, save the complete tiled CZI exactly once,
  directly to the local staging directory.  Generate no pyramid in this
  timing-critical path.
- The final standalone CZI necessarily serializes every output voxel once.
  "Zero-copy" here means no second in-memory composition/resampling copy
  between completed tile CZI files and the final ZEN document.
- Record worker fusion time, temporary-tile write time, queue delay, ZEN
  attachment time, final-save time, CPU/disk utilization, peak memory,
  temporary and final sizes, and output validation results.  Select the
  compression/block configuration by total elapsed time while preserving exact
  pixels, `M` dimensions, channel content, and placement metadata.

### Execution contract

1. A bounded process pool creates one job per Z-column.  Each job performs
   registration, multi-channel resampling, blending, and writes exactly one
   tile CZI to NVMe staging using `zstd0:ExplicitLevel=1` unless benchmarking
   selects another lossless setting.
2. A coordinator records completed tile paths in `tile_manifest.json`, ordered
   by their final M index.  It limits the completed-tile queue to the available
   staging capacity and does not serialize a growing final CZI.
3. `zen_macros/AssembleFusedTilesZeroCopy.py` opens each completed tile,
   attaches its final-resolution `ImageSubBlock` objects to the destination,
   converts S bounds to the required M index, and performs exactly one final
   `ForceCompressed + Zstd` save at quality 100.
4. The writer's 2-D CZI subblocks are kept below its 10 MB limit.  For the
   current 512x512 uint16 planes, each plane is already one practical native
   subblock; larger XY tiles are split into the largest legal blocks rather
   than plane fragments.  Z-plane slabs remain a bounded-memory processing
   unit, not a repeated final-file save.

## Required validation

- Prove masked overlap is used for registration and final blend support.
- Prove exact 10-pixel drift is not corrected and greater drift is corrected.
- Prove all channels from one source use the same composite transform.
- Validate the representative C4 input by CZI read-back: three M tiles,
  calibrated output, and retained tile-position metadata.
