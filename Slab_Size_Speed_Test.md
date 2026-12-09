# 3×3 slab size and source-plane cache speed test

The **16-plane configuration with caching** was the fastest to reproduce all nine baseline tiles exactly. It completed tile production in **376.58 s**, a reduction of **17.64 s (4.48%)** from the uncached 16-plane baseline. It fetched **4,729 fewer source planes (15.3%)**. Larger slabs reduced wall time in this sweep, but they changed decoded voxel values in all nine tiles.

## Test design

Use the same NVMe-staged nine-tile CZI for every condition. Hold the CPU-only Docker image (`lf4d-alignment:cpu-benchmark`), nine workers, one native thread per worker, registration channel 0, temporary-tile Zstd level 1, and 60 GiB container memory limit fixed. Write each condition to a fresh output directory. Time tile production separately from input staging, output verification, and final ZEN mosaic assembly.

1. Run the 16-, 32-, and 64-plane configurations once each with caching off, in that order. For every fusion read, log the tile, output slab, source scene, channel, and requested and fetched Z ranges. Count the requested planes shared with the preceding slab for the same scene and channel.
2. If any uncached condition shares at least 10% of its requested planes with the preceding slab, run each depth once with caching on. The cache retains the previous source range per scene and channel, fetches missing planes, and uses the same 128 MiB cap per worker at every depth. The 16-plane baseline met the trigger with 15.3% overlap.
3. Verify all nine temporary CZIs after each condition. Compare hashes of decoded voxel data and check dimensions, channel identities and order, voxel calibration, tile position, and manifest mosaic placement. Compare each condition against the 16-plane uncached baseline and each cached condition against the uncached run at the same depth.

### Timing source reads, fusion, and writing separately

The CZI writer pulls each output slab from a generator. Its elapsed time therefore contains both upstream slab computation and writing. Use nested timers around the existing calls:

| Measurement | How to time it |
|---|---|
| Source reads and cache handling | Time source reads and cache retrieval or reconstruction inside the fusion loop. Count actual slab read calls and planes fetched separately from requested planes. |
| Resampling and blending | Time each advance of the slab generator and subtract the timed reads and cache handling. This bucket also includes output slab preparation. |
| CZI compression and writing | Time the streaming writer and subtract the time spent advancing the generator. This bucket includes writer-side pixel conversion, encoding, file writes, metadata, and close. |

Check that the three buckets add up to the measured streaming interval for each tile. Report the slowest tile's stage times alongside the overall tile-production wall time. Worker intervals overlap because tiles run concurrently, so summed worker times measure cumulative work. Sample container memory during tile production and record the peak observed sample.

## Results

Input was `C4 - 40x LF4D VolStack-02_processed_9 tiles.czi`. All six conditions completed once in container `lf4d-slab-depth-sweep`.

| Slab depth | Cache | Wall time (s) | Change vs. baseline | CZI slab read calls | Planes fetched | Decoded data fetched (GiB) | Sampled peak memory (GiB) | Exact tile matches vs. baseline |
|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | Off | 394.22 | 0.00% | 1,872 | 30,868 | 30.14 | 12.53 | 9/9 |
| 32 | Off | 370.39 | −6.05% | 1,012 | 28,280 | 27.62 | 15.35 | 0/9 |
| 64 | Off | 379.26 | −3.79% | 580 | 27,180 | 26.54 | 20.84 | 0/9 |
| **16** | **On** | **376.58** | **−4.48%** | **1,837** | **26,139** | **25.53** | **13.67** | **9/9** |
| 32 | On | 372.49 | −5.51% | 1,010 | 27,580 | 26.93 | 16.58 | 0/9 |
| 64 | On | 373.94 | −5.14% | 579 | 27,071 | 26.44 | 21.71 | 0/9 |

The read counts cover source slab reads during fusion. Decoded data fetched measures the size of the source plane arrays returned by the CZI reader. Physical disk traffic was unmeasured.

### Stage times for the slowest tile

Manifest tile 4 was the slowest in all six conditions. The timings below cover its streaming stage. Overall wall time also includes registration and other tile-production work.

| Slab depth | Cache | Reads and cache (s) | Resampling and blending (s) | Compression and writing (s) |
|---:|:---:|---:|---:|---:|
| 16 | Off | 106.48 | 151.30 | 12.08 |
| 32 | Off | 73.88 | 164.66 | 11.31 |
| 64 | Off | 61.43 | 183.97 | 11.98 |
| 16 | On | 94.02 | 148.65 | 11.33 |
| 32 | On | 73.51 | 165.19 | 11.34 |
| 64 | On | 59.38 | 179.89 | 12.09 |

## Output verification and conclusion

Caching preserved decoded voxel values in all nine tiles at each fixed slab depth. Moving from 16 planes to 32 or 64 changed decoded voxel hashes in every tile, while dimensions, channel identities and order, calibration, tile position, and mosaic placement matched. Voxel difference magnitudes remain unmeasured.

Under the exact-match and memory criteria, the best measured configuration was **16 planes with caching**. The timing differences are single-run observations.

- [Benchmark runner](scripts/benchmark_slab_depth.py)
- [Earlier 3×3 CPU benchmark](artifacts/cpu_memory_strategy_benchmark_20261202.md)
- Raw results and per-condition manifests are under `C:\TempFusionFolder\slab-depth-sweep`. The summary file is `benchmark-summary.json`.
