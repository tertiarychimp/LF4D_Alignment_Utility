"""Assemble completed per-column CZI tiles without an image-level voxel copy.

Each manifest column records the fused grid's absolute physical origin and
its normalized final mosaic ``StartX``/``StartY`` coordinates.  ZEN attaches
the existing final-resolution ImageSubBlock objects, translating only their
directory bounds.  Pixels are serialized exactly once, during the final save.
"""
from __future__ import print_function
import json
import os
import time

MANIFEST = globals().get("LF4D_TILE_MANIFEST", os.environ.get("LF4D_TILE_MANIFEST", r"D:\LF4D_Alignment_Utility\artifacts\tile_manifest.json"))

with open(MANIFEST, "r") as handle:
    manifest = json.load(handle)
tile_files = manifest["tile_files"]
columns = manifest["columns"]
output_czi = manifest["output_czi"]
if not tile_files:
    raise RuntimeError("Tile manifest has no tile files.")
if len(tile_files) != len(columns):
    raise RuntimeError("Tile manifest has mismatched tile files and columns.")
if os.path.exists(output_czi):
    raise RuntimeError("Refusing to overwrite output: " + output_czi)

def _tile_start(record):
    value = record.get("mosaic_start_xy_px")
    if value is None or len(value) != 2:
        raise RuntimeError("Tile %s has no mosaic_start_xy_px placement." % record.get("tile"))
    return int(value[0]), int(value[1])

def _position_metadata(destination, record, m_index):
    """Record all tile positions for LF4D re-ingestion and audit."""
    attrs = destination.Core.Metadata.CustomAttributes
    absolute = record.get("absolute_origin_xyz_um")
    if absolute is None or len(absolute) != 3:
        raise RuntimeError("Tile %s has no absolute_origin_xyz_um." % m_index)
    attrs["LF4DAlignmentSchema"] = "2.1"
    attrs["LF4DTileCount"] = str(len(columns))
    attrs["LF4DTile%dAbsolutePositionXUm" % m_index] = str(float(absolute[0]))
    attrs["LF4DTile%dAbsolutePositionYUm" % m_index] = str(float(absolute[1]))
    attrs["LF4DTile%dAbsolutePositionZUm" % m_index] = str(float(absolute[2]))
    start_x, start_y = _tile_start(record)
    attrs["LF4DTile%dMosaicStartX" % m_index] = str(start_x)
    attrs["LF4DTile%dMosaicStartY" % m_index] = str(start_y)
    attrs["LF4DTile%dSourceScenes" % m_index] = ",".join(str(value) for value in record.get("scenes", []))

def _place_blocks(blocks, record, m_index):
    """Translate block directory bounds into the final mosaic coordinate frame."""
    start_x, start_y = _tile_start(record)
    count = 0
    for block in blocks:
        # Preserve any source-local chunk coordinate; only translate it.
        block.Bounds.StartX = int(block.Bounds.StartX) + start_x
        block.Bounds.StartY = int(block.Bounds.StartY) + start_y
        block.Bounds.ValidX = True
        block.Bounds.ValidY = True
        block.Bounds.StartM = m_index; block.Bounds.SizeM = 1; block.Bounds.ValidM = True
        block.Bounds.StartS = 0; block.Bounds.SizeS = 1; block.Bounds.ValidS = False
        count += 1
    if count == 0:
        raise RuntimeError("Tile %s contains no final-resolution blocks." % m_index)
    return count

started = time.time()
sources = []
destination = None
verify = None
try:
    for m_index, tile_file in enumerate(tile_files):
        source = Zen.Application.LoadImage(tile_file, False)
        sources.append(source)
        if destination is None:
            destination = Zen.Processing.Utilities.ShallowCloneSubset(source)
            _place_blocks(destination.Core.SubBlocks.GetFinalBlocks(), columns[m_index], m_index)
            _position_metadata(destination, columns[m_index], m_index)
            continue
        blocks = source.Core.SubBlocks.GetFinalBlocks()
        _place_blocks(blocks, columns[m_index], m_index)
        _position_metadata(destination, columns[m_index], m_index)
        for block in blocks:
            destination.Core.SubBlocks.Add(block)

    destination.Core.RecalculateBounds()
    expected = dict((index, _tile_start(record)) for index, record in enumerate(columns))
    observed = {}
    for block in destination.Core.SubBlocks.GetFinalBlocks():
        m_index = int(block.Bounds.StartM)
        observed.setdefault(m_index, [int(block.Bounds.StartX), int(block.Bounds.StartY)])
    if set(observed.keys()) != set(expected.keys()):
        raise RuntimeError("Final CZI does not contain every expected M tile: " + str(observed.keys()))
    for m_index, start_xy in expected.items():
        if tuple(observed[m_index]) != tuple(start_xy):
            raise RuntimeError("Tile %s placement mismatch: expected %s, found %s" % (m_index, start_xy, observed[m_index]))
    destination.Core.SetModified()
    destination.Core.RaiseDataChanged()
    assembly_seconds = time.time() - started
    save_started = time.time()
    destination.Save(output_czi, 100, ZenSaveCompressionMode.ForceCompressed, ZenCompressionMethod.Zstd)
    verify = Zen.Application.LoadImage(output_czi, False)
    verified = {}
    for block in verify.Core.SubBlocks.GetFinalBlocks():
        m_index = int(block.Bounds.StartM)
        verified.setdefault(m_index, [int(block.Bounds.StartX), int(block.Bounds.StartY)])
    if set(verified.keys()) != set(expected.keys()):
        raise RuntimeError("Saved CZI is missing expected M tiles: " + str(verified.keys()))
    for m_index, start_xy in expected.items():
        if tuple(verified[m_index]) != tuple(start_xy):
            raise RuntimeError("Saved CZI placement mismatch for tile %s: expected %s, found %s" % (m_index, start_xy, verified[m_index]))
    result = {
        "tile_count": len(tile_files), "assembly_seconds": assembly_seconds,
        "save_seconds": time.time() - save_started, "total_seconds": time.time() - started,
        "output_czi": output_czi, "bounds": str(destination.Core.Bounds),
        "subblocks": int(destination.Core.SubBlocks.Count), "tile_starts_xy_px": expected,
        "verified_tile_starts_xy_px": verified, "verified_bounds": str(verify.Core.Bounds),
        "compression": "ZEN ForceCompressed + Zstd, quality 100",
    }
    if manifest.get("review_files"):
        result["review_files"] = manifest["review_files"]
    if any("pairs" in record for record in manifest.get("columns", [])):
        result["column_registration"] = [
            {"tile": record["tile"], "scenes": record["scenes"], "pairs": record.get("pairs", [])}
            for record in manifest["columns"]
        ]
    if manifest.get("overlap_qc"):
        result["overlap_qc"] = manifest["overlap_qc"]
    with open(manifest.get("result_json", output_czi + ".json"), "w") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))
finally:
    # These images are private to the assembler. Release the CZI handles
    # before the runner acknowledges completion to the publisher.
    for image in [verify, destination] + list(reversed(sources)):
        if image is not None:
            try:
                image.Close()
            except Exception as error:
                print("Could not close staged image: " + str(error))
