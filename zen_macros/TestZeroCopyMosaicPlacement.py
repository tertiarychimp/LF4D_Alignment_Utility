"""Disposable proof that zero-copy block attachment retains mosaic placement."""
from __future__ import print_function

import datetime
import os
import System

STAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
PROJECT_ROOT = globals().get("PROJECT_ROOT", r"D:\LF4D_Alignment_Utility")
OUT = os.path.join(PROJECT_ROOT, "artifacts", "ZeroCopyMosaicPlacement", STAMP)
if not os.path.isdir(OUT):
    os.makedirs(OUT)

SIZE = 64
POSITIONS = [(0, 0), (64, 0), (128, 0), (0, 64), (64, 64), (128, 64)]
VALUES = [1000, 2000, 3000, 4000, 5000, 6000]

def pixel(image, subset):
    data = image.CopyPixelsToArray(subset, ZenPixelType.Gray16)
    return int(data[0]) + (int(data[1]) << 8)

def place(blocks, index, xy):
    for block in blocks:
        block.Bounds.StartX = int(block.Bounds.StartX) + xy[0]
        block.Bounds.StartY = int(block.Bounds.StartY) + xy[1]
        block.Bounds.ValidX = True; block.Bounds.ValidY = True
        block.Bounds.StartM = index; block.Bounds.SizeM = 1; block.Bounds.ValidM = True
        block.Bounds.StartS = 0; block.Bounds.SizeS = 1; block.Bounds.ValidS = False

paths = []
for index, value in enumerate(VALUES):
    image = ZenImage(SIZE, SIZE, ZenPixelType.Gray16, value)
    path = os.path.join(OUT, "tile_%d.czi" % index)
    image.Save(path)
    paths.append(path)

sources = [Zen.Application.LoadImage(path, False) for path in paths]
composite = Zen.Processing.Utilities.ShallowCloneSubset(sources[0])
place(composite.Core.SubBlocks.GetFinalBlocks(), 0, POSITIONS[0])
for index in range(1, len(sources)):
    blocks = sources[index].Core.SubBlocks.GetFinalBlocks()
    place(blocks, index, POSITIONS[index])
    for block in blocks:
        composite.Core.SubBlocks.Add(block)
composite.Core.RecalculateBounds()
composite.Core.SetModified(); composite.Core.RaiseDataChanged()

expected = dict((index, POSITIONS[index]) for index in range(len(POSITIONS)))
observed = {}
for block in composite.Core.SubBlocks.GetFinalBlocks():
    observed[int(block.Bounds.StartM)] = (int(block.Bounds.StartX), int(block.Bounds.StartY))
if observed != expected:
    raise RuntimeError("placement mismatch: expected %s observed %s" % (expected, observed))
if int(composite.Core.Bounds.SizeX) != 192 or int(composite.Core.Bounds.SizeY) != 128:
    raise RuntimeError("mosaic envelope mismatch: " + str(composite.Core.Bounds))

output = os.path.join(OUT, "mosaic.czi")
composite.Save(output, 100, ZenSaveCompressionMode.ForceCompressed, ZenCompressionMethod.Zstd)
verify = Zen.Application.LoadImage(output, False)
for index, xy in enumerate(POSITIONS):
    # CZI subset coordinates are one-based; each sample is at its tile's
    # translated top-left location.
    value = pixel(verify, "M(%d)|X(%d)|Y(%d)" % (index + 1, xy[0] + 1, xy[1] + 1))
    if value != VALUES[index]:
        raise RuntimeError("pixel mismatch at tile %d: %d" % (index, value))

result = os.path.join(OUT, "result.txt")
with open(result, "w") as handle:
    handle.write("status=ok\n")
    handle.write("output=%s\n" % output)
    handle.write("bounds=%s\n" % verify.Core.Bounds)
    handle.write("observed=%s\n" % observed)
print("RESULT_FILE=" + result)
Zen.Application.Documents.Add(verify)
