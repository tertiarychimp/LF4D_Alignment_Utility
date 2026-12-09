"""Re-save the supplied LF4D CZI with ZEN's lossless Zstandard compression."""

from __future__ import print_function

import os
import time


SOURCE = (r"D:\LF4D_Alignment_Utility\SourceDocs\TestData\ReaData"
          r"\C4 - 40x LF4D VolStack-02_processed_9 tiles.czi")
DESTINATION = (r"C:\TempFusionFolder"
               r"\C4 - 40x LF4D VolStack-02_processed_9 tiles_ZEN-lossless.czi")

if not os.path.isfile(SOURCE):
    raise RuntimeError("Source CZI is missing: " + SOURCE)
if os.path.exists(DESTINATION):
    raise RuntimeError("Refusing to overwrite existing destination: " + DESTINATION)

started = time.time()
image = Zen.Application.LoadImage(SOURCE, False)
image.Save(DESTINATION, 100, ZenSaveCompressionMode.ForceCompressed, ZenCompressionMethod.Zstd)

if not os.path.isfile(DESTINATION) or os.path.getsize(DESTINATION) == 0:
    raise RuntimeError("ZEN did not produce a non-empty output CZI.")

# Ensure ZEN can reopen the completed file before reporting success.
verify = Zen.Application.LoadImage(DESTINATION, False)
if verify is None:
    raise RuntimeError("ZEN could not reopen the compressed CZI.")

print("source=" + SOURCE)
print("destination=" + DESTINATION)
print("bytes=" + str(os.path.getsize(DESTINATION)))
print("seconds=" + str(time.time() - started))
