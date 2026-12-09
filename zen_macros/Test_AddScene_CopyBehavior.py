"""ZEN macro: test whether ZenImage.AddScene duplicates source voxels in RAM.

Loads two equal-size CZI volumes, adds both as scenes to a new ZenImage, and
records elapsed time and ZEN's private-memory change before any CZI is saved.
It deliberately does *not* save the assembled image: saving is always a new
CZI serialization and would obscure the AddScene-only result.
"""
import clr
clr.AddReference("System")
clr.AddReference("System.Windows.Forms")

from System import GC
from System.Diagnostics import Process, Stopwatch
from System.IO import File, Path
from System.Windows.Forms import MessageBox

ROOT = r"D:\LF4D_Alignment_Utility"
INPUT_DIR = Path.Combine(ROOT, "SourceDocs", "TestData", "DeformationTestDataSource")
FIRST = Path.Combine(INPUT_DIR, "25pcFill.czi")
SECOND = Path.Combine(INPUT_DIR, "50pcFill.czi")
REPORT = Path.Combine(ROOT, "artifacts", "zen_addscene_copy_test.txt")

def private_bytes():
    process = Process.GetCurrentProcess()
    process.Refresh()
    return process.PrivateMemorySize64

def mb(value):
    return "{0:0.1f}".format(value / 1024.0 / 1024.0)

if not File.Exists(FIRST) or not File.Exists(SECOND):
    raise Exception("Expected test inputs were not found: " + FIRST + " / " + SECOND)

GC.Collect()
before_load = private_bytes()
first = Zen.Application.LoadImage(FIRST, False)
second = Zen.Application.LoadImage(SECOND, False)
GC.Collect()
after_load = private_bytes()

# This is the candidate scene-assembly operation under test.  No pixel-copy
# method (CopyPixels*, AddSubImage) is called anywhere in this macro.
combined = ZenImage()
timer = Stopwatch.StartNew()
combined.AddScene(first, 0, 0)
combined.AddScene(second, 1, 0)
timer.Stop()
GC.Collect()
after_add = private_bytes()

report = "\r\n".join([
    "ZEN AddScene copy-behavior test",
    "source_1=" + FIRST,
    "source_2=" + SECOND,
    "addscene_elapsed_ms=" + str(timer.ElapsedMilliseconds),
    "private_mb_before_load=" + mb(before_load),
    "private_mb_after_load=" + mb(after_load),
    "private_mb_after_addscene=" + mb(after_add),
    "private_mb_delta_addscene=" + mb(after_add - after_load),
    "result=AddScene invoked for two images; no output CZI was saved.",
    "interpretation=near-zero time and memory delta supports reference assembly; a material volume-sized delta indicates a copy."
])
File.WriteAllText(REPORT, report)
Zen.Application.Documents.Add(combined)
MessageBox.Show(report, "LF4D AddScene test")
