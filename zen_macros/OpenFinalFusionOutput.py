"""Open the completed VolStack-02 fusion result as a visible ZEN document."""
from __future__ import print_function

PATH = (r"D:\LF4D_Alignment_Utility\SourceDocs\TestData\ReaData"
        r"\C4 - 40x LF4D VolStack-02_processed_output_202611250427.czi")

image = Zen.Application.LoadImage(PATH, False)
Zen.Application.Documents.Add(image)
print("Opened: " + PATH)
