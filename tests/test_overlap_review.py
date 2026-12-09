import numpy as np
import pytest

from lf4d_alignment.overlap_review import review_writer


def test_review_writes_alternating_scene_colors_for_arbitrary_counts(tmp_path):
    czi = pytest.importorskip("pylibCZIrw.czi")
    reader_type = pytest.importorskip("aicspylibczi").CziFile
    path = tmp_path / "review.czi"
    pixels = np.array([[[7, 8]]], dtype=np.float32)
    support = np.array([[[True, False]]])
    with review_writer(path, [4, 1, 8, 6, 0], (1, 2, 3), (4, 5, 6), np.dtype("uint16"), None) as write:
        write(0, (1, 1, 2), {4: (pixels, support)})
    meta = reader_type(str(path)).meta
    channels = meta.findall(".//DisplaySetting/Channels/Channel")
    assert [channel.findtext("Color") for channel in channels] == [
        "#FFFF0000", "#FF00FF00", "#FFFF0000", "#FF00FF00", "#FFFF0000",
    ]
    with czi.open_czi(str(path)) as reader:
        assert reader.total_bounding_box["C"] == (0, 5)
        assert reader.read(plane={"C": 4, "Z": 0}).ravel().tolist() == [7, 0]
        assert not reader.read(plane={"C": 3, "Z": 0}).any()
