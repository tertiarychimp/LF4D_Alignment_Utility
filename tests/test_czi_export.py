import sys
import types

import numpy as np

from lf4d_alignment.czi import write_single_stack_czi, write_single_tile_slabs_czi
from lf4d_alignment.export import czi_export_record


class _Writer:
    def __init__(self, path):
        self.path = path
        self.planes = []
        self.metadata = None

    def write(self, data, plane=None):
        self.planes.append((data.copy(), dict(plane)))

    def write_metadata(self, **kwargs):
        self.metadata = kwargs


class _Context:
    def __init__(self, path):
        self.writer = _Writer(path)
        self.path = path

    def __enter__(self):
        return self.writer

    def __exit__(self, *_):
        self.path.write_bytes(b"valid-czi")


def test_slabbed_writer_quantizes_without_a_full_volume_copy(monkeypatch, tmp_path) -> None:
    contexts = []

    def create_czi(path, exist_ok):
        context = _Context(tmp_path / "output.czi")
        contexts.append(context)
        return context

    monkeypatch.setitem(sys.modules, "pylibCZIrw", types.SimpleNamespace(czi=types.SimpleNamespace(create_czi=create_czi)))
    volume = np.array([[[1.2, -1.0]], [[70000.0, 2.8]], [[3.1, 4.9]]], dtype=np.float32)
    output = tmp_path / "output.czi"

    timings = write_single_stack_czi(output, volume, (1.0, 2.0, 3.0), slab_depth=2)

    writer = contexts[0].writer
    assert [coordinates["Z"] for _, coordinates in writer.planes] == [0, 1, 2]
    assert [plane.dtype for plane, _ in writer.planes] == [np.dtype("uint16")] * 3
    assert writer.planes[0][0].tolist() == [[1, 0]]
    assert writer.planes[1][0].tolist() == [[65535, 3]]
    assert writer.metadata["scale_z"] == 3e-6
    assert timings["slab_depth"] == 2
    assert timings["czi_bytes"] == len(b"valid-czi")


def test_export_record_captures_integrity_data(tmp_path) -> None:
    output = tmp_path / "volume.czi"
    output.write_bytes(b"czi")

    record = czi_export_record(output, (3, 4, 5), {"writer_seconds": 0.1})

    assert record["file"] == "volume.czi"
    assert record["bytes"] == 3
    assert record["shape_zyx"] == [3, 4, 5]
    assert len(record["sha256"]) == 64


def test_incremental_tile_writer_consumes_ordered_multichannel_slabs(monkeypatch, tmp_path) -> None:
    contexts = []

    def create_czi(path, exist_ok, compression_options=None):
        context = _Context(tmp_path / "tile.czi")
        contexts.append(context)
        return context

    monkeypatch.setitem(sys.modules, "pylibCZIrw", types.SimpleNamespace(czi=types.SimpleNamespace(create_czi=create_czi)))
    output = tmp_path / "tile.czi"
    slabs = iter(((0, {0: np.ones((2, 2, 2)), 1: np.full((2, 2, 2), 2)}), (2, {0: np.full((1, 2, 2), 3), 1: np.full((1, 2, 2), 4)})))

    result = write_single_tile_slabs_czi(
        output, slabs, (1.0, 1.0, 1.0), (2.0, 3.0, 4.0), {0: "C0", 1: "C1"}, (3, 2, 2), "zstd0:ExplicitLevel=1"
    )

    writer = contexts[0].writer
    assert [(coordinates["M"], coordinates["C"], coordinates["Z"]) for _, coordinates in writer.planes] == [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 0, 2), (0, 1, 2)
    ]
    assert writer.metadata["channel_names"] == {0: "C0", 1: "C1"}
    assert result["czi_bytes"] == len(b"valid-czi")
