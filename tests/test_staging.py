from pathlib import Path

from lf4d_alignment.staging import prepare_nvme_stage


def test_nonstaged_source_is_copied_and_verified(tmp_path: Path) -> None:
    source = tmp_path / "source" / "input.czi"
    source.parent.mkdir()
    source.write_bytes(b"immutable source")
    staged, record = prepare_nvme_stage(source, tmp_path / "stage")

    assert staged.read_bytes() == source.read_bytes()
    assert record["source_staged"] is True
    assert record["sha256"]


def test_staged_source_is_not_copied_again(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    source = stage / "source" / "input.czi"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"already staged")

    staged, record = prepare_nvme_stage(source, stage)

    assert staged == source.resolve()
    assert record["source_staged"] is False
