import pytest

pytest.importorskip("typer")
from typer.testing import CliRunner

from lf4d_alignment import cli


@pytest.mark.parametrize("command", ["fuse-czi-columns", "fuse-czi-columns-parallel"])
def test_review_option_reaches_worker_pool(monkeypatch, tmp_path, command):
    source = tmp_path / "input.czi"
    source.touch()
    passed = {}

    def run(*args, **kwargs):
        passed.update(kwargs)
        return {}

    monkeypatch.setattr(cli, "run_parallel_tiles", run)
    result = CliRunner().invoke(cli.app, [
        command, str(source), "--registration-channel", "0", "--output", str(tmp_path),
        "--nvme-stage-root", str(tmp_path), "--write-unfused-review",
    ])
    assert result.exit_code == 0, result.output
    assert passed["write_unfused_review"] is True
