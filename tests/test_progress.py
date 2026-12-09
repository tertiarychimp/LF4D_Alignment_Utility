import json

from lf4d_alignment.progress import timestamp_fields, write_overview, write_progress


def test_column_progress_retains_start_time_when_updated(tmp_path) -> None:
    start = timestamp_fields("column_started")
    write_progress(tmp_path, 3, status="processing", **start)
    write_progress(tmp_path, 3, status="completed", **timestamp_fields("column_finished"))

    record = json.loads((tmp_path / "column_003.json").read_text(encoding="utf-8"))

    assert record["column_id"] == 3
    assert record["column_started_at_utc"] == start["column_started_at_utc"]
    assert "column_finished_at_utc" in record


def test_job_overview_retains_start_time_when_completed(tmp_path) -> None:
    start = timestamp_fields("job_started")
    write_overview(tmp_path, status="running", **start)
    write_overview(tmp_path, status="complete", **timestamp_fields("job_finished"))

    overview = json.loads((tmp_path / "overview.json").read_text(encoding="utf-8"))

    assert overview["status"] == "complete"
    assert overview["job_started_at_utc"] == start["job_started_at_utc"]
    assert "job_finished_at_utc" in overview
