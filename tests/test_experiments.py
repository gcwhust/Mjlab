from datetime import UTC, datetime

from mjlab.experiments import ExperimentLayout, build_chronological_index


def test_experiment_layout_is_timestamped_and_categorized(tmp_path):
    layout = ExperimentLayout.create(
        tmp_path / "experiments",
        "Oracle V1",
        now=datetime(2026, 8, 20, 14, 30, 5, tzinfo=UTC),
    )
    assert layout.experiment_id == "20260820-143005_oracle-v1"
    assert all(
        path.is_dir()
        for path in (layout.logs, layout.checkpoints, layout.evaluation, layout.replays, layout.curves)
    )


def test_chronological_index_preserves_source_files(tmp_path):
    source = tmp_path / "artifacts" / "replays"
    source.mkdir(parents=True)
    video = source / "round.mp4"
    video.write_bytes(b"video")
    manifest = build_chronological_index(tmp_path)
    assert manifest.exists()
    assert video.read_bytes() == b"video"
    assert next(iter((tmp_path / "history").rglob("*.mp4"))).is_symlink()
