"""Smoke test for fly/shuffle_figure.py (Phase 7.3): it draws from the saved logs only."""

from fly import shuffle_figure as sf


def test_figure_is_written_from_saved_logs(tmp_path):
    out = sf.make_figure(path=tmp_path / "shuffle_histogram.png")
    assert out.exists() and out.stat().st_size > 10_000
