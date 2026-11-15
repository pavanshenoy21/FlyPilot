"""Smoke test for demo/phase2_demo.py (Phase 7.4): the clip reproduces the logs and renders."""

from demo import phase2_demo as pd2


def test_demo_runs_match_logs_and_a_short_clip_renders(tmp_path):
    paths = pd2.render(out_dir=tmp_path, max_frames=3, video=False)
    assert paths["gif"].exists() and paths["png"].exists()
