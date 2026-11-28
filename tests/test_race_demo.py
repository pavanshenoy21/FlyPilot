"""Tests for Phase 13 race demo."""

from __future__ import annotations

from pathlib import Path

from demo.race_demo import RACE_SEQUENCE, record_race_video, run_race, save_race_still
from fly.circuit import load_circuit
from models.cnn import SmallCNN, TorchWindowController
from sim.closed_loop import StreamingFlyController, make_real_fly_controller


def test_race_sequence_and_smoke_run(tmp_path: Path):
    fly = make_real_fly_controller()
    cnn = TorchWindowController(SmallCNN(), threshold=0.99)
    outcome = run_race(
        fly,
        cnn,
        name_b="CNN smoke",
        sequence=RACE_SEQUENCE[:2],
    )
    assert len(outcome.a_results) >= 1
    assert len(outcome.b_results) >= 1
    still = save_race_still(outcome, path=tmp_path / "race.png")
    assert still.exists()

    mp4, gif = record_race_video(
        StreamingFlyController(load_circuit(), fly.input_gain),
        cnn,
        spec=RACE_SEQUENCE[1],
        out_mp4=tmp_path / "race.mp4",
        out_gif=tmp_path / "race.gif",
    )
    assert (mp4 is not None and mp4.exists()) or (gif is not None and gif.exists())
