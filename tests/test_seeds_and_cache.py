"""Tests for Phase 8.3 (disjoint seed sets), 8.4 (episode disk cache), and 8.5 (prereg frozen)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from sim.cache import cache_key, episode_path, load_episode, load_or_render, save_episode
from sim.episodes import Episode, plan_episode
from sim.seeds import (
    all_seed_sets,
    check_disjoint,
    cnn_training_pool_specs,
    fly_calibration_specs,
    threshold_specs,
)
from sim.seeds import (
    test_specs as eval_test_specs,
)


def test_seed_sets_are_completely_disjoint():
    counts = check_disjoint(all_seed_sets())
    assert counts["fly_calibration"] == 30
    assert counts["cnn_training_pool_1000"] == 1000
    assert counts["validation"] == 60
    assert counts["shared_no_dodge_threshold_set"] == 100
    assert counts["test"] == 180
    assert counts["smoke_test"] == 20


def test_cnn_training_pools_are_strictly_nested():
    p10 = set(cnn_training_pool_specs(10))
    p30 = set(cnn_training_pool_specs(30))
    p100 = set(cnn_training_pool_specs(100))
    p300 = set(cnn_training_pool_specs(300))
    p1000 = set(cnn_training_pool_specs(1000))
    assert p10 < p30 < p100 < p300 < p1000
    assert len(p10) == 10 and len(p30) == 30 and len(p100) == 100
    assert len(p300) == 300 and len(p1000) == 1000


def test_fly_calibration_and_test_balance():
    cal = fly_calibration_specs()
    assert sum(s.kind == "approaching" and s.subset == "off_centre" for s in cal) == 10
    assert sum(s.kind == "passing" for s in cal) == 10
    assert sum(s.kind == "receding" for s in cal) == 10

    tst = eval_test_specs()
    assert sum(s.kind == "approaching" and s.subset == "off_centre" for s in tst) == 50
    assert sum(s.kind == "approaching" and s.subset == "head_on" for s in tst) == 30
    assert sum(s.kind == "passing" for s in tst) == 50
    assert sum(s.kind == "receding" for s in tst) == 50

    thr = threshold_specs()
    assert all(s.kind in ("passing", "receding") for s in thr)


def test_cache_round_trip(tmp_path: Path):
    plan = plan_episode("approaching", 10000, subset="off_centre")
    frames = np.full((len(plan.times_s), 128, 128), 0.5, dtype=np.float32)
    obj_px = np.full(len(plan.times_s), 42, dtype=np.int32)
    cent_px = np.full((len(plan.times_s), 2), 64.0, dtype=np.float32)
    ep = Episode(plan=plan, frames=frames, object_px=obj_px, centroid_px=cent_px)

    out = episode_path("approaching", 10000, subset="off_centre", cache_dir=tmp_path)
    save_episode(ep, out)
    assert out.exists()

    loaded = load_episode(out)
    assert loaded.kind == ep.kind
    assert loaded.plan.seed == ep.plan.seed
    assert loaded.plan.params == ep.plan.params
    assert np.allclose(loaded.frames, ep.frames)
    assert np.array_equal(loaded.object_px, ep.object_px)
    assert np.allclose(loaded.centroid_px, ep.centroid_px)
    assert np.allclose(loaded.ttc_s, ep.ttc_s, equal_nan=True)

    # load_or_render hits the cache without calling PyBullet
    cached = load_or_render("approaching", 10000, subset="off_centre", cache_dir=tmp_path)
    assert np.allclose(cached.frames, ep.frames)


def test_cache_key_includes_version():
    k = cache_key()
    assert k.startswith("episodes-1_") and len(k) == len("episodes-1_") + 12


def test_prereg_has_no_tbd_and_is_frozen():
    text = Path("configs/prereg.yaml").read_text()
    cfg = yaml.safe_load(text)
    assert cfg["meta"]["frozen"] is True
    assert cfg["meta"]["status"] == "frozen"
    assert "tbd" not in text.lower().split()
