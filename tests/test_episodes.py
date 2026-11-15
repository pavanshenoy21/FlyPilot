"""Tests for sim/episodes.py (Phase 8.1): exact geometry first, then the simulator rendering."""

import numpy as np
import pytest

from sim import episodes as ep

CFG = ep.ranges()
DRAWS = range(300)


def _fine_contact(p0, vel, reach, t_max=10.0, dt=1e-5):
    t = np.arange(0, t_max, dt)
    d = np.linalg.norm(p0 + t[:, None] * vel - ep.EYE, axis=1)
    hit = np.flatnonzero(d <= reach)
    return t[hit[0]] if len(hit) else np.nan


@pytest.mark.parametrize("seed", range(5))
def test_contact_time_matches_fine_time_stepping(seed):
    rng = np.random.default_rng(seed)
    p0 = ep.EYE + rng.uniform([2, -1, -0.5], [5, 1, 0.5])
    vel = (ep.EYE + rng.uniform(-0.2, 0.2, 3) - p0) / rng.uniform(1, 3)
    reach = rng.uniform(0.2, 0.5)
    assert ep.contact_time(p0, vel, reach) == pytest.approx(_fine_contact(p0, vel, reach), abs=2e-5)
    assert np.isnan(ep.contact_time(p0, -vel, reach))  # moving away never touches


def test_approaching_ttc_is_exact_and_counts_down_frame_by_frame():
    for s in range(50):
        pl = ep.plan_episode("approaching", s, CFG)
        assert pl.params["contact_s"] == pytest.approx(pl.params["duration_s"], abs=1e-9)
        assert pl.ttc_s[0] == pytest.approx(pl.params["duration_s"])
        assert np.allclose(np.diff(pl.ttc_s), -1 / ep.FPS)
        assert 0 < pl.ttc_s[-1] <= 1 / ep.FPS + 1e-9
        reach = pl.params["radius_m"] + CFG["drone_radius_m"]
        assert np.all(np.linalg.norm(pl.pos - ep.EYE, axis=1) > reach)  # no frame after contact


def test_approaching_object_keeps_constant_bearing_when_aimed_at_the_eye():
    centred = {**CFG, "collision_offset_fraction": 0.0}
    for s in range(50):
        pl = ep.plan_episode("approaching", s, centred)
        assert np.ptp(pl.azimuth_deg) < 1e-6 and np.ptp(pl.elevation_deg) < 1e-6


def test_aim_offset_only_shifts_the_bearing_by_the_offset_angle():
    for s in range(50):
        pl = ep.plan_episode("approaching", s, CFG)
        half = len(pl.times_s) // 2
        dist = np.linalg.norm(pl.pos[half] - ep.EYE)
        bound = np.degrees(np.arcsin(pl.params["aim_offset_m"] / dist)) + 1e-6
        drift = np.hypot(np.ptp(pl.azimuth_deg[: half + 1]), np.ptp(pl.elevation_deg[: half + 1]))
        assert drift <= bound


def test_passing_never_touches_and_misses_by_the_specified_margin():
    lo, hi = CFG["miss_margin_m"]
    for s in DRAWS:
        pl = ep.plan_episode("passing", s, CFG)
        assert np.all(np.isnan(pl.ttc_s)) and np.isnan(pl.params["contact_s"])
        gap = pl.params["closest_distance_m"] - pl.params["radius_m"] - CFG["drone_radius_m"]
        assert lo - 1e-9 <= gap <= hi + 1e-9
        assert pl.params["closest_approach_s"] == pytest.approx(pl.params["duration_s"])


def test_receding_moves_away():
    for s in range(50):
        pl = ep.plan_episode("receding", s, CFG)
        assert np.all(np.diff(np.linalg.norm(pl.pos - ep.EYE, axis=1)) > 0)
        assert np.all(np.isnan(pl.ttc_s))


@pytest.mark.parametrize("kind", ep.KINDS)
def test_every_start_is_in_view_and_inside_the_ranges(kind):
    r = CFG["ranges"]
    for s in DRAWS:
        pl = ep.plan_episode(kind, s, CFG)
        lim = CFG["max_start_bearing_deg"]
        assert abs(pl.azimuth_deg[0]) <= lim and abs(pl.elevation_deg[0]) <= lim
        for key in ("radius_m", "speed_mps", "duration_s"):
            assert r[key][0] <= pl.params[key] <= r[key][1]


@pytest.mark.parametrize("kind", ep.KINDS)
def test_object_never_touches_the_floor(kind):
    for s in DRAWS:
        pl = ep.plan_episode(kind, s, CFG)
        assert (pl.pos[:, 2] - pl.params["radius_m"]).min() >= CFG["floor_clearance_m"] - 1e-9


def test_side_labels_match_the_image_and_the_path():
    for kind in ("approaching", "passing"):
        for s in range(100):
            pl = ep.plan_episode(kind, s, CFG)
            col = ep.project(pl.pos[:1])[0, 0]
            assert (col < ep.SIZE / 2) == (pl.params["image_side_start"] == "left")
            assert pl.params["path_side"] == (
                "left" if pl.params["lateral_offset_m"] > 0 else "right"
            )
            if kind == "approaching":
                reach = pl.params["radius_m"] + CFG["drone_radius_m"]
                assert (
                    np.hypot(pl.params["lateral_offset_m"], pl.params["vertical_offset_m"]) < reach
                )
            else:
                assert pl.params["path_side"] == pl.params["passes_on"]


def test_plans_are_reproducible_and_kinds_use_separate_streams():
    a, b = ep.plan_episode("approaching", 7, CFG), ep.plan_episode("approaching", 7, CFG)
    assert np.array_equal(a.pos, b.pos) and a.params == b.params
    c = ep.plan_episode("receding", 7, CFG)
    assert a.params["radius_m"] != c.params["radius_m"]


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        ep.plan_episode("hovering", 0, CFG)


@pytest.fixture(scope="module")
def renderer():
    r = ep.Renderer()
    yield r
    r.close()


def test_rendered_object_matches_the_geometry(renderer):
    pl = ep.plan_episode("receding", 3, CFG)
    e = renderer.render(pl)
    assert e.frames.shape == (len(pl.times_s), ep.SIZE, ep.SIZE) and e.frames.dtype == np.float32
    assert 0.0 <= e.frames.min() and e.frames.max() <= 1.0
    for k in (0, len(pl.times_s) // 2):
        assert np.allclose(e.centroid_px[k], ep.project(pl.pos[k : k + 1])[0], atol=2.0)
        r_px = ep.focal_px() * np.tan(np.radians(pl.angular_radius_deg[k]))
        assert e.object_px[k] == pytest.approx(np.pi * r_px**2, rel=0.2)
    # the fly code reads the same fields as a synthetic Stimulus
    assert e.kind == "receding" and np.all(np.isnan(e.ttc_s)) and len(e.times_s) == len(e.frames)


def test_rendering_is_deterministic_and_independent_of_render_order(renderer):
    pl = ep.plan_episode("approaching", 2, CFG)
    short = ep.EpisodePlan(**{**pl.__dict__, "times_s": pl.times_s[:3], "pos": pl.pos[:3]})
    renderer.render(ep.plan_episode("receding", 5, CFG))  # a different radius first
    a = renderer.render(short)
    fresh = ep.Renderer()
    try:
        b = fresh.render(short)
    finally:
        fresh.close()
    assert np.array_equal(a.frames, b.frames)
    assert (a.centroid_px[0, 0] < ep.SIZE / 2) == (pl.params["image_side_start"] == "left")


@pytest.mark.parametrize("subset", ep.SUBSETS)
def test_subset_episodes_fall_in_their_class_and_score_by_the_hit_side(subset):
    for s in range(100):
        pl = ep.plan_episode("approaching", s, CFG, subset=subset)
        assert ep.subset_of(pl, CFG) == subset
        frac = abs(pl.params["lateral_offset_m"]) / (pl.params["radius_m"] + CFG["drone_radius_m"])
        if subset == "off_centre":
            assert frac >= CFG["off_centre_min_fraction"]
            away = "right" if pl.params["path_side"] == "left" else "left"
            assert ep.correct_dodges(pl, CFG) == {away}
        else:
            assert frac <= CFG["head_on_max_fraction"]
            assert ep.correct_dodges(pl, CFG) == {"left", "right"}


def test_subsets_use_their_own_random_streams_and_need_approaching():
    a = ep.plan_episode("approaching", 4, CFG, subset="off_centre")
    b = ep.plan_episode("approaching", 4, CFG, subset="head_on")
    assert a.params["radius_m"] != b.params["radius_m"]
    with pytest.raises(ValueError):
        ep.plan_episode("passing", 0, CFG, subset="head_on")
    with pytest.raises(ValueError):
        ep.plan_episode("approaching", 0, CFG, subset="sideways")


def test_between_episodes_are_not_scored_and_other_kinds_have_no_class():
    between = next(
        p
        for s in range(200)
        if ep.subset_of(p := ep.plan_episode("approaching", s, CFG), CFG) == "between"
    )
    assert ep.correct_dodges(between, CFG) == set()
    assert ep.subset_of(ep.plan_episode("receding", 0, CFG), CFG) is None


def test_random_streams_never_collide_across_kinds_subsets_and_seeds():
    seen = {}
    for kind in ep.KINDS:
        subs = [None, *ep.SUBSETS] if kind == "approaching" else [None]
        for sub in subs:
            for s in range(30):
                key = round(ep.plan_episode(kind, s, CFG, subset=sub).params["radius_m"], 12)
                assert key not in seen, (kind, sub, s, seen.get(key))
                seen[key] = (kind, sub, s)
