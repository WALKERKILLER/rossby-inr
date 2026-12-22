import numpy as np
import pytest

from rossby_inr.sampling import (
    distance_to_obs,
    glider_path,
    obs_spacing,
    random_points_mask,
    track_mask,
)


def test_random_fraction():
    m = random_points_mask((100, 100), 0.02, np.random.default_rng(0))
    assert m.sum() == 200


def test_track_spacing_controls_gap():
    a = track_mask((256, 256), 1.0, spacing=20.0)
    b = track_mask((256, 256), 1.0, spacing=60.0)
    assert obs_spacing(a, 1.0) < obs_spacing(b, 1.0)
    assert distance_to_obs(a, 1.0).max() <= 20.0


def test_random_points_spacing_scaling():
    # Delta_obs ~ 1/sqrt(density): 4x density -> ~half spacing
    rng = np.random.default_rng(0)
    s1 = obs_spacing(random_points_mask((200, 200), 0.01, rng), 1.0, periodic=True)
    s4 = obs_spacing(random_points_mask((200, 200), 0.04, rng), 1.0, periodic=True)
    assert s1 / s4 == pytest.approx(2.0, rel=0.15)


def test_glider_respects_speed_budget():
    path = glider_path(
        (0, 0), [(100, 0), (100, 100)], speed_km_per_day=20, days=7, sample_every_km=2
    )
    assert path[-1, 2] <= 7
    dist = np.sum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))
    assert dist <= 20 * 7 + 2


def test_glider_planner_budget_and_reward_seeking():
    from rossby_inr.glider import GliderBudget, plan

    ny, nx, dx, dy = 100, 120, 4.0, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    reward = np.exp(-(((xx - 90) * dx) ** 2 + ((yy - 20) * dy) ** 2) / (2 * 40.0**2))
    b = GliderBudget(n_gliders=2, days=5)
    paths = plan(reward, dx, b, dy=dy)
    for p in paths:
        d = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()
        assert d <= b.speed_km_day * b.days + b.step_km
        assert p[:, 2].max() <= b.days + 1e-9
    start = paths[0][0, :2]
    assert abs(start[0] - 90.5 * dx) < 3 * dx and abs(start[1] - 20.5 * dy) < 3 * dy
    rnd = plan(reward, dx, b, dy=dy, random_walk=True, rng=np.random.default_rng(1))
    assert len(rnd) == 2
