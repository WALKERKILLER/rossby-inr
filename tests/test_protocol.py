"""Regression tests for the audited protocol fixes (anisotropic grids, glider kinematics, clock)."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from rossby_inr.glider import GliderBudget, plan
from rossby_inr.verifier import laplacian, okubo_weiss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def _quadratic(a, b, c, dx=4.38114, dy=5.559746, n=40):
    y, x = np.mgrid[0:n, 0:n].astype(float)
    X, Y = x * dx, y * dy
    return a * X**2 + b * X * Y + c * Y**2, dx, dy


def test_finite_differences_use_each_axis_spacing():
    psi, dx, dy = _quadratic(1.0, 1.0, -1.0)
    inner = (slice(2, -2), slice(2, -2))
    # psi_xx = 2a, psi_xy = b, psi_yy = 2c
    assert np.allclose(laplacian(psi, dx, periodic=False, dy=dy)[inner], 0.0, atol=1e-9)
    ow = okubo_weiss(psi, dx, periodic=False, dy=dy)[inner]
    assert np.allclose(ow, 4 * 1.0**2 - 16 * 1.0 * -1.0)  # 4 b^2 - 16 a c
    plane = _quadratic(0.0, 0.0, 0.0)[0] + 2.0 * np.mgrid[0:40, 0:40][1] * dx
    plane = plane + 3.0 * np.mgrid[0:40, 0:40][0] * dy
    gy, gx = np.gradient(plane, dy, dx)
    assert np.allclose(gx, 2.0) and np.allclose(gy, 3.0)
    # the isotropic call (dy=dx) is wrong on this grid, which is what the fix removed
    assert not np.allclose(okubo_weiss(psi, dx, periodic=False)[inner], 20.0)


@pytest.mark.parametrize("random_walk", [True, False])
def test_glider_paths_respect_turn_limit_and_margin(random_walk):
    rng = np.random.default_rng(3)
    dx, dy = 4.38114, 5.559746
    reward = rng.random((60, 70))
    b = GliderBudget()
    paths = plan(reward, dx, b, rng=np.random.default_rng(7), random_walk=random_walk, dy=dy)
    Lx, Ly = 70 * dx, 60 * dy
    for p in paths:
        assert p[:, 0].min() >= b.margin_km and p[:, 0].max() <= Lx - b.margin_km
        assert p[:, 1].min() >= b.margin_km and p[:, 1].max() <= Ly - b.margin_km
        h = np.arctan2(np.diff(p[:, 1]), np.diff(p[:, 0]))
        turn = np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi)
        assert np.degrees(turn).max() <= b.turn_deg + 1e-6
        assert math.isclose(p[-1, 2], (len(p) - 1) * b.sample_km / b.speed_km_day)


def test_utc_clock_samples_ssh_at_true_times():
    from phase2_transfer import observe

    frame_t = np.array([0.0, 1.0, 2.125, 3.25, 4.5, 5.5])  # 24-30 h steps, as in HYCOM
    n = 32
    ssh = frame_t[:, None, None] * np.ones((1, n, n))  # SSH equal to its own time stamp
    meta = {"dx_km": 8.0, "lat0": 37.0}
    x, y, masks, slot_t, ft = observe(ssh, frame_t, meta, "utc")
    assert np.array_equal(slot_t, np.arange(6.0)) and np.array_equal(ft, frame_t)
    assert len(y) and np.allclose(y, x[:, 2])  # linear interpolation in time is exact here
    xi, yi, _, slot_i, ft_i = observe(ssh, frame_t, meta, "index")
    assert np.array_equal(ft_i, np.arange(6.0))  # archived protocol: frame k == day k
    assert np.allclose(yi, frame_t[xi[:, 2].astype(int)])
