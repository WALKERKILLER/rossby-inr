"""Glider path planning on a reward map, shared by every sampling strategy.

All strategies use the same kinematics (speed, turn limit, budget) and the same greedy
look-ahead planner; they differ only in the reward map they hand to :func:`plan`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates


@dataclass
class GliderBudget:
    n_gliders: int = 3
    speed_km_day: float = 25.9  # 0.3 m/s
    days: float = 15.0
    sample_km: float = 4.0
    step_km: float = 8.0
    turn_deg: float = 45.0
    margin_km: float = 20.0


def _sample(R, pts, dx, dy):
    """Bilinear sample of R (ny, nx) at km coordinates pts (n, 2) on a cell-centred grid."""
    c = np.vstack([pts[:, 1] / dy - 0.5, pts[:, 0] / dx - 0.5])
    return map_coordinates(R, c, order=1, mode="nearest")


def plan(
    reward: np.ndarray,
    dx: float,
    budget: GliderBudget,
    sep_km: float = 60.0,
    lookahead_km: float = 60.0,
    starts: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    random_walk: bool = False,
    dy: float | None = None,
) -> list[np.ndarray]:
    """Plan ``n_gliders`` paths; returns list of (n, 3) arrays of (x_km, y_km, t_day)."""
    rng = rng or np.random.default_rng(0)
    dy = dx if dy is None else dy
    ny, nx = reward.shape
    Lx, Ly = nx * dx, ny * dy
    m = budget.margin_km
    R = np.nan_to_num(np.asarray(reward, float))
    R = (R - R.min()) / (R.max() - R.min() + 1e-12)
    yy, xx = np.mgrid[0:ny, 0:nx]
    gx, gy = (xx + 0.5) * dx, (yy + 0.5) * dy

    def suppress(R, p, scale):
        return R * (1 - np.exp(-((gx - p[0]) ** 2 + (gy - p[1]) ** 2) / (2 * scale**2)))

    if starts is None:
        starts = []
        Rs = R.copy()
        inside = (gx > m) & (gx < Lx - m) & (gy > m) & (gy < Ly - m)
        for _ in range(budget.n_gliders):
            if random_walk:
                p = np.array([rng.uniform(m, Lx - m), rng.uniform(m, Ly - m)])
            else:
                j, i = np.unravel_index(np.argmax(np.where(inside, Rs, -1)), Rs.shape)
                p = np.array([gx[j, i], gy[j, i]])
                Rs = suppress(Rs, p, 2 * sep_km)
            starts.append(p)
        starts = np.asarray(starts)
    paths = []
    Rw = R.copy()
    n_steps = int(budget.speed_km_day * budget.days / budget.step_km)
    for g in range(budget.n_gliders):
        p = np.asarray(starts[g], float)
        pts = [p.copy()]
        head = rng.uniform(0, 2 * np.pi)
        for k in range(n_steps):
            if random_walk:
                cands = [head + rng.normal(0, math.radians(budget.turn_deg) / 2)]
            elif k == 0:
                cands = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            else:
                cands = head + np.radians(np.linspace(-budget.turn_deg, budget.turn_deg, 9))
            best, best_h = -np.inf, head
            for h in cands:
                ray = p + np.outer(
                    np.arange(1, int(lookahead_km / budget.step_km) + 1) * budget.step_km,
                    [math.cos(h), math.sin(h)],
                )
                if ray[0, 0] < m or ray[0, 0] > Lx - m or ray[0, 1] < m or ray[0, 1] > Ly - m:
                    continue
                ray = ray[
                    (ray[:, 0] > m) & (ray[:, 0] < Lx - m) & (ray[:, 1] > m) & (ray[:, 1] < Ly - m)
                ]
                v = float(_sample(Rw, ray, dx, dy).mean()) if len(ray) else -1.0
                if random_walk:
                    v = 0.0
                if v > best:
                    best, best_h = v, h
            if best == -np.inf:  # boxed in at a wall: turn around
                best_h = head + np.pi
            head = best_h
            p = np.clip(
                p + budget.step_km * np.array([math.cos(head), math.sin(head)]), m, [Lx - m, Ly - m]
            )
            pts.append(p.copy())
            Rw = suppress(Rw, p, sep_km / 2)
        Rw = np.minimum(Rw, suppress(Rw, pts[len(pts) // 2], sep_km))
        pts = np.asarray(pts)
        # resample every sample_km with time stamps
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        si = np.arange(0, s[-1], budget.sample_km)
        x = np.interp(si, s, pts[:, 0])
        y = np.interp(si, s, pts[:, 1])
        paths.append(np.c_[x, y, si / budget.speed_km_day])
    return paths
