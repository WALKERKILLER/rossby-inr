"""Observation operators: Argo-like random points, nadir altimeter tracks, glider paths."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree


def grid_coords(nx: int, ny: int, dx: float, dy: float | None = None) -> np.ndarray:
    """Cell-centre coordinates (km or m, same unit as dx) with shape (ny, nx, 2) as (x, y)."""
    dy = dx if dy is None else dy
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(x, y)
    return np.stack([X, Y], axis=-1)


def random_points_mask(shape: tuple[int, int], frac: float, rng: np.random.Generator) -> np.ndarray:
    """Boolean mask observing a random fraction of grid cells (Argo/drifter-like)."""
    n = shape[0] * shape[1]
    m = np.zeros(n, dtype=bool)
    m[rng.choice(n, size=max(1, int(round(frac * n))), replace=False)] = True
    return m.reshape(shape)


def track_mask(
    shape: tuple[int, int],
    dx: float,
    spacing: float,
    angle_deg: float = 60.0,
    width: float | None = None,
    offset: float = 0.0,
    both_directions: bool = True,
) -> np.ndarray:
    """Nadir-altimeter-like tracks: parallel lines at +-angle with cross-track ``spacing``.

    ``width`` is the footprint (defaults to one grid cell). ``offset`` shifts the tracks
    (used to emulate successive passes in time).
    """
    ny, nx = shape
    xy = grid_coords(nx, ny, dx)
    width = dx if width is None else width
    mask = np.zeros(shape, dtype=bool)
    angles = [angle_deg, -angle_deg] if both_directions else [angle_deg]
    for a in angles:
        th = math.radians(a)
        # signed distance to a family of lines with normal (-sin, cos)
        s = -xy[..., 0] * math.sin(th) + xy[..., 1] * math.cos(th) + offset
        d = np.abs((s + 0.5 * spacing) % spacing - 0.5 * spacing)
        mask |= d <= 0.5 * width
    return mask


def distance_to_obs(mask: np.ndarray, dx: float, periodic: bool = False) -> np.ndarray:
    """Distance from each grid cell to the nearest observed cell (same unit as dx)."""
    ny, nx = mask.shape
    xy = grid_coords(nx, ny, dx).reshape(-1, 2)
    obs = xy[mask.ravel()]
    if periodic:
        tree = cKDTree(obs, boxsize=(nx * dx, ny * dx))
    else:
        tree = cKDTree(obs)
    d, _ = tree.query(xy)
    return d.reshape(ny, nx)


def obs_spacing(mask: np.ndarray, dx: float, periodic: bool = False) -> float:
    """Characteristic observation spacing Delta_obs = 2 x mean distance-to-nearest-observation.

    For parallel tracks with spacing S the mean gap distance is S/4 (both families) to S/4,
    for random points with density rho it is 1/(2 sqrt(rho)); doubling gives a
    Nyquist-like sampling interval.
    """
    return 2.0 * float(distance_to_obs(mask, dx, periodic).mean())


def glider_path(
    start: tuple[float, float],
    waypoints: list[tuple[float, float]],
    speed_km_per_day: float,
    days: float,
    sample_every_km: float,
) -> np.ndarray:
    """Piecewise-linear glider trajectory sampled every ``sample_every_km``.

    Returns array (n, 3) of (x, y, t_day). Travel stops after ``days``.
    """
    pts = [np.asarray(start, float)] + [np.asarray(w, float) for w in waypoints]
    max_dist = speed_km_per_day * days
    out = []
    travelled = 0.0
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        seg = float(np.linalg.norm(b - a))
        if seg == 0:
            continue
        n = max(1, int(seg // sample_every_km))
        for i in range(n):
            d = travelled + i * seg / n
            if d > max_dist:
                return np.asarray(out)
            p = a + (b - a) * i / n
            out.append([p[0], p[1], d / speed_km_per_day])
        travelled += seg
    return np.asarray(out)


# Altimeter constellation (circa 2015): equatorial cross-track spacing of the full repeat
# grid (km), repeat period (days), inclination (deg), track-visit shift per cycle day.
CONSTELLATION = {
    "jason2": (315.0, 10, 66.0, 3),
    "sentinel3a": (104.0, 27, 98.65, 7),
    "saral": (80.0, 35, 98.55, 11),
}


def constellation_obs(
    n_days: int,
    n: int,
    dx: float,
    lat0: float,
    sats: dict | None = None,
    phase_seed: int = 0,
) -> list[np.ndarray]:
    """Daily boolean masks (n, n) of nadir tracks crossing a box centred at ``lat0``.

    Each satellite contributes ascending and descending track families with local spacing
    S_eq cos(lat0) and heading asin(|cos i| / cos lat0) from north; track j of a family is
    observed on days congruent to (j * shift + phase) mod repeat.
    """
    sats = CONSTELLATION if sats is None else sats
    rng = np.random.default_rng(phase_seed)
    xy = grid_coords(n, n, dx)
    masks = [np.zeros((n, n), bool) for _ in range(n_days)]
    for spacing_eq, repeat, inc, shift in sats.values():
        S = spacing_eq * math.cos(math.radians(lat0))
        head = math.asin(min(1.0, abs(math.cos(math.radians(inc))) / math.cos(math.radians(lat0))))
        phase = int(rng.integers(repeat))
        off = float(rng.uniform(0, S))
        for sign in (+1, -1):
            th = sign * head  # angle of track from north
            # cross-track coordinate: distance along the normal of the track direction
            s = xy[..., 0] * math.cos(th) - xy[..., 1] * math.sin(th) + off
            j = np.floor(s / S + 0.5)
            d = np.abs(s - j * S)
            on = d <= 0.5 * dx
            day_of = (j.astype(int) * shift + phase + (0 if sign > 0 else repeat // 2)) % repeat
            for t in range(n_days):
                masks[t] |= on & (day_of == t % repeat)
    return masks
