"""Physics-guided bandwidth rules (the paper's method in a few lines).

Pre-registered "min" form (double envelope):
    sigma_x = min(alpha / L, beta / Delta_obs)                      [cycles/km]
    sigma_t = min(sigma_x * U_eff, beta / Delta_t_obs)              [cycles/day]
"geo" form (selected in Phase 1 if it predicts held-out optima better):
    sigma_x = C / sqrt(L * Delta_obs)
    sigma_t = C / sqrt((L / U_eff) * Delta_t_obs)
with U_eff = sqrt(U_rms^2 + c_R^2) and c_R = beta_cor Rd^2.
"""

from __future__ import annotations

import math

import numpy as np

GRAV = 9.81
OMEGA = 7.2921e-5
EARTH_M = 6.371e6


def sigma_space(L_phys_km: float, delta_obs_km: float, alpha: float, beta: float) -> float:
    return min(alpha / L_phys_km, beta / delta_obs_km)


def bandwidths(
    consts: dict,
    L_km: float,
    dobs_km: float,
    u_eff_km_day: float,
    dt_obs_day: float,
    kappa: float = 1.0,
    form: str | None = None,
) -> tuple[float, float]:
    """(sigma_x, sigma_t) from the Phase-1 constants; ``kappa`` rescales every constant."""
    form = form or consts.get("form", "min")
    if form == "geo":
        c = kappa * consts["C"]
        return c / math.sqrt(L_km * dobs_km), c / math.sqrt(L_km / u_eff_km_day * dt_obs_day)
    a, b = kappa * consts["alpha"], kappa * consts["beta"]
    sx = sigma_space(L_km, dobs_km, a, b)
    return sx, sigma_time(sx, u_eff_km_day, dt_obs_day, b)


def long_rossby_speed_km_day(lat_deg: float, rd_km: float) -> float:
    b = 2 * OMEGA * math.cos(math.radians(lat_deg)) / EARTH_M
    return b * (rd_km * 1e3) ** 2 * 86400 / 1e3


def along_track_urms(x_km, y_km, t_day, ssh_m, lat_deg, max_sep_km=40.0, min_sep_km=20.0):
    """Geostrophic speed scale from along-track SSH slopes of same-day neighbours.

    Uses pairs separated by 20-40 km on the same day (suppresses instrument noise);
    cross-track velocity v = g/f d(eta)/ds, and U_rms = sqrt(2) * rms(v) for isotropy.
    """
    from scipy.spatial import cKDTree

    f = 2 * OMEGA * math.sin(math.radians(lat_deg))
    v = []
    for t in np.unique(t_day):
        sel = t_day == t
        if sel.sum() < 3:
            continue
        p = np.c_[x_km[sel], y_km[sel]]
        e = ssh_m[sel]
        tree = cKDTree(p)
        pairs = tree.query_pairs(max_sep_km, output_type="ndarray")
        if len(pairs) == 0:
            continue
        d = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
        ok = d >= min_sep_km
        if not ok.any():
            continue
        v.append(GRAV / f * (e[pairs[ok, 0]] - e[pairs[ok, 1]]) / (d[ok] * 1e3))
    v = np.concatenate(v)
    return float(math.sqrt(2) * np.sqrt(np.mean(v**2))) * 86.4  # m/s -> km/day


def sigma_time(sigma_x: float, u_eff_km_day: float, dt_obs_day: float, beta: float) -> float:
    """Temporal double envelope: dispersion rule capped by the revisit (Nyquist) interval."""
    return min(sigma_x * u_eff_km_day, beta / dt_obs_day)


def revisit_interval(x_obs: np.ndarray, grid_xy: np.ndarray, days, radius_km: float) -> float:
    """Delta_t_obs = 2 x mean time gap from (node, day) to the nearest-in-time observation
    lying within ``radius_km`` of the node (the temporal analogue of Delta_obs)."""
    from scipy.spatial import cKDTree

    tree = cKDTree(x_obs[:, :2])
    grid_xy = grid_xy[:: max(1, len(grid_xy) // 2000)]
    near = tree.query_ball_point(grid_xy, r=radius_km)
    gaps = []
    for idx in near:
        if not idx:
            continue
        t = np.sort(x_obs[idx, 2])
        for d in days:
            j = np.searchsorted(t, d)
            c = [abs(t[k] - d) for k in (j - 1, j) if 0 <= k < len(t)]
            gaps.append(min(c))
    return 2.0 * float(np.mean(gaps))
