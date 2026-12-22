"""Physics-guided bandwidth rules (the paper's method in a few lines).

sigma_x = min(alpha / L_phys, beta / Delta_obs)       [cycles/km]
sigma_t = sigma_x * U_eff,  U_eff = sqrt(U_rms^2 + c_R^2),  c_R = beta_cor Rd^2   [cycles/day]
"""

from __future__ import annotations

import math

import numpy as np

GRAV = 9.81
OMEGA = 7.2921e-5
EARTH_M = 6.371e6


def sigma_space(L_phys_km: float, delta_obs_km: float, alpha: float, beta: float) -> float:
    return min(alpha / L_phys_km, beta / delta_obs_km)


def long_rossby_speed_km_day(lat_deg: float, rd_km: float) -> float:
    b = 2 * OMEGA * math.cos(math.radians(lat_deg)) / EARTH_M
    return b * (rd_km * 1e3) ** 2 * 86400 / 1e3


def along_track_urms(x_km, y_km, t_day, ssh_m, lat_deg, max_sep_km=20.0, min_sep_km=12.0):
    """Geostrophic speed scale from along-track SSH slopes of same-day neighbours.

    Uses pairs separated by min_sep..max_sep km on the same day (reduces grid noise);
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
