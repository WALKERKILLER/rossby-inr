"""NATL60 (2020a data challenge) helpers: local projection, windows, observation tables."""

from __future__ import annotations

import json

import numpy as np

EARTH_KM = 6371.0
LAT0, LON0 = 38.0, -60.0
EVAL_DAYS = (21, 63)  # 2012-10-22 .. 2012-12-02 (days since 2012-10-01)


def to_km(lon, lat):
    x = EARTH_KM * np.cos(np.radians(LAT0)) * np.radians(np.asarray(lon) - LON0)
    y = EARTH_KM * np.radians(np.asarray(lat) - LAT0)
    return x, y


def load_ref():
    d = np.load("data/processed/natl60_ref_daily.npz")
    return d["ssh"].astype(float), d["day"], d["lon"], d["lat"]


def load_obs(day_lo, day_hi, field="ssh_obs"):
    d = np.load("data/processed/natl60_obs_4nadir.npz")
    lon, lat, day = d["lon"], d["lat"], d["day"]
    sel = (
        (day >= day_lo)
        & (day < day_hi)
        & (lon >= -65)
        & (lon <= -55)
        & (lat >= 33)
        & (lat <= 43)
        & np.isfinite(d[field])
    )
    x, y = to_km(lon[sel], lat[sel])
    return np.c_[x, y, day[sel]], d[field][sel], json.loads(str(d["sats"]))


def eval_coords(lon, lat, days):
    LON, LAT = np.meshgrid(lon, lat)
    x, y = to_km(LON, LAT)
    T = np.repeat(np.asarray(days, float), x.size)
    return np.c_[np.tile(x.ravel(), len(days)), np.tile(y.ravel(), len(days)), T]


def delta_obs_points(xobs, grid_xy, days, window=10):
    """2 x mean distance from grid nodes to the nearest observation within +-window/2 days."""
    from scipy.spatial import cKDTree

    out = []
    for t in days[::4]:
        sel = np.abs(xobs[:, 2] - t) <= window / 2
        d, _ = cKDTree(xobs[sel, :2]).query(grid_xy)
        out.append(2 * d.mean())
    return float(np.mean(out))
