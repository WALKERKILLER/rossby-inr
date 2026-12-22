"""HYCOM GOFS 3.1 reanalysis (GLBv0.08/expt_53.X) subsetting via THREDDS NCSS.

Fetches daily (12 UTC) surface elevation in a lat/lon box and regrids it to a local
tangent-plane grid in km (equirectangular about the box centre).
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

NCSS = "https://ncss.hycom.org/thredds/ncss/grid/GLBv0.08/expt_53.X/data/{year}"
EARTH_KM = 6371.0


def ncss_url(year, south, north, west, east, t0, t1, time_stride=8):
    q = (
        f"var=surf_el&north={north}&south={south}&west={west}&east={east}&horizStride=1"
        f"&time_start={t0}&time_end={t1}&timeStride={time_stride}&accept=netcdf4"
    )
    return NCSS.format(year=year) + "?" + q


def box_bounds(lat0, lon0, half_km, pad_deg=0.3):
    dlat = half_km / (EARTH_KM * np.pi / 180)
    dlon = dlat / np.cos(np.radians(lat0))
    return (
        lat0 - dlat - pad_deg,
        lat0 + dlat + pad_deg,
        lon0 - dlon - pad_deg,
        lon0 + dlon + pad_deg,
    )


def fetch_box(out: Path, lat0, lon0, half_km, year, t0, t1, timeout=600) -> Path:
    s, n, w, e = box_bounds(lat0, lon0, half_km)
    url = ncss_url(year, round(s, 3), round(n, 3), round(w, 3), round(e, 3), t0, t1)
    out.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=timeout) as r, open(out, "wb") as f:
        f.write(r.read())
    return out


def to_local_grid(lat, lon, field, lat0, lon0, half_km, dx_km):
    """Interpolate field(t, lat, lon) onto x, y in [-half_km, half_km) with spacing dx_km."""
    from scipy.interpolate import RegularGridInterpolator

    n = int(round(2 * half_km / dx_km))
    xc = (np.arange(n) + 0.5) * dx_km - half_km
    X, Y = np.meshgrid(xc, xc)
    la = lat0 + np.degrees(Y / EARTH_KM)
    lo = lon0 + np.degrees(X / (EARTH_KM * np.cos(np.radians(lat0))))
    out = np.empty((field.shape[0], n, n), np.float32)
    pts = np.stack([la.ravel(), lo.ravel()], -1)
    for t in range(field.shape[0]):
        it = RegularGridInterpolator((lat, lon), field[t], bounds_error=True)
        out[t] = it(pts).reshape(n, n)
    return xc, out, la, lo
