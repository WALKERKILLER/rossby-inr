"""Deformation-radius atlases: Chelton et al. (1998) and LaCasce & Groeskamp (2020)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RdAtlas:
    name: str
    lat: np.ndarray  # (ny,)
    lon: np.ndarray  # (nx,) degrees east in [0, 360)
    rd_km: np.ndarray  # (ny, nx), NaN on land / missing

    def box_median(self, lat0: float, lon0: float, half_km: float) -> float:
        """Median Rd over a square box of half-width ``half_km`` centred at (lat0, lon0)."""
        dlat = half_km / 111.2
        dlon = half_km / (111.2 * np.cos(np.radians(lat0)))
        lon0 = lon0 % 360
        la = (self.lat >= lat0 - dlat) & (self.lat <= lat0 + dlat)
        dl = (self.lon - lon0 + 180) % 360 - 180
        lo = np.abs(dl) <= dlon
        v = self.rd_km[np.ix_(la, lo)]
        return float(np.nanmedian(v))

    def at(self, lat0: float, lon0: float) -> float:
        j = int(np.argmin(np.abs(self.lat - lat0)))
        dl = np.abs((self.lon - lon0 % 360 + 180) % 360 - 180)
        return float(self.rd_km[j, int(np.argmin(dl))])


def load_chelton(path: str) -> RdAtlas:
    """ASCII table lat, lon(0-360), c (m/s), Rd (km) on a 1 degree grid."""
    a = np.loadtxt(path)
    lats = np.unique(a[:, 0])
    lons = np.arange(0.5, 360.0, 1.0)
    rd = np.full((len(lats), len(lons)), np.nan)
    j = np.searchsorted(lats, a[:, 0])
    i = np.round(a[:, 1] - 0.5).astype(int) % 360
    rd[j, i] = a[:, 3]
    return RdAtlas("Chelton1998", lats, lons, rd)


def load_lacasce(path: str) -> RdAtlas:
    """WOA18_Ld.mat (MATLAB v7.3): surface-mode deformation radius in metres."""
    import h5py

    with h5py.File(path, "r") as f:
        g = f["WOA18_Ld"]
        ld = np.asarray(g["Ld"][()], float)
        lon = np.asarray(g["xt"][()], float).ravel()
        lat = np.asarray(g["yt"][()], float).ravel()
    if ld.shape != (len(lat), len(lon)):
        ld = ld.T
    ld[~np.isfinite(ld) | (ld <= 0)] = np.nan
    return RdAtlas("LaCasce2020", lat, lon % 360, ld / 1e3)
