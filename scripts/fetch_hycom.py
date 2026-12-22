"""Fetch the three Phase-2 HYCOM boxes and store regridded SSH plus atlas Rd values."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xarray as xr

from rossby_inr.hycom import fetch_box, to_local_grid
from rossby_inr.rd import load_chelton, load_lacasce

BOXES = {
    "LOW_16N": (16.0, -140.0),
    "MID_37N": (37.0, -55.0),
    "HIGH_54N": (54.0, -30.0),
}
HALF_KM = 500.0
DX_KM = 8.0
YEAR, T0, T1 = 2015, "2015-01-01T12:00:00Z", "2015-03-01T12:00:00Z"


def main():
    raw = Path("data/raw/hycom")
    proc = Path("data/processed")
    proc.mkdir(parents=True, exist_ok=True)
    ch = load_chelton("data/raw/rd/chelton_rd.txt")
    lc = load_lacasce("data/raw/rd/WOA18_Ld.mat")
    for name, (lat0, lon0) in BOXES.items():
        f = raw / f"{name}.nc"
        if not f.exists():
            print("fetching", name, flush=True)
            fetch_box(f, lat0, lon0, HALF_KM, YEAR, T0, T1)
        ds = xr.open_dataset(f)
        ssh = ds["surf_el"].values.astype(float)
        if np.isnan(ssh).any():
            raise ValueError(f"{name}: land or missing values inside box")
        xc, grid, la, lo = to_local_grid(
            ds.lat.values, ds.lon.values, ssh, lat0, lon0, HALF_KM, DX_KM
        )
        grid = grid - grid.mean()
        meta = {
            "region": name,
            "lat0": lat0,
            "lon0": lon0,
            "dx_km": DX_KM,
            "n_days": int(grid.shape[0]),
            "f0": float(2 * 7.2921e-5 * np.sin(np.radians(lat0))),
            "rd_chelton_km": ch.box_median(lat0, lon0, HALF_KM),
            "rd_lacasce_km": lc.box_median(lat0, lon0, HALF_KM),
            "ssh_std_m": float(grid.std()),
            "source": "HYCOM GOFS3.1 GLBv0.08 expt_53.X",
            "period": f"{T0}/{T1}",
        }
        np.savez_compressed(
            proc / f"hycom_{name}.npz",
            ssh=grid,
            x_km=xc,
            time_days=np.arange(grid.shape[0], dtype=float),
            meta=json.dumps(meta),
        )
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
