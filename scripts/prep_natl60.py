"""Stream the 2020a data-challenge archives into compact daily arrays.

Reference: hourly 1/60 deg NATL60 SSH -> daily mean, 3x3 block mean -> 1/20 deg (200x200),
stored for the whole year without extracting the 12 GB archive. Observations: the four
nadir altimeters of the "4 nadirs" setup.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

RAW = Path("data/raw/natl60")
T0 = np.datetime64("2012-10-01")
NADIRS = ["topex-poseidon_interleaved", "jason1", "geosat2", "envisat"]


def prep_ref():
    days, maps = [], []
    lon = lat = None
    with tarfile.open(RAW / "dc_ref.tar.gz", "r|gz") as tf:
        for m in tf:
            if not m.name.endswith(".nc"):
                continue
            buf = tf.extractfile(m).read()
            with netCDF4.Dataset("mem", memory=buf) as ds:
                ssh = np.asarray(ds["sossheig"][:], np.float64).mean(0)
                if lon is None:
                    lon = np.asarray(ds["lon"][:]).reshape(-1, 3).mean(1)
                    lat = np.asarray(ds["lat"][:]).reshape(-1, 3).mean(1)
            maps.append(ssh.reshape(200, 3, 200, 3).mean(axis=(1, 3)).astype(np.float32))
            stamp = m.name.split("_y")[-1][:11]  # 2012m10d01
            d = np.datetime64(f"{stamp[:4]}-{stamp[5:7]}-{stamp[8:10]}")
            days.append(float((d - T0) / np.timedelta64(1, "D")))
            print(m.name, flush=True)
    o = np.argsort(days)
    np.savez_compressed(
        "data/processed/natl60_ref_daily.npz",
        ssh=np.asarray(maps)[o],
        day=np.asarray(days)[o],
        lon=lon,
        lat=lat,
    )


def prep_obs():
    out = {k: [] for k in ("lon", "lat", "day", "ssh_obs", "ssh_model", "sat")}
    for i, name in enumerate(NADIRS):
        ds = xr.open_dataset(RAW / "dc_obs" / f"2020a_SSH_mapping_NATL60_{name}.nc")
        t = (ds.time.values - T0) / np.timedelta64(1, "D")
        out["lon"].append(ds.lon.values)
        out["lat"].append(ds.lat.values)
        out["day"].append(t)
        out["ssh_obs"].append(ds.ssh_obs.values)
        out["ssh_model"].append(ds.ssh_model.values)
        out["sat"].append(np.full(len(t), i))
    out = {k: np.concatenate(v) for k, v in out.items()}
    lon = out["lon"]
    out["lon"] = np.where(lon > 180, lon - 360, lon)
    np.savez_compressed("data/processed/natl60_obs_4nadir.npz", **out, sats=json.dumps(NADIRS))
    d = out["ssh_obs"] - out["ssh_model"]
    print(
        {
            "n": int(len(lon)),
            "day_range": [float(out["day"].min()), float(out["day"].max())],
            "obs_minus_model_std": float(np.nanstd(d)),
        }
    )


if __name__ == "__main__":
    import sys

    if "obs" in sys.argv[1:] or len(sys.argv) == 1:
        prep_obs()
    if "ref" in sys.argv[1:] or len(sys.argv) == 1:
        prep_ref()
