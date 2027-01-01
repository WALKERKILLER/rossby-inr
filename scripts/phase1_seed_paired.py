"""Seed-paired QG check of the two one-length bandwidth rules (audit item on seed confounding).

The Phase-1 sweeps fitted one network per bandwidth with seed = bandwidth index, so neighbouring
grid points also differ in initialisation. For four L-family cases (sample 0; R_d = 15, 40 km;
5 % random points and 100 km tracks) this script refits the 14-point bandwidth grid with the same
three seeds at every bandwidth, and fits the geo and min predictions directly with those seeds.

Outputs: results/phase1_seed_paired.csv (one row per fit) and
results/phase1_seed_paired_summary.csv (grid minimum and direct geo-vs-min comparison per case).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from phase1_scaling import MASKS, SIGMAS, WIN, make_mask, windows

from rossby_inr.inr import EncodingSpec, FitConfig, fit_ensemble
from rossby_inr.sampling import distance_to_obs, grid_coords
from rossby_inr.verifier import verify

SEEDS = (0, 1, 2)
CASES = ((15, "rand", 0.05), (40, "rand", 0.05), (15, "track", 100.0), (40, "track", 100.0))


def main(iters=1000, out="results/phase1_seed_paired.csv"):
    const = json.loads(Path("results/phase1_constants.json").read_text())
    swept = pd.concat(pd.read_csv(f) for f in sorted(Path("results").glob("phase1_L_ff*.csv")))
    rows = []
    for rd, kind, val in CASES:
        d = np.load(f"data/processed/qg_L_rd{rd}.npz")
        dx = json.loads(str(d["meta"]))["dx_km"]
        sid, field = next(windows(d["ssh"], 1))
        f = (field - field.mean()) / field.std()
        rng = np.random.default_rng(10_000 * rd + 100 * sid + MASKS.index((kind, val)))
        mask = make_mask(kind, val, rng, dx)  # identical mask to the archived sweep
        dgap = distance_to_obs(mask, dx)
        dobs = 2.0 * float(dgap.mean())
        old = swept[(swept.rd_km == rd) & (swept["sample"] == sid) & (swept["mask"] == kind)]
        old = old[np.isclose(old.mask_param, val)]
        assert np.isclose(old.delta_obs_km.iloc[0], dobs, rtol=1e-12), "mask drifted from sweep"
        rules = {
            "geo": const["C"] / np.sqrt(rd * dobs),
            "min": min(const["alpha"] / rd, const["beta"] / dobs),
        }
        xy = grid_coords(WIN, WIN, dx).reshape(-1, 2)
        m = mask.ravel()
        for seed in SEEDS:
            fits = [("grid", i, float(s)) for i, s in enumerate(SIGMAS)]
            fits += [(name, -1, float(s)) for name, s in rules.items()]
            specs = [EncodingSpec("ff", sigma_x=s, seed=seed) for _, _, s in fits]
            t0 = time.time()
            pred = fit_ensemble(specs, xy[m], f.ravel()[m], xy, FitConfig(iters=iters, lr=1e-3))
            for (arm, i, s), p in zip(fits, pred, strict=True):
                r = verify(f, p.reshape(WIN, WIN), mask, dx, periodic=False, dgap=dgap)
                rows.append(
                    {
                        "rd_km": rd,
                        "mask": kind,
                        "mask_param": val,
                        "delta_obs_km": dobs,
                        "arm": arm,
                        "sigma_index": i,
                        "sigma": s,
                        "seed": seed,
                        "nrmse": r["nrmse"],
                        "archived_grid_index": int(old.nrmse.to_numpy().argmin()),
                    }
                )
            print(f"rd={rd} {kind}={val} seed={seed} {time.time() - t0:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    summary = []
    for (rd, kind), g in df.groupby(["rd_km", "mask"], sort=False):
        grid = g[g.arm == "grid"].groupby("sigma_index").nrmse.mean()
        geo = g[g.arm == "geo"].set_index("seed").nrmse
        env = g[g.arm == "min"].set_index("seed").nrmse
        diff = geo - env
        summary.append(
            {
                "rd_km": rd,
                "mask": kind,
                "archived_grid_index": int(g.archived_grid_index.iloc[0]),
                "paired_grid_index": int(grid.idxmin()),
                "paired_grid_min_nrmse": float(grid.min()),
                "sigma_geo": float(g[g.arm == "geo"].sigma.iloc[0]),
                "sigma_min": float(g[g.arm == "min"].sigma.iloc[0]),
                "direct_geo_nrmse": float(geo.mean()),
                "direct_min_nrmse": float(env.mean()),
                "geo_minus_min": float(diff.mean()),
                "geo_wins": int((diff < 0).sum()),
                "n_seeds": len(diff),
            }
        )
    s = pd.DataFrame(summary)
    s.to_csv(out.replace(".csv", "_summary.csv"), index=False)
    print(s.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--out", default="results/phase1_seed_paired.csv")
    a = ap.parse_args()
    main(a.iters, a.out)
