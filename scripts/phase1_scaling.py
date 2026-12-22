"""Phase 1 (RQ1/RQ2): bandwidth sweeps of Fourier-feature INRs on QG truth fields.

For every QG case, independent 1000 km windows are observed with random points or nadir-like
tracks; an 18-member ensemble (one member per bandwidth sigma) is fitted to the observations
and each member is scored by the verifier on the full window. Results -> results/phase1_<fam>.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from rossby_inr.inr import EncodingSpec, FitConfig, fit_ensemble
from rossby_inr.sampling import (
    distance_to_obs,
    grid_coords,
    random_points_mask,
    track_mask,
)
from rossby_inr.verifier import verify

SIGMAS = np.geomspace(3e-4, 0.06, 14)  # cycles per km
MASKS = (
    [("rand", f) for f in (0.005, 0.01, 0.02, 0.05, 0.10)]
    + [("track", s) for s in (25.0, 50.0, 100.0, 200.0)]
    + [("rand", 0.25)]  # laboratory-only density, to reach the physics-limited branch
)
WIN = 256


def windows(ssh: np.ndarray, n_snap: int):
    """Yield (sample_id, 1000 km window) from snapshot quadrants."""
    for s in range(min(n_snap, ssh.shape[0])):
        for q in range(4):
            j, i = divmod(q, 2)
            yield s * 4 + q, ssh[s, j * WIN : (j + 1) * WIN, i * WIN : (i + 1) * WIN]


def make_mask(kind, val, rng, dx):
    if kind == "rand":
        return random_points_mask((WIN, WIN), val, rng)
    return track_mask(
        (WIN, WIN), dx, spacing=val, angle_deg=60.0, offset=float(rng.uniform(0, val))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="L")
    ap.add_argument("--rd", type=int, nargs="*", default=[40, 25, 15, 10])
    ap.add_argument("--n-snap", type=int, default=1, help="snapshots used (x4 quadrants)")
    ap.add_argument("--masks", default="all", help="all | comma list of indices into MASKS")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--kind", default="ff", choices=["ff", "pl", "siren"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    masks = MASKS if a.masks == "all" else [MASKS[int(i)] for i in a.masks.split(",")]
    out = Path(a.out or f"results/phase1_{a.family}_{a.kind}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "family",
        "kind",
        "rd_km",
        "L_E_km",
        "sample",
        "mask",
        "mask_param",
        "obs_frac",
        "delta_obs_km",
        "sigma",
        "nrmse",
        "eff_res_km",
        "vort_corr",
        "overshoot_db",
        "blind_ratio",
    ]
    new = not out.exists()
    done = set()
    if not new:  # resume: skip (rd, sample, mask) groups already written
        with open(out) as f:
            for r in csv.DictReader(f):
                done.add((int(r["rd_km"]), int(r["sample"]), r["mask"], float(r["mask_param"])))
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if new:
        w.writeheader()
    cfg = FitConfig(iters=a.iters, lr=1e-3)
    for rd in a.rd:
        d = np.load(f"data/processed/qg_{a.family}_rd{rd}.npz")
        meta = json.loads(str(d["meta"]))
        dx = meta["dx_km"]
        xy = grid_coords(WIN, WIN, dx).reshape(-1, 2)
        for sid, field in windows(d["ssh"], a.n_snap):
            f = (field - field.mean()) / field.std()
            for kind, val in masks:
                mi = MASKS.index((kind, val))  # global index keeps seeds stable across subsets
                if (rd, sid, kind, float(val)) in done:
                    continue
                rng = np.random.default_rng(10_000 * rd + 100 * sid + mi)
                mask = make_mask(kind, val, rng, dx)
                dgap = distance_to_obs(mask, dx)
                dobs = 2.0 * float(dgap.mean())
                specs = [
                    EncodingSpec(a.kind, sigma_x=float(s), seed=k) for k, s in enumerate(SIGMAS)
                ]
                t0 = time.time()
                pred = fit_ensemble(specs, xy[mask.ravel()], f.ravel()[mask.ravel()], xy, cfg)
                for k, s in enumerate(SIGMAS):
                    r = verify(f, pred[k].reshape(WIN, WIN), mask, dx, periodic=False, dgap=dgap)
                    w.writerow(
                        {
                            "family": a.family,
                            "kind": a.kind,
                            "rd_km": rd,
                            "L_E_km": meta["L_E_km"],
                            "sample": sid,
                            "mask": kind,
                            "mask_param": val,
                            "obs_frac": float(mask.mean()),
                            "delta_obs_km": dobs,
                            "sigma": float(s),
                            "nrmse": r["nrmse"],
                            "eff_res_km": r["effective_resolution_km"],
                            "vort_corr": r["vorticity_corr"],
                            "overshoot_db": r["high_k_tail_overshoot_db"],
                            "blind_ratio": r["blind_zone_error_ratio"],
                        }
                    )
                fh.flush()
                print(
                    f"rd={rd} sample={sid} {kind}={val} dobs={dobs:.1f} "
                    f"best_sigma={SIGMAS[np.argmin(((pred - f.ravel()) ** 2).mean(1))]:.4f}"
                    f" {time.time() - t0:.1f}s",
                    flush=True,
                )
    fh.close()


if __name__ == "__main__":
    main()
