"""Phase 3a: external benchmark on the 2020a NATL60 OSSE (4 nadir altimeters, noisy obs).

Baselines reuse hyper-parameters tuned on HYCOM MID_37N (results/phase2.jsonl, stage=tune);
PG-FF uses the frozen Phase-1 constants, the Chelton Rd atlas and the observations only.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rossby_inr.bandwidth import along_track_urms, long_rossby_speed_km_day, sigma_space
from rossby_inr.baselines import gaussian_oi
from rossby_inr.inr import DEFAULT_LR, EncodingSpec, FitConfig, fit_ensemble
from rossby_inr.natl60 import (
    EVAL_DAYS,
    LAT0,
    LON0,
    delta_obs_points,
    eval_coords,
    load_obs,
    load_ref,
    to_km,
)
from rossby_inr.rd import load_chelton
from rossby_inr.verifier import data_challenge_scores

OUT = Path("results/phase3_natl60.jsonl")
LEADERBOARD = {  # from the challenge README (their implementation of the metrics)
    "baseline OI 4 nadirs": (0.83, 2.25),
    "DUACS 4 nadirs": (0.92, 1.42),
    "MIOST 4 nadirs": (0.93, 1.35),
    "4DVarNet v2022 4 nadirs": (0.94, 0.83),
}


def physics(xobs, yobs, grid_xy, days):
    consts = json.loads(Path("results/phase1_constants.json").read_text())
    rd = load_chelton("data/raw/rd/chelton_rd.txt").box_median(LAT0, LON0, 500.0)
    dobs = delta_obs_points(xobs, grid_xy, days)
    urms = along_track_urms(xobs[:, 0], xobs[:, 1], np.floor(xobs[:, 2]), yobs, LAT0)
    cr = long_rossby_speed_km_day(LAT0, rd)
    sx = sigma_space(rd, dobs, consts["alpha"], consts["beta"])
    return {
        "rd_km": rd,
        "delta_obs_km": dobs,
        "urms_km_day": urms,
        "cR_km_day": cr,
        "sigma_x": sx,
        "sigma_t": sx * float(np.hypot(urms, cr)),
    }


def tuned():
    best = {}
    for line in Path("results/phase2.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") == "tune" and (
            r["method"] not in best or r["nrmse"] < best[r["method"]]["nrmse"]
        ):
            best[r["method"]] = r
    return best


def main(iters=3000, seeds=3):
    ref, day, lon, lat = load_ref()
    ev = (day >= EVAL_DAYS[0]) & (day < EVAL_DAYS[1])
    days = day[ev]
    truth = ref[ev]
    xobs, yobs, _ = load_obs(0, EVAL_DAYS[1])
    grid = eval_coords(lon, lat, days)
    LON, LAT = np.meshgrid(lon, lat)
    gx, gy = to_km(LON, LAT)
    ph = physics(xobs, yobs, np.c_[gx.ravel(), gy.ravel()], days)
    tb = tuned()
    fh = open(OUT, "a")

    def log(rec):
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print(json.dumps(rec), flush=True)

    shape = truth.shape
    t = tb["oi"]
    t0 = time.time()
    p = gaussian_oi(xobs, yobs, grid, Lx=t["Lx"], Lt=t["Lt"], noise=0.05)
    log(
        {
            "method": "OI (tuned@MID)",
            **data_challenge_scores(truth, p.reshape(shape), 0.05),
            "wall_s": time.time() - t0,
            "n_obs": len(yobs),
            "physics": ph,
        }
    )
    runs = [
        ("FF (tuned@MID)", "ff", tb["ff"]["sigma_x"], tb["ff"]["sigma_t"]),
        ("SIREN (tuned@MID)", "siren", tb["siren"]["sigma_x"], tb["siren"]["sigma_t"]),
        ("PG-FF (ours)", "ff", ph["sigma_x"], ph["sigma_t"]),
    ]
    for name, kind, sx, st in runs:
        t0 = time.time()
        specs = [EncodingSpec(kind, sigma_x=sx, sigma_t=st, seed=s) for s in range(seeds)]
        P = fit_ensemble(specs, xobs, yobs, grid, FitConfig(iters=iters, lr=DEFAULT_LR[kind]))
        sc = [data_challenge_scores(truth, q.reshape(shape), 0.05) for q in P]
        rec = {
            "method": name,
            "sigma_x": sx,
            "sigma_t": st,
            **{k: float(np.mean([s[k] for s in sc])) for k in sc[0]},
            **{k + "_std": float(np.std([s[k] for s in sc])) for k in sc[0]},
            "wall_s": time.time() - t0,
        }
        log(rec)
        if name.startswith("PG-FF"):
            np.save("results/natl60_pgff_mean.npy", P.mean(0).reshape(shape).astype(np.float32))
    for k, (mu, lx) in LEADERBOARD.items():
        log({"method": k + " [leaderboard]", "mu_rmse": mu, "lambda_x_deg": lx})
    fh.close()


if __name__ == "__main__":
    main()
