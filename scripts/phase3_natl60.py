"""Phase 3a: external benchmark on the 2020a NATL60 OSSE (4 nadir altimeters, noisy obs).

Baselines reuse hyper-parameters tuned on HYCOM MID_37N (``--tuned-from``, stage=tune);
PG-FF uses the frozen Phase-1 constants, the Chelton Rd atlas and the observations only.

Time convention: reference map d is the mean of the hourly NATL60 output over UTC day d
(00:30-23:30), whereas along-track observations carry instantaneous times. The default
``--time-offset 0.5`` places each daily-mean map at its centre (noon) and scores the network or
OI prediction queried at that instant; ``--time-offset 0`` reproduces the archived protocol, which
labelled the daily mean at 00:00. The 42 evaluation dates and the observation cut-off
(2012-12-03T00Z) are the same in both conventions.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from rossby_inr.bandwidth import (
    along_track_urms,
    bandwidths,
    long_rossby_speed_km_day,
    revisit_interval,
)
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

OUT = {0.5: Path("results/phase3_natl60_noon.jsonl"), 0.0: Path("results/phase3_natl60.jsonl")}
LEADERBOARD = {  # mu(RMSE), lambda_x (deg), lambda_t (days) from the challenge README
    "baseline OI 4 nadirs": (0.83, 2.25, 15.67),
    "DUACS 4 nadirs": (0.92, 1.42, 12.13),
    "MIOST 4 nadirs": (0.93, 1.35, 10.41),
    "4DVarNet v2022 4 nadirs": (0.94, 0.83, 8.03),
}


def physics(xobs, yobs, grid_xy, days, kappa=1.0, form=None):
    consts = json.loads(Path("results/phase1_constants.json").read_text())
    rd = load_chelton("data/raw/rd/chelton_rd.txt").box_median(LAT0, LON0, 500.0)
    dobs = delta_obs_points(xobs, grid_xy, days)
    urms = along_track_urms(xobs[:, 0], xobs[:, 1], np.floor(xobs[:, 2]), yobs, LAT0)
    cr = long_rossby_speed_km_day(LAT0, rd)
    dt_obs = revisit_interval(xobs, grid_xy, days, dobs / 2)
    form = form or "min"  # the pre-registered envelope is the primary rule (see phase2_transfer)
    sx, st = bandwidths(consts, rd, dobs, float(np.hypot(urms, cr)), dt_obs, kappa, form)
    return {
        "rd_km": rd,
        "delta_obs_km": dobs,
        "dt_obs_day": dt_obs,
        "urms_km_day": urms,
        "cR_km_day": cr,
        "sigma_x": sx,
        "sigma_t": st,
        "form": form,
        "kappa": kappa,
    }


def superobs(xobs, yobs, k=3, max_jump_km=20.0):
    """Average k consecutive along-track samples (never across passes) for dense OI.

    The 1-Hz samples are ~6 km apart, far below the tuned OI scale (150 km), so
    k-point super-observations lose no resolvable signal and keep the noise averaging.
    """
    o = np.argsort(xobs[:, 2], kind="stable")
    x, y = xobs[o], yobs[o]
    jump = np.r_[True, np.hypot(*np.diff(x[:, :2], axis=0).T) > max_jump_km]
    seg = np.cumsum(jump)
    pos = np.arange(len(x)) - np.flatnonzero(jump)[seg - 1]
    grp = np.unique(seg * 10**6 + pos // k, return_inverse=True)[1]
    n = np.bincount(grp)
    xs = np.stack([np.bincount(grp, x[:, j]) / n for j in range(x.shape[1])], 1)
    return xs, np.bincount(grp, y) / n


def tuned(path="results/phase2_utc.jsonl"):
    best = {}
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        m = r.get("method") if r.get("stage") in ("tune", "calibrate") else None
        if m and (m not in best or r["nrmse"] < best[m]["nrmse"]):
            best[m] = r
    return best


def main(
    iters=3000,
    seeds=3,
    only=("oi", "ff", "siren", "pgff", "pgffk"),
    oi_device=None,
    time_offset=0.5,
    tuned_from="results/phase2_utc.jsonl",
):
    ref, day, lon, lat = load_ref()
    ev = (day >= EVAL_DAYS[0]) & (day < EVAL_DAYS[1])
    days = day[ev].astype(float) + time_offset
    truth = ref[ev]
    xobs, yobs, _ = load_obs(0, EVAL_DAYS[1])
    grid = eval_coords(lon, lat, days)
    LON, LAT = np.meshgrid(lon, lat)
    gx, gy = to_km(LON, LAT)
    tb = tuned(tuned_from)
    rule = {"pgff", "pgffk", "pgffa", "pgffg"} & set(only)
    gxy = np.c_[gx.ravel(), gy.ravel()]
    ph = physics(xobs, yobs, gxy, days) if rule else None
    phk = physics(xobs, yobs, gxy, days, kappa=tb["pgff"]["kappa"]) if rule else None
    fh = open(OUT[time_offset], "a")
    tag = "" if time_offset == 0 else "_noon"

    def log(rec):
        rec = {"time_offset_day": time_offset, "tuned_from": tuned_from, **rec}
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        print(json.dumps(rec), flush=True)

    shape = truth.shape
    if "oi" in only:
        t = tb["oi"]
        t0 = time.time()
        xs, ys = superobs(xobs, yobs)
        p = gaussian_oi(xs, ys, grid, Lx=t["Lx"], Lt=t["Lt"], noise=0.05, device=oi_device)
        np.save(f"results/natl60_oi{tag}.npy", p.reshape(shape).astype(np.float32))
        log(
            {
                "method": "OI (tuned@MID)",
                **data_challenge_scores(truth, p.reshape(shape), 0.05),
                "wall_s": time.time() - t0,
                "n_obs": len(yobs),
                "n_superobs": len(ys),
            }
        )
    runs = []
    for key, kind in (("ff", "ff"), ("siren", "siren")):
        if key in only:
            name = f"{key.upper()} (tuned@MID)"
            runs.append((name, kind, tb[key]["sigma_x"], tb[key]["sigma_t"], None))
    if "pgff" in only:
        runs.append(("PG-FF (ours)", "ff", ph["sigma_x"], ph["sigma_t"], ph))
    if "pgffk" in only:
        runs.append(("PG-FF-kappa (calibrated@MID)", "ff", phk["sigma_x"], phk["sigma_t"], phk))
    alt = "geo"
    if "pgffg" in only:
        phg = physics(xobs, yobs, gxy, days, form=alt)
        runs.append((f"PG-FF-{alt} (ours)", "ff", phg["sigma_x"], phg["sigma_t"], phg))
    if "pgffa" in only:
        pha = physics(xobs, yobs, gxy, days, tb["pgff_alt"]["kappa"], alt)
        runs.append(
            (f"PG-FF-{alt}-kappa (calibrated@MID)", "ff", pha["sigma_x"], pha["sigma_t"], pha)
        )
    for name, kind, sx, st, phys in runs:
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
            **({"physics": phys} if phys else {}),
        }
        log(rec)
        if name.startswith("PG-FF-kappa"):
            np.save(
                f"results/natl60_pgff_mean{tag}.npy", P.mean(0).reshape(shape).astype(np.float32)
            )
    if "leaderboard" in only:
        for k, (mu, lx, lt) in LEADERBOARD.items():
            log(
                {
                    "method": k + " [leaderboard]",
                    "mu_rmse": mu,
                    "lambda_x_deg": lx,
                    "lambda_t_days": lt,
                }
            )
    fh.close()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument(
        "--only",
        nargs="*",
        default=["oi", "ff", "siren", "pgff", "pgffk", "pgffa", "pgffg", "leaderboard"],
    )
    ap.add_argument("--oi-device", default=None)
    ap.add_argument("--time-offset", type=float, choices=[0.0, 0.5], default=0.5)
    ap.add_argument("--tuned-from", default="results/phase2_utc.jsonl")
    a = ap.parse_args()
    main(a.iters, a.seeds, tuple(a.only), a.oi_device, a.time_offset, a.tuned_from)
