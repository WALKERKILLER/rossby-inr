"""Phase 2 (RQ3): zero-tuning transfer across latitude on HYCOM boxes.

Protocol: every baseline may tune its hyper-parameters with oracle access to the truth of the
MID_37N box only; the tuned values are then frozen and applied to LOW_16N and HIGH_54N.
PG-FF uses alpha, beta locked in Phase 1 (QG) and the atlas Rd of each box, never the truth.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rossby_inr.bandwidth import (
    along_track_urms,
    long_rossby_speed_km_day,
    revisit_interval,
    sigma_space,
    sigma_time,
)
from rossby_inr.baselines import gaussian_oi
from rossby_inr.inr import DEFAULT_LR, EncodingSpec, FitConfig, fit_ensemble
from rossby_inr.sampling import constellation_obs, distance_to_obs
from rossby_inr.verifier import effective_resolution_stack, verify

REGIONS = ["LOW_16N", "MID_37N", "HIGH_54N"]
EVAL = slice(9, 49)
NOISE_M = 0.0


def load(region):
    d = np.load(f"data/processed/hycom_{region}.npz")
    return d["ssh"].astype(float), d["x_km"], json.loads(str(d["meta"]))


def observe(ssh, meta, seed=0):
    nt, n, _ = ssh.shape
    dx = meta["dx_km"]
    masks = constellation_obs(nt, n, dx, meta["lat0"], phase_seed=seed)
    xc = (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(xc, xc)
    pts, val = [], []
    for t, m in enumerate(masks):
        pts.append(np.c_[X[m], Y[m], np.full(m.sum(), float(t))])
        val.append(ssh[t][m])
    rng = np.random.default_rng(seed + 99)
    val = np.concatenate(val)
    val = val + NOISE_M * rng.standard_normal(val.shape)
    return np.concatenate(pts), val, masks


def delta_obs(masks, dx, window=10):
    """2 x mean distance to nearest observation within +-window/2 days, averaged over days."""
    nt = len(masks)
    out = []
    for t in range(EVAL.start, EVAL.stop, 4):
        lo, hi = max(0, t - window // 2), min(nt, t + window // 2 + 1)
        m = np.any(masks[lo:hi], axis=0)
        out.append(2 * distance_to_obs(m, dx).mean())
    return float(np.mean(out))


def eval_grid(n, dx, nt):
    xc = (np.arange(n) + 0.5) * dx
    T, Y, X = np.meshgrid(np.arange(nt, dtype=float), xc, xc, indexing="ij")
    return np.c_[X.ravel(), Y.ravel(), T.ravel()]


def score(truth, pred, masks, dx):
    tr, pr = truth[EVAL], pred[EVAL]
    rows = []
    for t in range(tr.shape[0]):
        m = np.any(masks[max(0, EVAL.start + t - 5) : EVAL.start + t + 6], axis=0)
        rows.append(verify(tr[t], pr[t], m, dx, periodic=False))
    keys = ["nrmse", "rmse", "vorticity_corr", "high_k_tail_overshoot_db", "blind_zone_error_ratio"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    out["eff_res_km"] = effective_resolution_stack(tr, pr, dx)
    return out


def run_inr(kind, sx, st, x, y, grid, seeds, iters, lap_reg=0.0):
    specs = [EncodingSpec(kind, sigma_x=sx, sigma_t=st, seed=s) for s in seeds]
    cfg = FitConfig(iters=iters, lr=DEFAULT_LR[kind], lap_reg=lap_reg)
    return fit_ensemble(specs, x, y, grid, cfg, domain_lo=grid.min(0), domain_hi=grid.max(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage", choices=["tune", "transfer", "ablate", "counterfactual"], required=True
    )
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="results/phase2.jsonl")
    ap.add_argument("--sx-grid", type=float, nargs="*", default=list(np.geomspace(2e-3, 4e-2, 6)))
    ap.add_argument("--st-grid", type=float, nargs="*", default=[0.01, 0.03, 0.1, 0.3])
    ap.add_argument("--tune-methods", nargs="*", default=["ff", "siren", "oi"])
    a = ap.parse_args()
    if a.stage != "tune":
        consts = json.loads(Path("results/phase1_constants.json").read_text())
        alpha, beta, scale = consts["alpha"], consts["beta"], consts.get("scale", "rd")
    out = open(a.out, "a")
    seeds = list(range(a.seeds))
    data = {r: load(r) for r in REGIONS}
    obs = {r: observe(data[r][0], data[r][2]) for r in REGIONS}

    def log(rec):
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)

    def physics(region, rd_source="rd_chelton_km", rd_override=None):
        ssh, _, meta = data[region]
        x, y, masks = obs[region]
        rd = rd_override if rd_override is not None else meta[rd_source]
        dobs = delta_obs(masks, meta["dx_km"])
        urms = along_track_urms(x[:, 0], x[:, 1], x[:, 2], y, meta["lat0"])
        cr = long_rossby_speed_km_day(meta["lat0"], rd)
        L = rd if scale == "rd" else consts["le_over_rd"] * rd
        sx = sigma_space(L, dobs, alpha, beta)
        n = ssh.shape[1]
        xc = (np.arange(n) + 0.5) * meta["dx_km"]
        X, Y = np.meshgrid(xc, xc)
        dt_obs = revisit_interval(
            x, np.c_[X.ravel(), Y.ravel()], np.arange(EVAL.start, EVAL.stop, 3), dobs / 2
        )
        ueff = float(np.hypot(urms, cr))
        return {
            "rd_km": rd,
            "delta_obs_km": dobs,
            "dt_obs_day": dt_obs,
            "urms_km_day": urms,
            "cR_km_day": cr,
            "sigma_x": sx,
            "sigma_t": sigma_time(sx, ueff, dt_obs, beta),
            "sigma_t_dispersion_only": sx * ueff,
            "sigma_x_phys_only": alpha / L,
            "sigma_x_obs_only": beta / dobs,
        }

    if a.stage == "tune":
        # oracle grid search on MID only, for each baseline family
        ssh, _, meta = data["MID_37N"]
        x, y, masks = obs["MID_37N"]
        grid = eval_grid(ssh.shape[1], meta["dx_km"], ssh.shape[0])
        kinds = [k for k in ("ff", "siren") if k in a.tune_methods]
        for kind, st_ in [(k, st) for k in kinds for st in a.st_grid]:
            t0 = time.time()
            configs = [(sx, st_) for sx in a.sx_grid]
            specs = [EncodingSpec(kind, sigma_x=sx, sigma_t=st, seed=0) for sx, st in configs]
            P = fit_ensemble(specs, x, y, grid, FitConfig(iters=a.iters, lr=DEFAULT_LR[kind]))
            for (sx, st), p in zip(configs, P, strict=True):
                s_ = score(ssh, p.reshape(ssh.shape), masks, meta["dx_km"])
                log(
                    {
                        "stage": "tune",
                        "method": kind,
                        "sigma_x": sx,
                        "sigma_t": st,
                        **s_,
                        "wall_s": time.time() - t0,
                    }
                )
        for Lx in (50.0, 75.0, 100.0, 150.0) if "oi" in a.tune_methods else ():
            for Lt in (5.0, 10.0, 20.0):
                p = gaussian_oi(x, y, grid, Lx=Lx, Lt=Lt, noise=0.01)
                s = score(ssh, p.reshape(ssh.shape), masks, meta["dx_km"])
                log({"stage": "tune", "method": "oi", "Lx": Lx, "Lt": Lt, **s})
        return

    tuned = {}
    for line in Path(a.out).read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") != "tune":
            continue
        m = r["method"]
        if m not in tuned or r["nrmse"] < tuned[m]["nrmse"]:
            tuned[m] = r

    for region in REGIONS:
        ssh, _, meta = data[region]
        x, y, masks = obs[region]
        dx = meta["dx_km"]
        grid = eval_grid(ssh.shape[1], dx, ssh.shape[0])
        ph = physics(region)

        def inr_eval(name, kind, sx, st, lap=0.0, extra=None):
            t0 = time.time()
            P = run_inr(kind, sx, st, x, y, grid, seeds, a.iters, lap)
            ss = [score(ssh, p.reshape(ssh.shape), masks, dx) for p in P]
            rec = {
                "stage": a.stage,
                "region": region,
                "method": name,
                "sigma_x": sx,
                "sigma_t": st,
                **{k: float(np.mean([s[k] for s in ss])) for k in ss[0]},
                **{k + "_std": float(np.std([s[k] for s in ss])) for k in ss[0]},
                "physics": ph,
                "wall_s": time.time() - t0,
                **(extra or {}),
            }
            log(rec)
            return P

        if a.stage == "transfer":
            run_dir = Path("results/runs")
            run_dir.mkdir(parents=True, exist_ok=True)

            def keep(tag, pred):
                np.save(
                    run_dir / f"phase2_{region}_{tag}.npy",
                    pred.reshape(ssh.shape)[EVAL].astype(np.float32),
                )

            t = tuned["oi"]
            p = gaussian_oi(x, y, grid, Lx=t["Lx"], Lt=t["Lt"], noise=0.01)
            keep("oi", p)
            log(
                {
                    "stage": "transfer",
                    "region": region,
                    "method": "OI (tuned@MID)",
                    **score(ssh, p.reshape(ssh.shape), masks, dx),
                    "physics": ph,
                }
            )
            for kind, name in (("ff", "FF (tuned@MID)"), ("siren", "SIREN (tuned@MID)")):
                t = tuned[kind]
                keep(kind, inr_eval(name, kind, t["sigma_x"], t["sigma_t"]).mean(0))
            keep("pgff", inr_eval("PG-FF (ours)", "ff", ph["sigma_x"], ph["sigma_t"]).mean(0))
            if region == REGIONS[0]:
                np.save(run_dir / "phase2_masks_note.npy", np.array([EVAL.start, EVAL.stop]))
        elif a.stage == "ablate":
            t = tuned["ff"]
            sx, st = ph["sigma_x"], ph["sigma_t"]
            inr_eval(
                "no Delta_obs cap", "ff", ph["sigma_x_phys_only"], ph["sigma_x_phys_only"] * st / sx
            )
            inr_eval(
                "no Rd (obs cap only)",
                "ff",
                ph["sigma_x_obs_only"],
                ph["sigma_x_obs_only"] * st / sx,
            )
            inr_eval("fixed sigma_t (tuned@MID)", "ff", sx, t["sigma_t"])
            inr_eval("no revisit cap on sigma_t", "ff", sx, ph["sigma_t_dispersion_only"])
            inr_eval("power-law spectrum", "pl", sx, st)
            inr_eval("+ Laplacian loss", "ff", sx, st, lap=0.05)
            ph2 = physics(region, rd_source="rd_lacasce_km")
            inr_eval(
                "Rd = LaCasce surface mode",
                "ff",
                ph2["sigma_x"],
                ph2["sigma_t"],
                extra={"physics_lacasce": ph2},
            )
        elif a.stage == "counterfactual":
            for other in REGIONS:
                if other == region:
                    continue
                rd_wrong = data[other][2]["rd_chelton_km"]
                phw = physics(region, rd_override=rd_wrong)
                inr_eval(
                    f"Rd swapped from {other}",
                    "ff",
                    phw["sigma_x"],
                    phw["sigma_t"],
                    extra={"physics_swapped": phw},
                )
    out.close()


if __name__ == "__main__":
    main()
