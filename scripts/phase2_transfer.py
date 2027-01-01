"""Phase 2 (RQ3): zero-tuning transfer across latitude on HYCOM boxes.

Protocol: every baseline may tune its hyper-parameters with oracle access to the truth of the
MID_37N box only; the tuned values are then frozen and applied to LOW_16N and HIGH_54N.
PG-FF uses alpha, beta locked in Phase 1 (QG) and the atlas Rd of each box, never the truth.
PG-FF-kappa rescales both constants by one factor calibrated on MID_37N (the same oracle access
the baselines get) and then transfers the physical scaling unchanged.
"""

from __future__ import annotations

import argparse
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
from rossby_inr.sampling import constellation_obs, distance_to_obs
from rossby_inr.verifier import effective_resolution_stack, verify

REGIONS = ["LOW_16N", "MID_37N", "HIGH_54N"]
ALT_NAME = {"geo": "geometric-mean law", "min": "min envelope (pre-registered)"}
# Phase 2 runs the pre-registered envelope as the primary rule and the geometric-mean law as the
# alternative, explicitly, whatever form the Phase-1 analysis selects (both are reported).
PRIMARY, ALT = "min", "geo"
EVAL = slice(9, 49)  # scored frames: 2015-01-11T03Z .. 2015-02-20T03Z on the UTC clock
NOISE_M = 0.0
HALF_WINDOW_DAYS = 5.0  # observations within +-5 days define "observed" pixels and Delta_obs
DEFAULT_OUT = {"utc": "results/phase2_utc.jsonl", "index": "results/phase2.jsonl"}


def load(region):
    d = np.load(f"data/processed/hycom_{region}.npz")
    return d["ssh"].astype(float), d["time_days"].astype(float), json.loads(str(d["meta"]))


def observe(ssh, frame_t, meta, clock, seed=0):
    """Simulated constellation samples; returns (x, y, masks, slot_t, frame_t).

    ``clock="utc"``: HYCOM frames sit at their true times (24-30 h apart); the constellation
    passes once per physical day and samples SSH interpolated linearly between the two
    neighbouring frames (never extrapolated). ``clock="index"`` reproduces the archived
    equal-step protocol in which frame k is treated as day k.
    """
    nt, n, _ = ssh.shape
    dx = meta["dx_km"]
    if clock == "index":
        frame_t = np.arange(nt, dtype=float)
        slot_t = frame_t.copy()
    else:
        slot_t = np.arange(int(np.floor(frame_t[-1])) + 1, dtype=float)
    masks = np.asarray(constellation_obs(len(slot_t), n, dx, meta["lat0"], phase_seed=seed))
    xc = (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(xc, xc)
    pts, val = [], []
    for q, m in zip(slot_t, masks, strict=True):
        b = int(np.searchsorted(frame_t, q))
        if frame_t[b] == q:
            field = ssh[b]
        else:
            w = (q - frame_t[b - 1]) / (frame_t[b] - frame_t[b - 1])
            assert 0.0 < w < 1.0
            field = (1 - w) * ssh[b - 1] + w * ssh[b]
        pts.append(np.c_[X[m], Y[m], np.full(m.sum(), q)])
        val.append(field[m])
    rng = np.random.default_rng(seed + 99)
    val = np.concatenate(val)
    val = val + NOISE_M * rng.standard_normal(val.shape)
    return np.concatenate(pts), val, masks, slot_t, frame_t


def near_mask(masks, slot_t, t):
    """Pixels observed within +-HALF_WINDOW_DAYS of time t."""
    return np.any(masks[np.abs(slot_t - t) <= HALF_WINDOW_DAYS], axis=0)


def delta_obs(masks, slot_t, frame_t, dx):
    """2 x mean distance to the nearest observation within +-5 days, every 4th scored frame."""
    ev = frame_t[EVAL][::4]
    return float(np.mean([2 * distance_to_obs(near_mask(masks, slot_t, t), dx).mean() for t in ev]))


def eval_grid(n, dx, frame_t):
    xc = (np.arange(n) + 0.5) * dx
    T, Y, X = np.meshgrid(np.asarray(frame_t, float), xc, xc, indexing="ij")
    return np.c_[X.ravel(), Y.ravel(), T.ravel()]


def score(truth, pred, masks, slot_t, frame_t, dx):
    tr, pr = truth[EVAL], pred[EVAL]
    rows = [
        verify(a, b, near_mask(masks, slot_t, t), dx, periodic=False)
        for a, b, t in zip(tr, pr, frame_t[EVAL], strict=True)
    ]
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
        "--stage",
        choices=[
            "tune",
            "oracle",
            "calibrate",
            "transfer",
            "ablate",
            "counterfactual",
            "kappa_sens",
        ],
        required=True,
    )
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--clock", choices=["utc", "index"], default="utc")
    ap.add_argument("--out", default=None, help="default: results/phase2_<clock>.jsonl")
    # one bandwidth grid for MID tuning and for the region-specific references (cycles/km, /day)
    ap.add_argument("--sx-grid", type=float, nargs="*", default=list(np.geomspace(2e-4, 2e-2, 9)))
    ap.add_argument(
        "--st-grid", type=float, nargs="*", default=[0.001, 0.002, 0.004, 0.01, 0.03, 0.1]
    )
    ap.add_argument("--tune-methods", nargs="*", default=["ff", "siren", "oi"])
    ap.add_argument("--oi-device", default=None)
    ap.add_argument(
        "--oi-lx", type=float, nargs="*", default=[50.0, 75.0, 100.0, 150.0, 200.0, 300.0]
    )
    ap.add_argument("--oi-lt", type=float, nargs="*", default=[5.0, 10.0, 20.0])
    ap.add_argument(
        "--only", nargs="*", default=["oi", "ff", "siren", "pgff", "pgffk", "pgffa", "pgffg"]
    )
    ap.add_argument("--calibrate", nargs="*", default=["pgff", "pgff_alt"])
    ap.add_argument(
        "--kappa-grid", type=float, nargs="*", default=list(np.geomspace(0.05, 0.8, 13))
    )
    # sensitivity of both calibrated rules to kappa in every box (three seeds per value)
    ap.add_argument(
        "--sens-kappa", type=float, nargs="*", default=list(np.geomspace(0.05, 0.8, 13)[::2])
    )
    # region-specific FF reference: the same single-seed search as "tune", on each box's own
    # truth; an approximate empirical reference, not a strict upper bound
    ap.add_argument("--oracle-sx", type=float, nargs="*", default=None, help="default: --sx-grid")
    ap.add_argument("--oracle-st", type=float, nargs="*", default=None, help="default: --st-grid")
    ap.add_argument("--regions", nargs="*", default=list(REGIONS))
    a = ap.parse_args()
    a.out = a.out or DEFAULT_OUT[a.clock]
    a.oracle_sx = a.oracle_sx or a.sx_grid
    a.oracle_st = a.oracle_st or a.st_grid
    cpath = Path("results/phase1_constants.json")
    needs_rule = a.stage not in ("tune", "oracle") and not (
        a.stage == "transfer" and set(a.only) <= {"oi", "ff", "siren"}
    )
    consts = json.loads(cpath.read_text()) if needs_rule else None
    scale = consts.get("scale", "rd") if consts else "rd"
    alt = ALT
    out = open(a.out, "a")
    seeds = list(range(a.seeds))
    data = {r: load(r) for r in REGIONS}
    obs = {r: observe(data[r][0], data[r][1], data[r][2], a.clock) for r in REGIONS}

    def log(rec):
        rec = {"clock": a.clock, **rec}
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(json.dumps(rec), flush=True)

    measured = {}

    def physics(
        region, rd_source="rd_chelton_km", rd_override=None, kappa=1.0, form=None, freeze=None
    ):
        """Bandwidths from observation-derived inputs only; ``freeze`` overrides inputs
        (ablations: hold one physical input at its MID value)."""
        ssh, _, meta = data[region]
        if region not in measured:  # observation-derived inputs, computed once per region
            x, y, masks, slot_t, frame_t = obs[region]
            dobs = delta_obs(masks, slot_t, frame_t, meta["dx_km"])
            xc = (np.arange(ssh.shape[1]) + 0.5) * meta["dx_km"]
            X, Y = np.meshgrid(xc, xc)
            measured[region] = {
                "delta_obs_km": dobs,
                "dt_obs_day": revisit_interval(
                    x, np.c_[X.ravel(), Y.ravel()], frame_t[EVAL][::3], dobs / 2
                ),
                "urms_km_day": along_track_urms(x[:, 0], x[:, 1], x[:, 2], y, meta["lat0"]),
            }
        rd = rd_override if rd_override is not None else meta[rd_source]
        inp = {"rd_km": rd, **measured[region]}
        inp.update(freeze or {})
        rd, dobs, dt_obs = inp["rd_km"], inp["delta_obs_km"], inp["dt_obs_day"]
        cr = long_rossby_speed_km_day(meta["lat0"], rd)
        L = rd if scale == "rd" else consts["le_over_rd"] * rd
        ueff = float(np.hypot(inp["urms_km_day"], cr))
        form = form or PRIMARY
        sx, st = bandwidths(consts, L, dobs, ueff, dt_obs, kappa, form)
        return {
            **inp,
            "cR_km_day": cr,
            "u_eff_km_day": ueff,
            "sigma_x": sx,
            "sigma_t": st,
            "sigma_t_dispersion_only": sx * ueff,
            "kappa": kappa,
            "form": form,
        }

    if a.stage == "tune":
        # oracle grid search on MID only, for each baseline family
        ssh, _, meta = data["MID_37N"]
        x, y, masks, slot_t, frame_t = obs["MID_37N"]
        grid = eval_grid(ssh.shape[1], meta["dx_km"], frame_t)
        kinds = [k for k in ("ff", "siren") if k in a.tune_methods]
        for kind, st_ in [(k, st) for k in kinds for st in a.st_grid]:
            t0 = time.time()
            configs = [(sx, st_) for sx in a.sx_grid]
            specs = [EncodingSpec(kind, sigma_x=sx, sigma_t=st, seed=0) for sx, st in configs]
            P = fit_ensemble(specs, x, y, grid, FitConfig(iters=a.iters, lr=DEFAULT_LR[kind]))
            for (sx, st), p in zip(configs, P, strict=True):
                s_ = score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, meta["dx_km"])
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
        for Lx in a.oi_lx if "oi" in a.tune_methods else ():
            for Lt in a.oi_lt:
                p = gaussian_oi(x, y, grid, Lx=Lx, Lt=Lt, noise=0.01, device=a.oi_device)
                s = score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, meta["dx_km"])
                log({"stage": "tune", "method": "oi", "Lx": Lx, "Lt": Lt, **s})
        return

    if a.stage == "oracle":
        # FF tuned with oracle access to each box's own truth: the same single-seed grid search
        # as "tune", then the selected bandwidths re-fitted with all seeds as in "transfer"
        for region in a.regions:
            ssh, _, meta = data[region]
            x, y, masks, slot_t, frame_t = obs[region]
            dx = meta["dx_km"]
            grid = eval_grid(ssh.shape[1], dx, frame_t)
            best = None
            for st_ in a.oracle_st:
                t0 = time.time()
                configs = [(sx, st_) for sx in a.oracle_sx]
                specs = [EncodingSpec("ff", sigma_x=sx, sigma_t=st, seed=0) for sx, st in configs]
                P = fit_ensemble(specs, x, y, grid, FitConfig(iters=a.iters, lr=DEFAULT_LR["ff"]))
                for (sx, st), p in zip(configs, P, strict=True):
                    s_ = score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, dx)
                    rec = {"stage": "oracle_search", "region": region, "method": "ff"}
                    log({**rec, "sigma_x": sx, "sigma_t": st, **s_, "wall_s": time.time() - t0})
                    if best is None or s_["nrmse"] < best[2]:
                        best = (sx, st, s_["nrmse"])
            t0 = time.time()
            P = run_inr("ff", best[0], best[1], x, y, grid, seeds, a.iters)
            ss = [score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, dx) for p in P]
            log(
                {
                    "stage": "oracle",
                    "region": region,
                    "method": "FF (region-specific reference)",
                    "sigma_x": best[0],
                    "sigma_t": best[1],
                    **{k: float(np.mean([s[k] for s in ss])) for k in ss[0]},
                    **{k + "_std": float(np.std([s[k] for s in ss])) for k in ss[0]},
                    "wall_s": time.time() - t0,
                }
            )
        return

    if a.stage == "calibrate":
        # one overall factor on (alpha, beta), oracle-selected on MID like the baselines
        ssh, _, meta = data["MID_37N"]
        x, y, masks, slot_t, frame_t = obs["MID_37N"]
        grid = eval_grid(ssh.shape[1], meta["dx_km"], frame_t)
        forms = [(m, f) for m, f in (("pgff", PRIMARY), ("pgff_alt", ALT)) if m in a.calibrate]
        phs = [(m, physics("MID_37N", kappa=k, form=f)) for m, f in forms for k in a.kappa_grid]
        specs = [EncodingSpec("ff", sigma_x=p["sigma_x"], sigma_t=p["sigma_t"]) for _, p in phs]
        cfg = FitConfig(iters=a.iters, lr=DEFAULT_LR["ff"])
        P = np.concatenate(  # chunks of 8 networks keep GPU memory bounded
            [fit_ensemble(specs[i : i + 8], x, y, grid, cfg) for i in range(0, len(specs), 8)]
        )
        for (m, ph), p in zip(phs, P, strict=True):
            s_ = score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, meta["dx_km"])
            log({"stage": "calibrate", "method": m, "kappa": ph["kappa"], **s_, "physics": ph})
        return

    tuned = {}  # best oracle record per method; calibrate records give kappa per rule form
    for line in Path(a.out).read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") not in ("tune", "calibrate"):
            continue
        m = r["method"]
        if m not in tuned or r["nrmse"] < tuned[m]["nrmse"]:
            tuned[m] = r
    kappa = tuned.get("pgff")

    for region in REGIONS:
        ssh, _, meta = data[region]
        x, y, masks, slot_t, frame_t = obs[region]
        dx = meta["dx_km"]
        grid = eval_grid(ssh.shape[1], dx, frame_t)
        # ablations and counterfactuals perturb the calibrated rule when a kappa exists
        k0 = kappa["kappa"] if (kappa is not None and a.stage != "transfer") else 1.0
        ph = physics(region, kappa=k0) if consts else None

        def inr_eval(name, kind, sx, st, lap=0.0, extra=None):
            t0 = time.time()
            P = run_inr(kind, sx, st, x, y, grid, seeds, a.iters, lap)
            ss = [score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, dx) for p in P]
            rec = {
                "stage": a.stage,
                "region": region,
                "method": name,
                "sigma_x": sx,
                "sigma_t": st,
                **{k: float(np.mean([s[k] for s in ss])) for k in ss[0]},
                **{k + "_std": float(np.std([s[k] for s in ss])) for k in ss[0]},
                **({"physics": ph} if ph else {}),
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

            if "oi" in a.only:
                t = tuned["oi"]
                p = gaussian_oi(x, y, grid, Lx=t["Lx"], Lt=t["Lt"], noise=0.01, device=a.oi_device)
                keep("oi", p)
                log(
                    {
                        "stage": "transfer",
                        "region": region,
                        "method": "OI (tuned@MID)",
                        **score(ssh, p.reshape(ssh.shape), masks, slot_t, frame_t, dx),
                    }
                )
            for kind, name in (("ff", "FF (tuned@MID)"), ("siren", "SIREN (tuned@MID)")):
                if kind in a.only:
                    t = tuned[kind]
                    keep(kind, inr_eval(name, kind, t["sigma_x"], t["sigma_t"]).mean(0))
            if "pgff" in a.only:
                keep("pgff", inr_eval("PG-FF (ours)", "ff", ph["sigma_x"], ph["sigma_t"]).mean(0))
            if "pgffg" in a.only:  # alternative form, zero tuning
                pg = physics(region, form=alt)
                keep(
                    "pgffg",
                    inr_eval(
                        f"PG-FF-{alt} (ours)",
                        "ff",
                        pg["sigma_x"],
                        pg["sigma_t"],
                        extra={"physics": pg},
                    ).mean(0),
                )
            if "pgff_alt" in tuned and "pgffa" in a.only:  # alternative form, calibrated
                pa = physics(region, kappa=tuned["pgff_alt"]["kappa"], form=alt)
                keep(
                    "pgffa",
                    inr_eval(
                        f"PG-FF-{alt}-kappa (calibrated@MID)",
                        "ff",
                        pa["sigma_x"],
                        pa["sigma_t"],
                        extra={"physics_kappa": pa},
                    ).mean(0),
                )
            if kappa is not None and "pgffk" in a.only:
                pk = physics(region, kappa=kappa["kappa"])
                keep(
                    "pgffk",
                    inr_eval(
                        "PG-FF-kappa (calibrated@MID)",
                        "ff",
                        pk["sigma_x"],
                        pk["sigma_t"],
                        extra={"physics_kappa": pk},
                    ).mean(0),
                )
            if region == REGIONS[0]:
                np.save(run_dir / "phase2_masks_note.npy", np.array([EVAL.start, EVAL.stop]))
        elif a.stage == "ablate":
            t = tuned["ff"]
            sx, st = ph["sigma_x"], ph["sigma_t"]
            mid = physics("MID_37N")
            for name, frz in (
                ("Rd frozen at MID", {"rd_km": mid["rd_km"]}),
                (
                    "sampling frozen at MID",
                    {k: mid[k] for k in ("delta_obs_km", "dt_obs_day", "urms_km_day")},
                ),
            ):
                if region != "MID_37N":
                    pf = physics(region, kappa=k0, freeze=frz)
                    inr_eval(
                        name, "ff", pf["sigma_x"], pf["sigma_t"], extra={"physics_ablated": pf}
                    )
            if "pgff_alt" in tuned:
                pm = physics(region, kappa=tuned["pgff_alt"]["kappa"], form=alt)
                inr_eval(
                    ALT_NAME[alt],
                    "ff",
                    pm["sigma_x"],
                    pm["sigma_t"],
                    extra={"physics_ablated": pm},
                )
            inr_eval("fixed sigma_t (tuned@MID)", "ff", sx, t["sigma_t"])
            mid_k = physics("MID_37N", kappa=k0)
            inr_eval("fixed sigma_t (rule value @MID)", "ff", sx, mid_k["sigma_t"])
            inr_eval("sigma_t dispersion only", "ff", sx, ph["sigma_t_dispersion_only"])
            inr_eval("power-law spectrum", "pl", sx, st)
            inr_eval("+ Laplacian loss", "ff", sx, st, lap=0.05)
            ph2 = physics(region, rd_source="rd_lacasce_km", kappa=k0)
            inr_eval(
                "Rd = LaCasce surface mode",
                "ff",
                ph2["sigma_x"],
                ph2["sigma_t"],
                extra={"physics_lacasce": ph2},
            )
        elif a.stage == "kappa_sens":
            for m, form in (("pgff", PRIMARY), ("pgff_alt", ALT)):
                for k in a.sens_kappa:
                    pk = physics(region, kappa=k, form=form)
                    inr_eval(
                        m,
                        "ff",
                        pk["sigma_x"],
                        pk["sigma_t"],
                        extra={"kappa": k, "form": form, "physics_kappa": pk},
                    )
        elif a.stage == "counterfactual":
            for other in REGIONS:
                if other == region:
                    continue
                rd_wrong = data[other][2]["rd_chelton_km"]
                phw = physics(region, rd_override=rd_wrong, kappa=k0)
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
