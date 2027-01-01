"""Phase 3b (RQ4): fixed-budget glider OSSE on NATL60 with a verifier-grounded loop.

Episodes: four development episodes in 2013 (truth used only for scoring by the verifier)
and three held-out test episodes starting 2012-10-22 (start of the data-challenge window),
2012-11-22 and 2013-09-01.
Usage:
  python scripts/phase3_glider.py --arm baselines --episodes dev|test
  python scripts/phase3_glider.py --arm agent_only --version v1 --episodes dev
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from phase3_natl60 import superobs
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from rossby_inr import policies
from rossby_inr.bandwidth import (
    along_track_urms,
    bandwidths,
    long_rossby_speed_km_day,
    revisit_interval,
)
from rossby_inr.baselines import gaussian_oi
from rossby_inr.glider import GliderBudget, plan
from rossby_inr.inr import EncodingSpec, FitConfig, fit_ensemble
from rossby_inr.natl60 import LAT0, LON0, delta_obs_points, eval_coords, load_obs, load_ref, to_km
from rossby_inr.rd import load_chelton
from rossby_inr.verifier import okubo_weiss

DEV = [123, 182, 243, 304]  # 2013-02-01, 04-01, 06-01, 08-01
TEST = [21, 52, 335]  # 2012-10-22 (challenge window), 2012-11-22, 2013-09-01
SPIN, DUR, TAIL = 21, 15, 6
GLIDER_NOISE = 0.01
# Corrected protocol (common feasible headings for every strategy, axis-aware grid spacing,
# daily-mean truth labelled at its noon centre, history-only velocity estimate). Records of the
# original exploratory protocol stay in results/phase3_glider.jsonl and are never appended to.
PROTOCOL = "feasible-v1-noon"
OUT = Path("results/phase3_glider_corrected.jsonl")
CACHE = Path("results/runs_glider") / PROTOCOL
# OI scorer settings and the envelope kappa come from the HYCOM MID tuning on the UTC clock
TUNED = "results/phase2_utc.jsonl"


class Episode:
    def __init__(
        self, D, ref, day, lon, lat, iters, seeds, scorer="oi", time_offset=0.5, tuned_from=TUNED
    ):
        self.D, self.iters, self.seeds, self.scorer = D, iters, seeds, scorer
        self.time_offset = time_offset
        self.lon, self.lat = lon, lat
        LON, LAT = np.meshgrid(lon, lat)
        self.gx, self.gy = to_km(LON, LAT)
        self.dx = float(np.diff(self.gx[100]).mean())
        self.dy = float(np.diff(self.gy[:, 0]).mean())
        int_days = np.arange(D, D + DUR, dtype=int)
        self.days = int_days.astype(float) + time_offset
        self.truth = ref[[int(np.flatnonzero(day.astype(int) == d_int)[0]) for d_int in int_days]]
        self.ref, self.refday = ref, day.astype(float) + time_offset
        self.xobs, self.yobs, _ = load_obs(D - SPIN, D + DUR + TAIL)
        past = self.xobs[:, 2] < D
        self.xobs_past, self.yobs_past = self.xobs[past], self.yobs[past]
        self.xobs_tracks = self.xobs[:, :3].copy()
        self.grid = eval_coords(lon, lat, self.days)
        consts = json.loads(Path("results/phase1_constants.json").read_text())
        self.rd = load_chelton("data/raw/rd/chelton_rd.txt").box_median(LAT0, LON0, 500.0)
        gxy = np.c_[self.gx.ravel(), self.gy.ravel()]
        dobs = delta_obs_points(self.xobs_tracks, gxy, self.days)
        urms = along_track_urms(
            self.xobs_past[:, 0],
            self.xobs_past[:, 1],
            np.floor(self.xobs_past[:, 2]),
            self.yobs_past,
            LAT0,
        )
        cal = [json.loads(r) for r in Path(tuned_from).read_text().splitlines()]
        oi = [r for r in cal if r.get("stage") == "tune" and r["method"] == "oi"]
        self.oi = min(oi, key=lambda r: r["nrmse"])
        cal = [r for r in cal if r.get("stage") == "calibrate" and r["method"] == "pgff"]
        kappa = min(cal, key=lambda r: r["nrmse"])["kappa"] if cal else 1.0
        ueff = float(np.hypot(urms, long_rossby_speed_km_day(LAT0, self.rd)))
        dt_obs = revisit_interval(self.xobs_tracks, gxy, self.days, dobs / 2)
        # pinned: every glider arm was developed with the envelope rule and its MID kappa
        self.sx, self.st = bandwidths(consts, self.rd, dobs, ueff, dt_obs, kappa, form="min")
        lx, lt = self.oi["Lx"], self.oi["Lt"]
        self.key = f"{self.sx:.3e}_{self.st:.3e}_{lx}_{lt}_{iters}_{seeds}_{PROTOCOL}"
        CACHE.mkdir(parents=True, exist_ok=True)
        fut = (self.xobs_tracks[:, 2] >= D) & (self.xobs_tracks[:, 2] < D + DUR)
        gap, _ = cKDTree(self.xobs_tracks[fut, :2]).query(np.c_[self.gx.ravel(), self.gy.ravel()])
        self.gap = gap.reshape(self.gx.shape)
        self.blind = self.gap > 2 * np.median(self.gap)

    def fit(self, x, y, coords):
        specs = [
            EncodingSpec("ff", sigma_x=self.sx, sigma_t=self.st, seed=s) for s in range(self.seeds)
        ]
        return fit_ensemble(specs, x, y, coords, FitConfig(iters=self.iters, lr=1e-3))

    def features(self):
        f = CACHE / f"features_D{self.D}_{self.key}.npz"
        if f.exists():
            d = np.load(f)
            return {k: d[k] for k in d.files} | {"rd": self.rd}
        coords = eval_coords(self.lon, self.lat, [float(self.D)])
        P = self.fit(self.xobs_past, self.yobs_past, coords).reshape(self.seeds, *self.gx.shape)
        eta, std = P.mean(0), P.std(0)
        gy_, gx_ = np.gradient(eta, self.dy, self.dx)
        ow = okubo_weiss(eta, self.dx, periodic=False, dy=self.dy)
        feats = {
            "eta": eta,
            "std": std,
            "grad": np.hypot(gx_, gy_),
            "ow": ow / ow.std(),
            "gap": self.gap,
        }
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, **feats)
        return feats | {"rd": self.rd}

    def glider_obs(self, paths, noise_rng):
        """Sample daily-mean truth along paths (bilinear, linear in time); never extrapolate."""
        pts = np.concatenate([np.c_[p[:, 0], p[:, 1], p[:, 2] + self.D] for p in paths])
        lon = LON0 + np.degrees(pts[:, 0] / (6371.0 * np.cos(np.radians(LAT0))))
        lat = LAT0 + np.degrees(pts[:, 1] / 6371.0)
        valid = (
            (pts[:, 2] >= self.refday[0])
            & (pts[:, 2] <= self.refday[-1])
            & (lat >= self.lat[0])
            & (lat <= self.lat[-1])
            & (lon >= self.lon[0])
            & (lon <= self.lon[-1])
        )
        pts, lon, lat = pts[valid], lon[valid], lat[valid]
        vals = np.empty(len(pts))
        for i, (lo, la, t) in enumerate(zip(lon, lat, pts[:, 2], strict=True)):
            k = int(np.searchsorted(self.refday, t, side="right") - 1)
            k = len(self.refday) - 2 if t == self.refday[-1] else k
            w = (t - self.refday[k]) / (self.refday[k + 1] - self.refday[k])
            a = RegularGridInterpolator((self.lat, self.lon), self.ref[k], bounds_error=True)(
                [[la, lo]]
            )[0]
            b = RegularGridInterpolator((self.lat, self.lon), self.ref[k + 1], bounds_error=True)(
                [[la, lo]]
            )[0]
            vals[i] = (1 - w) * a + w * b
        return pts, vals + GLIDER_NOISE * noise_rng.standard_normal(len(vals))

    def score(self, extra_x=None, extra_y=None, tag="base"):
        f = CACHE / f"pred_D{self.D}_{self.key}_{self.scorer}_{tag}.npy"
        if tag == "base" and f.exists():
            P = np.load(f)
        elif self.scorer == "oi":
            # deterministic analysis: a gain can only come from the information in the samples
            x, y = superobs(self.xobs, self.yobs)
            if extra_x is not None:
                x, y = np.r_[x, extra_x], np.r_[y, extra_y]
            t = self.oi
            P = gaussian_oi(x, y, self.grid, Lx=t["Lx"], Lt=t["Lt"], noise=0.05, device="cpu")
            P = P.reshape(1, *self.truth.shape)
            if tag == "base":
                np.save(f, P.astype(np.float32))
        else:
            x, y = self.xobs, self.yobs
            if extra_x is not None:
                x, y = np.r_[x, extra_x], np.r_[y, extra_y]
            P = self.fit(x, y, self.grid).reshape(self.seeds, *self.truth.shape)
            if tag == "base":
                np.save(f, P.astype(np.float32))
        err = P - self.truth[None]
        rm = np.sqrt((err**2).mean(axis=(1, 2, 3)))
        rb = np.sqrt((err[:, :, self.blind] ** 2).mean(axis=(1, 2)))
        return rm, rb


def run_policy(ep, name, fn, path_rng, noise_rng):
    feats = ep.features()
    reward, kw = fn(feats)
    budget = GliderBudget()
    if reward is None:
        reward = np.zeros_like(ep.gap)
    paths = plan(reward, ep.dx, budget, rng=path_rng, dy=ep.dy, **kw)
    gx0, gy0 = ep.gx[100, 0] - 0.5 * ep.dx, ep.gy[0, 100] - 0.5 * ep.dy
    paths = [np.c_[p[:, 0] + gx0, p[:, 1] + gy0, p[:, 2]] for p in paths]
    gxo, gyo = ep.glider_obs(paths, noise_rng)
    return paths, gxo, gyo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["baselines", "agent_only", "human_agent"])
    ap.add_argument("--version", default="v0")
    ap.add_argument("--episodes", default="dev", choices=["dev", "test"])
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=4)  # 4-member planning ensemble
    ap.add_argument("--random-reps", type=int, default=10)
    ap.add_argument("--scorer", default="oi", choices=["oi", "inr"])
    ap.add_argument("--tuned-from", default=TUNED)
    a = ap.parse_args()
    ref, day, lon, lat = load_ref()
    eps = DEV if a.episodes == "dev" else TEST
    if a.arm == "baselines":
        pols = dict(policies.BASELINES)
    else:
        table = policies.AGENT_ONLY if a.arm == "agent_only" else policies.HUMAN_AGENT
        pols = {f"{a.arm}:{a.version}": table[a.version]}
    fh = open(OUT, "a")
    for D in eps:
        t0 = time.time()
        ep = Episode(D, ref, day, lon, lat, a.iters, a.seeds, a.scorer, tuned_from=a.tuned_from)
        base_m, base_b = ep.score()
        for name, fn in pols.items():
            reps = a.random_reps if name == "Random" else 1
            for r in range(reps):
                path_rng = np.random.default_rng(1000 * D + r)
                noise_rng = np.random.default_rng(200000 + 1000 * D + r)
                paths, gx, gy = run_policy(ep, name, fn, path_rng, noise_rng)
                m, b = ep.score(gx, gy, tag=f"{name}_{r}")
                rec = {
                    "episode": int(D),
                    "split": a.episodes,
                    "policy": name,
                    "rep": r,
                    "rmse_gain_pct": float(100 * np.mean(1 - m / base_m)),
                    "blind_rmse_gain_pct": float(100 * np.mean(1 - b / base_b)),
                    "base_rmse": float(base_m.mean()),
                    "n_glider_obs": int(len(gy)),
                    "sigma_x": ep.sx,
                    "sigma_t": ep.st,
                    "scorer": a.scorer,
                    "protocol": PROTOCOL,
                    "tuned_from": a.tuned_from,
                    "path_seed": 1000 * D + r,
                    "wall_s": time.time() - t0,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(json.dumps(rec), flush=True)
                np.save(
                    CACHE / f"paths_D{D}_{name.replace(':', '_')}_{r}.npy",
                    np.asarray(paths, dtype=object),
                    allow_pickle=True,
                )
    fh.close()


if __name__ == "__main__":
    main()
