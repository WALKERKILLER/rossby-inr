"""Mechanism figures: bandwidth as a spectral filter (fig_mechanism) and the anatomy of a glider
policy (fig_policy).

``compute`` runs two small controlled experiments and caches the results in
results/mechanism.npz:
  * spatial: one QG window (Rd = 15 km, tracks 50 km apart) fitted with sigma*/4, sigma*, 4 sigma*,
    where sigma* = C / sqrt(Rd * Delta_obs) is the frozen Phase-1 law;
  * temporal: the 54N HYCOM box fitted with PG-FF-kappa (revisit-capped sigma_t) and with the
    dispersion-only sigma_t, everything else identical (3 seeds, 3000 iterations, as Phase 2).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rossby_inr import plotting as P
from rossby_inr.inr import EncodingSpec, FitConfig, fit_ensemble
from rossby_inr.sampling import distance_to_obs, grid_coords, track_mask
from rossby_inr.verifier import isotropic_psd

sys.path.insert(0, "scripts")
from phase2_transfer import EVAL, eval_grid, load, observe, run_inr  # noqa: E402

RES = Path("results")
CACHE = RES / "mechanism.npz"
WIN, RD, SPACING = 256, 15, 50.0
LABELS = ["$\\sigma^\\ast/4$", "$\\sigma^\\ast$", "$4\\sigma^\\ast$"]
SIG_COLORS = ["#9ECAE1", "#2171B5", "#08306B"]  # sequential: bandwidth is a magnitude
CAP, DISP = P.METHOD_COLORS["PG-FF-$\\kappa$"], P.TOL_BRIGHT[3]


def _rows():
    return [json.loads(x) for x in (RES / "phase2_utc.jsonl").read_text().splitlines()]


def _tuned(method):
    rows = [r for r in _rows() if r.get("stage") == "tune" and r["method"] == method]
    return min(rows, key=lambda r: r["nrmse"])


def _transfer_record(region):
    for r in _rows():
        if (
            r.get("stage") == "transfer"
            and r["region"] == region
            and r["method"].startswith("PG-FF-kappa")
        ):
            return r
    raise KeyError(region)


def compute():
    out = {}
    # ---- spatial: sigma below / at / above the law on one QG window
    d = np.load(f"data/processed/qg_L_rd{RD}.npz")
    meta = json.loads(str(d["meta"]))
    dx = meta["dx_km"]
    f = d["ssh"][0, :WIN, :WIN]
    f = (f - f.mean()) / f.std()
    rng = np.random.default_rng(7)
    mask = track_mask((WIN, WIN), dx, spacing=SPACING, angle_deg=60.0, offset=rng.uniform(0, 50))
    dobs = 2.0 * float(distance_to_obs(mask, dx).mean())
    C = json.loads((RES / "phase1_constants.json").read_text())["C"]
    s_star = C / np.sqrt(RD * dobs)
    sig = np.array([s_star / 4, s_star, 4 * s_star])
    xy = grid_coords(WIN, WIN, dx).reshape(-1, 2)
    specs = [EncodingSpec("ff", sigma_x=float(s), seed=0) for s in sig]
    pred = fit_ensemble(specs, xy[mask.ravel()], f.ravel()[mask.ravel()], xy, FitConfig(iters=1000))
    out |= {"qg_truth": f, "qg_mask": mask, "qg_pred": pred.reshape(3, WIN, WIN), "qg_sig": sig}
    out |= {"qg_dx": dx, "qg_dobs": dobs, "qg_rd": RD}
    # ---- temporal: four sigma_t choices at 54N on the UTC clock (3 seeds each, as Phase 2)
    reg = "HIGH_54N"
    ssh, frame_t, m = load(reg)
    x, y, masks, slot_t, frame_t = observe(ssh, frame_t, m, "utc")
    dxh, n = m["dx_km"], ssh.shape[1]
    ph = _transfer_record(reg)["physics_kappa"]
    ff = _tuned("ff")
    mid = _transfer_record("MID_37N")["physics_kappa"]
    grid = eval_grid(n, dxh, frame_t)
    arms = {
        "cap": (ph["sigma_x"], ph["sigma_t"]),
        "midst": (ph["sigma_x"], mid["sigma_t"]),
        "disp": (ph["sigma_x"], ph["sigma_t_dispersion_only"]),
        "ff": (ff["sigma_x"], ff["sigma_t"]),
    }
    preds = {
        tag: run_inr("ff", sx, st, x, y, grid, [0, 1, 2], 3000).mean(0).reshape(ssh.shape)
        for tag, (sx, st) in arms.items()
    }
    tr = ssh[EVAL]
    ft = frame_t[EVAL]
    # time from each scored (frame, node) to the nearest overpass within Delta_obs / 2
    r = ph["delta_obs_km"] / 2
    seen = np.array([distance_to_obs(mk, dxh) <= r for mk in masks])  # (slots, n, n)
    tg = np.full(tr.shape, np.inf)
    for q, sq in zip(slot_t, seen, strict=True):
        tg = np.minimum(tg, np.where(sq[None], np.abs(ft - q)[:, None, None], np.inf))
    never = ~seen.any(0)
    # bins: [b, b+1) days for b = 0..7, then >= 8 days, then nodes never observed
    lag = np.where(never[None], 9, np.minimum(np.floor(tg), 8)).astype(int)
    bins = np.arange(10)
    for tag in preds:
        e = preds[tag][EVAL] - tr
        out[f"t_rmse_{tag}"] = np.array(
            [np.sqrt(np.mean(e[lag == b] ** 2)) if np.any(lag == b) else np.nan for b in bins]
        )
        out[f"t_rmse_pooled_{tag}"] = float(np.sqrt(np.mean(e[(lag >= 1) & (lag < 8)] ** 2)))
        out[f"t_nrmse_{tag}"] = float(np.sqrt(np.mean(e**2)) / tr.std())
    out["t_bins"] = bins
    out["t_frac"] = np.array([np.mean(lag == b) for b in bins])
    out["t_arms_sigma"] = np.array([arms[k] for k in ("cap", "midst", "disp", "ff")])
    # Hovmoeller diagrams along the central row of the box (no node selection)
    j = n // 2
    xc = (np.arange(n) + 0.5) * dxh
    row = (np.abs(x[:, 1] - xc[j]) < 1e-6) & (x[:, 2] >= ft[0]) & (x[:, 2] <= ft[-1])
    out |= {"hov_truth": tr[:, j], "hov_cap": preds["cap"][EVAL, j]}
    out |= {"hov_disp": preds["disp"][EVAL, j], "hov_t": ft, "hov_x": xc - n * dxh / 2}
    out |= {"hov_obs": np.c_[x[row, 0] - n * dxh / 2, x[row, 2]], "hov_t0_utc": m["t0_utc"]}
    out |= {"t_st": [ph["sigma_t"], ph["sigma_t_dispersion_only"]], "t_dt_obs": ph["dt_obs_day"]}
    np.savez_compressed(CACHE, **out)
    print({k: np.round(v, 3) for k, v in out.items() if k.startswith("t_")})


def _map(ax, a, v, title=None):
    ax.imshow(a, origin="lower", cmap=P.DIVERGING, vmin=-v, vmax=v, interpolation="bilinear")
    ax.set(xticks=[], yticks=[])
    if title:
        ax.set_title(title, pad=3)


def fig_mechanism():
    c = np.load(CACHE)
    P.setup()
    fig = plt.figure(figsize=(P.COL2, 4.25))
    top = fig.add_gridspec(
        1,
        6,
        width_ratios=[1, 1, 1, 1, 0.3, 1.5],
        wspace=0.1,
        left=0.035,
        right=0.985,
        top=0.94,
        bottom=0.6,
    )
    bot = fig.add_gridspec(
        1,
        6,
        width_ratios=[1, 1, 1, 0.12, 0.3, 1.6],
        wspace=0.1,
        left=0.06,
        right=0.985,
        top=0.47,
        bottom=0.09,
    )
    f, mask, pred, sig = c["qg_truth"], c["qg_mask"], c["qg_pred"], c["qg_sig"]
    dx, dobs, rd = float(c["qg_dx"]), float(c["qg_dobs"]), float(c["qg_rd"])
    v = np.percentile(np.abs(f), 99)
    ax = fig.add_subplot(top[0, 0])
    _map(ax, f, v, P.tr("(a) truth + tracks", "(a) 真值 + 轨道"))
    yy, xx = np.nonzero(mask)
    ax.scatter(xx, yy, s=0.15, color=P.INK, lw=0, alpha=0.6, rasterized=True)
    for k in range(3):
        ax = fig.add_subplot(top[0, k + 1])
        nr = np.sqrt(np.mean((pred[k] - f) ** 2)) / f.std()
        _map(ax, pred[k], v, f"({'bcd'[k]}) {LABELS[k]}")
        ax.text(
            0.03,
            0.04,
            f"NRMSE {nr:.2f}",
            transform=ax.transAxes,
            fontsize=7,
            color=P.INK,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2),
        )
        for sp in ax.spines.values():
            sp.set_edgecolor(SIG_COLORS[k])
            sp.set_linewidth(1.8 if k == 1 else 1.0)
    ax = fig.add_subplot(top[0, 5])
    k, pt = isotropic_psd(f, dx, periodic=False)
    lam = 2 * np.pi / k
    ok = lam < WIN * dx / 1.5
    ax.loglog(lam[ok], pt[ok], color=P.INK, lw=1.6, label=P.tr("truth", "真值"))
    for j in range(3):
        _, pp = isotropic_psd(pred[j], dx, periodic=False)
        ax.loglog(lam[ok], pp[ok], color=SIG_COLORS[j], lw=1.6 if j == 1 else 1.1, label=LABELS[j])
        ax.plot(1 / sig[j], pt[ok].max() * 3, "v", ms=4, color=SIG_COLORS[j], clip_on=False)
    for x0, lab in ((2 * np.pi * rd, "$2\\pi R_d$"), (dobs, "$\\Delta_{obs}$")):
        ax.axvline(x0, color=P.MUTED, lw=0.7, ls=":")
        ax.text(
            x0 * 1.06, pt[ok].min() * 2, lab, fontsize=7, color=P.MUTED, rotation=90, va="bottom"
        )
    ax.invert_xaxis()
    ax.set(
        xlabel=P.tr("wavelength (km)", "波长 (km)"),
        ylabel="PSD",
        title=P.tr("(e) spectra; ", "(e) 功率谱；") + "$\\blacktriangledown$ $1/\\sigma$",
    )
    ax.set_ylim(top=pt[ok].max() * 6)
    ax.legend(frameon=False, fontsize=7, loc="lower left", handlelength=1.2)
    # ---- temporal mechanism: Hovmoeller diagrams along the central row of the 54N box
    x, days, tr = c["hov_x"], c["hov_t"], c["hov_truth"]
    vh = np.percentile(np.abs(tr - tr.mean()), 99)
    hov = [
        (tr, P.tr("(f) truth", "(f) 真值")),
        (c["hov_disp"], P.tr("(g) dispersion-only $\\sigma_t$", "(g) 仅频散 $\\sigma_t$")),
        (c["hov_cap"], P.tr("(h) revisit-capped $\\sigma_t$", "(h) 重访上限 $\\sigma_t$")),
    ]
    obs = c["hov_obs"]
    for k, (a, title) in enumerate(hov):
        ax = fig.add_subplot(bot[0, k])
        ax.pcolormesh(
            x,
            days,
            a - tr.mean(),
            cmap=P.DIVERGING,
            vmin=-vh,
            vmax=vh,
            shading="nearest",
            rasterized=True,
        )
        ax.scatter(obs[:, 0], obs[:, 1], s=1.2, color=P.INK, lw=0, rasterized=True)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([-400, 0, 400])
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("$x$ (km)")
        if k == 0:
            ax.set_ylabel(P.tr("days since 1 Jan 2015, 12 UTC", "自 2015-01-01 12 UTC 起的天数"))
        else:
            ax.set_yticklabels([])
        for sp, col in ((1, DISP), (2, CAP)):
            if k == sp:
                for s_ in ax.spines.values():
                    s_.set_edgecolor(col)
                    s_.set_linewidth(1.4)
    ax = fig.add_subplot(bot[0, 5])
    b = c["t_bins"]
    arms = (
        ("cap", CAP, "o-", P.tr("revisit-capped", "重访上限")),
        (
            "midst",
            P.TOL_BRIGHT[2],
            "s--",
            P.tr("$\\sigma_t$ of 37°N rule", "37°N 规则的 $\\sigma_t$"),
        ),
        ("disp", DISP, "^-", P.tr("dispersion only", "仅频散")),
        ("ff", P.MUTED, "d:", P.tr("FF tuned at 37°N", "37°N 调参 FF")),
    )
    for tag, col, sty, lab in arms:
        ax.plot(
            b,
            100 * c[f"t_rmse_{tag}"],
            sty,
            color=col,
            lw=1.2,
            ms=3,
            label=f"{lab}: NRMSE {float(c[f't_nrmse_{tag}']):.3f}",
        )
    frac = 100 * c["t_frac"]
    ax.set_xticks(b, [*map(str, b[:8]), "$\\geq$8", P.tr("none", "无")])
    for bb, fr in zip(b, frac, strict=True):
        ax.text(
            bb,
            0.02,
            f"{fr:.0f}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            fontsize=7,
            color=P.MUTED,
        )
    ax.set(
        xlabel=P.tr(
            "days to nearest overpass (grey: \\% of scored nodes)",
            "距最近过境的天数（灰字：节点占比 \\%）",
        ),
        ylabel="RMSE (cm)",
        title=P.tr("(i) error vs time to the nearest overpass", "(i) 误差随距最近过境时间的变化"),
    )
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.75 * (hi - lo))  # room for the legend above the data
    ax.legend(frameon=False, fontsize=7, loc="upper left", handlelength=1.6)
    P.save(fig, "fig_mechanism")


def fig_policy(D_dev=123, D_test=21):
    from rossby_inr.natl60 import LAT0, LON0
    from rossby_inr.policies import AGENT_ONLY, HUMAN_AGENT, _pos
    from rossby_inr.rd import load_chelton

    rd = load_chelton("data/raw/rd/chelton_rd.txt").box_median(LAT0, LON0, 500.0)
    P.setup()
    # development rounds: archived protocol (as developed); test panels: corrected protocol
    arch = [json.loads(x) for x in (RES / "phase3_glider.jsonl").read_text().splitlines()]
    corr = [json.loads(x) for x in (RES / "phase3_glider_corrected.jsonl").read_text().splitlines()]
    gl = RES / "runs_glider" / "feasible-v1-noon"

    def gain(pol, split="dev", rows=arch):
        g = [r["blind_rmse_gain_pct"] for r in rows if r["policy"] == pol and r["split"] == split]
        return np.mean(g) if g else np.nan

    def feats(D, d=RES / "runs_glider", pat="*_4.npz"):
        return np.load(sorted(d.glob(f"features_D{D}_{pat}"))[-1])

    def paths(D, pol, d=RES / "runs_glider"):
        p = d / f"paths_D{D}_{pol}_0.npy"
        return [np.asarray(q, float) for q in np.load(p, allow_pickle=True)] if p.exists() else []

    def draw_paths(ax, ps, col):
        for p in ps:
            px, py = p[:, 0] / 4.38 + 100, p[:, 1] / 5.56 + 100
            ax.plot(px, py, color="white", lw=2.6, solid_capstyle="round")
            ax.plot(px, py, color=col, lw=1.4, solid_capstyle="round")
            ax.plot(px[0], py[0], "o", ms=3, color=P.INK)

    fig = plt.figure(figsize=(P.COL2, 3.15))
    gs = fig.add_gridspec(
        2, 6, wspace=0.3, hspace=0.42, left=0.02, right=0.98, top=0.92, bottom=0.05
    )
    f = feats(D_test, gl, "*.npz")
    blind = f["gap"] > 2 * np.median(f["gap"])
    e = f["eta"] - f["eta"].mean()
    v = np.percentile(np.abs(e), 99)
    R, _ = HUMAN_AGENT["v2"](dict(f) | {"rd": rd})
    panels = [
        (
            e,
            P.tr("(a) $\\hat\\eta$ (4-member mean)", "(a) $\\hat\\eta$（4 成员均值）"),
            dict(cmap=P.DIVERGING, vmin=-v, vmax=v),
        ),
        (_pos(f["grad"]), "(b) $|\\nabla\\hat\\eta|$", dict(cmap="Blues", vmin=0, vmax=1)),
        (
            _pos(np.maximum(f["ow"], 0)),
            P.tr("(c) $W^+$ (strain)", "(c) $W^+$（应变）"),
            dict(cmap="Reds", vmin=0, vmax=1),
        ),
        (R, P.tr("(d) reward $R$", "(d) 奖励 $R$"), dict(cmap="magma")),
    ]
    axs = []
    for k, (a_, title, kw) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(a_, origin="lower", interpolation="bilinear", **kw)
        ax.set(xticks=[], yticks=[])
        ax.set_title(title, fontsize=7)
        axs.append(ax)
    ax = fig.add_subplot(gs[0, 4])
    ax.imshow(R, cmap="magma", alpha=0.55, origin="lower", interpolation="bilinear")
    draw_paths(ax, paths(D_test, "human_agent_v2", gl), P.METHOD_COLORS["Human+Agent"])
    ax.set(xticks=[], yticks=[], xlim=(0, 199), ylim=(0, 199))
    ax.set_title(P.tr("(e) planned paths", "(e) 规划路径"), fontsize=7)
    axs.append(ax)
    ax = fig.add_subplot(gs[0, 5])
    ax.imshow(f["gap"], origin="lower", cmap="Greys", interpolation="bilinear")
    ax.imshow(
        np.ma.masked_where(~blind, np.ones_like(f["gap"])),
        origin="lower",
        cmap="Reds",
        vmin=0,
        vmax=2.5,
        alpha=0.55,
    )
    ax.set(xticks=[], yticks=[])
    ax.set_title(P.tr("(f) scoring: blind zone", "(f) 评分：盲区"), fontsize=7)
    for a0, a1, op in zip(
        axs[:4], axs[1:5], ["$\\nabla$", "$\\times$", "$=$", "$\\rightarrow$"], strict=True
    ):
        p0, p1 = a0.get_position(), a1.get_position()
        fig.text(
            (p0.x1 + p1.x0) / 2,
            p0.y0 + p0.height / 2,
            op,
            ha="center",
            va="center",
            fontsize=10,
            color=P.INK,
        )
    fig.text(
        0.5,
        0.515,
        "$R=\\mathrm{pos}(|\\nabla\\hat\\eta|)\\,\\big(1+\\mathrm{pos}(W^+)\\big)$"
        + P.tr(
            " (human+agent v2); greedy look-ahead planner, soft reward suppression on scale $2R_d$"
            " (no hard spacing), turns $\\leq 45^\\circ$, 0.3 m s$^{-1}$, 15 days;"
            " gain = blind-zone RMSE reduction of the OI analysis",
            "（人机 v2）；贪心前瞻规划，奖励按尺度 $2R_d$ 软抑制（非硬间距），"
            "转角 $\\leq 45^\\circ$，0.3 m s$^{-1}$，15 天；增益 = OI 分析在盲区的 RMSE 降幅",
        ),
        ha="center",
        fontsize=7,
        color=P.MUTED,
    )
    # ---- evolution across rounds on a development episode
    fd = dict(feats(D_dev)) | {"rd": rd}
    arms = [
        ("human_agent", "v0", HUMAN_AGENT),
        ("human_agent", "v1", HUMAN_AGENT),
        ("human_agent", "v2", HUMAN_AGENT),
        ("agent_only", "v1", AGENT_ONLY),
        ("agent_only", "v2", AGENT_ONLY),
    ]
    for k, (arm, ver, table) in enumerate(arms):
        ax = fig.add_subplot(gs[1, k])
        R, _ = table[ver](fd)
        ax.imshow(R, cmap="magma", alpha=0.6, origin="lower", interpolation="bilinear")
        col = P.METHOD_COLORS["Human+Agent" if arm == "human_agent" else "Agent only"]
        draw_paths(ax, paths(D_dev, f"{arm}_{ver}"), col)
        name = P.tr("H+A", "人机") if arm == "human_agent" else P.tr("Agent", "智能体")
        pol = f"{arm}:{ver}"
        ax.set(xticks=[], yticks=[], xlim=(0, 199), ylim=(0, 199))
        ax.set_title(f"({'ghijk'[k]}) {name} {ver}: {gain(pol):+.1f}\\%", fontsize=7)
    ax = fig.add_subplot(gs[1, 5])
    ax.set_axis_off()
    txt = (
        P.tr("dev.\\ gain (archived)\n", "开发集增益（存档协议）\n")
        + P.tr("Random", "随机")
        + f" {gain('Random'):+.1f}\\%\n"
        + P.tr("Max-grad.", "最大梯度")
        + f" {gain('Max-gradient'):+.1f}\\%\n\n"
        + P.tr("test (corrected)\n", "测试时段（修正协议）\n")
        + P.tr("Random", "随机")
        + f" {gain('Random', 'test', corr):+.1f}\\%\n"
        + P.tr("H+A", "人机")
        + f" v2 {gain('human_agent:v2', 'test', corr):+.1f}\\%\n"
        + P.tr("Agent", "智能体")
        + f" v2 {gain('agent_only:v2', 'test', corr):+.1f}\\%"
    )
    ax.text(
        0.02,
        0.5,
        txt,
        transform=ax.transAxes,
        va="center",
        fontsize=7,
        color=P.INK,
        linespacing=1.35,
    )
    P.save(fig, "fig_policy")


if __name__ == "__main__":
    what = sys.argv[1:] or ["mechanism", "policy"]
    if "compute" in what or ("mechanism" in what and not CACHE.exists()):
        compute()
    if "mechanism" in what:
        fig_mechanism()
    if "policy" in what:
        fig_policy()
