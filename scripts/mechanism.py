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


def _transfer_record(region):
    for line in (RES / "phase2.jsonl").read_text().splitlines():
        r = json.loads(line)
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
    # ---- temporal: revisit-capped vs dispersion-only sigma_t at 54N
    reg = "HIGH_54N"
    ssh, xc, m = load(reg)
    x, y, masks = observe(ssh, m)
    ph = _transfer_record(reg)["physics_kappa"]
    grid = eval_grid(len(xc), m["dx_km"], ssh.shape[0])
    preds = {}
    for tag, st in (("cap", ph["sigma_t"]), ("disp", ph["sigma_t_dispersion_only"])):
        p = run_inr("ff", ph["sigma_x"], st, x, y, grid, [0, 1, 2], 3000).mean(0)
        preds[tag] = p.reshape(ssh.shape)
    tr = ssh[EVAL]
    # temporal distance from each (day, node) to the nearest observation within Delta_obs / 2
    r = ph["delta_obs_km"] / 2
    seen = np.array([distance_to_obs(mk, m["dx_km"]) <= r for mk in masks])  # (nt, n, n)
    days = np.arange(len(masks))
    tgap = np.full(ssh.shape, np.inf)
    for t in days:
        tgap = np.minimum(tgap, np.where(seen[t][None], np.abs(days - t)[:, None, None], np.inf))
    tg = tgap[EVAL]
    bins = np.arange(0, 9)
    for tag in preds:
        e = preds[tag][EVAL] - tr
        out[f"t_rmse_{tag}"] = np.array(
            [np.sqrt(np.mean(e[tg == b] ** 2)) if np.any(tg == b) else np.nan for b in bins]
        )
        out[f"t_nrmse_{tag}"] = float(np.sqrt(np.mean(e**2)) / tr.std())
    out["t_bins"] = bins
    out["t_frac"] = np.array([np.mean(tg == b) for b in bins])
    # Hovmoeller diagrams along the central row of the box (no node selection)
    j = len(xc) // 2
    out |= {"hov_truth": ssh[EVAL, j], "hov_cap": preds["cap"][EVAL, j]}
    out |= {"hov_disp": preds["disp"][EVAL, j], "hov_seen": np.asarray(masks)[EVAL, j]}
    out |= {"hov_x": xc, "hov_t0": EVAL.start}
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
            fontsize=6.5,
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
            x0 * 1.06, pt[ok].min() * 2, lab, fontsize=6.5, color=P.MUTED, rotation=90, va="bottom"
        )
    ax.invert_xaxis()
    ax.set(
        xlabel=P.tr("wavelength (km)", "波长 (km)"),
        ylabel="PSD",
        title=P.tr("(e) spectra; ", "(e) 功率谱；") + "$\\blacktriangledown$ $1/\\sigma$",
    )
    ax.set_ylim(top=pt[ok].max() * 6)
    ax.legend(frameon=False, fontsize=6, loc="lower left", handlelength=1.2)
    # ---- temporal mechanism: Hovmoeller diagrams along the central row of the 54N box
    x, t0 = c["hov_x"], int(c["hov_t0"])
    tr = c["hov_truth"]
    days = t0 + np.arange(tr.shape[0])
    ext = [x[0], x[-1], days[0], days[-1]]
    vh = np.percentile(np.abs(tr - tr.mean()), 99)
    hov = [
        (tr, P.tr("(f) truth", "(f) 真值")),
        (c["hov_disp"], P.tr("(g) dispersion-only $\\sigma_t$", "(g) 仅频散 $\\sigma_t$")),
        (c["hov_cap"], P.tr("(h) revisit-capped $\\sigma_t$", "(h) 重访上限 $\\sigma_t$")),
    ]
    tt, xx = np.nonzero(c["hov_seen"])
    for k, (a, title) in enumerate(hov):
        ax = fig.add_subplot(bot[0, k])
        ax.imshow(
            a - tr.mean(),
            origin="lower",
            aspect="auto",
            extent=ext,
            cmap=P.DIVERGING,
            vmin=-vh,
            vmax=vh,
            interpolation="bilinear",
        )
        ax.scatter(x[xx], days[tt], s=1.2, color=P.INK, lw=0, rasterized=True)
        ax.set_title(title, fontsize=7.5)
        ax.set_xticks([-400, 0, 400])
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel("$x$ (km)")
        if k == 0:
            ax.set_ylabel(P.tr("day (2015)", "2015 年积日"))
        else:
            ax.set_yticklabels([])
        for sp, col in ((1, DISP), (2, CAP)):
            if k == sp:
                for s_ in ax.spines.values():
                    s_.set_edgecolor(col)
                    s_.set_linewidth(1.4)
    ax = fig.add_subplot(bot[0, 5])
    b = c["t_bins"]
    for tag, col, lab in (
        ("disp", DISP, P.tr("dispersion only", "仅频散")),
        ("cap", CAP, P.tr("revisit-capped", "重访上限")),
    ):
        ax.plot(
            b,
            100 * c[f"t_rmse_{tag}"],
            "o-",
            color=col,
            lw=1.4,
            ms=3.5,
            label=f"{lab}: NRMSE {float(c[f't_nrmse_{tag}']):.2f}",
        )
    ax.set(
        xlabel=P.tr("days to nearest overpass", "距最近过境的天数"),
        ylabel="RMSE (cm)",
        title=P.tr("(i) error vs time to the nearest overpass", "(i) 误差随距最近过境时间的变化"),
    )
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    P.save(fig, "fig_mechanism")


def fig_policy(D_dev=123, D_test=21):
    from rossby_inr.natl60 import LAT0, LON0
    from rossby_inr.policies import AGENT_ONLY, HUMAN_AGENT, _pos
    from rossby_inr.rd import load_chelton

    rd = load_chelton("data/raw/rd/chelton_rd.txt").box_median(LAT0, LON0, 500.0)
    P.setup()
    rows = [json.loads(x) for x in (RES / "phase3_glider.jsonl").read_text().splitlines()]

    def gain(pol, split="dev"):
        g = [r["blind_rmse_gain_pct"] for r in rows if r["policy"] == pol and r["split"] == split]
        return np.mean(g) if g else np.nan

    def feats(D):
        return np.load(sorted((RES / "runs_glider").glob(f"features_D{D}_*_4.npz"))[-1])

    def paths(D, pol):
        p = RES / "runs_glider" / f"paths_D{D}_{pol}_0.npy"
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
    f = feats(D_test)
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
    draw_paths(ax, paths(D_test, "human_agent_v2"), P.METHOD_COLORS["Human+Agent"])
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
            " (human+agent v2); greedy look-ahead planner, gliders $\\geq 2R_d$ apart, "
            "0.3 m s$^{-1}$, 15 days; gain = blind-zone RMSE reduction of the OI analysis",
            "（人类 + 智能体 v2）；贪心前瞻规划，glider 间距 $\\geq 2R_d$，"
            "0.3 m s$^{-1}$，15 天；增益 = OI 分析在盲区的 RMSE 降幅",
        ),
        ha="center",
        fontsize=6.8,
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
        P.tr("dev.\\ blind-zone gain\n", "开发集盲区增益\n")
        + P.tr("Random", "随机")
        + f" {gain('Random'):+.1f}\\%\n"
        + P.tr("Max-grad.", "最大梯度")
        + f" {gain('Max-gradient'):+.1f}\\%\n\n"
        + P.tr("held-out test\n", "held-out 测试集\n")
        + P.tr("H+A", "人机")
        + f" v2 {gain('human_agent:v2', 'test'):+.1f}\\%\n"
        + P.tr("Agent", "智能体")
        + f" v2 {gain('agent_only:v2', 'test'):+.1f}\\%"
    )
    ax.text(
        0.02,
        0.5,
        txt,
        transform=ax.transAxes,
        va="center",
        fontsize=6.8,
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
