"""Phase-2 figures (transfer maps + NSR spectra, ablation matrix, cross-task ranking) and the
HYCOM table, all from the UTC-clock rerun in results/phase2_utc.jsonl."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rossby_inr import plotting as P
from rossby_inr.verifier import isotropic_psd, laplacian

sys.path.insert(0, "scripts")
from phase2_transfer import EVAL, REGIONS, load, near_mask, observe  # noqa: E402

RUNS = Path("results/runs")
P2 = Path("results/phase2_utc.jsonl")
NAMES = {
    "LOW_16N": P.tr("16$^\\circ$N Pacific", "16$^\\circ$N 太平洋"),
    "MID_37N": P.tr("37$^\\circ$N Gulf Stream", "37$^\\circ$N 湾流"),
    "HIGH_54N": P.tr("54$^\\circ$N Iceland Basin", "54$^\\circ$N 冰岛海盆"),
}
TABLES = Path("paper-zh/tables" if P.ZH else "paper/tables")
METHODS = [
    ("oi", "OI", "OI (tuned@MID)"),
    ("ff", "FF", "FF (tuned@MID)"),
    ("siren", "SIREN", "SIREN (tuned@MID)"),
    ("pgff", "PG-FF", "PG-FF (ours)"),
    ("pgffk", "PG-FF-$\\kappa$", "PG-FF-kappa (calibrated@MID)"),
]
BEST = "pgffk"  # shown in the maps; ablations perturb this calibrated rule


def records(stage):
    out = []
    for line in P2.read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") == stage:
            out.append(r)
    return out


def oracle_records():
    """Region-specific grid-search reference (scripts/phase2_transfer.py --stage oracle)."""
    return records("oracle")


def figure2(day=20):
    P.setup()
    fig = plt.figure(figsize=(P.COL2, 4.5))
    gs = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 1, 1.25], wspace=0.08, hspace=0.12)
    for i, reg in enumerate(REGIONS):
        ssh, frame_t, meta = load(reg)
        _, _, masks, slot_t, frame_t = observe(ssh, frame_t, meta, "utc")
        xc = np.arange(ssh.shape[1])
        tr = ssh[EVAL][day]
        pr = {k: np.load(RUNS / f"phase2_{reg}_{k}.npy")[day] for k, _, _ in METHODS}
        dx = meta["dx_km"]
        vmax = np.percentile(np.abs(tr - tr.mean()), 99)
        ext = [0, len(xc) * dx, 0, len(xc) * dx]
        win = near_mask(masks, slot_t, frame_t[EVAL][day])  # tracks within +-5 days
        zt = laplacian(tr, dx, periodic=False)
        zmax = np.percentile(np.abs(zt), 99)
        panels = [
            (tr - tr.mean(), P.tr("Truth $\\eta$", "真值 $\\eta$"), P.DIVERGING, vmax),
            (
                pr["ff"] - tr.mean(),
                P.tr("FF (tuned at 37$^\\circ$N)", "FF（37$^\\circ$N 调参）"),
                P.DIVERGING,
                vmax,
            ),
            (pr[BEST] - tr.mean(), "PG-FF-$\\kappa$", P.DIVERGING, vmax),
            (zt, P.tr("Truth $\\nabla^2\\eta$", "真值 $\\nabla^2\\eta$"), P.DIVERGING, zmax),
            (
                laplacian(pr[BEST], dx, periodic=False),
                "PG-FF-$\\kappa$ $\\nabla^2\\eta$",
                P.DIVERGING,
                zmax,
            ),
        ]
        for j, (f, title, cmap, vm) in enumerate(panels):
            ax = fig.add_subplot(gs[i, j])
            ax.imshow(f, origin="lower", cmap=cmap, vmin=-vm, vmax=vm, extent=ext)
            if j == 0:
                yy, xx = np.nonzero(win)
                ax.scatter(
                    (xx + 0.5) * dx,
                    (yy + 0.5) * dx,
                    s=0.05,
                    c=P.INK,
                    lw=0,
                    alpha=0.5,
                    rasterized=P.ZH,  # too many points for the XeLaTeX (pgf) path
                )
                ax.set_ylabel(NAMES[reg] + "\n$y$ (km)")
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(title)
            ax.set_xticks([0, 400, 800])
            ax.set_yticks([0, 400, 800])
            if j:
                ax.set_yticklabels([])
            if i < 2:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("$x$ (km)")
            ax.tick_params(length=2)
        ax = fig.add_subplot(gs[i, 5])
        truth = ssh[EVAL]
        for key, lab, _ in METHODS:
            pred = np.load(RUNS / f"phase2_{reg}_{key}.npy")
            pt = pe = 0
            for t in range(truth.shape[0]):
                k, a = isotropic_psd(truth[t], dx, periodic=False)
                pt = pt + a
                pe = pe + isotropic_psd(pred[t] - truth[t], dx, periodic=False)[1]
            ax.plot(2 * np.pi / k, pe / pt, color=P.METHOD_COLORS[lab], label=lab)
        ax.axhline(0.5, color=P.MUTED, lw=0.6, ls="--")
        ax.axvline(meta["rd_chelton_km"] * 2 * np.pi, color=P.MUTED, lw=0.6, ls=":")
        ax.set(xscale="log", yscale="log", ylim=(1e-2, 3))
        ax.set_box_aspect(1)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_ylabel("NSR")
        if i == 0:
            ax.set_title("NSR$(\\lambda)$")
            ax.legend(frameon=False, loc="lower left", fontsize=7)
        if i == 2:
            ax.set_xlabel(P.tr("wavelength (km)", "波长 (km)"))
        else:
            ax.set_xticklabels([])
    P.save(fig, "fig2_transfer")


def table_transfer():
    rows = records("transfer")
    meth = METHODS + [
        ("pgffg", "PG-FF-geo", "PG-FF-geo (ours)"),
        ("pgffa", "PG-FF-geo-$\\kappa$", "PG-FF-geo-kappa (calibrated@MID)"),
    ]
    oracle = {r["region"]: r for r in oracle_records()}
    lines = []
    for reg in REGIONS:
        rr = [next(x for x in rows if x["region"] == reg and x["method"] == n) for *_, n in meth]
        best = {  # best value per column within the region
            "nrmse": min(r["nrmse"] for r in rr),
            "eff_res_km": min(r["eff_res_km"] for r in rr),
            "vorticity_corr": max(r["vorticity_corr"] for r in rr),
        }
        for (_, lab, _), r in zip(meth, rr, strict=True):
            sd = r.get("nrmse_std")
            cells = []
            for k, txt in (
                ("nrmse", f"{r['nrmse']:.3f}"),
                ("eff_res_km", f"{r['eff_res_km']:.0f}"),
                ("vorticity_corr", f"{r['vorticity_corr']:.2f}"),
            ):
                cells.append(f"\\textbf{{{txt}}}" if np.isclose(r[k], best[k]) else txt)
            cells[0] += f"$\\pm${sd:.3f}" if sd else ""
            lsd = r.get("eff_res_km_std")
            cells[1] += f"$\\pm${lsd:.0f}" if lsd else ""
            cells.append(f"{r['high_k_tail_overshoot_db']:+.0f}")
            first = NAMES[reg] if lab == "OI" else ""
            lines.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
        orc = oracle.get(reg)
        if orc:  # reference only: tuned on this box's own truth, never marked best
            sd = orc.get("nrmse_std")
            cells = [
                f"{orc['nrmse']:.3f}" + (f"$\\pm${sd:.3f}" if sd else ""),
                f"{orc['eff_res_km']:.0f}$\\pm${orc['eff_res_km_std']:.0f}",
                f"{orc['vorticity_corr']:.2f}",
                f"{orc['high_k_tail_overshoot_db']:+.0f}",
            ]
            lab = P.tr(r"\textit{FF, reference}", "FF（本海区网格搜索参考）")
            lines.append(f" & {lab} & " + " & ".join(cells) + r" \\")
        if reg != REGIONS[-1]:
            lines.append(r"\middlehline")
    TABLES.mkdir(parents=True, exist_ok=True)
    lines.append(r"\bottomhline")  # inside the file: \noalign must follow a row directly
    (TABLES / "transfer.tex").write_text("\n".join(lines) + "\n")


PRETTY = {
    "Rd frozen at MID": "$R_d$ frozen at 37$^\\circ$N value",
    "sampling frozen at MID": "$\\Delta_{obs},\\Delta t_{obs},U_{rms}$ frozen at 37$^\\circ$N",
    "geometric-mean law": "geometric-mean law (own $\\kappa$)",
    "fixed sigma_t (tuned@MID)": "$\\sigma_t$ fixed (tuned at 37$^\\circ$N)",
    "fixed sigma_t (rule value @MID)": "$\\sigma_t$ fixed (rule value at 37$^\\circ$N)",
    "sigma_t dispersion only": "$\\sigma_t$ without revisit cap",
    "power-law spectrum": "power-law frequency density",
    "+ Laplacian loss": "+ Laplacian penalty",
    "Rd = LaCasce surface mode": "$R_d$ of LaCasce \\& Groeskamp",
    "Rd swapped": "$R_d$ of another box (worst)",
}
PRETTY_ZH = {
    "Rd frozen at MID": "$R_d$ 固定为 37$^\\circ$N 值",
    "sampling frozen at MID": "$\\Delta_{obs},\\Delta t_{obs},U_{rms}$ 固定为 37$^\\circ$N 值",
    "geometric-mean law": "几何平均律（各自 $\\kappa$）",
    "fixed sigma_t (tuned@MID)": "$\\sigma_t$ 固定（37$^\\circ$N 调参）",
    "fixed sigma_t (rule value @MID)": "$\\sigma_t$ 固定（37$^\\circ$N 规则值）",
    "sigma_t dispersion only": "$\\sigma_t$ 去掉重访上限",
    "power-law spectrum": "幂律频率密度",
    "+ Laplacian loss": "+ 拉普拉斯惩罚",
    "Rd = LaCasce surface mode": "$R_d$ 取 LaCasce \\& Groeskamp",
    "Rd swapped": "$R_d$ 取另一海区（最差）",
}


def figure3():
    """Ablation and counterfactual matrix: change of NRMSE and lambda_x vs full PG-FF (%)."""
    base = {r["region"]: r for r in records("transfer") if r["method"] == METHODS[-1][2]}
    rows = records("ablate") + records("counterfactual")
    names = []
    for r in rows:
        n = r["method"] if not r["method"].startswith("Rd swapped") else "Rd swapped"
        if n not in names:
            names.append(n)
    M = np.full((len(names), 2 * len(REGIONS)), np.nan)
    for r in rows:
        n = r["method"] if not r["method"].startswith("Rd swapped") else "Rd swapped"
        i = names.index(n)
        j = REGIONS.index(r["region"])
        b = base[r["region"]]
        dn = 100 * (r["nrmse"] / b["nrmse"] - 1)
        dl = 100 * (r["eff_res_km"] / b["eff_res_km"] - 1)
        # swapped Rd: report the worst of the two swaps
        M[i, j] = dn if np.isnan(M[i, j]) else max(M[i, j], dn)
        M[i, len(REGIONS) + j] = (
            dl if np.isnan(M[i, len(REGIONS) + j]) else max(M[i, len(REGIONS) + j], dl)
        )
    P.setup()
    fig, ax = plt.subplots(figsize=(0.62 * P.COL2, 0.25 * len(names) + 0.6))
    lim = 30.0  # colour saturates at +-30 %; the numbers carry the exact values
    ax.imshow(M, cmap=P.DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                v = round(M[i, j])
                ax.text(
                    j,
                    i,
                    f"{v:+d}" if v else "0",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(M[i, j]) > 0.6 * lim else P.INK,
                )
    short = ["16$^\\circ$N", "37$^\\circ$N", "54$^\\circ$N"]
    ax.set_xticks(range(M.shape[1]), [f"{s}" for s in short] * 2)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "--", ha="center", va="center", fontsize=7, color=P.MUTED)
    pretty = PRETTY_ZH if P.ZH else PRETTY
    ax.set_yticks(range(len(names)), [pretty.get(n, n) for n in names], fontsize=7)
    ax.tick_params(axis="x", labelsize=7)
    ax.minorticks_off()
    ax.axvline(2.5, color="white", lw=2)
    for x0, lab in [(1, "$\\Delta$NRMSE (\\%)"), (4, "$\\Delta\\lambda_x$ (\\%)")]:
        ax.text(x0, -0.7, lab, ha="center", va="bottom", fontsize=7)
    ax.tick_params(length=0)
    P.save(fig, "fig3_ablation")


def table_clock():
    """Appendix: NRMSE and lambda_x on the archived index clock vs the UTC clock."""

    def load_rows(path):
        rows = [json.loads(x) for x in Path(path).read_text().splitlines()]
        out = {(r["region"], r["method"]): r for r in rows if r.get("stage") == "transfer"}
        for r in rows:
            if r.get("stage") == "oracle":
                out[(r["region"], "ref")] = r
        return out

    idx = load_rows("results/phase2.jsonl")
    for r in (json.loads(x) for x in Path("results/phase2_oracle.jsonl").read_text().splitlines()):
        if r.get("stage") == "oracle":
            idx[(r["region"], "ref")] = r
    utc = load_rows(P2)
    meth = [
        ("OI (tuned@MID)", "OI"),
        ("FF (tuned@MID)", "FF"),
        ("SIREN (tuned@MID)", "SIREN"),
        ("PG-FF-kappa (calibrated@MID)", "PG-FF-$\\kappa$"),
        ("PG-FF-geo-kappa (calibrated@MID)", "PG-FF-geo-$\\kappa$"),
        ("ref", P.tr("FF, reference", "FF，参考")),
    ]
    lines = []
    for name, lab in meth:
        cells = []
        for reg in REGIONS:
            a, b = idx.get((reg, name)), utc.get((reg, name))
            cells += [f"{a['nrmse']:.3f}" if a else "--", f"{b['nrmse']:.3f}" if b else "--"]
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomhline")
    (TABLES / "clock.tex").write_text("\n".join(lines) + "\n")


RANK = [  # (record name, label, colour key, marker)
    ("OI (tuned@MID)", "OI$^\\ast$", "OI", "o"),
    ("FF (tuned@MID)", "FF$^\\ast$", "FF", "o"),
    ("SIREN (tuned@MID)", "SIREN$^\\ast$", "SIREN", "o"),
    ("PG-FF (ours)", "min, $\\kappa=1$", "PG-FF", "s"),
    ("PG-FF-geo (ours)", "geo, $\\kappa=1$", "PG-FF", "D"),
    ("PG-FF-kappa (calibrated@MID)", "min, $\\kappa$", "PG-FF-$\\kappa$", "s"),
    ("PG-FF-geo-kappa (calibrated@MID)", "geo, $\\kappa$", "PG-FF-$\\kappa$", "D"),
]


def figure_ranking():
    """Main Fig. 2: how the two rules rank from QG snapshots to space-time mapping."""
    import pandas as pd

    P.setup()
    fig, ax = plt.subplots(1, 3, figsize=(P.COL2, 2.55), gridspec_kw={"wspace": 0.55})
    # (a) QG, seed-paired direct fits of the two rules, relative to the paired grid minimum
    a = ax[0]
    sm = pd.read_csv("results/phase1_seed_paired.csv")
    cases = list(sm.groupby(["rd_km", "mask"], sort=False))
    for i, ((_rd, _kind), g) in enumerate(cases):
        gmin = g[g.arm == "grid"].groupby("sigma_index").nrmse.mean().min()
        for arm, mk, off in (("geo", "D", -0.12), ("min", "s", 0.12)):
            v = 100 * (g[g.arm == arm].nrmse.to_numpy() / gmin - 1)
            a.plot(
                v,
                np.full(len(v), i + off),
                mk,
                ms=3.5,
                mfc="white" if arm == "min" else P.INK,
                color=P.INK,
                lw=0,
            )
    a.axvline(0, color=P.MUTED, lw=0.6)
    a.set_yticks(
        range(len(cases)),
        [
            f"{int(rd)} km, {P.tr(k, {'rand': '随机点', 'track': '轨道'}[k])}"
            for (rd, k), _ in cases
        ],
    )
    a.invert_yaxis()
    a.set(
        xlabel=P.tr("NRMSE above grid min. (\\%)", "高于网格最小值的 NRMSE (\\%)"),
        title=P.tr("(a) QG, 3 paired seeds", "(a) QG，3 个配对种子"),
    )
    a.plot([], [], "D", color=P.INK, ms=3.5, label="geo")
    a.plot([], [], "s", color=P.INK, mfc="white", ms=3.5, label="min")
    a.legend(frameon=False, fontsize=7, loc="lower right", handletextpad=0.1)
    # (b) HYCOM, UTC clock: NRMSE relative to the region-specific grid-search reference
    a = ax[1]
    tr = {(r["region"], r["method"]): r for r in records("transfer")}
    ref = {r["region"]: r for r in oracle_records()}
    shade = {"LOW_16N": -0.25, "MID_37N": 0.0, "HIGH_54N": 0.25}  # top to bottom
    for i, (name, _lab, ck, mk) in enumerate(RANK):
        for reg in REGIONS:
            r = tr.get((reg, name))
            if r is None or reg not in ref:
                continue
            v = r["nrmse"] / ref[reg]["nrmse"]
            e = r.get("nrmse_std", 0.0) / ref[reg]["nrmse"]
            col = P.METHOD_COLORS[ck]
            a.errorbar(
                v,
                i + shade[reg],
                xerr=e,
                fmt=mk,
                ms=3.2,
                color=col,
                lw=0.6,
                mfc=col if reg != "MID_37N" else "white",
            )
    a.axvline(1, color=P.MUTED, lw=0.6)
    a.set_xscale("log")
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    a.set_xticks([0.9, 1, 1.2, 1.4])
    a.set_yticks(range(len(RANK)), [lab for _, lab, _, _ in RANK])
    a.invert_yaxis()
    a.set(
        xlabel=P.tr("NRMSE / reference", "NRMSE / 参考"),
        title=P.tr(
            "(b) HYCOM: 16, 37 (open), 54$^\\circ$N", "(b) HYCOM：16、37（空心）、54$^\\circ$N"
        ),
    )
    # (c) NATL60 (noon labels): local scores; leaderboard quoted separately
    a = ax[2]
    rows = [
        json.loads(x) for x in Path("results/phase3_natl60_noon.jsonl").read_text().splitlines()
    ]
    first = {}
    for r in rows:
        first.setdefault(r["method"], r)
    for i, (name, _lab, ck, mk) in enumerate(RANK):
        r = first.get(name)
        if r:
            a.plot(r["mu_rmse"], i, mk, ms=3.5, color=P.METHOD_COLORS[ck])
    lb = [
        (m.replace(" 4 nadirs [leaderboard]", ""), r["mu_rmse"])
        for m, r in first.items()
        if "[leaderboard]" in m
    ]
    for m, v in lb:
        a.axvline(v, color=P.MUTED, lw=0.5, ls=":")
        a.text(  # names at the bottom, clear of the panel title
            v,
            len(RANK) - 0.6,
            m.replace("baseline ", "").replace(" v2022", ""),
            rotation=90,
            fontsize=7,
            color=P.MUTED,
            ha="right",
            va="bottom",
        )
    a.set_yticks(range(len(RANK)), [lab for _, lab, _, _ in RANK])
    a.set_ylim(len(RANK) - 0.5, -0.5)
    a.set(
        xlabel=P.tr("$\\mu$(RMSE), local", "$\\mu$(RMSE)，本地"),
        title=P.tr("(c) NATL60 benchmark", "(c) NATL60 基准"),
    )
    P.save(fig, "fig_ranking")


def figure_kappa():
    """Appendix: NRMSE of both calibrated rules against kappa in every box (three seeds)."""
    ks = records("kappa_sens")
    tr = {(r["region"], r["method"]): r for r in records("transfer")}
    ref = {r["region"]: r for r in oracle_records()}
    P.setup()
    fig, ax = plt.subplots(1, 3, figsize=(P.COL2, 2.2), gridspec_kw={"wspace": 0.3})
    arms = (
        ("pgff", "PG-FF-kappa (calibrated@MID)", "min", "s", P.METHOD_COLORS["PG-FF-$\\kappa$"]),
        ("pgff_alt", "PG-FF-geo-kappa (calibrated@MID)", "geo", "D", P.INK),
    )
    for a, reg in zip(ax, REGIONS, strict=True):
        for m, tname, lab, mk, col in arms:
            rr = sorted(
                (r for r in ks if r["region"] == reg and r["method"] == m), key=lambda r: r["kappa"]
            )
            if not rr:
                continue
            k = np.array([r["kappa"] for r in rr])
            v = np.array([r["nrmse"] for r in rr])
            e = np.array([r["nrmse_std"] for r in rr])
            a.errorbar(k, v, yerr=e, fmt=mk + "-", ms=3, lw=0.8, color=col, mfc="white", label=lab)
            sel = tr.get((reg, tname))
            if sel:  # the kappa selected on the 37N box, applied here
                a.plot(sel["physics_kappa"]["kappa"], sel["nrmse"], mk, ms=5, color=col, mfc=col)
        if reg in ref:
            a.axhline(ref[reg]["nrmse"], color=P.MUTED, lw=0.6, ls="--")
        ff = tr.get((reg, "FF (tuned@MID)"))
        if ff:
            a.axhline(ff["nrmse"], color=P.METHOD_COLORS["FF"], lw=0.6, ls=":")
        a.set_xscale("log")
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_formatter(plt.NullFormatter())
        a.set_xticks([0.05, 0.1, 0.2, 0.4, 0.8])
        a.set(xlabel="$\\kappa$", title=NAMES[reg])
    ax[0].set_ylabel("NRMSE")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    P.save(fig, "fig_kappa")


if __name__ == "__main__":
    what = sys.argv[1:] or ["fig2", "table", "fig3", "ranking", "clock", "kappa"]
    if "fig2" in what:
        figure2()
    if "table" in what:
        table_transfer()
    if "fig3" in what:
        figure3()
    if "ranking" in what:
        figure_ranking()
    if "clock" in what:
        table_clock()
    if "kappa" in what:
        figure_kappa()
