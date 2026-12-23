"""Figure 2 (cross-latitude maps + NSR spectra), Figure 3 (ablation matrix), LaTeX tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rossby_inr import plotting as P
from rossby_inr.verifier import isotropic_psd, laplacian

sys.path.insert(0, "scripts")
from phase2_transfer import EVAL, REGIONS, load, observe  # noqa: E402

RUNS = Path("results/runs")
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
    for line in Path("results/phase2.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("stage") == stage:
            out.append(r)
    return out


def oracle_records():
    """Per-box oracle FF (scripts/phase2_transfer.py --stage oracle), if it has been run."""
    p = Path("results/phase2_oracle.jsonl")
    rows = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    return [r for r in rows if r.get("stage") == "oracle"]


def figure2(day=20):
    P.setup()
    fig = plt.figure(figsize=(P.COL2, 4.5))
    gs = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 1, 1, 1.25], wspace=0.08, hspace=0.12)
    for i, reg in enumerate(REGIONS):
        ssh, xc, meta = load(reg)
        _, _, masks = observe(ssh, meta)
        tr = ssh[EVAL][day]
        pr = {k: np.load(RUNS / f"phase2_{reg}_{k}.npy")[day] for k, _, _ in METHODS}
        dx = meta["dx_km"]
        vmax = np.percentile(np.abs(tr - tr.mean()), 99)
        ext = [0, len(xc) * dx, 0, len(xc) * dx]
        win = np.any(masks[EVAL.start + day - 5 : EVAL.start + day + 6], axis=0)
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
            ax.legend(frameon=False, loc="lower left", fontsize=6)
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
            cells.append(f"{r['high_k_tail_overshoot_db']:+.0f}")
            first = NAMES[reg] if lab == "OI" else ""
            lines.append(f"{first} & {lab} & " + " & ".join(cells) + r" \\")
        orc = oracle.get(reg)
        if orc:  # reference only: tuned on this box's own truth, never marked best
            sd = orc.get("nrmse_std")
            cells = [
                f"{orc['nrmse']:.3f}" + (f"$\\pm${sd:.3f}" if sd else ""),
                f"{orc['eff_res_km']:.0f}",
                f"{orc['vorticity_corr']:.2f}",
                f"{orc['high_k_tail_overshoot_db']:+.0f}",
            ]
            lab = P.tr(r"\textit{FF, own-box oracle}", "FF（本海区 oracle）")  # CJK has no italic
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
    fig, ax = plt.subplots(figsize=(P.COL1, 0.23 * len(names) + 0.55))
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
                    fontsize=5.5,
                    color="white" if abs(M[i, j]) > 0.6 * lim else P.INK,
                )
    short = ["16$^\\circ$N", "37$^\\circ$N", "54$^\\circ$N"]
    ax.set_xticks(range(M.shape[1]), [f"{s}" for s in short] * 2)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isfinite(M[i, j]):
                ax.text(j, i, "--", ha="center", va="center", fontsize=5.5, color=P.MUTED)
    pretty = PRETTY_ZH if P.ZH else PRETTY
    ax.set_yticks(range(len(names)), [pretty.get(n, n) for n in names], fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6.5)
    ax.minorticks_off()
    ax.axvline(2.5, color="white", lw=2)
    for x0, lab in [(1, "$\\Delta$NRMSE (\\%)"), (4, "$\\Delta\\lambda_x$ (\\%)")]:
        ax.text(x0, -0.7, lab, ha="center", va="bottom", fontsize=7)
    ax.tick_params(length=0)
    P.save(fig, "fig3_ablation")


if __name__ == "__main__":
    what = sys.argv[1:] or ["fig2", "table", "fig3"]
    if "fig2" in what:
        figure2()
    if "table" in what:
        table_transfer()
    if "fig3" in what:
        figure3()
