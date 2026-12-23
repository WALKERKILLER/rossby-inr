"""Figure 4 (glider OSSE: paths on the Okubo-Weiss field, gains per strategy, agent rounds)
and the NATL60 benchmark table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rossby_inr import plotting as P

RES = Path("results")
LABEL = {"Random": "Random", "Max-gradient": "Max-gradient", "Max-variance": "Max-variance"}
ZH_NAMES = {
    "Random": "随机",
    "Max-gradient": "最大梯度",
    "Max-variance": "最大方差",
    "Agent only": "仅智能体",
    "Human+Agent": "人类 + 智能体",
}


def disp(lab):
    """Display name of a strategy (colours stay keyed by the English name)."""
    return P.tr(lab, ZH_NAMES.get(lab, lab))


def label(policy):
    if policy.startswith("agent_only"):
        return "Agent only"
    if policy.startswith("human_agent"):
        return "Human+Agent"
    return LABEL.get(policy, policy)


def load_glider():
    return [json.loads(x) for x in (RES / "phase3_glider.jsonl").read_text().splitlines()]


def final_versions(rows):
    """Last development version of each agent arm (the one evaluated on the test split)."""
    tested = {r["policy"] for r in rows if r["split"] == "test"}
    return tested


def figure4(test_D=21, chosen=None):
    rows = load_glider()
    tested = final_versions(rows)
    P.setup()
    fig = plt.figure(figsize=(P.COL2, 2.9))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.62, left=0.01, right=0.985, bottom=0.15
    )
    # (a) map of the test episode
    ax = fig.add_subplot(gs[0, 0])
    feats = sorted(
        (RES / "runs_glider").glob(f"features_D{test_D}_*.npz"), key=lambda q: q.stat().st_mtime
    )
    f = np.load(feats[-1])
    ow = f["ow"]
    ax.imshow(
        np.clip(ow, -2, 2),
        origin="lower",
        cmap=P.DIVERGING,
        vmin=-2,
        vmax=2,
        alpha=0.45,
        extent=[0, 200, 0, 200],
    )
    blind = np.ma.masked_where(f["gap"] <= 2 * np.median(f["gap"]), np.ones_like(f["gap"]))
    ax.imshow(
        blind, origin="lower", cmap="Greys", vmin=0, vmax=4, alpha=0.6, extent=[0, 200, 0, 200]
    )
    for pol in sorted(tested):
        path = RES / "runs_glider" / f"paths_D{test_D}_{pol.replace(':', '_')}_0.npy"
        if not path.exists():
            continue
        for p in np.load(path, allow_pickle=True):
            p = np.asarray(p, float)
            ax.plot(
                p[:, 0] / 4.38 + 100,
                p[:, 1] / 5.56 + 100,
                lw=1.3,
                color=P.METHOD_COLORS[label(pol)],
            )
    ax.set(
        xticks=[],
        yticks=[],
        title=P.tr(f"(a) test day {test_D}: paths on $W$", f"(a) 测试日 {test_D}：$W$ 上的路径"),
    )
    # (b) gains per strategy (dev mean +- sd, test marker)
    ax = fig.add_subplot(gs[0, 1])
    order = ["Random", "Max-gradient", "Max-variance", "Agent only", "Human+Agent"]
    for i, lab in enumerate(order):
        pols = [p for p in tested if label(p) == lab]
        if not pols:
            continue
        dev = [
            r["blind_rmse_gain_pct"] for r in rows if r["split"] == "dev" and r["policy"] in pols
        ]
        tst = [
            r["blind_rmse_gain_pct"] for r in rows if r["split"] == "test" and r["policy"] in pols
        ]
        c = P.METHOD_COLORS[lab]
        ax.barh(
            i,
            np.mean(dev),
            xerr=np.std(dev),
            color=c,
            height=0.6,
            alpha=0.85,
            error_kw={"lw": 0.6, "ecolor": P.MUTED},
        )
        ax.plot(np.mean(tst), i, marker="D", color=P.INK, ms=3.5, lw=0)
    ax.set_yticks(range(len(order)), [disp(o) for o in order])
    ax.invert_yaxis()
    ax.axvline(0, color=P.MUTED, lw=0.6)
    ax.set(
        xlabel=P.tr("blind-zone RMSE reduction (\\%)", "盲区 RMSE 降幅 (\\%)"),
        title=P.tr(
            "(b) dev (bars) and test ($\\diamond$)", "(b) 开发集（柱）与测试集（$\\diamond$）"
        ),
    )
    # (c) development rounds of the two agent arms
    ax = fig.add_subplot(gs[0, 2])
    for arm, lab in (("agent_only", "Agent only"), ("human_agent", "Human+Agent")):
        vers = []
        for r in rows:
            if r["split"] == "dev" and r["policy"].startswith(arm + ":"):
                v = r["policy"].split(":")[1]
                if v not in vers:
                    vers.append(v)
        ys = [
            np.mean(
                [
                    r["blind_rmse_gain_pct"]
                    for r in rows
                    if r["split"] == "dev" and r["policy"] == f"{arm}:{v}"
                ]
            )
            for v in vers
        ]
        ax.plot(range(len(ys)), ys, marker="o", color=P.METHOD_COLORS[lab], label=disp(lab))
    for lab, ls in (("Max-gradient", "--"), ("Random", ":")):
        v = [
            r["blind_rmse_gain_pct"]
            for r in rows
            if r["split"] == "dev" and label(r["policy"]) == lab
        ]
        m = np.mean(v)
        ax.axhline(m, color=P.METHOD_COLORS[lab], lw=0.8, ls=ls)
        # direct labels: the reference lines stay out of the legend
        right = lab == "Random"
        ax.text(
            2.0 if right else 0.0,
            m + (0.03 if right else -0.03),
            P.tr(f"{lab} (dev)", f"{disp(lab)}（开发集）"),
            ha="right" if right else "left",
            va="bottom" if right else "top",
            fontsize=6,
            color=P.MUTED,
        )
    ax.set_xticks([0, 1, 2], ["v0", "v1", "v2"])
    ax.set(
        xlabel=P.tr("development round", "开发轮次"),
        ylabel=P.tr("dev blind-zone gain (\\%)", "开发集盲区增益 (\\%)"),
        title=P.tr("(c) verifier-grounded rounds", "(c) 验证器驱动的迭代"),
    )
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=6)
    P.save(fig, "fig4_glider")


def table_natl60():
    rows = [json.loads(x) for x in (RES / "phase3_natl60.jsonl").read_text().splitlines()]
    first = {}
    for r in rows:
        first.setdefault(r["method"], r)
    ours = [r for m, r in first.items() if "[leaderboard]" not in m]
    best = {
        "mu_rmse": max(r["mu_rmse"] for r in ours),
        "lambda_x_deg": min(r["lambda_x_deg"] for r in ours),
        "lambda_t_days": min(r["lambda_t_days"] for r in ours),
    }
    lines = []
    rank = ["OI (", "FF (", "SIREN (", "PG-FF (", "PG-FF-kappa", "PG-FF-geo (", "PG-FF-geo-kappa"]

    def key(m):  # our methods in table order, then the leaderboard
        hits = [i for i, p in enumerate(rank) if m.startswith(p)]
        return (1, 0) if "[leaderboard]" in m else (0, hits[0] if hits else len(rank))

    order = sorted(first, key=key)
    for m in order:
        r = first[m]
        lb = "[leaderboard]" in m
        if lb and "\\middlehline" not in lines:
            lines.append("\\middlehline")
        name = m.replace(" [leaderboard]", "$^\\dagger$").replace(" (calibrated@MID)", "")
        name = name.replace(" (tuned@MID)", "$^\\ast$")
        name = name.replace(" (ours)", "")
        name = name.replace("-geo-kappa", "-geo-$\\kappa$").replace("-kappa", "-$\\kappa$")
        name = name.replace("baseline OI", P.tr("baseline OI", "基线 OI"))
        name = name.replace(" 4 nadirs", P.tr(" 4 nadirs", "（4 颗高度计）"))
        cells = []
        for k, fmt in (
            ("mu_rmse", "{:.3f}"),
            ("lambda_x_deg", "{:.2f}"),
            ("lambda_t_days", "{:.1f}"),
        ):
            txt = (fmt if not lb else "{:.2f}").format(r[k])
            top = not lb and txt == fmt.format(best[k])  # ties at the printed precision
            cells.append(f"\\textbf{{{txt}}}" if top else txt)
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    out = Path("paper-zh/tables" if P.ZH else "paper/tables")
    out.mkdir(parents=True, exist_ok=True)
    lines.append(r"\bottomhline")  # inside the file: \noalign must follow a row directly
    (out / "natl60.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    import sys

    what = sys.argv[1:] or ["fig4", "table"]
    if "fig4" in what:
        figure4()
    if "table" in what:
        table_natl60()
