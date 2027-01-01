"""Figure 4 (glider OSSE: paths on the Okubo-Weiss field, gains per strategy, agent rounds)
and the NATL60 benchmark table."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from rossby_inr import plotting as P

RES = Path("results")
NATL60 = "phase3_natl60_noon.jsonl"  # daily means labelled at noon (corrected protocol)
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


GLIDER = RES / "phase3_glider_corrected.jsonl"
GCACHE = RES / "runs_glider" / "feasible-v1-noon"
TEST_DATES = {21: "2012-10-22", 52: "2012-11-22", 335: "2013-09-01"}
FINAL = ["Max-gradient", "Max-variance", "agent_only:v2", "human_agent:v2"]
MARK = {"Max-gradient": "s", "Max-variance": "^", "Agent only": "o", "Human+Agent": "D"}


def load_glider():
    return [json.loads(x) for x in GLIDER.read_text().splitlines()]


def paired(rows, split="test"):
    """Blind-zone RMSE change relative to the mean of the random paths of the same episode (%).

    g and r are reductions relative to the satellite-only analysis (%); the RMSE of a policy
    relative to that of random paths is then 100 (g - r) / (100 - r).
    """
    out = {}
    for D in sorted({r["episode"] for r in rows if r["split"] == split}):
        ep = [r for r in rows if r["split"] == split and r["episode"] == D]
        rnd = np.array([r["blind_rmse_gain_pct"] for r in ep if r["policy"] == "Random"])
        mu = rnd.mean()
        out[D] = {"Random": 100 * (rnd - mu) / (100 - mu)}
        for r in ep:
            if r["policy"] != "Random":
                out[D][r["policy"]] = 100 * (r["blind_rmse_gain_pct"] - mu) / (100 - mu)
    return out


def figure4(test_D=21):
    rows = load_glider()
    P.setup()
    fig = plt.figure(figsize=(P.COL2, 2.9))
    gs = fig.add_gridspec(
        1,
        3,
        width_ratios=[1.0, 1.3, 1.0],
        wspace=0.55,
        left=0.01,
        right=0.985,
        bottom=0.17,
        top=0.84,
    )
    # (a) map of the first test episode with the paths of every final strategy
    ax = fig.add_subplot(gs[0, 0])
    feats = sorted(GCACHE.glob(f"features_D{test_D}_*.npz"), key=lambda q: q.stat().st_mtime)
    f = np.load(feats[-1])
    ext = [0, 200, 0, 200]
    ax.imshow(
        np.clip(f["ow"], -2, 2),
        origin="lower",
        cmap=P.DIVERGING,
        vmin=-2,
        vmax=2,
        alpha=0.45,
        extent=ext,
    )
    blind = np.ma.masked_where(f["gap"] <= 2 * np.median(f["gap"]), np.ones_like(f["gap"]))
    ax.imshow(blind, origin="lower", cmap="Greys", vmin=0, vmax=4, alpha=0.6, extent=ext)
    for pol in ["Random", *FINAL]:
        path = GCACHE / f"paths_D{test_D}_{pol.replace(':', '_')}_0.npy"
        if not path.exists():
            continue
        for q in np.load(path, allow_pickle=True):
            q = np.asarray(q, float)
            ax.plot(
                q[:, 0] / 4.38 + 100,
                q[:, 1] / 5.56 + 100,
                lw=1.2,
                color=P.METHOD_COLORS[label(pol)],
            )
    ax.set(xticks=[], yticks=[])
    ax.set_title(
        P.tr(
            f"(a) test episode from {TEST_DATES[test_D]}",
            f"(a) 测试时段（始于 {TEST_DATES[test_D]}）",
        ),
        fontsize=7.5,
    )
    # (b) per-episode paired difference with the distribution of random paths
    ax = fig.add_subplot(gs[0, 1])
    pt = paired(rows)
    rng = np.random.default_rng(0)
    for i, d in enumerate(pt.values()):
        rr = d["Random"]
        ax.scatter(
            rr,
            i + rng.uniform(-0.12, 0.12, len(rr)),
            s=7,
            color=P.METHOD_COLORS["Random"],
            lw=0,
            alpha=0.8,
            label=disp("Random") if i == 0 else None,
        )
        for k, pol in enumerate(FINAL):
            if pol in d:
                lab = label(pol)
                ax.plot(
                    d[pol],
                    i - 0.3 + 0.15 * k,
                    MARK[lab],
                    color=P.METHOD_COLORS[lab],
                    ms=4,
                    label=disp(lab) if i == 0 else None,
                )
    ax.axvline(0, color=P.MUTED, lw=0.6)
    ax.set_yticks(range(len(pt)), [TEST_DATES.get(D, D) for D in pt])
    ax.invert_yaxis()
    ax.set(
        xlabel=P.tr(
            "blind-zone RMSE reduction vs. random mean (\\%)", "相对随机均值的盲区 RMSE 降幅 (\\%)"
        ),
        title=P.tr("(b) test episodes, paired", "(b) 留出测试时段（配对）"),
    )
    h, lab_ = ax.get_legend_handles_labels()
    fig.legend(  # one row above the panels, clear of the tick labels of (c)
        h,
        lab_,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(lab_),
        frameon=False,
        fontsize=7,
        handletextpad=0.2,
        columnspacing=1.2,
    )
    # (c) equal-weight mean over episodes: development vs held-out (same corrected protocol)
    ax = fig.add_subplot(gs[0, 2])
    dev = paired(rows, "dev")
    for k, pol in enumerate(FINAL):
        lab = label(pol)
        for j, (split, d) in enumerate((("dev", dev), ("test", pt))):
            v = [e[pol] for e in d.values() if pol in e]
            if not v:
                continue
            ax.plot(
                np.mean(v),
                k + 0.18 * (2 * j - 1),
                MARK[lab],
                color=P.METHOD_COLORS[lab],
                ms=4,
                mfc=P.METHOD_COLORS[lab] if split == "test" else "white",
            )
            ax.plot(
                [min(v), max(v)], [k + 0.18 * (2 * j - 1)] * 2, color=P.METHOD_COLORS[lab], lw=0.7
            )
    ax.axvline(0, color=P.MUTED, lw=0.6)
    ax.set_yticks(range(len(FINAL)), [disp(label(p)) for p in FINAL])
    ax.invert_yaxis()
    ax.set(
        xlabel=P.tr("mean over episodes (\\%)", "各时段等权均值 (\\%)"),
        title=P.tr("(c) dev (open) vs. test (filled)", "(c) 开发（空心）与测试（实心）"),
    )
    P.save(fig, "fig4_glider")


def table_natl60():
    rows = [json.loads(x) for x in (RES / NATL60).read_text().splitlines()]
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
