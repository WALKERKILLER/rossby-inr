"""Analyse Phase-1 sweeps: optimal bandwidth sigma*, scaling-law fits, regret, Figure 1."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from rossby_inr import plotting as P

KEYS = ["rd_km", "sample", "mask", "mask_param"]


def optimum(g: pd.DataFrame) -> pd.Series:
    g = g.sort_values("sigma")
    ls, e = np.log(g["sigma"].to_numpy()), g["nrmse"].to_numpy()
    i = int(np.argmin(e))
    if 0 < i < len(e) - 1:
        c = np.polyfit(ls[i - 1 : i + 2], e[i - 1 : i + 2], 2)
        x = -c[1] / (2 * c[0]) if c[0] > 0 else ls[i]
        x = float(np.clip(x, ls[i - 1], ls[i + 1]))
    else:
        x = ls[i]
    return pd.Series(
        {
            "log_sigma_star": x,
            "nrmse_min": e[i],
            "edge": i in (0, len(e) - 1),
            "delta_obs_km": g["delta_obs_km"].iloc[0],
            "L_E_km": g["L_E_km"].iloc[0],
            "curve_ls": ls,
            "curve_e": e,
        }
    )


MODELS = {
    "Rd only": (lambda p, d: p[0] - np.log(d.rd_km), [np.log(0.3)]),
    "Delta_obs only": (lambda p, d: p[0] - np.log(d.delta_obs_km), [np.log(0.3)]),
    "min(Rd, Delta_obs)": (
        lambda p, d: np.minimum(p[0] - np.log(d.rd_km), p[1] - np.log(d.delta_obs_km)),
        [np.log(0.3), np.log(0.3)],
    ),
    "min(L_E, Delta_obs)": (
        lambda p, d: np.minimum(p[0] - np.log(d.L_E_km), p[1] - np.log(d.delta_obs_km)),
        [np.log(2.0), np.log(0.3)],
    ),
    "geometric mean": (
        lambda p, d: p[0] - 0.5 * (np.log(d.rd_km) + np.log(d.delta_obs_km)),
        [np.log(0.1)],
    ),
    "geometric mean (L_E)": (
        lambda p, d: p[0] - 0.5 * (np.log(d.L_E_km) + np.log(d.delta_obs_km)),
        [np.log(0.3)],
    ),
    "free power law": (
        lambda p, d: p[0] + p[1] * np.log(d.rd_km) + p[2] * np.log(d.delta_obs_km),
        [np.log(0.3), -0.5, -0.5],
    ),
}


def fit(model, d):
    f, p0 = MODELS[model]
    r = minimize(
        lambda p: np.mean((f(p, d) - d.log_sigma_star) ** 2),
        p0,
        method="Nelder-Mead",
        options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 20000},
    )
    return r.x


def regret(model, p, d):
    f, _ = MODELS[model]
    pred = f(p, d)
    out = []
    for lp, ls, e, m in zip(pred, d.curve_ls, d.curve_e, d.nrmse_min, strict=True):
        out.append(np.interp(lp, ls, e) / m - 1.0)
    return np.asarray(out)


def regret_table(test, params):
    """Per-curve held-out regret of the two one-length rules (S family) and its summary.

    Regret = NRMSE interpolated linearly in log sigma at the predicted bandwidth, divided by the
    grid-minimum NRMSE of the same curve, minus one. Wins are strict paired comparisons.
    """
    rows = test[KEYS].copy()
    for tag, m in (("geo", "geometric mean"), ("min", "min(Rd, Delta_obs)")):
        rows[f"sigma_{tag}"] = np.exp(MODELS[m][0](params[m], test))
        rows[f"regret_{tag}_pct"] = 100 * regret(m, params[m], test)
    rows["in_grid"] = [
        bool(ls[0] <= np.log(r.sigma_geo) <= ls[-1] and ls[0] <= np.log(r.sigma_min) <= ls[-1])
        for ls, r in zip(test.curve_ls, rows.itertuples(), strict=True)
    ]
    summary = {}
    for rd, g in [("all", rows), *rows.groupby("rd_km")]:
        d = g.regret_geo_pct - g.regret_min_pct
        summary[rd if rd == "all" else str(int(rd))] = {
            "n": int(len(g)),
            "geo_median_pct": float(np.median(g.regret_geo_pct)),
            "min_median_pct": float(np.median(g.regret_min_pct)),
            "geo_p90_pct": float(np.quantile(g.regret_geo_pct, 0.9)),
            "min_p90_pct": float(np.quantile(g.regret_min_pct, 0.9)),
            "geo_wins": int((d < 0).sum()),
            "min_wins": int((d > 0).sum()),
            "paired_median_geo_minus_min_pct": float(np.median(d)),
            "out_of_grid": int((~g.in_grid).sum()),
        }
    return rows, summary


def main(out="results/phase1_constants.json", fig=True):
    res = Path("results")
    df = pd.concat([pd.read_csv(f) for f in sorted(res.glob("phase1_L_ff*.csv"))])
    opt = df.groupby(KEYS).apply(optimum, include_groups=False).reset_index()
    opt = opt[~opt["edge"]].copy()
    summary = {"n_cases_L": int(len(opt))}
    params, table = {}, []
    for m in MODELS:
        p = fit(m, opt)
        params[m] = p
        rg = regret(m, p, opt)
        rms = float(np.sqrt(np.mean((MODELS[m][0](p, opt) - opt.log_sigma_star) ** 2)))
        table.append(
            {
                "model": m,
                "params": [float(x) for x in np.exp(p[:2])]
                if m != "free power law"
                else [float(x) for x in p],
                "rms_log": rms,
                "median_regret": float(np.median(rg)),
                "p90_regret": float(np.quantile(rg, 0.9)),
            }
        )
    test = None
    fS = sorted(res.glob("phase1_S_ff*.csv"))
    if fS:
        dS = pd.concat([pd.read_csv(f) for f in fS])
        test = dS.groupby(KEYS).apply(optimum, include_groups=False).reset_index()
        test = test[~test["edge"]].copy()
        for row in table:
            rg = regret(row["model"], params[row["model"]], test)
            row["S_median_regret"] = float(np.median(rg))
            row["S_p90_regret"] = float(np.quantile(rg, 0.9))
            row["S_median_regret_by_rd"] = {
                str(int(r)): float(np.median(rg[test.rd_km.to_numpy() == r]))
                for r in sorted(test.rd_km.unique())
            }
    # the rule used downstream: the one-length form with the lowest held-out regret
    key = "S_median_regret" if test is not None else "median_regret"
    cand = {
        t["model"]: t[key] for t in table if t["model"] in ("min(Rd, Delta_obs)", "geometric mean")
    }
    form = "geo" if cand["geometric mean"] < cand["min(Rd, Delta_obs)"] else "min"
    C = float(np.exp(params["geometric mean"][0]))
    alpha, beta = np.exp(params["min(Rd, Delta_obs)"])
    alpha_le, beta_le = np.exp(params["min(L_E, Delta_obs)"])
    if test is not None:
        rows, s_regret = regret_table(test, params)
        rows.to_csv(res / "phase1_regret_S.csv", index=False)
        summary["S_regret"] = s_regret
    # scale-collapse diagnostics in the physics-limited regime
    phys = opt[alpha / opt.rd_km < beta / opt.delta_obs_km].copy()
    phys["a_rd"] = np.exp(phys.log_sigma_star) * phys.rd_km
    phys["a_le"] = np.exp(phys.log_sigma_star) * phys.L_E_km
    med_rd = phys.groupby("rd_km")["a_rd"].median()
    med_le = phys.groupby("rd_km")["a_le"].median()
    # collapse of the geometric-mean constant C* = sigma* sqrt(L Delta_obs), all sampling regimes
    opt["c_rd"] = np.exp(opt.log_sigma_star) * np.sqrt(opt.rd_km * opt.delta_obs_km)
    opt["c_le"] = np.exp(opt.log_sigma_star) * np.sqrt(opt.L_E_km * opt.delta_obs_km)
    # the same alpha* statistic on every L curve (no branch selection), for the denominator
    opt["a_rd"] = np.exp(opt.log_sigma_star) * opt.rd_km
    med_rd_all = opt.groupby("rd_km")["a_rd"].median()
    n_phys_by_rd = phys.groupby("rd_km").size()
    c_rd = opt.groupby("rd_km")["c_rd"].median()
    c_le = opt.groupby("rd_km")["c_le"].median()
    le_over_rd = opt.groupby("rd_km")["L_E_km"].first() / opt.groupby("rd_km")["rd_km"].first()
    summary.update(
        {
            "form": form,
            "form_selected_by": key,
            "C": C,
            "alpha": float(alpha),
            "beta": float(beta),
            "alpha_LE": float(alpha_le),
            "beta_LE": float(beta_le),
            "scale": "rd",
            "le_over_rd": float(le_over_rd.mean()),
            "le_over_rd_by_rd": {str(k): float(v) for k, v in le_over_rd.items()},
            "physics_limited_cases": int(len(phys)),
            "physics_limited_cases_by_rd": {str(k): int(v) for k, v in n_phys_by_rd.items()},
            "alpha_star_by_rd": {str(k): float(v) for k, v in med_rd.items()},
            # CVs of the four per-Rd medians use the sample std (ddof=1); the per-curve CVs pool
            # every selected curve, i.e. the spread a single new field would see
            "cv_alpha_rd": float(med_rd.std() / med_rd.mean()) if len(med_rd) > 1 else None,
            "cv_alpha_le": float(med_le.std() / med_le.mean()) if len(med_le) > 1 else None,
            "alpha_star_by_rd_all": {str(k): float(v) for k, v in med_rd_all.items()},
            "cv_alpha_rd_all": float(med_rd_all.std() / med_rd_all.mean()),
            "cv_alpha_rd_per_curve": float(phys.a_rd.std() / phys.a_rd.mean()),
            "cv_alpha_rd_all_per_curve": float(opt.a_rd.std() / opt.a_rd.mean()),
            "C_star_by_rd": {str(k): float(v) for k, v in c_rd.items()},
            "cv_C_rd": float(c_rd.std() / c_rd.mean()) if len(c_rd) > 1 else None,
            "cv_C_le": float(c_le.std() / c_le.mean()) if len(c_le) > 1 else None,
            "cv_C_rd_per_curve": float(opt.c_rd.std() / opt.c_rd.mean()),
            "models": table,
        }
    )
    Path(out).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if fig:
        figure1(df, opt, alpha, beta, C, table, test)


def figure1(df, opt, alpha, beta, C, table, test):
    P.setup()
    fig, ax = plt.subplots(2, 2, figsize=(P.COL2, 4.5))
    dense = df[(df["mask"] == "rand") & (df["mask_param"] == 0.10)]
    for rd, g in dense.groupby("rd_km"):
        s = g.groupby("sigma")["nrmse"]
        med, lo, hi = s.median(), s.quantile(0.25), s.quantile(0.75)
        c = P.RD_COLORS[int(rd)]
        for a, x in ((ax[0, 0], med.index), (ax[0, 1], med.index * rd)):
            a.plot(x, med.values, color=c, marker="o", label=rf"$R_d={int(rd)}$ km")
            a.fill_between(x, lo.values, hi.values, color=c, alpha=0.15, lw=0)
    ax[0, 0].set(
        xscale="log",
        yscale="log",
        xlabel=P.tr(r"bandwidth $\sigma$ (cycles km$^{-1}$)", r"带宽 $\sigma$ (周/km)"),
        ylabel="NRMSE",
        title=P.tr(r"(a) raw sweep, 10\% random points", r"(a) 原始扫描：10\% 随机点"),
    )
    ax[0, 1].set(
        xscale="log",
        yscale="log",
        xlabel=r"$\sigma R_d$",
        title=P.tr(r"(b) rescaled by $R_d$", r"(b) 以 $R_d$ 归一化"),
    )
    ax[0, 0].legend(frameon=False)
    # (c) envelope collapse
    a = ax[1, 0]
    x = opt.delta_obs_km / opt.rd_km
    y = np.exp(opt.log_sigma_star) * opt.rd_km
    for rd in sorted(opt.rd_km.unique(), reverse=True):
        sel = opt.rd_km == rd
        for kind, mk in (("rand", "o"), ("track", "^")):
            s2 = sel & (opt["mask"] == kind)
            a.scatter(
                x[s2],
                y[s2],
                s=9,
                marker=mk,
                color=P.RD_COLORS[int(rd)],
                alpha=0.6,
                lw=0,
                label=None,
            )
    xx = np.geomspace(x.min() * 0.8, x.max() * 1.2, 200)
    a.plot(
        xx,
        np.minimum(alpha, beta / xx),
        color=P.INK,
        lw=1.2,
        label=rf"$\min(\alpha,\beta R_d/\Delta_{{obs}})$: "
        rf"$\alpha={alpha:.2f}$, $\beta={beta:.2f}$",
    )
    a.plot(
        xx,
        C / np.sqrt(xx),
        color=P.INK,
        lw=1.2,
        ls="--",
        label=rf"$C\,(R_d/\Delta_{{obs}})^{{1/2}}$: $C={C:.3f}$",
    )
    if test is not None:
        a.scatter(
            test.delta_obs_km / test.rd_km,
            np.exp(test.log_sigma_star) * test.rd_km,
            s=12,
            marker="x",
            color=P.MUTED,
            lw=0.8,
            label=P.tr("family S (held out)", "S 族（held-out）"),
        )
    a.set(
        xscale="log",
        yscale="log",
        xlabel=r"$\Delta_{obs}/R_d$",
        ylabel=r"$\sigma^\star R_d$",
        title=P.tr(
            r"(c) one law for all $R_d$ and samplings", r"(c) 一条定律覆盖全部 $R_d$ 与采样"
        ),
    )
    for axis, ticks in ((a.xaxis, [0.2, 0.5, 1, 2, 5]), (a.yaxis, [0.03, 0.05, 0.1, 0.2])):
        axis.set_major_locator(mticker.FixedLocator(ticks))
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_formatter(mticker.NullFormatter())
    a.legend(frameon=False, loc="lower left", fontsize=7)
    # (d) held-out family S: paired regret of the two one-length rules, per R_d
    a = ax[1, 1]
    rows = pd.read_csv(Path("results") / "phase1_regret_S.csv")
    for i, (rd, g) in enumerate(rows.groupby("rd_km")):
        x0 = 3 * i
        for _, r in g.iterrows():
            a.plot([x0, x0 + 1], [r.regret_geo_pct, r.regret_min_pct], color=P.MUTED, lw=0.4)
        for dx_, col, mk in ((0, "regret_geo_pct", "o"), (1, "regret_min_pct", "s")):
            v = g[col].to_numpy()
            a.scatter(
                np.full(len(v), x0 + dx_),
                v,
                s=10,
                marker=mk,
                color=P.RD_COLORS[int(rd)],
                lw=0,
                alpha=0.8,
                zorder=3,
            )
            a.plot([x0 + dx_ - 0.3, x0 + dx_ + 0.3], [np.median(v)] * 2, color=P.INK, lw=1.4)
        wins = int((g.regret_geo_pct < g.regret_min_pct).sum())
        a.text(
            x0 + 0.5,
            300,
            P.tr(f"geo lower in {wins}/{len(g)}", f"geo 更低 {wins}/{len(g)}"),
            ha="center",
            fontsize=7,
            color=P.INK,
        )
    a.set_yscale("symlog", linthresh=1.0)
    a.set_ylim(0, 600)
    a.set_xticks(
        [0, 1, 3, 4],
        ["geo", "min", "geo", "min"],
    )
    a.set_xlim(-0.6, 4.6)
    for i, rd in enumerate(sorted(rows.rd_km.unique())):
        a.text(
            3 * i + 0.5,
            -0.17,
            rf"$R_d={int(rd)}$ km",
            transform=a.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
        )
    a.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set(
        ylabel=P.tr(r"regret vs. grid minimum (\%)", r"相对网格最小值的 regret (\%)"),
        title=P.tr("(d) selection family S, paired", "(d) 选型用 S 族（配对）"),
    )
    fig.tight_layout()
    P.save(fig, "fig1_scaling")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/phase1_constants.json")
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    main(a.out, not a.no_fig)
