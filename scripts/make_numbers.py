"""Write paper/generated/numbers.tex: every number quoted in the text, read from results/."""

from __future__ import annotations

import json
from pathlib import Path

RES = Path("results")
OUT = Path("paper/generated/numbers.tex")


def jl(path):
    p = RES / path
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


REG = {"LOW_16N": "Low", "MID_37N": "Mid", "HIGH_54N": "High"}
METH = {
    "OI (tuned@MID)": "OI",
    "FF (tuned@MID)": "FF",
    "SIREN (tuned@MID)": "Siren",
    "PG-FF (ours)": "Pg",
    "PG-FF-kappa (calibrated@MID)": "Pgk",
    "PG-FF-geo-kappa (calibrated@MID)": "Pga",
    "PG-FF-geo (ours)": "Pgg",
}


def phase2(num, src="phase2_utc.jsonl", pre=""):
    """HYCOM numbers; ``pre="Idx"`` writes the archived index-clock run for the appendix."""
    rows = jl(src)
    if not rows:
        return
    num = _Prefixed(num, pre)
    cal = {}
    for r in rows:
        if r["stage"] == "calibrate" and (
            r["method"] not in cal or r["nrmse"] < cal[r["method"]]["nrmse"]
        ):
            cal[r["method"]] = r
    if "pgff" in cal:
        num["KappaMin"] = f"{cal['pgff']['kappa']:.2f}"
        num["KappaGeo"] = f"{cal['pgff_alt']['kappa']:.2f}"
    tr = {(r["region"], r["method"]): r for r in rows if r["stage"] == "transfer"}
    for (reg, meth), r in tr.items():
        if meth not in METH:
            continue
        k = REG[reg] + METH[meth]
        num[f"Nr{k}"] = f"{r['nrmse']:.3f}"
        if "nrmse_std" in r:
            num[f"NrSd{k}"] = f"{r['nrmse_std']:.3f}"
            num[f"LxSd{k}"] = f"{r['eff_res_km_std']:.0f}"
        num[f"Lx{k}"] = f"{r['eff_res_km']:.0f}"
        num[f"Vc{k}"] = f"{r['vorticity_corr']:.2f}"
        num[f"Os{k}"] = f"{r['high_k_tail_overshoot_db']:+.0f}"
        if "physics" in r and "sigma_x" in r:
            num[f"Sx{k}"] = f"{1e4 * r['sigma_x']:.1f}"
            num[f"St{k}"] = f"{r['sigma_t']:.4f}"
            num[f"SxL{k}"] = f"{1000 * r['sigma_x']:.2f}"  # cycles across the 1000 km box
    for reg in ("LOW_16N", "HIGH_54N"):
        pk = tr.get((reg, "PG-FF-kappa (calibrated@MID)"))
        for meth in ("FF (tuned@MID)", "OI (tuned@MID)", "SIREN (tuned@MID)"):
            b = tr.get((reg, meth))
            if pk and b:
                k = REG[reg] + METH[meth]
                num[f"GainNr{k}"] = f"{round(100 * (1 - pk['nrmse'] / b['nrmse'])):d}"
                num[f"GainLx{k}"] = f"{round(100 * (1 - pk['eff_res_km'] / b['eff_res_km'])):d}"
    ab_key = {
        "Rd frozen at MID": "RdFrozen",
        "sampling frozen at MID": "SampFrozen",
        "geometric-mean law": "GeoLaw",
        "fixed sigma_t (tuned@MID)": "FixedSt",
        "fixed sigma_t (rule value @MID)": "FixedStRule",
        "sigma_t dispersion only": "NoCap",
        "power-law spectrum": "PowerLaw",
        "+ Laplacian loss": "Lap",
        "Rd = LaCasce surface mode": "LaCasce",
        "Rd swapped from LOW_16N": "SwapLow",
        "Rd swapped from MID_37N": "SwapMid",
        "Rd swapped from HIGH_54N": "SwapHigh",
    }
    for r in rows:
        if r["stage"] in ("ablate", "counterfactual") and r["method"] in ab_key:
            b = tr[(r["region"], "PG-FF-kappa (calibrated@MID)")]
            k = ab_key[r["method"]] + REG[r["region"]]
            num[f"AbNr{k}"] = f"{round(100 * (r['nrmse'] / b['nrmse'] - 1)):+d}"
            num[f"AbLx{k}"] = f"{round(100 * (r['eff_res_km'] / b['eff_res_km'] - 1)):+d}"
            num[f"AbNrAbs{k}"] = f"{r['nrmse']:.3f}"
            num[f"AbLxAbs{k}"] = f"{r['eff_res_km']:.0f}"
    # region-specific grid-search reference (FF tuned on each box's own truth); approximate,
    # searched with one seed, so a rule can come out slightly below it
    orc = [r for r in rows if r["stage"] == "oracle"]
    if not orc:  # archived index-clock run kept it in a separate file
        orc = [r for r in jl("phase2_oracle.jsonl") if r["stage"] == "oracle"] if pre else []
    for r in orc:
        k = REG[r["region"]]
        num[f"Nr{k}Oracle"] = f"{r['nrmse']:.3f}"
        num[f"Lx{k}Oracle"] = f"{r['eff_res_km']:.0f}"
        num[f"Sx{k}Oracle"] = f"{1e4 * r['sigma_x']:.1f}"
        num[f"St{k}Oracle"] = f"{r['sigma_t']:.3f}"
        num[f"SxL{k}Oracle"] = f"{1000 * r['sigma_x']:.2f}"
        for meth in METH:
            b = tr.get((r["region"], meth))
            if b:  # excess over the reference, NRMSE and lambda_x (%)
                num[f"Ex{k}{METH[meth]}"] = f"{100 * (b['nrmse'] / r['nrmse'] - 1):+.1f}"
                num[f"ExLx{k}{METH[meth]}"] = (
                    f"{round(100 * (b['eff_res_km'] / r['eff_res_km'] - 1)):+d}"
                )
    for reg, key in (("LOW_16N", "Low"), ("MID_37N", "Mid"), ("HIGH_54N", "High")):
        r = tr.get((reg, "PG-FF-kappa (calibrated@MID)"))
        if r and "physics_kappa" in r:
            ph = r["physics_kappa"]
            num[f"Rd{key}"] = f"{ph['rd_km']:.0f}"
            num[f"Dobs{key}"] = f"{ph['delta_obs_km']:.0f}"
            num[f"Dt{key}"] = f"{ph['dt_obs_day']:.1f}"
            num[f"Urms{key}"] = f"{ph['urms_km_day']:.0f}"
            num[f"Cr{key}"] = f"{ph['cR_km_day']:.1f}"
            num[f"St{key}Pgk"] = f"{ph['sigma_t']:.4f}"
            num[f"StDisp{key}Pgk"] = f"{ph['sigma_t_dispersion_only']:.4f}"
    # kappa sensitivity (three seeds per value): best kappa per box and the NRMSE cost of using
    # the kappa calibrated at 37N instead
    ks = [r for r in rows if r["stage"] == "kappa_sens"]
    for m, rule, tname in (
        ("pgff", "Min", "PG-FF-kappa (calibrated@MID)"),
        ("pgff_alt", "Geo", "PG-FF-geo-kappa (calibrated@MID)"),
    ):
        for reg in REG:
            rr = [r for r in ks if r["method"] == m and r["region"] == reg]
            sel = tr.get((reg, tname))
            if not rr or sel is None:
                continue
            b = min(rr, key=lambda r: r["nrmse"])
            k = rule + REG[reg]
            num[f"KsBest{k}"] = f"{b['kappa']:.2f}"
            num[f"KsBestNr{k}"] = f"{b['nrmse']:.3f}"
            num[f"KsLoss{k}"] = f"{100 * (sel['nrmse'] / b['nrmse'] - 1):.1f}"
    tune = [r for r in rows if r["stage"] == "tune"]
    for m, k in (("ff", "FF"), ("siren", "Siren")):
        t = [r for r in tune if r["method"] == m]
        if t:
            b = min(t, key=lambda r: r["nrmse"])
            num[f"Tune{k}Sx"] = f"{1e4 * b['sigma_x']:.1f}"
            num[f"Tune{k}St"] = f"{b['sigma_t']:.3f}"
    t = [r for r in tune if r["method"] == "ff"]
    if t:  # best FF error over sigma_t at each sigma_x of the 37N grid, relative to the minimum
        gmin = min(r["nrmse"] for r in t)
        best = {}
        for r in t:
            best[r["sigma_x"]] = min(best.get(r["sigma_x"], 9.0), r["nrmse"])
        sx = sorted(best)
        flat = [x for x in sx if best[x] <= 1.02 * gmin]
        num["TuneFFFlatSx"] = f"{1e4 * max(flat):.1f}"
        nxt = [x for x in sx if x > max(flat)][:2]
        for name, x in zip(("A", "B"), nxt, strict=False):
            num[f"TuneFFSx{name}"] = f"{1e4 * x:.0f}"
            num[f"TuneFFEx{name}"] = f"{round(100 * (best[x] / gmin - 1)):d}"
    t = [r for r in tune if r["method"] == "oi"]
    if t:
        b = min(t, key=lambda r: r["nrmse"])
        num["TuneOILx"], num["TuneOILt"] = f"{b['Lx']:.0f}", f"{b['Lt']:.0f}"
        num["TuneNOI"] = f"{len(t)}"
    num["TuneNFF"] = f"{sum(r['method'] == 'ff' for r in tune)}"
    num["TuneNSiren"] = f"{sum(r['method'] == 'siren' for r in tune)}"


class _Prefixed(dict):
    """Write-through view that prefixes every key (archived runs share the macro names)."""

    def __init__(self, base, pre):
        super().__init__()
        self.base, self.pre = base, pre

    def __setitem__(self, k, v):
        self.base[self.pre + k] = v


def natl60(num, src="phase3_natl60_noon.jsonl", pre=""):
    num = _Prefixed(num, pre)
    seen = {}
    for r in jl(src):
        seen.setdefault(r["method"], r)
    for meth, k in METH.items():
        r = seen.get(meth)
        if r:
            num[f"NatMu{k}"] = f"{r['mu_rmse']:.3f}"
            num[f"NatLx{k}"] = f"{r['lambda_x_deg']:.2f}"
            num[f"NatLt{k}"] = f"{r['lambda_t_days']:.1f}"
            if "mu_rmse_std" in r:
                num[f"NatMuSd{k}"] = f"{r['mu_rmse_std']:.3f}"


def hycom_truth(num):
    """Frame-to-frame jumps of the box-mean SSH in the scored HYCOM window (cm)."""
    import sys

    import numpy as np

    sys.path.insert(0, "scripts")
    from phase2_transfer import EVAL, load

    for reg, key in REG.items():
        ssh = load(reg)[0][EVAL]
        m = ssh.mean(axis=(1, 2))
        num[f"FrameMeanSd{key}"] = f"{100 * m.std():.1f}"
        num[f"FrameMeanJump{key}"] = f"{100 * np.abs(np.diff(m)).max():.1f}"
        num[f"SpatialSd{key}"] = f"{100 * ssh.std(axis=(1, 2)).mean():.1f}"


def mechanism(num):
    """Controlled experiments of scripts/mechanism.py (fig_mechanism)."""
    p = RES / "mechanism.npz"
    if not p.exists():
        return
    import numpy as np

    c = np.load(p)
    f, pred = c["qg_truth"], c["qg_pred"]
    for k, name in enumerate(("Low", "Opt", "High")):
        num[f"MechQg{name}"] = f"{np.sqrt(np.mean((pred[k] - f) ** 2)) / f.std():.2f}"
    num["MechDobs"] = f"{float(c['qg_dobs']):.0f}"
    if "t_rmse_pooled_cap" not in c:
        return
    tags = (("cap", "Cap"), ("disp", "Disp"), ("midst", "MidSt"), ("ff", "FF"))
    for tag, name in tags:
        r = 100 * c[f"t_rmse_{tag}"]
        num[f"MechNr{name}"] = f"{float(c[f't_nrmse_{tag}']):.3f}"
        num[f"MechRmseZero{name}"] = f"{r[0]:.1f}"
        num[f"MechRmseFar{name}"] = f"{100 * float(c[f't_rmse_pooled_{tag}']):.1f}"  # pooled 1-8 d
        num[f"MechRmseFarEq{name}"] = f"{np.mean(r[1:8]):.1f}"  # equal weight per 1-day bin
        num[f"MechRmseBeyond{name}"] = f"{r[8]:.1f}"
        num[f"MechRmseNever{name}"] = f"{r[9]:.1f}"
    fr = 100 * c["t_frac"]
    num["MechFracZero"] = f"{fr[0]:.1f}"
    num["MechFracNear"] = f"{fr[:8].sum():.1f}"
    num["MechFracBeyond"] = f"{fr[8]:.1f}"
    num["MechFracNever"] = f"{fr[9]:.1f}"
    num["MechStCap"] = f"{c['t_st'][0]:.4f}"
    num["MechStDisp"] = f"{c['t_st'][1]:.4f}"


GL_NAMES = {
    "Random": "Rand",
    "Max-gradient": "Grad",
    "Max-variance": "Var",
    "agent_only:v0": "AgZero",
    "agent_only:v1": "AgOne",
    "agent_only:v2": "AgTwo",
    "human_agent:v0": "HaZero",
    "human_agent:v1": "HaOne",
    "human_agent:v2": "HaTwo",
}


def glider(num, src="phase3_glider_corrected.jsonl", pre=""):
    """Blind-zone gains g (vs satellite-only, %) and paired changes vs random paths.

    Per episode, r is the mean gain of the random paths; a policy's RMSE relative to random is
    100 (g - r) / (100 - r). Summaries average the episodes with equal weight.
    """
    rows = jl(src)
    if not rows:
        return
    import numpy as np

    num = _Prefixed(num, pre)
    for split in ("dev", "test"):
        S = split.capitalize()
        eps = sorted({r["episode"] for r in rows if r["split"] == split})
        rmean, rsd, rall = {}, [], {}
        for e in eps:
            v = [
                r["blind_rmse_gain_pct"]
                for r in rows
                if r["split"] == split and r["episode"] == e and r["policy"] == "Random"
            ]
            if v:
                rmean[e] = float(np.mean(v))
                rsd.append(float(np.std(v, ddof=1)))
                rall[e] = v
        if rsd:
            num[f"GlRandSd{S}Max"] = f"{max(rsd):.1f}"
            num[f"GlRandSd{S}Min"] = f"{min(rsd):.1f}"
            n_rand = sum(r["split"] == split and r["policy"] == "Random" for r in rows)
            num[f"GlRandN{S}"] = f"{n_rand // len(rsd)}"
        num[f"GlNEp{S}"] = f"{len(eps)}"
        for pol, k in GL_NAMES.items():
            g, rel = [], []
            for e in eps:
                v = [
                    r["blind_rmse_gain_pct"]
                    for r in rows
                    if r["split"] == split and r["episode"] == e and r["policy"] == pol
                ]
                if not v:
                    continue
                g.append(float(np.mean(v)))
                if e in rmean:
                    rel.append(100 * (g[-1] - rmean[e]) / (100 - rmean[e]))
            if not g:
                continue
            if pol != "Random" and len(g) == len(eps) and all(e in rall for e in eps):
                # random deployments of the same episode that this strategy beats
                num[f"GlBeatsRand{k}{S}"] = (
                    f"{sum(x < gi for e, gi in zip(eps, g, strict=True) for x in rall[e])}"
                )
                num[f"GlRandPairs{S}"] = f"{sum(len(rall[e]) for e in eps)}"
            num[f"Gl{k}{S}"] = f"{np.mean(g):+.2f}"
            num[f"GlMin{k}{S}"] = f"{min(g):+.2f}"
            num[f"GlMax{k}{S}"] = f"{max(g):+.2f}"
            if rel and pol != "Random":
                num[f"GlRel{k}{S}"] = f"{np.mean(rel):+.2f}"
                num[f"GlRelMin{k}{S}"] = f"{min(rel):+.2f}"
                num[f"GlRelMax{k}{S}"] = f"{max(rel):+.2f}"
                num[f"GlRelWins{k}{S}"] = f"{sum(x > 0 for x in rel)}"
                for e, x in zip(eps, rel, strict=False):
                    num[f"GlRel{k}{S}D{_word(e)}"] = f"{x:+.2f}"


def _word(n):
    """Digits are not allowed in TeX macro names."""
    return "".join("ABCDEFGHIJ"[int(c)] for c in str(n))


def qg_paired(num):
    import pandas as pd

    p = RES / "phase1_seed_paired_summary.csv"
    if not p.exists():
        return
    s = pd.read_csv(p)
    num["QgPairGeoWins"] = f"{int(s.geo_wins.sum())}"
    num["QgPairN"] = f"{int(s.n_seeds.sum())}"
    num["QgPairSameMin"] = f"{int((s.archived_grid_index == s.paired_grid_index).sum())}"
    num["QgPairCases"] = f"{len(s)}"
    for _, r in s.iterrows():
        k = f"{_word(r.rd_km)}{r['mask'].capitalize()}"
        num[f"QgPairGeo{k}"] = f"{r.direct_geo_nrmse:.3f}"
        num[f"QgPairMin{k}"] = f"{r.direct_min_nrmse:.3f}"
        num[f"QgPairGrid{k}"] = f"{r.paired_grid_min_nrmse:.3f}"
        num[f"QgPairWins{k}"] = f"{int(r.geo_wins)}"
        for arm in ("geo", "min"):
            ex = 100 * (r[f"direct_{arm}_nrmse"] / r.paired_grid_min_nrmse - 1)
            num[f"QgPairEx{arm.capitalize()}{k}"] = f"{ex:+.0f}"


def main():
    num = {}
    c = json.loads((RES / "phase1_constants.json").read_text())
    m = {r["model"]: r for r in c["models"]}
    num["NcasesL"] = f"{c['n_cases_L']}"
    num["Cgeo"] = f"{c['C']:.3f}"
    num["CvC"] = f"{100 * c['cv_C_rd']:.1f}"
    num["CvCLE"] = f"{100 * c['cv_C_le']:.1f}"
    num["CvAlpha"] = f"{100 * c['cv_alpha_rd']:.1f}"
    num["CvAlphaAll"] = f"{100 * c['cv_alpha_rd_all']:.1f}"
    num["CvAlphaCurve"] = f"{100 * c['cv_alpha_rd_per_curve']:.1f}"
    num["CvAlphaAllCurve"] = f"{100 * c['cv_alpha_rd_all_per_curve']:.1f}"
    num["CvCCurve"] = f"{100 * c['cv_C_rd_per_curve']:.1f}"
    num["NPhys"] = f"{c['physics_limited_cases']}"
    for rd, n in c["physics_limited_cases_by_rd"].items():
        num[f"NPhys{_word(rd)}"] = f"{n}"
    for rd, v in c["S_regret"].items():
        w = {"15": "Fifteen", "40": "Forty", "all": "All"}[rd]
        num[f"SWinsGeo{w}"] = f"{v['geo_wins']}"
        num[f"SN{w}"] = f"{v['n']}"
        num[f"SPairMed{w}"] = f"{v['paired_median_geo_minus_min_pct']:.1f}"
        num[f"SPNinetyGeo{w}"] = f"{v['geo_p90_pct']:.0f}"
        num[f"SPNinetyMin{w}"] = f"{v['min_p90_pct']:.0f}"
    num["AlphaMin"] = f"{c['alpha']:.3f}"
    num["BetaMin"] = f"{c['beta']:.3f}"
    fp = m["free power law"]["params"]
    num["ExpRd"] = f"{fp[1]:.2f}"
    num["ExpDobs"] = f"{fp[2]:.2f}"
    for key, name in (
        ("min(Rd, Delta_obs)", "Min"),
        ("geometric mean", "Geo"),
        ("geometric mean (L_E)", "GeoLE"),
        ("free power law", "Free"),
        ("Rd only", "RdOnly"),
        ("Delta_obs only", "DobsOnly"),
    ):
        r = m[key]
        num[f"Rms{name}"] = f"{r['rms_log']:.2f}"
        num[f"Reg{name}"] = f"{100 * r['median_regret']:.1f}"
        num[f"RegP{name}"] = f"{100 * r['p90_regret']:.0f}"
        if "S_median_regret" in r:
            num[f"RegS{name}"] = f"{100 * r['S_median_regret']:.1f}"
            num[f"RegSP{name}"] = f"{100 * r['S_p90_regret']:.0f}"
            for rd, v in r.get("S_median_regret_by_rd", {}).items():
                word = {"15": "Fifteen", "40": "Forty"}.get(rd, "Other")
                num[f"RegS{word}{name}"] = f"{100 * v:.1f}"
    lr = c["le_over_rd_by_rd"]
    num["LErdMin"] = f"{min(lr.values()):.1f}"
    num["LErdMax"] = f"{max(lr.values()):.1f}"
    num["Form"] = c["form"]
    qg_paired(num)
    phase2(num)
    phase2(num, "phase2.jsonl", "Idx")  # archived index-clock protocol (appendix)
    natl60(num)
    natl60(num, "phase3_natl60.jsonl", "Zero")  # archived 00:00 labels (appendix)
    mechanism(num)
    hycom_truth(num)
    glider(num)
    glider(num, "phase3_glider.jsonl", "Arch")  # archived kinematics and dev rounds
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # zero without a sign; a typographic minus for negative numbers (a bare "-" is a hyphen)
    num = {
        k: v.lstrip("+-") if v.lstrip("+-") in ("0", "0.0", "0.00") else v for k, v in num.items()
    }
    num = {
        k: "\\ensuremath{-}" + v[1:] if v[:1] == "-" and v[1:2].isdigit() else v
        for k, v in num.items()
    }
    lines = [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(num.items())]
    OUT.write_text(
        "% generated by scripts/make_numbers.py; do not edit\n" + "\n".join(lines) + "\n"
    )
    print(f"{len(num)} numbers -> {OUT}")


if __name__ == "__main__":
    main()
