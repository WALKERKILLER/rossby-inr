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


def phase2(num):
    rows = jl("phase2.jsonl")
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
        num[f"Lx{k}"] = f"{r['eff_res_km']:.0f}"
        num[f"Vc{k}"] = f"{r['vorticity_corr']:.2f}"
        num[f"Os{k}"] = f"{r['high_k_tail_overshoot_db']:+.0f}"
        if "physics" in r and "sigma_x" in r:
            num[f"Sx{k}"] = f"{1e4 * r['sigma_x']:.1f}"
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
    # per-box oracle FF (own truth): an upper bound for every bandwidth rule
    for r in jl("phase2_oracle.jsonl"):
        if r["stage"] != "oracle":
            continue
        k = REG[r["region"]]
        num[f"Nr{k}Oracle"] = f"{r['nrmse']:.3f}"
        num[f"Lx{k}Oracle"] = f"{r['eff_res_km']:.0f}"
        for meth in ("PG-FF-kappa (calibrated@MID)", "FF (tuned@MID)", "OI (tuned@MID)"):
            b = tr.get((r["region"], meth))
            if b:  # excess over the oracle, NRMSE and lambda_x (%)
                num[f"Ex{k}{METH[meth]}"] = f"{round(100 * (b['nrmse'] / r['nrmse'] - 1)):d}"
                num[f"ExLx{k}{METH[meth]}"] = (
                    f"{round(100 * (b['eff_res_km'] / r['eff_res_km'] - 1)):d}"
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


def natl60(num):
    seen = {}
    for r in jl("phase3_natl60.jsonl"):
        seen.setdefault(r["method"], r)
    for meth, k in METH.items():
        r = seen.get(meth)
        if r:
            num[f"NatMu{k}"] = f"{r['mu_rmse']:.3f}"
            num[f"NatLx{k}"] = f"{r['lambda_x_deg']:.2f}"
            num[f"NatLt{k}"] = f"{r['lambda_t_days']:.1f}"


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
    for tag, name in (("cap", "Cap"), ("disp", "Disp")):
        r = 100 * c[f"t_rmse_{tag}"]
        num[f"MechNr{name}"] = f"{float(c[f't_nrmse_{tag}']):.2f}"
        num[f"MechRmseZero{name}"] = f"{r[0]:.1f}"
        num[f"MechRmseFar{name}"] = f"{np.nanmean(r[1:]):.1f}"
    num["MechStCap"] = f"{c['t_st'][0]:.4f}"
    num["MechStDisp"] = f"{c['t_st'][1]:.4f}"


def glider(num):
    rows = jl("phase3_glider.jsonl")
    if not rows:
        return
    import numpy as np

    def per_episode(policy, split, key="blind_rmse_gain_pct"):
        eps = sorted({r["episode"] for r in rows if r["split"] == split})
        out = []
        for e in eps:
            v = [
                r[key]
                for r in rows
                if r["split"] == split and r["policy"] == policy and r["episode"] == e
            ]
            if v:
                out.append(float(np.mean(v)))
        return out

    names = {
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
    for pol, k in names.items():
        for split in ("dev", "test"):
            v = per_episode(pol, split)
            if v:
                num[f"Gl{k}{split.capitalize()}"] = f"{np.mean(v):+.1f}"
                num[f"GlMin{k}{split.capitalize()}"] = f"{min(v):+.1f}"
                num[f"GlMax{k}{split.capitalize()}"] = f"{max(v):+.1f}"
    rnd = [
        r["blind_rmse_gain_pct"] for r in rows if r["split"] == "test" and r["policy"] == "Random"
    ]
    if rnd:
        num["GlRandTestSd"] = f"{np.std(rnd):.1f}"
        num["GlRandTestN"] = f"{len(rnd)}"
        best = per_episode("agent_only:v2", "test")
        if best:
            num["GlAgTwoAboveRand"] = f"{100 * np.mean(np.array(rnd) < np.mean(best)):.0f}"


def main():
    num = {}
    c = json.loads((RES / "phase1_constants.json").read_text())
    m = {r["model"]: r for r in c["models"]}
    num["NcasesL"] = f"{c['n_cases_L']}"
    num["Cgeo"] = f"{c['C']:.3f}"
    num["CvC"] = f"{100 * c['cv_C_rd']:.0f}"
    num["CvCLE"] = f"{100 * c['cv_C_le']:.0f}"
    num["CvAlpha"] = f"{100 * c['cv_alpha_rd']:.0f}" if c.get("cv_alpha_rd") else "--"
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
    phase2(num)
    natl60(num)
    mechanism(num)
    glider(num)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in sorted(num.items())]
    OUT.write_text(
        "% generated by scripts/make_numbers.py; do not edit\n" + "\n".join(lines) + "\n"
    )
    print(f"{len(num)} numbers -> {OUT}")


if __name__ == "__main__":
    main()
