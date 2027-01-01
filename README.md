# rossby-inr — Choosing Fourier-feature bandwidths for sparse SSH mapping: from QG snapshots to simulated altimetry

**Rossby-radius-constrained Fourier-feature implicit neural representations (INRs) for sparse
ocean reconstruction, with a verifier-grounded human–agent observation-design loop.**

The research design is in
[`docs/plan.md`](docs/plan.md); the literature check that validated and amended it is in
[`docs/validation.md`](docs/validation.md). The compiled report is `paper/main.pdf`; a Chinese
version in the CCL 2025 Chinese template is `paper-zh/main.pdf`.

## Core idea

The Fourier-feature bandwidth sigma of a coordinate network sets which spatial scales it can
represent (its NTK bandwidth). We test whether it can be set, instead of grid-searched per
region, from physical lengths and times that are known *before* seeing the truth: the first baroclinic
deformation radius `Rd`, the observation spacing `Delta_obs`, the revisit interval `Delta_t_obs`
and the eddy velocity scale `U_eff = sqrt(U_rms^2 + (beta_c Rd^2)^2)`.
Two candidate forms are implemented in `src/rossby_inr/bandwidth.py`:

```
# envelope written in the project plan ("min")
sigma_x = kappa * min(alpha / Rd, beta / Delta_obs)
sigma_t = min(sigma_x * U_eff, kappa * beta / Delta_t_obs)   # dispersion, capped by revisits
# geometric-mean law ("geo"), chosen on QG family S (a selection set, not a test set)
sigma_x = kappa * C / sqrt(Rd * Delta_obs)
sigma_t = kappa * C / sqrt((Rd / U_eff) * Delta_t_obs)
```

The constants are fitted once on idealised quasi-geostrophic (QG) turbulence
(`results/phase1_constants.json`) and then frozen; kappa = 1 keeps them (PG-FF, PG-FF-geo), and
PG-FF-kappa / PG-FF-geo-kappa rescale all constants of their rule by one factor chosen on the 37N
box with the same truth access as the tuned baselines.

## Main results (corrected protocols; details and caveats in the report)

| Question | Outcome |
|---|---|
| RQ1/RQ2 QG snapshots | The optimum depends on both Rd and Delta_obs, with a gradual transition. On selection family S the median regret is 5.3 % (geo) vs 26.9 % (min), but seed-paired direct fits show no uniform winner (geo better in 6 of 12). The alpha* collapse criterion (CV < 20 %) holds on the physics-limited branch (15.6 %), not on all curves (45.0 %). |
| RQ3 HYCOM (UTC clock) | Both rules fail with the QG constants (worst two methods in every box). With kappa calibrated at 37N they come within 0.2-4.2 % NRMSE of the FF region-specific reference at 16N and 54N, but FF tuned at 37N transfers as well (+0.0 %, +2.0 %). Rd swaps and the revisit cap change NRMSE by a few per cent at most; SIREN is best in every box. |
| RQ3 NATL60 (local metrics, noon labels) | PG-FF-geo-kappa mu 0.896 vs tuned FF 0.900 and SIREN 0.914; PG-FF-kappa 0.877 (lambda_t 23 d); no map reaches the DUACS lambda_x of 1.42 deg reported on the leaderboard. |
| RQ4 glider OSSE | With shared kinematics, gradient-guided strategies beat 27-28 of 30 random test deployments, by +0.9 to +3.8 % blind-zone RMSE relative to random; the 15 % target is missed, and neither the agent nor the human priors improve on the max-gradient heuristic. |

Archived numbers from the first version (index clock, 00:00 NATL60 labels, unequal glider
kinematics) are kept in `results/phase2.jsonl`, `results/phase3_natl60.jsonl` and
`results/phase3_glider.jsonl`; `docs/decisions/0001-corrected-clocks-as-primary-protocol.md`
records why the corrected protocols are primary.

## Layout

| Path | Content |
|---|---|
| `src/rossby_inr/qg.py` | two-layer QG pseudo-spectral solver (PyTorch, pyqg conventions) |
| `src/rossby_inr/inr.py` | batched ensembles of FF-MLP / power-law FF / SIREN networks |
| `src/rossby_inr/bandwidth.py` | the physics-guided bandwidth rules |
| `src/rossby_inr/verifier.py` | deterministic JSON verifier (NRMSE, lambda_x, vorticity, Okubo–Weiss hotspots) |
| `src/rossby_inr/sampling.py` | Argo-like points, nadir tracks, altimeter constellation, glider paths |
| `src/rossby_inr/baselines.py` | Gaussian optimal interpolation (OI) |
| `src/rossby_inr/rd.py`, `hycom.py` | deformation-radius atlases, HYCOM subsetting |
| `scripts/` | one script per experiment phase (see below) |
| `tests/` | unit + physics tests (energy conservation, analytic baroclinic growth rate, …) |
| `paper/` | LaTeX report (Copernicus *Ocean Science* class) |
| `paper-zh/` | Chinese report (CCL 2025 Chinese template, XeLaTeX); shares numbers and bibliography with `paper/` |
| `figures/drawio/` | schematic sources (draw.io; `*-zh` = Chinese) |
| `figures/generated-zh/` | the generated figures with Chinese labels |
| `logs/human_agent_trace.jsonl` | auditable human–agent loop trace |

## Reproduce

There are three paths, from cheapest to most expensive. Archived and corrected protocols write to
separate files (see `docs/decisions/0001-corrected-clocks-as-primary-protocol.md`), so reruns never
mix them; result files are appended to, so delete a file before regenerating it from scratch.

**1. Typeset only** (no Python, no GPU): the generated tables, figures and
`paper/generated/numbers.tex` are committed.

```bash
make -C paper && make -C paper-zh                              # pdflatex / XeLaTeX + ctex
```

**2. Regenerate numbers, tables and figures from the committed results** (CPU; needs the raw data
for the map panels):

```bash
uv sync && uv run pytest
uv run python scripts/analyze_phase1.py         # QG constants, S-family regret, Fig. 1
uv run python scripts/figures_phase2.py         # Table 1, ranking figure, maps, ablations, clock table, kappa
uv run python scripts/figures_phase3.py         # glider figure, Table 2
uv run python scripts/mechanism.py mechanism policy
uv run python scripts/make_numbers.py           # paper/generated/numbers.tex
for s in analyze_phase1.py figures_phase2.py figures_phase3.py "mechanism.py mechanism policy"; do
  FIG_LANG=zh uv run python scripts/$s           # Chinese labels -> figures/generated-zh/
done
```

**3. Rerun the experiments** (RTX 4060 laptop GPU: about 1 h for Phase 1 per family, 3 h for
Phase 2 plus 1 h for the kappa sensitivity, 3 h for the glider OSSE):

```bash
# Phase 1: QG truth and bandwidth sweeps (family S: Rd 15 and 40 km, mask indices 1,3,5,7,9)
uv run python scripts/gen_qg.py --family L --nx 512 --L 2e6     # likewise --family S
FAM=L scripts/queue_phase1.sh 10 15 25 40
FAM=S scripts/queue_phase1.sh 15:1,3,5,7,9 40:1,3,5,7,9
uv run python scripts/analyze_phase1.py
uv run python scripts/phase1_seed_paired.py                      # seed-paired check of geo vs min
# Phase 2: HYCOM on the UTC clock (default) -> results/phase2_utc.jsonl
uv run python scripts/fetch_hycom.py
for s in tune calibrate oracle transfer ablate counterfactual kappa_sens; do
  uv run python scripts/phase2_transfer.py --stage $s --oi-device cpu
done
uv run python scripts/mechanism.py compute                       # temporal mechanism fits
# Phase 3: NATL60 (noon labels) and the glider OSSE (feasible kinematics)
uv run python scripts/prep_natl60.py
uv run python scripts/phase3_natl60.py --oi-device cpu           # -> results/phase3_natl60_noon.jsonl
for split in test dev; do
  uv run python scripts/phase3_glider.py --arm baselines --episodes $split --random-reps 10
  uv run python scripts/phase3_glider.py --arm agent_only --version v2 --episodes $split
  uv run python scripts/phase3_glider.py --arm human_agent --version v2 --episodes $split
done
for arm in agent_only human_agent; do  # intermediate development rounds
  for v in v0 v1; do uv run python scripts/phase3_glider.py --arm $arm --version $v --episodes dev; done
done
uv run python scripts/phase3_glider.py --arm human_agent --version v1 --episodes test  # post-hoc check
# archived protocols (frozen; their grids are recorded in the result files):
#   phase2_transfer.py --clock index  -> results/phase2.jsonl (+ results/phase2_oracle.jsonl)
#   phase3_natl60.py --time-offset 0 --tuned-from results/phase2.jsonl -> results/phase3_natl60.jsonl
# method schematic (data thumbnails -> draw.io -> PDF with text converted to outlines)
uv run python scripts/schematic.py && FIG_LANG=zh uv run python scripts/schematic.py
for f in method method-zh; do
  xvfb-run -a drawio -x -f pdf --crop -o /tmp/$f.pdf figures/drawio/$f.drawio
  pdftocairo -pdf /tmp/$f.pdf /tmp/$f.cairo.pdf
  gs -q -o figures/drawio/$f.pdf -sDEVICE=pdfwrite -dNoOutputFonts /tmp/$f.cairo.pdf
done
```

The glider development rounds (`--version v0`, `v1`) were chosen under the archived protocol
(`results/phase3_glider.jsonl`; `docs/validation.md` and the trace record how) and are re-scored
with the shared feasible planner in `results/phase3_glider_corrected.jsonl`, together with a
post-hoc test run of human+agent v1 that is not part of the frozen comparison.

Every number quoted in the report is generated from `results/` by `scripts/make_numbers.py`;
the generated figures and tables are committed so that CI can compile the report without GPUs.

Data are downloaded into `data/raw` (git-ignored); see `docs/data.md` for sources and licences.

## Citation

Liu, S., Wang, Q., Wang, W., Wu, G., Yang, P., Yao, Y. and Zhang, C. (2026): Choosing
Fourier-feature bandwidths for sparse SSH mapping: from QG snapshots to simulated altimetry,
course research report, code and data at https://github.com/WALKERKILLER/rossby-inr.

## Licence

- Code (`src/`, `scripts/`, `tests/`, the CI workflow and the build files) is released under the
  MIT License (`LICENSE`).
- The reports in `paper/` and `paper-zh/` (sources and PDFs), the figures in `figures/`, the result
  files in `results/`, the documentation in `docs/` and the decision trace in `logs/` are released
  under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
  `LICENSE-CC-BY-4.0.txt`).
- Third-party files keep their own terms: the Copernicus class, bibliography style and
  configuration in `paper/` (Copernicus Publications), the LaTeX support files in
  `paper/localtex/` (LPPL), the CCL 2025 template files in `paper-zh/`, the icons in
  `figures/drawio/icons/` (see `ATTRIBUTION.md` there) and the governance scripts from repo-seed
  (MIT, see `NOTICE`).
- External datasets are not redistributed; their sources, citations and terms are listed in
  `docs/data.md`, and figures derived from them should also credit those sources.
