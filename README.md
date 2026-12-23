# rossby-inr — Deformation radius and observation sampling set the INR bandwidth for SSH mapping

**Rossby-radius-constrained Fourier-feature implicit neural representations (INRs) for sparse
ocean reconstruction, with a verifier-grounded human–agent observation-design loop.**

The research design is in
[`docs/plan.md`](docs/plan.md); the literature check that validated and amended it is in
[`docs/validation.md`](docs/validation.md). The compiled report is `paper/main.pdf`; a Chinese
version in the CCL 2025 Chinese template is `paper-zh/main.pdf`.

## Core idea

The Fourier-feature bandwidth sigma of a coordinate network sets which spatial scales it can
represent (its NTK bandwidth). Instead of grid-searching sigma per region, we set it from
physical lengths and times that are known *before* seeing the truth: the first baroclinic
deformation radius `Rd`, the observation spacing `Delta_obs`, the revisit interval `Delta_t_obs`
and the eddy velocity scale `U_eff = sqrt(U_rms^2 + (beta_c Rd^2)^2)`.
Two candidate forms are implemented in `src/rossby_inr/bandwidth.py`:

```
# pre-registered envelope ("min")
sigma_x = min(alpha / Rd, beta / Delta_obs)
sigma_t = min(sigma_x * U_eff, beta / Delta_t_obs)       # dispersion, capped by revisits
# geometric-mean law ("geo"), selected on held-out QG family S
sigma_x = C / sqrt(Rd * Delta_obs)
sigma_t = C / sqrt((Rd / U_eff) * Delta_t_obs)
```

The constants are fitted once on idealised quasi-geostrophic (QG) turbulence
(`results/phase1_constants.json`) and then frozen; PG-FF-kappa additionally rescales all of them by
one factor kappa chosen on the 37N tuning box with the same oracle access as the baselines.

## Main results (details and caveats in the report)

| Question | Outcome |
|---|---|
| RQ1 scaling law | Optimal sigma follows both Rd and Delta_obs; geometric-mean constant C* varies by ~4 % (CV) across Rd = 10-40 km; median regret on held-out family S: geo 5 %, min 27 %. |
| RQ2 double envelope | Present but smooth: the min envelope over-penalises the transition zone. |
| RQ3 transfer | Zero-tuning PG-FF fails on HYCOM (QG constants are ~3x too high for 10-day revisits). PG-FF-kappa (min), calibrated at 37N only, matches FF tuned on each box's own truth at 16N and 54N (NRMSE 0.363 vs 0.366, 0.472 vs 0.478; 7 % above it in the calibration box) and is best at 54N: NRMSE 0.47 vs 0.52 (FF), lambda_x 244 vs 387 km (-37 %). Ablations attribute most of the gain to the revisit-aware temporal bandwidth sigma_t; Rd swaps cost only 3 %/11 %. |
| NATL60 benchmark | PG-FF-geo-kappa: mu 0.913, lambda_x 1.70 deg, lambda_t 12.5 d, on par with tuned FF/SIREN, below DUACS/4DVarNet. |
| RQ4 glider OSSE | Human+agent policies reach +0.6 % blind-zone RMSE reduction vs nadir-only on held-out days (agent-only overfits to -0.1 %); all within random-path spread; the 15 % target is not met. |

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

```bash
uv sync                                                        # Python 3.12, CUDA torch if available
uv run pytest                                                  # tests
# Phase 1: QG truth, bandwidth sweeps, scaling law (Fig. 1)
uv run python scripts/gen_qg.py --family L --nx 512 --L 2e6    # likewise --family S
FAM=L scripts/queue_phase1.sh 10 15 25 40                      # sweeps (resumable lanes)
uv run python scripts/analyze_phase1.py                        # constants + scaling figure
# Phase 2: HYCOM transfer, ablations, counterfactuals
uv run python scripts/fetch_hycom.py
for s in tune calibrate transfer ablate counterfactual; do
  uv run python scripts/phase2_transfer.py --stage $s
done
uv run python scripts/phase2_transfer.py --stage oracle --out results/phase2_oracle.jsonl  # own-box upper bound
uv run python scripts/figures_phase2.py                        # transfer + ablation figures, Table 1
# Phase 3: NATL60 OSSE benchmark and glider human-agent loop
uv run python scripts/phase3_natl60.py
uv run python scripts/phase3_glider.py --arm baselines --seeds 4          # then agent_only /
uv run python scripts/phase3_glider.py --arm human_agent --version v2 --seeds 4 --episodes test
uv run python scripts/figures_phase3.py                        # glider figure, NATL60 table
uv run python scripts/mechanism.py compute mechanism policy      # mechanism + policy figures
uv run python scripts/make_numbers.py                          # paper/generated/numbers.tex
uv run python scripts/schematic.py                             # method schematic (draw.io source)
xvfb-run -a drawio -x -f pdf --crop -o figures/drawio/method.pdf figures/drawio/method.drawio
make -C paper                                                  # report
# Chinese report: the same figures with Chinese labels (typeset by XeLaTeX with Noto CJK)
for s in analyze_phase1.py figures_phase2.py figures_phase3.py "mechanism.py mechanism policy" schematic.py; do
  FIG_LANG=zh uv run python scripts/$s
done
xvfb-run -a drawio -x -f pdf --crop -o figures/drawio/method-zh.pdf figures/drawio/method-zh.drawio
make -C paper-zh                                               # needs XeLaTeX + ctex
```

Every number quoted in the report is generated from `results/` by `scripts/make_numbers.py`;
the generated figures and tables are committed so that CI can compile the report without GPUs.

Data are downloaded into `data/raw` (git-ignored); see `docs/data.md` for sources and licences.
