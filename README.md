# rossby-inr — Scaling bandwidth by physics

**Rossby-radius-constrained Fourier-feature implicit neural representations (INRs) for sparse
ocean reconstruction, with a verifier-grounded human–agent observation-design loop.**

Course project for *AI and Physics* (ocean science track). The research design is in
[`docs/plan.md`](docs/plan.md); the literature check that validated and amended it is in
[`docs/validation.md`](docs/validation.md). The compiled report is `paper/main.pdf`.

## Core idea

The Fourier-feature bandwidth sigma of a coordinate network sets which spatial scales it can
represent (its NTK bandwidth). Instead of grid-searching sigma per region, we set it from two
physical lengths that are known *before* seeing the truth:

```
sigma_x = min(alpha / Rd, beta / Delta_obs)      # deformation radius vs. sampling interval
sigma_t = sigma_x * sqrt(U_rms^2 + (beta_c Rd^2)^2)   # advection / long-Rossby-wave speed
```

`alpha`, `beta` are fitted once on idealised quasi-geostrophic (QG) turbulence and then frozen.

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
| `figures/drawio/` | schematic sources (draw.io) |
| `logs/human_agent_trace.jsonl` | auditable human–agent loop trace |

## Reproduce

```bash
uv sync                                  # Python 3.12, CUDA torch if available
uv run pytest                            # tests
uv run python scripts/gen_qg.py --family L --nx 512 --L 2e6   # Phase 1 truth (QG)
uv run python scripts/phase1_scaling.py --family L --n-snap 2 # bandwidth sweeps
uv run python scripts/analyze_phase1.py                       # scaling law + Fig. 1
uv run python scripts/fetch_hycom.py                          # Phase 2 data (HYCOM)
uv run python scripts/phase2_transfer.py --stage tune|transfer|ablate|counterfactual
make -C paper                                                  # report
```

Data are downloaded into `data/raw` (git-ignored); see `docs/data.md` for sources and licences.
