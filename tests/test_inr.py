import numpy as np
import torch

from rossby_inr.baselines import gaussian_oi
from rossby_inr.inr import EncodingSpec, FitConfig, fit_ensemble, sample_frequencies


def test_frequency_bandwidths():
    B = sample_frequencies(EncodingSpec("ff", sigma_x=0.05, sigma_t=0.2), 4096, 3)
    assert abs(B[:2].std().item() - 0.05) < 0.005
    assert abs(B[2].std().item() - 0.2) < 0.02
    P = sample_frequencies(EncodingSpec("pl", sigma_x=0.05), 4096, 2)
    r = torch.sqrt(P[0] ** 2 + P[1] ** 2)
    assert r.max().item() <= 0.1 + 1e-6


def test_ensemble_members_are_independent_and_fit():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 100, size=(400, 2))
    y = np.sin(2 * np.pi * x[:, 0] / 50) * np.cos(2 * np.pi * x[:, 1] / 50)
    specs = [EncodingSpec("ff", sigma_x=s, seed=i) for i, s in enumerate([0.0002, 0.02])]
    cfg = FitConfig(iters=400, lr=3e-3, device="cpu")
    pred = fit_ensemble(specs, x, y, x, cfg, hidden=64, n_feat=64)
    err = np.sqrt(((pred - y[None]) ** 2).mean(1))
    assert pred.shape == (2, 400)
    # too-low bandwidth cannot represent a 50 km wave; matched bandwidth can
    assert err[1] < 0.2 < err[0]


def test_siren_and_lap_reg_run():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 100, size=(200, 2))
    y = np.sin(2 * np.pi * x[:, 0] / 60)
    cfg = FitConfig(iters=50, lr=1e-3, device="cpu", lap_reg=0.1, n_colloc=64)
    p = fit_ensemble(
        [EncodingSpec("siren", sigma_x=0.01, seed=0), EncodingSpec("siren", sigma_x=0.02, seed=1)],
        x,
        y,
        x,
        cfg,
        hidden=32,
    )
    assert np.isfinite(p).all()


def test_oi_interpolates_observations():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 100, size=(150, 2))
    y = np.sin(x[:, 0] / 15)
    p = gaussian_oi(x, y, x, Lx=10.0, noise=1e-6, device="cpu")
    np.testing.assert_allclose(p, y, atol=1e-3)
