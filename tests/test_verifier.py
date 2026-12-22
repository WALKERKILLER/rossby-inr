import json

import numpy as np
import pytest

from rossby_inr.verifier import (
    effective_resolution,
    isotropic_psd,
    laplacian,
    okubo_weiss,
    verify,
)


def _field(n=128, dx=2.0, seed=0, slope=-4.0):
    rng = np.random.default_rng(seed)
    k = np.sqrt(np.fft.fftfreq(n)[:, None] ** 2 + np.fft.fftfreq(n)[None, :] ** 2)
    k[0, 0] = 1.0
    amp = k ** (slope / 2)
    amp[0, 0] = 0
    return np.real(np.fft.ifft2(amp * np.fft.fft2(rng.standard_normal((n, n))))), dx


def test_psd_peak_location():
    n, dx = 128, 1.0
    x = np.arange(n) * dx
    f = np.sin(2 * np.pi * 8 * x / (n * dx))[None, :] * np.ones((n, 1))
    k, p = isotropic_psd(f, dx)
    assert k[np.argmax(p)] == pytest.approx(2 * np.pi * 8 / (n * dx), rel=0.1)


def test_perfect_reconstruction_resolves_grid_scale():
    f, dx = _field()
    assert effective_resolution(f, f, dx) == pytest.approx(2 * dx)


def test_lowpass_reconstruction_resolution_tracks_cutoff():
    f, dx = _field()
    n = f.shape[0]
    kx = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    K = np.sqrt(kx[:, None] ** 2 + kx[None, :] ** 2)
    out = []
    for lam in (16.0, 32.0, 64.0):
        g = np.real(np.fft.ifft2(np.fft.fft2(f) * (K < 2 * np.pi / lam)))
        out.append(effective_resolution(f, g, dx))
    assert out[0] < out[1] < out[2]
    for lam, r in zip((16.0, 32.0, 64.0), out, strict=True):
        assert r == pytest.approx(lam, rel=0.25)


def test_okubo_weiss_signs():
    n, dx = 64, 1.0
    x = (np.arange(n) - n / 2) * dx
    X, Y = np.meshgrid(x, x)
    vortex = np.exp(-(X**2 + Y**2) / 50.0)  # solid-body-like core: W < 0
    w = okubo_weiss(vortex, dx, periodic=False)
    assert w[n // 2, n // 2] < 0
    strain = X * Y  # pure strain streamfunction: W > 0
    ws = okubo_weiss(strain, dx, periodic=False)
    assert ws[n // 2, n // 2] > 0


def test_laplacian_spectral_vs_fd():
    f, dx = _field(slope=-8.0)
    a = laplacian(f, dx, True)
    b = laplacian(f, dx, False)
    assert np.corrcoef(a[4:-4, 4:-4].ravel(), b[4:-4, 4:-4].ravel())[0, 1] > 0.95


def test_verify_package_is_json_serialisable():
    f, dx = _field()
    rng = np.random.default_rng(3)
    mask = rng.random(f.shape) < 0.05
    pred = f + 0.1 * f.std() * rng.standard_normal(f.shape)
    res = verify(f, pred, mask, dx, meta={"region": "test"})
    s = json.dumps(res)
    assert "effective_resolution_km" in s
    assert res["nrmse"] == pytest.approx(0.1, rel=0.1)
    assert len(res["top_error_hotspots"]) == 3
    assert res["region"] == "test"


def test_data_challenge_scores_perfect_and_smoothed():
    from rossby_inr.verifier import data_challenge_scores

    rng = np.random.default_rng(0)
    base = np.stack([_field(n=64, seed=s)[0] for s in range(1)])[0]
    ref = np.stack([np.roll(base, t, axis=1) for t in range(40)])  # eastward drift
    s = data_challenge_scores(ref, ref + 1e-6 * rng.standard_normal(ref.shape), 0.05)
    assert s["mu_rmse"] > 0.99
    k = np.fft.fftfreq(64)
    lowpass = np.real(np.fft.ifft(np.fft.fft(ref, axis=2) * (np.abs(k) < 0.1), axis=2))
    s2 = data_challenge_scores(ref, lowpass, 0.05)
    assert s2["lambda_x_deg"] > s["lambda_x_deg"]
