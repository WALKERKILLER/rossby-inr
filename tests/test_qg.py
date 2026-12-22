import math

import numpy as np
import pytest
import torch

from rossby_inr.qg import QGModel, QGParams, energy_containing_scale, latitude_params


def test_inversion_roundtrip():
    m = QGModel(QGParams(nx=32))
    rng = np.random.default_rng(0)
    psi = rng.standard_normal((2, 32, 32))
    psi -= psi.mean(axis=(1, 2), keepdims=True)
    m.set_psi(psi)
    np.testing.assert_allclose(m.psi, psi, atol=1e-10)


def test_inviscid_energy_conservation():
    # no mean flow, no beta, no drag, no filter: KE + APE must be conserved
    p = QGParams(nx=64, U1=0.0, U2=0.0, beta=0.0, rek=0.0, filterfac=0.0, dt=600.0)
    m = QGModel(p, seed=1)
    rng = np.random.default_rng(1)
    k = np.fft.fftfreq(64)[:, None] ** 2 + np.fft.fftfreq(64)[None, :] ** 2
    spec = np.exp(-k / 0.002)  # smooth, well-resolved initial condition
    psi = np.real(np.fft.ifft2(spec * np.fft.fft2(rng.standard_normal((2, 64, 64)))))
    m.set_psi(1e4 * psi / np.abs(psi).max())
    e0 = sum(m.energy())
    m.run(300)
    e1 = sum(m.energy())
    assert abs(e1 - e0) / e0 < 1e-4


def _analytic_growth(p: QGParams, k: float) -> float:
    F1, F2 = p.F1, p.F2
    M = np.array([[-(k**2) - F1, F1], [F2, -(k**2) - F2]])
    U = np.diag([p.U1, p.U2])
    Qy = np.diag([p.beta + F1 * (p.U1 - p.U2), p.beta - F2 * (p.U1 - p.U2)])
    A = np.linalg.solve(M, k * U @ M + k * Qy)
    return float(np.max(np.linalg.eigvals(A).imag))


def test_linear_baroclinic_growth_rate():
    p = QGParams(nx=64, rek=0.0, U1=0.05, beta=1.0e-11, dt=900.0)
    m = QGModel(p)
    n = 4  # zonal mode number
    k = 2 * math.pi * n / p.L
    sigma = _analytic_growth(p, k)
    assert sigma > 0
    x = np.arange(64) * p.dx
    psi = np.zeros((2, 64, 64))
    psi[0] = np.cos(k * x)[None, :]
    psi[1] = 0.3 * np.sin(k * x)[None, :]
    m.set_psi(1e-3 * psi)
    amp = []
    t = []
    for _ in range(40):
        m.run(50, check_every=0)
        ph = np.fft.rfft2(m.psi[0])
        amp.append(abs(ph[0, n]))
        t.append(m.t)
    rate = np.polyfit(t[-15:], np.log(amp[-15:]), 1)[0]
    assert rate == pytest.approx(sigma, rel=0.03)


def test_latitude_params_and_criticality():
    p = latitude_params(45.0, rd=15e3, U1=0.2, delta=0.5)
    assert p.f0 == pytest.approx(2 * 7.2921e-5 * math.sin(math.pi / 4))
    assert p.criticality() > 1


def test_energy_containing_scale_of_single_peak():
    kc = np.linspace(1e-6, 1e-3, 500)
    k0 = 2 * math.pi / 100e3
    spec = np.exp(-(((kc - k0) / (0.02 * k0)) ** 2))
    assert energy_containing_scale(kc, spec) == pytest.approx(100e3, rel=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    p = QGParams(nx=32)
    a, b = QGModel(p, device="cpu"), QGModel(p, device="cuda")
    a.run(20)
    b.run(20)
    np.testing.assert_allclose(a.psi, b.psi, rtol=1e-6, atol=1e-12)
