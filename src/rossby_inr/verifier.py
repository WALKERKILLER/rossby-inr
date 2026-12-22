"""Deterministic physics verifier: one JSON diagnostic package per reconstruction.

All model comparisons in this repository go through :func:`verify`. Metrics:

* ``rmse`` / ``nrmse`` (RMSE normalised by the truth standard deviation)
* ``effective_resolution_km``: lambda_x where NSR(k) = PSD(pred-true)/PSD(true) first reaches 0.5
* ``vorticity_corr``: Pearson correlation of the Laplacian (relative vorticity up to g/f)
* ``high_k_tail_overshoot_db``: 10 log10 of predicted/true power above ``k_tail``
* ``blind_zone_error_ratio``: RMSE where distance-to-observation > ``blind_km`` over RMSE elsewhere
* ``top_error_hotspots``: largest error patches labelled with Okubo-Weiss regime and obs gap
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np

from .sampling import distance_to_obs


def _window(ny: int, nx: int) -> np.ndarray:
    return np.outer(np.hanning(ny), np.hanning(nx))


def isotropic_psd(field: np.ndarray, dx: float, periodic: bool = True):
    """Radially averaged 2-D power spectral density. Returns (k [rad/unit], psd)."""
    f = np.asarray(field, float)
    f = f - f.mean()
    ny, nx = f.shape
    if not periodic:
        # remove plane trend, then taper
        yy, xx = np.mgrid[0:ny, 0:nx]
        A = np.c_[xx.ravel(), yy.ravel(), np.ones(nx * ny)]
        coef, *_ = np.linalg.lstsq(A, f.ravel(), rcond=None)
        f = f - (A @ coef).reshape(ny, nx)
        w = _window(ny, nx)
        f = f * w / math.sqrt((w**2).mean())
    F = np.fft.fft2(f)
    P = np.abs(F) ** 2 * dx * dx / (nx * ny)
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=dx)
    K = np.sqrt(kx[None, :] ** 2 + ky[:, None] ** 2)
    dk = 2 * np.pi / (max(nx, ny) * dx)
    kmax = np.pi / dx
    edges = np.arange(0.5 * dk, kmax + 0.5 * dk, dk)
    idx = np.digitize(K.ravel(), edges)
    num = np.bincount(idx, weights=P.ravel(), minlength=len(edges) + 1)[1 : len(edges)]
    cnt = np.bincount(idx, minlength=len(edges) + 1)[1 : len(edges)]
    kc = 0.5 * (edges[1:] + edges[:-1])
    # ring-mean power times ring circumference: 1-D spectral density up to a constant
    psd = np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0) * 2 * np.pi * kc
    return kc, psd


def effective_resolution(truth, pred, dx, periodic=True, threshold=0.5) -> float:
    """Wavelength (unit of dx) where NSR first exceeds ``threshold`` going from large scales."""
    k, pt = isotropic_psd(truth, dx, periodic)
    _, pe = isotropic_psd(pred - truth, dx, periodic)
    nsr = pe / np.maximum(pt, 1e-30)
    above = np.nonzero(nsr >= threshold)[0]
    if len(above) == 0:
        return float(2 * dx)  # resolved down to the grid scale
    i = above[0]
    if i == 0:
        return float(2 * np.pi / k[0])
    # log-linear interpolation of the crossing
    x0, x1 = math.log(k[i - 1]), math.log(k[i])
    y0, y1 = nsr[i - 1], nsr[i]
    kx = math.exp(x0 + (threshold - y0) * (x1 - x0) / (y1 - y0 + 1e-30))
    return float(2 * np.pi / kx)


def effective_resolution_stack(truth, pred, dx, periodic=False, threshold=0.5) -> float:
    """As :func:`effective_resolution` but with PSDs averaged over a stack of 2-D maps."""
    k, pt = isotropic_psd(truth[0], dx, periodic)
    pt = np.zeros_like(pt)
    pe = np.zeros_like(pt)
    for a, b in zip(truth, pred, strict=True):
        pt += isotropic_psd(a, dx, periodic)[1]
        pe += isotropic_psd(b - a, dx, periodic)[1]
    nsr = pe / np.maximum(pt, 1e-30)
    above = np.nonzero(nsr >= threshold)[0]
    if len(above) == 0:
        return float(2 * dx)
    i = above[0]
    if i == 0:
        return float(2 * np.pi / k[0])
    x0, x1 = math.log(k[i - 1]), math.log(k[i])
    kx = math.exp(x0 + (threshold - nsr[i - 1]) * (x1 - x0) / (nsr[i] - nsr[i - 1] + 1e-30))
    return float(2 * np.pi / kx)


def laplacian(field: np.ndarray, dx: float, periodic=True) -> np.ndarray:
    if periodic:
        ny, nx = field.shape
        kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=dx)
        K2 = kx[None, :] ** 2 + ky[:, None] ** 2
        return np.real(np.fft.ifft2(-K2 * np.fft.fft2(field)))
    gy, gx = np.gradient(field, dx)
    return np.gradient(gx, dx, axis=1) + np.gradient(gy, dx, axis=0)


def okubo_weiss(psi: np.ndarray, dx: float, periodic=True) -> np.ndarray:
    """W = s_n^2 + s_s^2 - zeta^2 from a streamfunction-like field (u=-psi_y, v=psi_x)."""
    if periodic:
        ny, nx = psi.shape
        kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)[None, :]
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=dx)[:, None]
        P = np.fft.fft2(psi)

        def d(op):
            return np.real(np.fft.ifft2(op * P))

        pxx, pyy, pxy = d(-kx * kx), d(-ky * ky), d(-kx * ky)
    else:
        py, px = np.gradient(psi, dx)
        pxx = np.gradient(px, dx, axis=1)
        pyy = np.gradient(py, dx, axis=0)
        pxy = np.gradient(px, dx, axis=0)
    # u = -psi_y, v = psi_x  ->  s_n = u_x - v_y = -2 psi_xy, s_s = v_x + u_y = psi_xx - psi_yy
    sn = -2 * pxy
    ss = pxx - pyy
    zeta = pxx + pyy
    return sn**2 + ss**2 - zeta**2


def high_k_overshoot_db(truth, pred, dx, k_tail, periodic=True) -> float:
    k, pt = isotropic_psd(truth, dx, periodic)
    _, pp = isotropic_psd(pred, dx, periodic)
    sel = k >= k_tail
    if not sel.any():
        return 0.0
    return float(10 * np.log10((pp[sel].sum() + 1e-30) / (pt[sel].sum() + 1e-30)))


def error_hotspots(err, ow, dgap, dx, n=3, patch=8):
    """Top-``n`` patches of mean squared error with Okubo-Weiss regime and observation gap."""
    ny, nx = err.shape
    out = []
    e2 = err**2
    sig = ow.std() + 1e-30
    for j0 in range(0, ny - patch + 1, patch):
        for i0 in range(0, nx - patch + 1, patch):
            sl = (slice(j0, j0 + patch), slice(i0, i0 + patch))
            w = float(ow[sl].mean()) / sig
            regime = "eddy_core" if w < -0.2 else ("strain_front" if w > 0.2 else "background")
            out.append(
                {
                    "x_km": float((i0 + patch / 2) * dx),
                    "y_km": float((j0 + patch / 2) * dx),
                    "mse": float(e2[sl].mean()),
                    "ow_regime": regime,
                    "obs_gap_km": float(dgap[sl].mean()),
                }
            )
    out.sort(key=lambda r: -r["mse"])
    return out[:n]


def verify(
    truth: np.ndarray,
    pred: np.ndarray,
    mask: np.ndarray,
    dx: float,
    periodic: bool = True,
    blind_km: float | None = None,
    k_tail: float | None = None,
    meta: dict | None = None,
    dgap: np.ndarray | None = None,
) -> dict:
    """Return the standard diagnostic package (all lengths in the unit of ``dx``, usually km)."""
    truth = np.asarray(truth, float)
    pred = np.asarray(pred, float)
    err = pred - truth
    std = float(truth.std())
    dgap = distance_to_obs(mask, dx, periodic) if dgap is None else dgap
    blind_km = float(2 * np.median(dgap[dgap > 0])) if blind_km is None else blind_km
    blind = dgap > blind_km
    near = ~blind
    rmse_blind = float(np.sqrt((err[blind] ** 2).mean())) if blind.any() else float("nan")
    rmse_near = float(np.sqrt((err[near] ** 2).mean())) if near.any() else float("nan")
    k_tail = (np.pi / (2 * float(dgap.mean()) + dx)) if k_tail is None else k_tail
    zt, zp = laplacian(truth, dx, periodic), laplacian(pred, dx, periodic)
    ow = okubo_weiss(truth, dx, periodic)
    rmse = float(np.sqrt((err**2).mean()))
    out = {
        "rmse": rmse,
        "nrmse": rmse / (std + 1e-30),
        "effective_resolution_km": effective_resolution(truth, pred, dx, periodic),
        "vorticity_corr": float(np.corrcoef(zt.ravel(), zp.ravel())[0, 1]),
        "high_k_tail_overshoot_db": high_k_overshoot_db(truth, pred, dx, k_tail, periodic),
        "blind_zone_error_ratio": rmse_blind / (rmse_near + 1e-30),
        "blind_km": blind_km,
        "obs_fraction": float(mask.mean()),
        "mean_obs_gap_km": float(dgap.mean()),
        "top_error_hotspots": error_hotspots(err, ow, dgap, dx),
    }
    if meta:
        out = {**meta, **out}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify a reconstruction against truth (.npy files)")
    ap.add_argument("--truth", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--dx", type=float, required=True, help="grid spacing in km")
    ap.add_argument("--nonperiodic", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    res = verify(
        np.load(a.truth),
        np.load(a.pred),
        np.load(a.mask).astype(bool),
        a.dx,
        periodic=not a.nonperiodic,
    )
    txt = json.dumps(res, indent=2)
    if a.out:
        with open(a.out, "w") as f:
            f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
