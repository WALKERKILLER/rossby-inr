"""Classical optimal interpolation (OI / kriging) with a separable Gaussian covariance."""

from __future__ import annotations

import numpy as np
import torch


def gaussian_oi(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    x_eval: np.ndarray,
    Lx: float,
    Lt: float | None = None,
    noise: float = 0.05,
    device: str | None = None,
    periodic_box: float | None = None,
) -> np.ndarray:
    """Simple-kriging OI with C = exp(-r^2/(2 Lx^2) - dt^2/(2 Lt^2)) and relative noise.

    Coordinates columns: (x, y[, t]). ``periodic_box`` wraps x/y distances (doubly periodic QG).
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    xo = torch.tensor(np.asarray(x_obs, float), dtype=torch.float64, device=dev)
    xe = torch.tensor(np.asarray(x_eval, float), dtype=torch.float64, device=dev)
    mu = float(np.mean(y_obs))
    yo = torch.tensor(np.asarray(y_obs, float) - mu, dtype=torch.float64, device=dev)
    scale = torch.ones(xo.shape[1], dtype=torch.float64, device=dev)
    scale[:2] = 1.0 / Lx
    if xo.shape[1] > 2:
        scale[2:] = 1.0 / (Lt if Lt else 1e9)

    def cov(a, b):
        if periodic_box is None:
            # squared scaled distance via a GEMM (cdist); in-place ops keep one n x m buffer
            d = torch.cdist(a * scale, b * scale)
            return d.square_().mul_(-0.5).exp_()
        d = a[:, None, :] - b[None, :, :]
        d[..., :2] = d[..., :2] - periodic_box * torch.round(d[..., :2] / periodic_box)
        return torch.exp(-0.5 * ((d * scale) ** 2).sum(-1))

    C = cov(xo, xo)
    C.diagonal().add_(noise)
    w = torch.linalg.solve(C, yo)
    out = []
    for i in range(0, len(xe), 8192):
        out.append(cov(xe[i : i + 8192], xo) @ w)
    return torch.cat(out).cpu().numpy() + mu
