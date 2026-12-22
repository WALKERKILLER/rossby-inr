"""Two-layer quasi-geostrophic pseudo-spectral solver (PyTorch).

Equations and conventions follow ``pyqg.QGModel`` (Abernathey et al.):

    q1 = lap(psi1) + F1 (psi2 - psi1),   q2 = lap(psi2) + F2 (psi1 - psi2)
    dq_i/dt + J(psi_i, q_i) + U_i dq_i/dx + Qy_i dpsi_i/dx = -delta_i2 rek lap(psi2)

with F1 = 1 / (rd^2 (1 + delta)), F2 = delta F1, delta = H1/H2,
Qy1 = beta + F1 (U1 - U2), Qy2 = beta - F2 (U1 - U2).
Time stepping is third-order Adams-Bashforth with an exponential spectral filter.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

OMEGA = 7.2921e-5
EARTH_RADIUS = 6.371e6
GRAVITY = 9.81


@dataclass
class QGParams:
    nx: int = 256
    L: float = 1.0e6
    rd: float = 15.0e3
    delta: float = 0.25
    U1: float = 0.025
    U2: float = 0.0
    beta: float = 1.5e-11
    rek: float = 5.787e-7
    dt: float = 3600.0
    f0: float = 1.0e-4
    filterfac: float = 23.6

    @property
    def F1(self) -> float:
        return 1.0 / (self.rd**2 * (1.0 + self.delta))

    @property
    def F2(self) -> float:
        return self.delta * self.F1

    @property
    def dx(self) -> float:
        return self.L / self.nx

    def criticality(self) -> float:
        """Ratio F2 (U1-U2) / beta; baroclinic instability requires > 1."""
        return self.F2 * (self.U1 - self.U2) / self.beta if self.beta > 0 else math.inf

    def to_dict(self) -> dict:
        return asdict(self)


def latitude_params(lat_deg: float, rd: float, **kw) -> QGParams:
    """Beta-plane parameters at a given latitude (f0, beta from Earth rotation)."""
    phi = math.radians(lat_deg)
    f0 = 2 * OMEGA * math.sin(phi)
    beta = 2 * OMEGA * math.cos(phi) / EARTH_RADIUS
    return QGParams(rd=rd, f0=f0, beta=beta, **kw)


class QGModel:
    def __init__(self, p: QGParams, device: str = "cpu", dtype=torch.float64, seed: int = 0):
        self.p = p
        self.device = torch.device(device)
        self.dtype = dtype
        self.cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
        n, dx = p.nx, p.dx
        k1 = 2 * math.pi * torch.fft.fftfreq(n, d=dx, dtype=dtype, device=self.device)
        k2 = 2 * math.pi * torch.fft.rfftfreq(n, d=dx, dtype=dtype, device=self.device)
        self.l, self.k = torch.meshgrid(k1, k2, indexing="ij")  # shape (n, n//2+1)
        self.ik = 1j * self.k
        self.il = 1j * self.l
        self.wv2 = self.k**2 + self.l**2
        # Inversion matrix q = M psi, solved per wavenumber.
        F1, F2 = p.F1, p.F2
        a11, a12 = -self.wv2 - F1, torch.full_like(self.wv2, F1)
        a21, a22 = torch.full_like(self.wv2, F2), -self.wv2 - F2
        det = a11 * a22 - a12 * a21
        det[0, 0] = 1.0
        self.inv = (
            torch.stack([torch.stack([a22, -a12]), torch.stack([-a21, a11])]) / det
        )  # (2, 2, n, n/2+1)
        self.inv[:, :, 0, 0] = 0.0
        self.M = torch.stack([torch.stack([a11, a12]), torch.stack([a21, a22])])
        self.U = torch.tensor([p.U1, p.U2], dtype=dtype, device=self.device)[:, None, None]
        self.Qy = torch.tensor(
            [p.beta + F1 * (p.U1 - p.U2), p.beta - F2 * (p.U1 - p.U2)],
            dtype=dtype,
            device=self.device,
        )[:, None, None]
        cphi = 0.65 * math.pi
        wvx = torch.sqrt((self.k * dx) ** 2 + (self.l * dx) ** 2)
        filt = torch.exp(-p.filterfac * (wvx - cphi) ** 4)
        filt[wvx <= cphi] = 1.0
        self.filtr = filt
        g = torch.Generator(device="cpu").manual_seed(seed)
        q0 = 1e-7 * torch.randn((2, n, n), generator=g, dtype=dtype).to(self.device)
        self.qh = torch.fft.rfft2(q0)
        self.qh[:, 0, 0] = 0.0
        self.t = 0.0
        self.tc = 0
        self._hist: list[torch.Tensor] = []

    # -- state helpers ---------------------------------------------------------
    def invert(self, qh: torch.Tensor) -> torch.Tensor:
        return torch.einsum("ijxy,jxy->ixy", self.inv.to(self.cdtype), qh)

    def set_q(self, q: np.ndarray | torch.Tensor) -> None:
        q = torch.as_tensor(q, dtype=self.dtype, device=self.device)
        self.qh = torch.fft.rfft2(q)
        self.qh[:, 0, 0] = 0.0
        self._hist.clear()

    def set_psi(self, psi: np.ndarray | torch.Tensor) -> None:
        psi = torch.as_tensor(psi, dtype=self.dtype, device=self.device)
        ph = torch.fft.rfft2(psi)
        self.set_q(
            torch.fft.irfft2(
                torch.einsum("ijxy,jxy->ixy", self.M.to(self.cdtype), ph), s=psi.shape[-2:]
            )
        )

    @property
    def psi(self) -> np.ndarray:
        n = self.p.nx
        return torch.fft.irfft2(self.invert(self.qh), s=(n, n)).cpu().numpy()

    @property
    def q(self) -> np.ndarray:
        n = self.p.nx
        return torch.fft.irfft2(self.qh, s=(n, n)).cpu().numpy()

    # -- dynamics ------------------------------------------------------------
    def tendency(self, qh: torch.Tensor) -> torch.Tensor:
        n = self.p.nx
        ph = self.invert(qh)
        q = torch.fft.irfft2(qh, s=(n, n))
        u = torch.fft.irfft2(-self.il * ph, s=(n, n))
        v = torch.fft.irfft2(self.ik * ph, s=(n, n))
        uqh = torch.fft.rfft2(u * q)
        vqh = torch.fft.rfft2(v * q)
        dq = -(self.ik * uqh + self.il * vqh) - self.ik * self.U * qh - self.ik * self.Qy * ph
        dq[1] = dq[1] + self.p.rek * self.wv2 * ph[1]
        dq[:, 0, 0] = 0.0
        return dq

    def step(self) -> None:
        dt = self.p.dt
        dq = self.tendency(self.qh)
        self._hist.insert(0, dq)
        h = self._hist
        if len(h) == 1:
            incr = dt * h[0]
        elif len(h) == 2:
            incr = dt * (1.5 * h[0] - 0.5 * h[1])
        else:
            incr = dt * (23.0 / 12.0 * h[0] - 16.0 / 12.0 * h[1] + 5.0 / 12.0 * h[2])
        del h[3:]
        self.qh = self.filtr * (self.qh + incr)
        self.t += dt
        self.tc += 1

    def run(self, nsteps: int, check_every: int = 500) -> None:
        for i in range(nsteps):
            self.step()
            if check_every and (i + 1) % check_every == 0 and not torch.isfinite(self.qh).all():
                raise FloatingPointError(f"QG model blew up at step {self.tc}")

    def cfl(self) -> float:
        """Advective CFL number max(|u| + |U|) dt / dx over both layers."""
        n = self.p.nx
        ph = self.invert(self.qh)
        u = torch.fft.irfft2(-self.il * ph, s=(n, n)) + self.U
        v = torch.fft.irfft2(self.ik * ph, s=(n, n))
        return float((u.abs() + v.abs()).max()) * self.p.dt / self.p.dx

    def set_dt(self, dt: float) -> None:
        """Change the time step; Adams-Bashforth history is restarted."""
        self.p.dt = dt
        self._hist.clear()

    # -- diagnostics -----------------------------------------------------------
    def energy(self) -> tuple[float, float]:
        """Layer-weighted kinetic and available potential energy per unit mass (m^2 s^-2)."""
        n, p = self.p.nx, self.p
        ph = self.invert(self.qh)
        norm = n**4
        w = torch.ones_like(self.wv2)
        w[:, 1:-1] = 2.0  # rfft half-plane weights (n even)
        H = torch.tensor([p.delta / (1 + p.delta), 1 / (1 + p.delta)], device=self.device)
        ke_l = 0.5 * (w * self.wv2 * ph.abs() ** 2).sum(dim=(-2, -1)) / norm
        ke = float((H.to(self.dtype) * ke_l).sum())
        ape = float(0.5 * p.F1 * H[0] * (w * (ph[0] - ph[1]).abs() ** 2).sum() / norm)
        return ke, ape

    def upper_ke_spectrum(self) -> tuple[np.ndarray, np.ndarray]:
        n = self.p.nx
        ph = self.invert(self.qh)[0]
        return isotropic_spectrum_from_rfft(
            0.5 * self.wv2 * ph.abs() ** 2 / n**4, self.k, self.l, self.p.dx
        )

    def ssh(self) -> np.ndarray:
        """Upper-layer SSH anomaly eta = f0 psi1 / g (m)."""
        return self.p.f0 * self.psi[0] / GRAVITY


def isotropic_spectrum_from_rfft(field_h2, k, l, dx):
    """Radially bin a half-plane (rfft) spectral density."""
    w = torch.ones_like(field_h2)
    w[:, 1:-1] = 2.0
    kk = torch.sqrt(k**2 + l**2).flatten().cpu().numpy()
    val = (w * field_h2).flatten().cpu().numpy()
    dk = float(k[0, 1] - k[0, 0])
    kmax = math.pi / dx
    edges = np.arange(0.5 * dk, kmax + dk, dk)
    idx = np.digitize(kk, edges)
    spec = np.bincount(idx, weights=val, minlength=len(edges) + 1)[1 : len(edges)] / dk
    kc = 0.5 * (edges[1:] + edges[:-1])
    return kc, spec


def energy_containing_scale(kc: np.ndarray, spec: np.ndarray) -> float:
    """L_E = 2 pi / k_centroid, with k_centroid = int k E dk / int E dk."""
    kcen = float((kc * spec).sum() / spec.sum())
    return 2 * math.pi / kcen
