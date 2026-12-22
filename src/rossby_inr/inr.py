"""Ensembles of coordinate networks trained in parallel (one batched forward pass).

* ``ff``    Fourier-feature MLP, B ~ N(0, sigma^2) per coordinate (Tancik et al. 2020)
* ``pl``    Fourier-feature MLP with isotropic power-law radial frequencies on (0, k_max]
* ``siren`` sine-activated MLP (Sitzmann et al. 2020) with first-layer scale omega0

Frequencies are expressed in cycles per unit of the *physical* coordinate (e.g. cycles/km and
cycles/day); coordinates are fed unnormalised except for centring, so a bandwidth chosen from a
physical length (Rd, Delta_obs) transfers between domains without retuning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

# Adam learning rates: SIREN needs a smaller step (Sitzmann et al. 2020 use 1e-4).
DEFAULT_LR = {"ff": 1e-3, "pl": 1e-3, "siren": 1e-4}


@dataclass
class EncodingSpec:
    """Per-member spatial/temporal bandwidths (cycles per coordinate unit)."""

    kind: str = "ff"  # ff | pl | siren
    sigma_x: float = 0.01
    sigma_t: float = 0.0
    slope: float = 3.0  # power-law exponent for kind="pl" (p(k) ~ k^-slope above k_min)
    seed: int = 0


def sample_frequencies(spec: EncodingSpec, n_feat: int, d_in: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(spec.seed)
    d_sp = 2 if d_in >= 2 else d_in
    if spec.kind == "ff":
        B = torch.randn(d_in, n_feat, generator=g, dtype=torch.float64)
        B[:d_sp] *= spec.sigma_x
    elif spec.kind == "pl":
        # radial frequency with density ~ k^-s on [k_min, k_max], k_max = 2 sigma_x
        kmax = 2.0 * spec.sigma_x
        kmin = kmax / 64.0
        u = torch.rand(n_feat, generator=g, dtype=torch.float64)
        s = spec.slope
        if abs(s - 1.0) < 1e-9:
            r = kmin * (kmax / kmin) ** u
        else:
            a, b = kmin ** (1 - s), kmax ** (1 - s)
            r = (a + u * (b - a)) ** (1 / (1 - s))
        th = 2 * math.pi * torch.rand(n_feat, generator=g, dtype=torch.float64)
        B = torch.zeros(d_in, n_feat, dtype=torch.float64)
        B[0], B[1] = r * torch.cos(th), r * torch.sin(th)
        if d_in > 2:
            B[2:] = torch.randn(d_in - 2, n_feat, generator=g, dtype=torch.float64)
    else:
        raise ValueError(spec.kind)
    if d_in > 2:
        B[2:] *= spec.sigma_t
    return B.float()


class EnsembleINR(nn.Module):
    """E independent MLPs evaluated with batched matmuls. Input (N, d) -> output (E, N)."""

    def __init__(
        self,
        specs: list[EncodingSpec],
        d_in: int,
        n_feat: int = 128,
        hidden: int = 256,
        depth: int = 4,
        omega0: float = 30.0,
    ):
        super().__init__()
        self.E = len(specs)
        self.kinds = {s.kind for s in specs}
        if len(self.kinds) != 1:
            raise ValueError("one encoding kind per ensemble")
        self.kind = specs[0].kind
        self.d_in = d_in
        self.omega0 = omega0
        widths = []
        if self.kind == "siren":
            # bandwidth of the first sine layer: omega0 * W x with W ~ U(-1/d, 1/d) * scale
            scale = torch.tensor(
                [[s.sigma_x] * min(d_in, 2) + [s.sigma_t] * (d_in - 2) for s in specs],
                dtype=torch.float32,
            )
            self.register_buffer("in_scale", scale[:, None, :])  # (E,1,d)
            widths = [d_in] + [hidden] * (depth - 1) + [1]
        else:
            B = torch.stack([sample_frequencies(s, n_feat, d_in) for s in specs])
            self.register_buffer("B", B)  # (E, d, m)
            widths = [2 * n_feat] + [hidden] * (depth - 1) + [1]
        self.W = nn.ParameterList()
        self.b = nn.ParameterList()
        gens = [torch.Generator().manual_seed(1000 + s.seed) for s in specs]
        for li, (a, o) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            if self.kind == "siren":
                bound = (1 / a) if li == 0 else math.sqrt(6 / a) / omega0
            else:
                bound = 1 / math.sqrt(a)
            w = torch.stack([(torch.rand(a, o, generator=g) * 2 - 1) * bound for g in gens])
            bb = torch.stack([(torch.rand(o, generator=g) * 2 - 1) / math.sqrt(a) for g in gens])
            self.W.append(nn.Parameter(w))
            self.b.append(nn.Parameter(bb[:, None, :]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (N, d) shared by all members, or (E, N, d) member-specific."""
        n = len(self.W)
        xe = x if x.dim() == 3 else x[None].expand(self.E, -1, -1)
        if self.kind == "siren":
            # first-layer weights ~ U(-1/d, 1/d) have std 1/(d sqrt 3); rescale so that the
            # pre-activation frequency std equals sigma (cycles/unit), as for FF networks
            h = xe * (2 * math.pi * self.in_scale * math.sqrt(3) * self.d_in / self.omega0)
            for i in range(n - 1):
                h = torch.bmm(h, self.W[i]) + self.b[i]
                h = torch.sin(self.omega0 * h)
            return (torch.bmm(h, self.W[-1]) + self.b[-1])[..., 0]
        with torch.autocast(xe.device.type, enabled=False):
            # phases reach O(10^2) rad: keep the projection in fp32 even under autocast
            proj = 2 * math.pi * torch.bmm(xe.float(), self.B)
        h = torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)
        for i in range(n - 1):
            h = nn.functional.silu(torch.bmm(h, self.W[i]) + self.b[i])
        return (torch.bmm(h, self.W[-1]) + self.b[-1])[..., 0]


@dataclass
class FitConfig:
    iters: int = 2000
    lr: float = 1e-3
    weight_decay: float = 0.0
    lap_reg: float = 0.0  # weak vorticity-variance penalty at collocation points
    n_colloc: int = 2048
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    log_every: int = 0
    amp: bool = False  # fp16 autocast for hidden-layer matmuls (CUDA only)
    history: list = field(default_factory=list)


def fit_ensemble(
    specs: list[EncodingSpec],
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    x_eval: np.ndarray,
    cfg: FitConfig | None = None,
    domain_lo: np.ndarray | None = None,
    domain_hi: np.ndarray | None = None,
    **model_kw,
) -> np.ndarray:
    """Fit E members to the same observations and return predictions (E, N_eval).

    Coordinates are centred (not rescaled). Targets are standardised by the observation std.
    ``lap_reg`` adds mean(|lap f|^2) over random collocation points inside the domain box,
    normalised by its value at initialisation (weak smoothness / vorticity prior).
    """
    cfg = cfg or FitConfig()
    dev = torch.device(cfg.device)
    x_obs = np.asarray(x_obs, np.float64)
    centre = x_obs.mean(0)
    mu, sd = float(np.mean(y_obs)), float(np.std(y_obs) + 1e-12)
    xo = torch.tensor(x_obs - centre, dtype=torch.float32, device=dev)
    yo = torch.tensor((np.asarray(y_obs) - mu) / sd, dtype=torch.float32, device=dev)
    model = EnsembleINR(specs, d_in=x_obs.shape[1], **model_kw).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.iters, eta_min=cfg.lr * 0.02)
    if cfg.lap_reg > 0:
        lo = torch.tensor(
            (domain_lo if domain_lo is not None else x_obs.min(0)) - centre,
            dtype=torch.float32,
            device=dev,
        )
        hi = torch.tensor(
            (domain_hi if domain_hi is not None else x_obs.max(0)) - centre,
            dtype=torch.float32,
            device=dev,
        )
    lap0 = None
    use_amp = cfg.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    torch.backends.cuda.matmul.allow_tf32 = True
    for it in range(cfg.iters):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(xo)
        loss_e = ((out.float() - yo[None]) ** 2).mean(1)  # per member
        loss = loss_e.sum()
        if cfg.lap_reg > 0:
            xc = lo + (hi - lo) * torch.rand(model.E, cfg.n_colloc, len(lo), device=dev)
            xc.requires_grad_(True)
            f = model(xc)
            # members and points are independent, so d(sum f)/dxc is the per-point gradient
            g = torch.autograd.grad(f.sum(), xc, create_graph=True)[0]
            lap = 0.0
            for d in range(2):
                lap = lap + torch.autograd.grad(g[..., d].sum(), xc, create_graph=True)[0][..., d]
            pen = (lap**2).mean(1)  # per member
            if lap0 is None:
                lap0 = pen.detach() + 1e-12
            loss = loss + cfg.lap_reg * (pen / lap0).sum()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        if cfg.log_every and it % cfg.log_every == 0:
            cfg.history.append(loss_e.detach().cpu().numpy())
    model.eval()
    xe = torch.tensor(np.asarray(x_eval, np.float64) - centre, dtype=torch.float32, device=dev)
    outs = []
    step = max(2048, 131072 // len(specs))  # bounds eval memory for large ensembles
    with torch.no_grad():
        for i in range(0, len(xe), step):
            outs.append(model(xe[i : i + step]))
    return torch.cat(outs, dim=1).cpu().numpy() * sd + mu
