"""Phase 1 truth data: two-layer QG turbulence at four deformation radii.

Families
  L  latitude-consistent: beta(phi), f0(phi); criticality xi rises poleward
  S  self-similar control: xi and rek*Rd/U fixed, so dynamics differ only by L/Rd
Outputs data/processed/qg_<family>_rd<km>.npz with SSH snapshots, spectra and diagnostics.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from rossby_inr.qg import QGModel, energy_containing_scale, latitude_params

CASES = {  # rd_km: (latitude, xi_L)
    40: (25.0, 1.5),
    25: (35.0, 2.5),
    15: (45.0, 4.0),
    10: (55.0, 6.0),
}
DELTA = 0.5
REK = 5.787e-7


def make_params(family: str, rd_km: float, nx: int, L: float):
    lat, xi = CASES[rd_km]
    rd = rd_km * 1e3
    p = latitude_params(lat, rd=rd, delta=DELTA, nx=nx, L=L, rek=REK)
    if family == "S":
        xi = 3.0
    F2 = DELTA / (rd**2 * (1 + DELTA))
    p.U1 = xi * p.beta / F2
    if family == "S":
        # match rek * Rd / U to the Rd = 25 km reference case
        lat0, _ = CASES[25]
        p0 = latitude_params(lat0, rd=25e3, delta=DELTA)
        U0 = 3.0 * p0.beta / (DELTA / (25e3**2 * (1 + DELTA)))
        p.rek = REK * (25e3 / U0) / (rd / p.U1)
    # advective CFL guess: eddy speeds ~ 5 U1
    p.dt = float(min(3600.0, 0.25 * p.dx / (5 * p.U1)))
    return p


def run_case(family, rd_km, nx, L, spin_years, n_snap, snap_days, out_dir, device):
    p = make_params(family, rd_km, nx, L)
    m = QGModel(p, device=device, dtype=torch.float64, seed=int(rd_km))
    day = 86400.0
    steps_per_day = max(1, int(round(day / p.dt)))
    m.set_dt(day / steps_per_day)

    spd0 = steps_per_day

    def advance_day():
        nonlocal steps_per_day
        m.run(steps_per_day, check_every=steps_per_day)
        while m.cfl() > 0.3:
            steps_per_day *= 2
            m.set_dt(day / steps_per_day)
            if steps_per_day > 16 * spd0:
                raise FloatingPointError("dt collapsed: likely numerical instability")

    ke_t, t_days = [], []
    t0 = time.time()
    n_days = int(spin_years * 365)
    for d in range(n_days):
        advance_day()
        if d % 10 == 0:
            ke, ape = m.energy()
            ke_t.append(ke)
            t_days.append(d)
        if d % 100 == 0:
            print(
                f"rd={rd_km} day={d} dt={m.p.dt:.0f} ke={ke:.3e} cfl={m.cfl():.2f} "
                f"wall={time.time() - t0:.0f}s",
                flush=True,
            )
    snaps, specs = [], []
    for _ in range(n_snap):
        for _ in range(int(snap_days)):
            advance_day()
        snaps.append(m.ssh())
        kc, sp = m.upper_ke_spectrum()
        specs.append(sp)
        ke, _ = m.energy()
        ke_t.append(ke)
        t_days.append(m.t / day)
    psi1 = m.psi[0]
    u = -np.gradient(psi1, p.dx, axis=0)
    v = np.gradient(psi1, p.dx, axis=1)
    umax = float(np.sqrt(u**2 + v**2).max())
    spec = np.mean(specs, axis=0)
    LE = energy_containing_scale(kc, spec)
    meta = {
        "family": family,
        "rd_km": rd_km,
        "lat": CASES[rd_km][0],
        "xi": p.criticality(),
        "U1": p.U1,
        "beta": p.beta,
        "f0": p.f0,
        "rek": p.rek,
        "dt": p.dt,
        "L_km": L / 1e3,
        "nx": nx,
        "dx_km": p.dx / 1e3,
        "L_E_km": LE / 1e3,
        "L_E_over_Rd": LE / (rd_km * 1e3),
        "cfl_max": umax * p.dt / p.dx,
        "urms_upper": float(np.sqrt((u**2 + v**2).mean())),
        "wall_s": time.time() - t0,
    }
    out = Path(out_dir) / f"qg_{family}_rd{int(rd_km)}.npz"
    np.savez_compressed(
        out,
        ssh=np.asarray(snaps, np.float32),
        ke_t=np.asarray(ke_t),
        t_days=np.asarray(t_days),
        k=kc / 1e-3,  # rad/km
        ke_spec=spec,
        meta=json.dumps(meta),
    )
    print(json.dumps(meta), flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="L", choices=["L", "S"])
    ap.add_argument("--rd", type=float, nargs="*", default=list(CASES))
    ap.add_argument("--nx", type=int, default=256)
    ap.add_argument("--L", type=float, default=1.0e6)
    ap.add_argument("--spin-years", type=float, default=15.0)
    ap.add_argument("--n-snap", type=int, default=24)
    ap.add_argument("--snap-days", type=float, default=15.0)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for rd in a.rd:
        run_case(a.family, rd, a.nx, a.L, a.spin_years, a.n_snap, a.snap_days, a.out, a.device)


if __name__ == "__main__":
    main()
