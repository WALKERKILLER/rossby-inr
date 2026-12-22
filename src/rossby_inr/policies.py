"""Glider sampling policies: each maps planning features to a reward map + planner settings.

Features (all on the 200x200 evaluation grid, available at deployment time D):
  eta   ensemble-mean SSH reconstruction at day D (nadir data from D-21..D)
  std   ensemble spread at day D
  grad  |grad eta|
  ow    Okubo-Weiss parameter of eta, normalised by its standard deviation
  gap   distance (km) to the nearest *future* nadir observation in D..D+15 (orbits are known)
  rd    deformation radius (km, atlas)
Baselines use one generic feature; the two agent arms are edited round by round (see trace).
"""

from __future__ import annotations

import numpy as np


def _z(a):
    a = np.asarray(a, float)
    return (a - a.mean()) / (a.std() + 1e-12)


def _pos(a):
    a = np.asarray(a, float)
    return (a - a.min()) / (a.max() - a.min() + 1e-12)


def random_policy(f):
    return None, {"random_walk": True}


def max_gradient(f):
    return f["grad"], {}


def max_variance(f):
    return f["std"], {}


# ---- agent-only arm: generic features (std, grad, gap); no Okubo-Weiss, no Rd ------------
AGENT_ONLY = {
    "v0": lambda f: (_pos(f["std"]) * _pos(f["gap"]), {}),
    # r1: v0 starved fronts (gap ~ 0 near tracks), where errors sit -> gradient-led, mild gap bonus
    "v1": lambda f: (_pos(f["grad"]) * (1 + 0.5 * _pos(f["gap"])), {}),
    # r2: the gap bonus cost 0.4 points against pure gradient -> drop it, sharpen the focus
    "v2": lambda f: (_pos(f["grad"]) ** 2, {}),
}

# ---- human-prior + agent arm: may use ow and rd ------------------------------------------
HUMAN_AGENT = {
    "v0": lambda f: (
        _pos(f["std"]) * _pos(f["gap"]) * (1 + _pos(np.maximum(f["ow"], 0))),
        {"sep_km": 3 * f["rd"]},
    ),
    # r1: same gradient-led structure as agent_only:v1, plus the human priors: both Okubo-Weiss
    # regimes (fronts W>0 and eddy cores W<0) and gliders spaced one eddy wavelength (2 pi Rd)
    "v1": lambda f: (
        _pos(f["grad"]) * (1 + 0.5 * _pos(f["gap"])) * (1 + _pos(np.abs(f["ow"]))),
        {"sep_km": 2 * np.pi * f["rd"]},
    ),
    # r2: wide 2 pi Rd spacing and |W| pulled gliders off the fronts -> back to the prior's
    # strain-dominated fronts (W > 0) only, gliders two deformation radii apart, no gap term
    "v2": lambda f: (
        _pos(f["grad"]) * (1 + _pos(np.maximum(f["ow"], 0))),
        {"sep_km": 2 * f["rd"]},
    ),
}

BASELINES = {"Random": random_policy, "Max-gradient": max_gradient, "Max-variance": max_variance}
