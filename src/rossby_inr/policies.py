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
}

# ---- human-prior + agent arm: may use ow and rd ------------------------------------------
HUMAN_AGENT = {
    "v0": lambda f: (
        _pos(f["std"]) * _pos(f["gap"]) * (1 + _pos(np.maximum(f["ow"], 0))),
        {"sep_km": 3 * f["rd"]},
    ),
}

BASELINES = {"Random": random_policy, "Max-gradient": max_gradient, "Max-variance": max_variance}
