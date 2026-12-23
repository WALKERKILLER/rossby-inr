"""Figure style shared by every plot (SciencePlots + LaTeX/Times to match the report).

Colour rules: categorical identity uses Paul Tol's colour-blind-safe "bright" palette in a
fixed order keyed by entity (never by rank); fields with polarity use a diverging map with a
neutral midpoint; magnitudes use a single-hue sequential map.

``FIG_LANG=zh`` switches every figure to Chinese labels: text is typeset by XeLaTeX (pgf
backend, Noto Serif CJK SC + newtx) and written to ``figures/generated-zh``.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

TOL_BRIGHT = ["#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"]
INK = "#222222"
MUTED = "#666666"

# fixed entity -> colour assignments
RD_COLORS = {40: TOL_BRIGHT[0], 25: TOL_BRIGHT[2], 15: TOL_BRIGHT[3], 10: TOL_BRIGHT[1]}
METHOD_COLORS = {
    "OI": TOL_BRIGHT[6],
    "FF": TOL_BRIGHT[0],
    "SIREN": TOL_BRIGHT[3],
    "PG-FF": TOL_BRIGHT[1],
    "PG-FF-$\\kappa$": TOL_BRIGHT[5],
    "Random": TOL_BRIGHT[6],
    "Max-gradient": TOL_BRIGHT[4],
    "Max-variance": TOL_BRIGHT[0],
    "Agent only": TOL_BRIGHT[3],
    "Human+Agent": TOL_BRIGHT[1],
}
DIVERGING = "RdBu_r"
SEQUENTIAL = "Blues"

COL1 = 3.35  # single-column width (inch), Copernicus two-column layout
COL2 = 7.0

ZH = os.environ.get("FIG_LANG", "en") == "zh"
# xeCJK must be loaded before newtxtext, which otherwise breaks fontspec's font lookup
ZH_PREAMBLE = (
    r"\usepackage{xeCJK}\setCJKmainfont{Noto Serif CJK SC}"
    r"\usepackage{newtxtext}\usepackage{newtxmath}"
)


def tr(en: str, zh: str) -> str:
    """Label in the language selected by FIG_LANG."""
    return zh if ZH else en


def setup(usetex: bool = True) -> None:
    import scienceplots  # noqa: F401  (registers styles)

    plt.style.use(["science"] + ([] if usetex else ["no-latex"]))
    mpl.rcParams.update(
        {
            "text.usetex": usetex,
            "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}",
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#DDDDDD",
            "grid.linewidth": 0.4,
            "axes.prop_cycle": mpl.cycler(color=TOL_BRIGHT),
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    )
    if ZH:
        mpl.rcParams.update(
            {
                "text.usetex": False,
                "pgf.texsystem": "xelatex",
                "pgf.rcfonts": False,
                "pgf.preamble": ZH_PREAMBLE,
            }
        )


def save(fig, name: str, outdir: str | None = None) -> None:
    outdir = outdir or ("figures/generated-zh" if ZH else "figures/generated")
    kw = {"backend": "pgf"} if ZH else {}
    Path(outdir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(outdir) / f"{name}.pdf", bbox_inches="tight", **kw)
    fig.savefig(Path(outdir) / f"{name}.png", bbox_inches="tight", dpi=200, **kw)
    plt.close(fig)
