"""Figure 1 (method schematic): data-driven thumbnails + programmatic draw.io layout.

Every thumbnail is drawn from project data (QG truth, Phase-1 sweeps, HYCOM, Phase-2/3 runs);
text, equations and arrows are draw.io cells (MathJax), so the figure stays editable.
Writes figures/drawio/method.drawio (``FIG_LANG=zh``: method-zh.drawio); export with
``drawio -x -f pdf --crop -o figures/drawio/method.pdf figures/drawio/method.drawio``.
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from rossby_inr import plotting as P
from rossby_inr.rd import load_chelton
from rossby_inr.verifier import isotropic_psd, laplacian

sys.path.insert(0, "scripts")
from analyze_phase1 import KEYS, optimum  # noqa: E402
from phase2_transfer import EVAL, load, observe  # noqa: E402

OUT = Path("figures/drawio/method-zh.drawio" if P.ZH else "figures/drawio/method.drawio")
ICONS = Path("figures/drawio/icons")
RES = Path("results")
GL = RES / "runs_glider" / "feasible-v1-noon"  # corrected glider protocol
DIV = P.DIVERGING
SERIF = "Times New Roman,Noto Serif CJK SC" if P.ZH else "Times New Roman"
t = P.tr


# ---------------------------------------------------------------- thumbnails
def _fig(w=1.2, h=1.2):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def _uri(fig, fmt="png"):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=250, transparent=True)
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/{'svg+xml' if fmt == 'svg' else 'png'},{b64}"


def _field(a, cmap=DIV, clim=None, alpha=1.0):
    fig, ax = _fig()
    v = clim or np.percentile(np.abs(a), 99)
    ax.imshow(a, origin="lower", cmap=cmap, vmin=-v, vmax=v, alpha=alpha, interpolation="bilinear")
    ax.set_axis_off()
    return fig, ax


def _bare(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(P.MUTED)
        ax.spines[s].set_linewidth(0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.minorticks_off()


def thumbs():
    P.setup(usetex=False)
    T = {}
    # (a) QG truth at the same physical window (1000 km) for each Rd
    for rd in (10, 15, 25, 40):
        s = np.load(f"data/processed/qg_L_rd{rd}.npz")["ssh"][3, :256, :256]
        T[f"qg{rd}"] = _uri(_field((s - s.mean()) / s.std(), clim=2.6)[0])
    # (a) sweeps and scaling law from the Phase-1 results
    df = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("phase1_L_ff*.csv"))])
    df = df.drop_duplicates(KEYS + ["sigma"])
    opt = df.groupby(KEYS).apply(optimum, include_groups=False).reset_index()
    C = json.loads((RES / "phase1_constants.json").read_text())["C"]
    fig, ax = _fig(1.6, 1.05)
    for rd in (10, 15, 25, 40):
        o = opt[(opt.rd_km == rd) & (opt["sample"] == 0) & (opt["mask"] == "track")]
        o = o[o.mask_param == 50.0].iloc[0]
        c = P.RD_COLORS[rd]
        ax.plot(o.curve_ls, o.curve_e, color=c, lw=1.4)
        ax.plot(
            o.log_sigma_star,
            np.interp(o.log_sigma_star, o.curve_ls, o.curve_e),
            "o",
            ms=4.5,
            color=c,
            mec="white",
            mew=0.8,
        )
    ax.set_ylim(top=min(1.05, ax.get_ylim()[1]))
    _bare(ax)
    T["sweep"] = _uri(fig, "svg")
    fig, ax = _fig(1.25, 1.05)
    pred = C / np.sqrt(opt.rd_km * opt.delta_obs_km)
    lo, hi = np.exp(opt.log_sigma_star).min() * 0.7, np.exp(opt.log_sigma_star).max() * 1.4
    ax.plot([lo, hi], [lo, hi], color=P.MUTED, lw=0.9, ls="--")
    for rd in (40, 25, 15, 10):
        m = opt.rd_km == rd
        ax.scatter(
            pred[m],
            np.exp(opt.log_sigma_star[m]),
            s=7,
            color=P.RD_COLORS[rd],
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )
    ax.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi))
    _bare(ax)
    T["law"] = _uri(fig, "svg")

    # (b) deformation-radius atlas with the three HYCOM boxes
    at = load_chelton("data/raw/rd/chelton_rd.txt")
    fig, ax = _fig(2.9, 1.0)
    lon = (at.lon + 180) % 360 - 180
    o = np.argsort(lon)
    sel = (at.lat > -62) & (at.lat < 66)
    ax.set_facecolor("#E4E4E4")
    ax.pcolormesh(
        lon[o],
        at.lat[sel],
        at.rd_km[sel][:, o],
        cmap="YlGnBu",
        norm=LogNorm(8, 220),
        shading="auto",
        rasterized=True,
    )
    for reg in ("LOW_16N", "MID_37N", "HIGH_54N"):
        meta = load(reg)[2]
        ax.add_patch(
            plt.Rectangle(
                (meta["lon0"] - 6, meta["lat0"] - 4.5),
                12,
                9,
                fill=False,
                ec=P.TOL_BRIGHT[1],
                lw=1.4,
            )
        )
    ax.set(xlim=(-180, 180), ylim=(-62, 66))
    ax.set_axis_off()
    T["rdmap"] = _uri(fig)
    # (b) constellation tracks over the 37N box, coloured by day
    ssh, frame_t, meta = load("MID_37N")
    _, _, masks, slot_t, frame_t = observe(ssh, frame_t, meta, "utc")
    xc = (np.arange(ssh.shape[1]) + 0.5) * meta["dx_km"]
    fig, ax = _field(ssh[EVAL][0] - ssh[EVAL][0].mean(), alpha=0.35)
    cm = plt.get_cmap("viridis")
    first = int(np.searchsorted(slot_t, frame_t[EVAL][0]))
    for d in range(10):
        yy, xx = np.nonzero(masks[first + d])
        ax.scatter(xx, yy, s=0.5, color=cm(d / 9), lw=0, rasterized=True)
    ax.set(xlim=(0, len(xc) - 1), ylim=(0, len(xc) - 1))
    T["tracks"] = _uri(fig)
    # (b) along-track SSH and local slopes
    eta = ssh[EVAL][0][60, :] * 100
    s = xc
    fig, ax = _fig(1.35, 0.95)
    ax.plot(s, eta, color=P.INK, lw=1.2)
    g = np.gradient(eta, s)
    for i in (25, 62, 98):
        ds = 14
        ax.plot(
            [s[i] - ds * 8, s[i] + ds * 8],
            [eta[i] - g[i] * ds * 8, eta[i] + g[i] * ds * 8],
            color=P.TOL_BRIGHT[1],
            lw=1.6,
        )
        ax.plot(s[i], eta[i], "o", ms=3, color=P.TOL_BRIGHT[1])
    _bare(ax)
    T["slope"] = _uri(fig, "svg")

    # (c) Fourier-feature waves and the frequency density p(B)
    xx, yy = np.meshgrid(np.linspace(0, 1, 160), np.linspace(0, 1, 160))
    for i, (b1, b2) in enumerate([(0.8, 1.4), (2.6, -1.2), (-3.2, 5.0)]):
        fig, ax = _field(np.cos(2 * np.pi * (b1 * xx + b2 * yy)), cmap="RdBu_r", clim=1.6)
        T[f"wave{i}"] = _uri(fig)
    rng = np.random.default_rng(1)
    b = rng.standard_normal((260, 2)) * [1.0, 0.45]
    fig, ax = _fig(1.15, 1.15)
    ax.axhline(0, color=P.MUTED, lw=0.6)
    ax.axvline(0, color=P.MUTED, lw=0.6)
    ax.scatter(b[:, 0], b[:, 1], s=2.5, color=P.TOL_BRIGHT[0], alpha=0.7, lw=0)
    t = np.linspace(0, 2 * np.pi, 200)
    for k in (1, 2):
        ax.plot(k * np.cos(t), k * 0.45 * np.sin(t), color=P.TOL_BRIGHT[1], lw=1.1)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
    ax.set_axis_off()
    T["bspec"] = _uri(fig, "svg")
    # (c) outputs of PG-FF-kappa on the 37N box (day 20): SSH + geostrophic arrows, vorticity
    pr = np.load(RES / "runs" / "phase2_MID_37N_pgffk.npy")[20]
    pr = pr - pr.mean()
    fig, ax = _field(pr)
    gy, gx = np.gradient(pr)
    k = 9
    Y, X = np.mgrid[0 : pr.shape[0] : k, 0 : pr.shape[1] : k]
    ax.quiver(
        X,
        Y,
        -gy[::k, ::k],
        gx[::k, ::k],
        color=P.INK,
        scale=None,
        width=0.008,
        headwidth=3.5,
        alpha=0.8,
    )
    T["eta"] = _uri(fig)
    T["zeta"] = _uri(_field(laplacian(pr, meta["dx_km"], periodic=False), cmap="PuOr_r")[0])

    # (d) verifier: noise-to-signal spectrum on the 37N evaluation window
    tr = ssh[EVAL]
    pk = np.load(RES / "runs" / "phase2_MID_37N_pgffk.npy")
    ks, nsr = None, []
    for d in range(0, len(tr), 4):
        ks, pt = isotropic_psd(tr[d], meta["dx_km"], periodic=False)
        _, pe = isotropic_psd(pk[d] - tr[d], meta["dx_km"], periodic=False)
        nsr.append(pe / np.maximum(pt, 1e-30))
    nsr = np.mean(nsr, 0)
    lam = 2 * np.pi / ks
    m = (lam > 2.5 * meta["dx_km"]) & (lam < 900)
    fig, ax = _fig(1.45, 1.0)
    ax.loglog(lam[m], nsr[m], color=P.METHOD_COLORS["PG-FF-$\\kappa$"], lw=1.4)
    ax.axhline(0.5, color=P.MUTED, lw=0.8, ls="--")
    j = np.nonzero(m & (nsr > 0.5))[0]
    lx = lam[j].max() if len(j) else lam[m].max()
    ax.axvline(lx, color=P.MUTED, lw=0.8, ls=":")
    ax.fill_between(
        lam[m], nsr[m], 0.5, where=nsr[m] > 0.5, color=P.TOL_BRIGHT[1], alpha=0.15, lw=0
    )
    ax.invert_xaxis()
    _bare(ax)
    T["nsr"] = _uri(fig, "svg")
    # (d) Okubo-Weiss regimes, blind zone and uncertainty hotspots (glider test day 21)
    f = np.load(sorted(GL.glob("features_D21_*.npz"))[-1])
    blind = f["gap"] > 2 * np.median(f["gap"])
    fig, ax = _field(np.clip(f["ow"], -2, 2), clim=2, alpha=0.6)
    ax.imshow(
        np.ma.masked_where(~blind, np.ones_like(f["gap"])),
        origin="lower",
        cmap="Greys",
        vmin=0,
        vmax=3,
        alpha=0.55,
    )
    sd = np.where(blind, f["std"], -np.inf)
    sd[:20], sd[-20:], sd[:, :20], sd[:, -20:] = -np.inf, -np.inf, -np.inf, -np.inf
    for _ in range(3):
        y, x = np.unravel_index(np.argmax(sd), sd.shape)
        ax.add_patch(plt.Circle((x, y), 14, fill=False, ec=P.INK, lw=1.3))
        sd[max(0, y - 40) : y + 40, max(0, x - 40) : x + 40] = -np.inf
    T["ow"] = _uri(fig)
    # (d) glider paths of the final human+agent policy on the planning SSH map
    e = f["eta"] - f["eta"].mean()
    fig, ax = _field(e, alpha=0.55)
    ax.contour(e, levels=10, colors=P.MUTED, linewidths=0.35, alpha=0.7)
    for p in np.load(GL / "paths_D21_human_agent_v2_0.npy", allow_pickle=True):
        p = np.asarray(p, float)
        px, py = p[:, 0] / 4.38 + 100, p[:, 1] / 5.56 + 100
        ax.plot(px, py, color=P.METHOD_COLORS["Human+Agent"], lw=1.8)
        ax.plot(px[0], py[0], "o", ms=3.5, color=P.INK)
    ax.set(xlim=(0, 199), ylim=(0, 199))
    T["glider"] = _uri(fig)
    return T


# ---------------------------------------------------------------- draw.io layout
class Doc:
    def __init__(self):
        self.cells, self.n = [], 0

    def _id(self):
        self.n += 1
        return f"c{self.n}"

    def vertex(self, x, y, w, h, value="", style="", cid=None):
        cid = cid or self._id()
        if P.ZH:  # Chinese is set upright: no synthetic italics
            value = value.replace("<i>", "").replace("</i>", "")
            style = style.replace("fontStyle=2;", "")
        self.cells.append(
            f'<mxCell id="{cid}" value="{escape(value)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
        return cid

    def edge(self, src, tgt, style="", pts=(), value=""):
        cid = self._id()
        arr = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts)
        arr = f'<Array as="points">{arr}</Array>' if pts else ""
        self.cells.append(
            f'<mxCell id="{cid}" value="{escape(value)}" style="{style}" edge="1" parent="1" '
            f'source="{src}" target="{tgt}"><mxGeometry relative="1" as="geometry">{arr}'
            f"</mxGeometry></mxCell>"
        )
        return cid

    def line(self, x0, y0, x1, y1, style):
        cid = self._id()
        self.cells.append(
            f'<mxCell id="{cid}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" '
            f'as="geometry"><mxPoint x="{x0}" y="{y0}" as="sourcePoint"/>'
            f'<mxPoint x="{x1}" y="{y1}" as="targetPoint"/></mxGeometry></mxCell>'
        )

    def xml(self, w, h):
        body = "".join(self.cells)
        return (
            '<mxfile host="drawio" version="24.0.0"><diagram id="method" name="method">'
            f'<mxGraphModel dx="{w}" dy="{h}" grid="0" gridSize="10" guides="1" tooltips="1" '
            f'connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{w}" '
            f'pageHeight="{h}" math="1" shadow="0"><root><mxCell id="0"/>'
            f'<mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram></mxfile>\n'
        )


def txt(size=14, color=P.INK, align="center", valign="middle", extra=""):
    return (
        f"text;html=1;whiteSpace=wrap;align={align};verticalAlign={valign};fontFamily={SERIF};"
        f"fontSize={size};fontColor={color};spacing=0;{extra}"
    )


def box(fill, stroke, width=1, extra=""):
    return (
        f"rounded=1;arcSize=6;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
        f"strokeWidth={width};fontFamily={SERIF};fontSize=14;fontColor={P.INK};{extra}"
    )


def img(uri, border=None):
    b = f"imageBorder={border};" if border else ""
    return f"shape=image;html=1;imageAspect=0;aspect=fixed;{b}image={uri};"


def icon(name, color=None):
    """Icon from figures/drawio/icons as a data URI.

    Monochrome SVG glyphs are recoloured; brand-colour SVGs keep their colours; a PNG (rendered
    from the official SVG where draw.io's PDF export mishandles masks/filters) is used as is.
    """
    png = ICONS / f"{name}.png"
    if png.exists():
        return "data:image/png," + base64.b64encode(png.read_bytes()).decode()
    svg = re.sub(r"<title>.*?</title>", "", (ICONS / f"{name}.svg").read_text())
    svg = re.sub(r'\s(width|height)="1em"|\sstyle="[^"]*"', "", svg)
    if name == "codex-color":  # drop the white app-tile background, keep the mark
        svg = re.sub(r'<path d="M19\.503 0H4\.496[^>]*fill="#fff"></path>', "", svg)
    if color:
        svg = svg.replace('fill="currentColor"', "")
        svg = svg.replace("<svg ", f'<svg fill="{color}" ', 1)
    return "data:image/svg+xml," + base64.b64encode(svg.encode()).decode()


def avatar(D, x, y, color, name, size=40):
    D.vertex(x, y, size, size, "", f"ellipse;html=1;fillColor={color};strokeColor=none;")
    g = int(size * 0.64)
    D.vertex(x + (size - g) / 2, y + (size - g) / 2, g, g, style=img(icon(name, "#FFFFFF")))


ARROW = (
    f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor={P.INK};strokeWidth=1.4;"
    "endArrow=block;endFill=1;endSize=5;"
)
DASHED = ARROW + "dashed=1;dashPattern=6 4;"
THIN = "endArrow=none;html=1;strokeColor=#9AA5B1;strokeWidth=0.6;"
CODE = (
    "rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#2B2F36;strokeColor=none;"
    "fontFamily=Courier New;fontSize=11;fontColor=#E8E8E8;align=left;spacingLeft=6;"
)
BLUE, RED, GREEN, YELLOW, PURPLE = (P.TOL_BRIGHT[i] for i in (0, 1, 2, 3, 5))
TINT = {BLUE: "#EEF3F9", RED: "#FDF0F2", GREEN: "#EEF6EF", YELLOW: "#FBF8EA", PURPLE: "#F6EEF3"}


def panel(D, x, y, w, h, color, title):
    D.vertex(x, y, w, h, style=box(TINT[color], color, 1.2, "arcSize=2;"))
    D.vertex(
        x + 10, y + 5, w - 20, 24, f"<b>{title}</b>", txt(15, align="left", extra="fontStyle=0;")
    )


def numbers():
    c = json.loads((RES / "phase1_constants.json").read_text())
    reg = {m["model"]: m["S_median_regret"] for m in c["models"]}
    rec = [
        json.loads(x)
        for x in (RES / "phase2_utc.jsonl").read_text().splitlines()
        if '"transfer"' in x and "MID_37N" in x
    ]
    v = next(r for r in rec if r["method"].startswith("PG-FF-kappa"))
    return {
        "alpha": c["alpha"],
        "beta": c["beta"],
        "C": c["C"],
        "cv": 100 * c["cv_C_rd"],
        "n": c["n_cases_L"],
        "geo": 100 * reg["geometric mean"],
        "min": 100 * reg["min(Rd, Delta_obs)"],
        "nrmse": v["nrmse"],
        "lx": v["eff_res_km"],
        "vc": v["vorticity_corr"],
        "br": v["blind_zone_error_ratio"],
        "os": v["high_k_tail_overshoot_db"],
    }


def build(T, N):
    D = Doc()
    W, H = 1160, 772
    # ---------------- (a) Phase 1 -----------------------------------------
    panel(
        D,
        4,
        4,
        W - 8,
        198,
        PURPLE,
        t(
            "(a) Phase 1 &#8212; offline calibration on idealised two-layer QG turbulence",
            "(a) 阶段 1 &#8212; 在理想化两层准地转湍流上离线标定",
        ),
    )
    xs = [18, 108, 198, 288]
    for x, rd in zip(xs, (10, 15, 25, 40), strict=True):
        D.vertex(x, 40, 82, 82, style=img(T[f"qg{rd}"], P.MUTED))
        D.vertex(x - 4, 125, 90, 18, f"\\(R_d={rd}\\)&#8201;km", txt(13))
    D.vertex(
        18,
        146,
        352,
        34,
        t(
            "truth \\(\\eta\\) (same 1000&#8201;km window): the eddy scale follows \\(R_d\\)",
            "真值 \\(\\eta\\)（同一 1000&#8201;km 窗口）：涡旋尺度随 \\(R_d\\) 变化",
        ),
        txt(12.5, P.MUTED, extra="fontStyle=2;"),
    )
    qg = D.vertex(374, 79, 1, 12, style="text;")
    sw = D.vertex(430, 36, 150, 98, style=img(T["sweep"]))
    D.vertex(430, 134, 150, 18, "\\(\\log\\sigma\\)", txt(13))
    D.vertex(440, 38, 60, 16, "NRMSE", txt(12.5, align="left"))
    D.vertex(
        412,
        152,
        190,
        34,
        t(
            f"{N['n']} sparse-sampling cases: sweep \\(\\sigma\\), locate \\(\\sigma^\\ast\\)",
            f"{N['n']} 个采样案例：扫描 \\(\\sigma\\)，定位 \\(\\sigma^\\ast\\)",
        ),
        txt(12.5, P.MUTED, extra="fontStyle=2;"),
    )
    lw = D.vertex(650, 36, 118, 98, style=img(T["law"]))
    D.vertex(640, 134, 140, 18, "\\(C/\\sqrt{R_d\\,\\Delta_{obs}}\\)", txt(13))
    D.vertex(654, 20, 40, 18, "\\(\\sigma^\\ast\\)", txt(13, align="left"))
    D.vertex(
        624,
        152,
        170,
        34,
        t(
            f"CV of median \\(C^\\ast\\) over \\(R_d\\): {N['cv']:.1f}&#8201;%",
            f"\\(C^\\ast\\) 各 \\(R_d\\) 中位数的 CV：{N['cv']:.1f}&#8201;%",
        ),
        txt(12.5, P.MUTED, extra="fontStyle=2;"),
    )
    fz = D.vertex(
        820,
        40,
        170,
        118,
        t("<b>Frozen constants</b>", "<b>冻结常数</b>")
        + f"<br>\\(\\alpha={N['alpha']:.3f},\\ \\beta={N['beta']:.3f}\\)"
        f"<br>\\(C={N['C']:.3f}\\)"
        + t(
            "<br><font color='#666666'><i>never refitted on ocean data</i></font>",
            "<br><font color='#666666'><i>不在海洋数据上重新拟合</i></font>",
        ),
        box("#FFFFFF", PURPLE, 1.8),
    )
    D.vertex(966, 46, 18, 18, style=img(icon("lock", PURPLE)))
    ho = D.vertex(
        1012,
        40,
        134,
        118,
        t(
            "<b>Selection QG</b><br>family S (\\(\\xi=3\\))<br>median regret<br>",
            "<b>选型用 QG</b><br>S 族（\\(\\xi=3\\)）<br>中位 regret<br>",
        )
        + f"geo {N['geo']:.0f}&#8201;% &#183; min {N['min']:.0f}&#8201;%<br>"
        + t(
            "<font color='#666666'><i>selects the form</i></font>",
            "<font color='#666666'><i>据此选定形式</i></font>",
        ),
        box("#FFFFFF", P.MUTED, 1, "dashed=1;fontSize=13;"),
    )
    D.edge(qg, sw, ARROW)
    D.edge(sw, lw, ARROW, value="")
    D.edge(lw, fz, ARROW + "entryX=0;entryY=0.38;")
    D.edge(fz, ho, ARROW + "startArrow=block;startFill=1;startSize=5;endSize=5;")

    # ---------------- (b) priors --------------------------------------------
    y0 = 212
    panel(
        D,
        4,
        y0,
        306,
        532,
        BLUE,
        t("(b) Physical priors &#8212; no access to the truth", "(b) 物理先验 &#8212; 不接触真值"),
    )
    c1 = D.vertex(14, y0 + 36, 286, 150, style=box("#FFFFFF", BLUE))
    D.vertex(
        22,
        y0 + 40,
        270,
        20,
        t(
            "<b>Deformation radius</b> \\(R_d\\) &#8201;(atlas)",
            "<b>变形半径</b> \\(R_d\\)（图集）",
        ),
        txt(14, align="left"),
    )
    D.vertex(20, y0 + 62, 274, 94, style=img(T["rdmap"], "#BBBBBB"))
    D.vertex(
        20,
        y0 + 160,
        274,
        22,
        "Chelton (1998) / LaCasce (2020); \\(c_R=\\beta R_d^2\\)",
        txt(12.5, P.MUTED),
    )
    c2 = D.vertex(14, y0 + 196, 286, 160, style=box("#FFFFFF", BLUE))
    D.vertex(
        22,
        y0 + 200,
        270,
        20,
        t("<b>Observation geometry</b>", "<b>观测几何</b>"),
        txt(14, align="left"),
    )
    D.vertex(22, y0 + 224, 118, 118, style=img(T["tracks"], "#BBBBBB"))
    D.vertex(
        146,
        y0 + 222,
        150,
        126,
        t(
            "3-altimeter tracks,<br>10 days (colour = day)<br><br>"
            "\\(\\Delta_{obs}\\) = 2 &#215; mean gap<br>\\(\\Delta t_{obs}\\) = revisit interval",
            "3 颗高度计轨道，<br>10 天（颜色 = 日期）<br><br>"
            "\\(\\Delta_{obs}\\) = 2 &#215; 平均间距<br>\\(\\Delta t_{obs}\\) = 重访间隔",
        ),
        txt(13, align="left"),
    )
    c3 = D.vertex(14, y0 + 366, 286, 156, style=box("#FFFFFF", BLUE))
    D.vertex(
        22,
        y0 + 370,
        270,
        20,
        t("<b>Eddy velocity scale</b>", "<b>涡旋速度尺度</b>"),
        txt(14, align="left"),
    )
    D.vertex(26, y0 + 396, 128, 90, style=img(T["slope"]))
    D.vertex(
        26,
        y0 + 488,
        128,
        18,
        t("along-track \\(\\eta(s)\\)", "沿轨 \\(\\eta(s)\\)"),
        txt(12.5, P.MUTED),
    )
    D.vertex(
        158,
        y0 + 398,
        138,
        110,
        "\\(U_{rms}=\\sqrt2\\,\\mathrm{rms}\\!\\left(\\tfrac{g}{f}\\partial_s\\eta\\right)\\)"
        "<br><br>\\(U_{eff}=\\sqrt{U_{rms}^2+c_R^2}\\)",
        txt(13, align="left"),
    )

    # ---------------- (c) PG-FF INR ------------------------------------------
    x0 = 320
    panel(
        D,
        x0,
        y0,
        516,
        532,
        RED,
        t(
            "(c) Physics-guided Fourier-feature INR (PG-FF)",
            "(c) 物理引导的傅里叶特征 INR（PG-FF）",
        ),
    )
    rule = D.vertex(
        x0 + 12,
        y0 + 36,
        376,
        128,
        t(
            "<b>Bandwidth rule</b> (min envelope | geometric mean)<br>",
            "<b>带宽规则</b>（min 包络 | 几何平均）<br>",
        )
        + "\\(\\sigma_x=\\min\\!\\big(\\tfrac{\\alpha}{R_d},\\tfrac{\\beta}{\\Delta_{obs}}\\big)"
        "\\ \\big|\\ \\tfrac{C}{\\sqrt{R_d\\Delta_{obs}}}\\)<br>"
        "\\(\\sigma_t=\\min\\!\\big(\\sigma_xU_{eff},\\tfrac{\\beta}{\\Delta t_{obs}}\\big)"
        "\\ \\big|\\ \\tfrac{C}{\\sqrt{(R_d/U_{eff})\\Delta t_{obs}}}\\)<br>"
        + t(
            "<div style='margin-top:6px'><font color='#666666'><i>"
            "all constants &#215; \\(\\kappa\\) for PG-FF-\\(\\kappa\\)</i></font></div>",
            "<div style='margin-top:6px'><font color='#666666'><i>PG-FF-\\(\\kappa\\)："
            "全部常数乘以 \\(\\kappa\\)</i></font></div>",
        ),
        box("#FFFFFF", RED, 2),
    )
    bs = D.vertex(x0 + 404, y0 + 40, 98, 98, style=img(T["bspec"]))
    D.vertex(x0 + 476, y0 + 76, 26, 18, "\\(k\\)", txt(12))
    D.vertex(x0 + 440, y0 + 36, 30, 16, "\\(\\omega\\)", txt(12))
    D.vertex(x0 + 460, y0 + 140, 50, 18, "\\(p(\\mathbf B)\\)", txt(12.5, P.MUTED, align="left"))
    D.edge(rule, bs, ARROW)
    # input coordinates
    ny = y0 + 200
    ins = []
    for i, lab in enumerate("xyt"):
        ins.append(
            D.vertex(
                x0 + 16,
                ny + 34 + 46 * i,
                30,
                30,
                f"\\({lab}\\)",
                "ellipse;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor="
                f"{P.INK};fontFamily={SERIF};fontSize=14;",
            )
        )
    D.vertex(x0 + 6, ny + 2, 50, 26, "\\(\\mathbf v\\)", txt(15))
    # Fourier-feature block
    ffb = D.vertex(x0 + 76, ny, 112, 186, style=box(TINT[RED], RED, 1.2))
    D.vertex(x0 + 76, ny + 4, 112, 20, t("<b>Fourier features</b>", "<b>傅里叶特征</b>"), txt(13))
    for i in range(3):
        D.vertex(x0 + 92 + 10 * i, ny + 34 + 22 * i, 64, 64, style=img(T[f"wave{i}"], P.MUTED))
    D.vertex(
        x0 + 76,
        ny + 128,
        112,
        54,
        "\\(\\cos2\\pi\\mathbf B\\mathbf v\\)<br>\\(\\sin2\\pi\\mathbf B\\mathbf v\\)",
        txt(12.5),
    )
    for c in ins:
        D.edge(
            c, ffb, "endArrow=block;endFill=1;endSize=4;html=1;strokeColor=#444444;strokeWidth=1;"
        )
    D.edge(
        bs,
        ffb,
        DASHED + "exitX=0.5;exitY=1;entryX=0.5;entryY=0;",
        pts=[(x0 + 453, y0 + 174), (x0 + 132, y0 + 174)],
    )
    D.vertex(
        x0 + 196,
        y0 + 177,
        250,
        18,
        t("sample ", "采样 ") + "\\(\\mathbf B\\sim\\mathcal N\\big(0,"
        "\\mathrm{diag}(\\sigma_x^2,\\sigma_x^2,\\sigma_t^2)\\big)\\)",
        txt(12.5, P.MUTED, extra="fontStyle=2;"),
    )
    # MLP drawn node by node
    cols = [x0 + 218, x0 + 262, x0 + 306, x0 + 350]
    rows = [ny + 22 + 30 * i for i in range(5)]
    for a, b in zip(cols[:-1], cols[1:], strict=True):
        for ya in rows:
            for yb in rows:
                D.line(a + 9, ya + 9, b + 9, yb + 9, THIN)
    for ya in rows:
        D.line(x0 + 188, ny + 93, cols[0] + 9, ya + 9, THIN)
        D.line(cols[-1] + 9, ya + 9, x0 + 398, ny + 93, THIN)
    for j, c in enumerate(cols):
        for ya in rows:
            D.vertex(
                c,
                ya,
                18,
                18,
                "",
                f"ellipse;html=1;fillColor={'#FFFFFF' if j % 2 else TINT[BLUE]};"
                f"strokeColor={BLUE};strokeWidth=1.2;",
            )
    D.vertex(cols[0] - 6, ny + 172, 160, 18, "4 &#215; 256, SiLU", txt(12.5, P.MUTED))
    D.vertex(cols[0] - 10, ny - 2, 170, 18, "<b>MLP</b> \\(f_\\theta\\)", txt(13))
    outn = D.vertex(
        x0 + 392,
        ny + 79,
        30,
        30,
        "\\(\\hat\\eta\\)",
        f"ellipse;whiteSpace=wrap;html=1;fillColor={TINT[RED]};strokeColor={RED};"
        f"strokeWidth=1.5;fontFamily={SERIF};fontSize=14;",
    )
    # outputs
    o1 = D.vertex(x0 + 438, ny + 2, 70, 70, style=img(T["eta"], P.MUTED))
    D.vertex(x0 + 430, ny + 73, 86, 18, "\\(\\hat\\eta,\\ (u_g,v_g)\\)", txt(12))
    o2 = D.vertex(x0 + 438, ny + 96, 70, 70, style=img(T["zeta"], P.MUTED))
    D.vertex(x0 + 430, ny + 167, 86, 18, "\\(\\zeta\\propto\\nabla^2\\hat\\eta\\)", txt(12))
    D.edge(
        outn,
        o1,
        "edgeStyle=none;html=1;endArrow=block;endFill=1;endSize=5;strokeWidth=1.1;"
        f"strokeColor={P.INK};exitX=1;exitY=0.3;entryX=0;entryY=0.6;",
    )
    D.edge(
        outn,
        o2,
        "edgeStyle=none;html=1;endArrow=block;endFill=1;endSize=5;strokeWidth=1.1;"
        f"strokeColor={P.INK};exitX=1;exitY=0.7;entryX=0;entryY=0.4;",
    )
    D.vertex(
        x0 + 418,
        ny + 188,
        100,
        18,
        t("finite differences (scoring)", "有限差分（评分）"),
        txt(12.5, P.MUTED, extra="fontStyle=2;"),
    )
    # loss + training
    loss = D.vertex(
        x0 + 12,
        ny + 214,
        492,
        56,
        "\\(\\mathcal L(\\theta)=\\frac1N\\sum_i"
        "\\big(f_\\theta(\\gamma(\\mathbf v_i))-\\eta_i^{obs}\\big)^2\\)"
        + t("&#8195;Adam, ensemble of 3&#8211;4 seeds", "&#8195;Adam，3&#8211;4 个随机种子集成"),
        box("#FFFFFF", P.MUTED, 1),
    )
    D.edge(loss, outn, DASHED + "strokeColor=#888888;exitX=0.803;exitY=0;entryX=0.5;entryY=1;")
    D.vertex(x0 + 410, ny + 196, 1, 1, "", "text;")
    D.vertex(
        x0 + 14,
        ny + 280,
        492,
        42,
        t(
            "applied unchanged to HYCOM 16&#176;N &#183; 37&#176;N &#183; 54&#176;N (Phase 2) "
            "and the NATL60 SSH-mapping OSSE (Phase 3)",
            "原样用于 HYCOM 16&#176;N &#183; 37&#176;N &#183; 54&#176;N（阶段 2）"
            "与 NATL60 SSH 制图 OSSE（阶段 3）",
        ),
        txt(12.5, P.MUTED, extra="fontStyle=2;"),
    )
    D.edge(
        fz,
        rule,
        ARROW + "exitX=0.5;exitY=1;entryX=0.88;entryY=0;",
        pts=[(905, 205), (x0 + 343, 205)],
    )
    D.vertex(
        x0 + 352,
        182,
        140,
        20,
        "\\(\\alpha,\\beta,C\\)" + t(" (frozen)", "（冻结）"),
        txt(12.5, P.MUTED),
    )
    for c, (ex, ey) in ((c1, (1, 0.35)), (c2, (1, 0.3)), (c3, (1, 0.3))):
        D.edge(c, rule, ARROW + f"exitX={ex};exitY={ey};entryX=0;entryY=0.5;")

    # ---------------- (d) human-agent loop -----------------------------------
    x1 = 846
    panel(
        D,
        x1,
        y0,
        W - x1 - 4,
        532,
        GREEN,
        t("(d) Verifier-grounded human&#8211;agent loop", "(d) 验证器驱动的人&#8211;智能体闭环"),
    )
    ver = D.vertex(x1 + 10, y0 + 36, 290, 196, style=box("#FFFFFF", GREEN, 1.6))
    D.vertex(
        x1 + 18,
        y0 + 40,
        274,
        20,
        t("<b>Deterministic verifier</b> (JSON)", "<b>确定性验证器</b>（JSON）"),
        txt(14, align="left"),
    )
    D.vertex(x1 + 22, y0 + 64, 126, 88, style=img(T["nsr"]))
    D.vertex(
        x1 + 20, y0 + 152, 130, 18, "NSR(\\(\\lambda\\)) \\(\\rightarrow\\lambda_x\\)", txt(12)
    )
    D.vertex(x1 + 196, y0 + 64, 90, 90, style=img(T["ow"], P.MUTED))
    D.vertex(
        x1 + 162,
        y0 + 152,
        130,
        18,
        t("Okubo&#8211;Weiss + hotspots", "Okubo&#8211;Weiss + 热点"),
        txt(12),
    )
    D.vertex(
        x1 + 18,
        y0 + 174,
        274,
        52,
        f'{{"nrmse": {N["nrmse"]:.3f}, "lambda_x_km": {N["lx"]:.0f},<br>&#160;"vort_corr": '
        f'{N["vc"]:.2f}, "blind_ratio": {N["br"]:.2f},<br>&#160;"hotspots": [...]}}',
        CODE,
    )
    hum = D.vertex(x1 + 10, y0 + 246, 138, 132, style=box(TINT[YELLOW], YELLOW, 1.4))
    avatar(D, x1 + 18, y0 + 254, BLUE, "psychology")
    D.vertex(
        x1 + 64,
        y0 + 254,
        82,
        40,
        t("<b>Human</b><br>expert priors", "<b>人类</b><br>专家先验"),
        txt(13, align="left"),
    )
    D.vertex(
        x1 + 16,
        y0 + 302,
        128,
        74,
        t(
            "\\(R_d\\)-scaled suppression,<br>OW regimes,<br>glider kinematics,"
            "<br>written in the plan",
            "\\(R_d\\) 尺度抑制，<br>OW 分区，<br>glider 运动学，<br>写入计划",
        ),
        txt(12.5, P.MUTED, align="left", valign="top"),
    )
    ag = D.vertex(x1 + 162, y0 + 246, 138, 132, style=box(TINT[YELLOW], YELLOW, 1.4))
    avatar(D, x1 + 170, y0 + 254, "#2B2F36", "smart_toy")
    D.vertex(
        x1 + 218,
        y0 + 254,
        82,
        40,
        t("<b>Agent</b><br>LLM-driven", "<b>智能体</b><br>大模型驱动"),
        txt(13, align="left"),
    )
    D.vertex(
        x1 + 168,
        y0 + 300,
        128,
        34,
        t(
            "reads verifier JSON,<br>writes &amp; runs policies",
            "读取验证器 JSON，<br>编写并运行策略",
        ),
        txt(12.5, P.MUTED, align="left", valign="top"),
    )
    # any coding agent can fill the slot (Claude Code was used here); tools it drives below
    agents = ("claudecode-color", "codex-color", "antigravity-color", "githubcopilot", "cursor")
    for i, name in enumerate(agents):
        mono = None if name.endswith("-color") else "#2B2F36"
        D.vertex(x1 + 170 + 25 * i, y0 + 336, 18, 18, style=img(icon(name, mono)))
    D.line(x1 + 170, y0 + 359, x1 + 293, y0 + 359, "endArrow=none;html=1;strokeColor=#D8CF9A;")
    for i, (name, col) in enumerate(
        (("python", "#3776AB"), ("pytorch", "#EE4C2C"), ("git", "#F03C2E"))
    ):
        D.vertex(x1 + 172 + 25 * i, y0 + 362, 13, 13, style=img(icon(name, col)))
    gl = D.vertex(x1 + 10, y0 + 392, 290, 130, style=box("#FFFFFF", GREEN, 1.6))
    D.vertex(x1 + 18, y0 + 398, 110, 110, style=img(T["glider"], P.MUTED))
    D.vertex(
        x1 + 136,
        y0 + 396,
        160,
        20,
        t("<b>Glider deployment</b>", "<b>Glider 部署</b>"),
        txt(13.5, align="left"),
    )
    D.vertex(
        x1 + 136,
        y0 + 418,
        160,
        40,
        t(
            "3 gliders &#215; 15 days,<br>fixed speed budget",
            "3 台 glider &#215; 15 天，<br>固定航速预算",
        ),
        txt(12.5, P.MUTED, align="left", valign="top"),
    )
    D.vertex(x1 + 136, y0 + 462, 156, 52, "score = grad&#183;<br>&#160;(1 + max(OW,0))", CODE)
    D.edge(o1, ver, ARROW + "exitX=1;exitY=0.5;entryX=0;entryY=0.35;")
    D.edge(ver, ag, ARROW + "exitX=0.75;exitY=1;entryX=0.5;entryY=0;")
    D.edge(hum, ag, ARROW + "startArrow=block;startFill=1;startSize=5;endSize=5;")
    D.edge(ag, gl, ARROW + "exitX=0.5;exitY=1;entryX=0.75;entryY=0;")
    D.edge(
        gl,
        c2,
        DASHED + "exitX=0.5;exitY=1;entryX=0;entryY=0.5;",
        pts=[(x1 + 155, 758), (9, 758), (9, y0 + 276)],
    )
    D.vertex(
        330,
        746,
        500,
        22,
        t(
            "new glider data join the observations &#8594; re-fit, re-verify (3 rounds per arm)",
            "新的 glider 数据并入观测 &#8594; 重新拟合、重新验证（每组 3 轮）",
        ),
        txt(12.5, P.MUTED, extra="fontStyle=2;fillColor=#FFFFFF;"),
    )
    return D.xml(W, H)


def main():
    OUT.write_text(build(thumbs(), numbers()))
    print(OUT, OUT.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
