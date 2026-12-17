"""Draws the four figures in docs/ from results/ (and, for the first, from the twin itself).

    python scripts/figures.py
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES, DOCS = ROOT / "results", ROOT / "docs"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
NAMES = {"CsUnc": "Cs", "Cc": "Cc", "dE": "dE", "convTEM": "convTEM", "magCal": "magCal", "camLCal": "camLCal", "ellip": "ellip",
         "ellipAng": "ellipAng", "sourceSize": "sourceSize", "scanAspect": "scanAspect", "scanShear": "scanShear"}


def fig_fit():
    from calib37 import twin as T
    data = T.load_mystery()
    prof = {**T.base_profile(), **json.loads((RES / "mystery-A.profile.json").read_text())}
    fit = json.loads((RES / "mystery-A.fit.json").read_text())
    tem = T.sim_tem(prof)[2]
    dif = T.sim_diffraction(prof)
    stm = T.sim_stem(prof)
    cols = [("TEM, defocus −90 nm", data["series"][2], tem, fit["tem"]["deviance_per_px"], None),
            ("Diffraction, gold (log scale, centre)", data["diffraction"], dif, fit["diffraction"]["deviance_per_px"], (48, 208)),
            ("HAADF-STEM, SrTiO$_3$ [001]", data["stem"], stm, fit["stem"]["deviance_per_px"], None)]
    fig, ax = plt.subplots(3, 3, figsize=(7.2, 7.0))
    for j, (title, d, s, dev, crop) in enumerate(cols):
        lam = s / s.mean() * d.mean()
        res = (d - lam) / np.sqrt(np.clip(lam, 1, None))
        if crop:
            a, b = crop
            d, lam, res = d[a:b, a:b], lam[a:b, a:b], res[a:b, a:b]
        show = (lambda x: np.log10(1 + x)) if crop else (lambda x: x)
        lo, hi = np.percentile(show(d), [0.5, 99.5])
        ax[0, j].imshow(show(d), cmap="gray", vmin=lo, vmax=hi)
        ax[1, j].imshow(show(lam), cmap="gray", vmin=lo, vmax=hi)
        im = ax[2, j].imshow(res, cmap="RdBu_r", vmin=-4, vmax=4)
        ax[0, j].set_title(title)
        ax[2, j].set_xlabel(f"residual sd {res.std():.3f}\ndeviance per pixel {dev:.3f}")
        for i in range(3):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            for sp in ax[i, j].spines.values():
                sp.set_visible(False)
    ax[0, 0].set_ylabel("mystery-A data")
    ax[1, 0].set_ylabel("TEM-view with the fitted profile")
    ax[2, 0].set_ylabel("(data − fit) / √fit")
    cb = fig.colorbar(im, ax=ax[2, :], shrink=0.8, pad=0.02)
    cb.set_label("standard deviations of Poisson noise")
    fig.savefig(DOCS / "fit.png", bbox_inches="tight")
    plt.close(fig)


def fig_identifiability():
    from calib37 import estimate as E
    fit = json.loads((RES / "mystery-A.fit.json").read_text())
    chk = json.loads((RES / "checks.json").read_text())
    prof = json.loads((RES / "mystery-A.profile.json").read_text())
    D, sd = fit["tem"]["focal_spread_A"], fit["sd"]["focal_spread_A"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.15, 1]))
    a = ax[0]
    dEs = np.linspace(0.3, 1.2, 400)
    Ccs = np.array([D / E.focal_spread(1.0, e) for e in dEs])
    a.add_patch(plt.Rectangle((0.3, 1.0), 0.9, 2.0, fill=False, ls="--", lw=0.8, color="0.5"))
    a.text(1.19, 2.97, "allowed ranges", ha="right", va="top", color="0.4", fontsize=7)
    for f in (0.8, 0.9, 1.1, 1.2):
        a.plot(dEs, Ccs * f, color="0.8", lw=0.6)
    a.plot(dEs, Ccs, color="k", lw=1.8, label=f"focal spread {D:.2f} ± {sd:.2f} Å:\nthe same images all along it")
    pts = chk["cc_de"]["ridge"]
    a.plot([p["dE"] for p in pts], [p["Cc"] for p in pts], "o", ms=4, mfc="white", mec="k", label="checked: deviance identical\nto 17 digits")
    a.plot(prof["dE"], prof["Cc"], "s", ms=6, color="#c0392b", label="submitted: best expected score")
    a.set_xlim(0.25, 1.25); a.set_ylim(0.9, 3.1)
    a.set_xlabel("energy spread dE (eV)"); a.set_ylabel("chromatic aberration Cc (mm)")
    a.set_title("Cc and dE: only their focal spread is in the data")
    a.legend(loc="upper right", frameon=False, bbox_to_anchor=(1.0, 0.92), fontsize=6.5)
    a.text(0.31, 1.03, "grey: ±10 % and ±20 % focal spread", color="0.5", fontsize=6.5)
    b = ax[1]
    vis = chk["visibility"]["chi2_one_tolerance"]
    keys = list(NAMES)
    blocks = ["tem", "diffraction", "stem"]
    M = np.array([[vis[k][bl] for bl in blocks] for k in keys])
    L = np.log10(np.clip(M, 1e-3, None))
    im = b.imshow(np.where(M > 0, L, np.nan), cmap="Greys", vmin=0, vmax=7, aspect="auto")
    for i in range(len(keys)):
        for j in range(3):
            v = M[i, j]
            txt = "–" if v == 0 else (f"{v:.0e}".replace("e+0", "e").replace("e+", "e") if v >= 1000 else f"{v:.0f}")
            b.text(j, i, txt, ha="center", va="center", fontsize=6.5, color="white" if v > 0 and L[i, j] > 4.5 else "black")
    b.set_xticks(range(3)); b.set_xticklabels(["TEM focal series", "diffraction", "HAADF-STEM"])
    b.set_yticks(range(len(keys))); b.set_yticklabels([NAMES[k] for k in keys])
    b.set_title("χ² of a one-tolerance change in each acquisition")
    for sp in b.spines.values():
        sp.set_visible(False)
    b.tick_params(length=0)
    cos = chk["visibility"]["cos_tem_change_Cc_vs_dE"]
    b.set_xlabel(f"Cc and dE change the TEM images in the same direction (cosine {cos:.6f})")
    fig.tight_layout()
    fig.savefig(DOCS / "identifiability.png", bbox_inches="tight")
    plt.close(fig)


def fig_synthetic():
    rows = []
    for p in sorted(RES.glob("synthetic_*.json")):
        rows += json.loads(p.read_text())
    keys = list(NAMES)
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    rng = np.random.default_rng(0)
    for i, k in enumerate(keys + ["total"]):
        y = [r["score"]["total"] if k == "total" else r["score"]["per_parameter"][k] for r in rows]
        x = i + rng.uniform(-0.15, 0.15, len(y))
        ax.plot(x, y, "o", ms=3.5, mfc="white" if k in ("Cc", "dE") else "k", mec="k", alpha=0.9)
        ax.plot([i - 0.28, i + 0.28], [np.median(y)] * 2, color="#c0392b", lw=1.6)
    ax.set_xticks(range(len(keys) + 1)); ax.set_xticklabels([NAMES[k] for k in keys] + ["mean of all 11"], rotation=30, ha="right")
    ax.set_ylim(-3, 103); ax.set_ylabel("challenge score (100 = exact)")
    ax.axvline(len(keys) - 0.5, color="0.8", lw=0.8)
    ax.set_title(f"The same method on {len(rows)} synthetic mystery instruments, drawn at random from the allowed ranges (red: median)")
    fig.tight_layout()
    fig.savefig(DOCS / "synthetic.png", bbox_inches="tight")
    plt.close(fig)
    return rows


def fig_crossexam():
    from calib37 import run as R
    cx = json.loads((RES / "crossexam.json").read_text())
    keys = [k for k in NAMES if k not in ("Cc", "dE")]
    tol = R.SCORE.TOL
    shift = [cx["rows"][k]["shift"] / tol[k] for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    y = np.arange(len(keys))[::-1]
    ax.barh(y, shift, color=["#c0392b" if abs(s) > 1 else "0.55" for s in shift], height=0.6)
    ax.axvline(0, color="k", lw=0.8)
    for s in (-1, 1):
        ax.axvline(s, color="0.6", lw=0.8, ls="--")
    ax.set_yticks(y); ax.set_yticklabels([NAMES[k] for k in keys])
    ax.set_xlabel("shift of the calibrated value, in units of the challenge's tolerance (dashed: one tolerance)")
    D = cx["rows"]["focal_spread_A"]
    ax.set_title(f"A microscope with the six physics fixes, calibrated with TEM-view as shipped: focal spread {D['fitted'] / D['truth']:.1f} times too large")
    unit = {"CsUnc": " mm", "convTEM": " mrad", "sourceSize": " Å", "ellipAng": "°", "scanShear": "°"}
    for yi, s, k in zip(y, shift, keys):
        ax.text(s + (0.08 if s >= 0 else -0.08), yi, f"{cx['rows'][k]['shift']:+.2g}{unit.get(k, '')}", va="center", ha="left" if s >= 0 else "right", fontsize=6.5)
    lim = max(2.5, max(abs(s) for s in shift) * 1.25)
    ax.set_xlim(-lim, lim)
    fig.tight_layout()
    fig.savefig(DOCS / "crossexam.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    which = sys.argv[1:] or ["fit", "identifiability", "synthetic", "crossexam"]
    for w in which:
        globals()[f"fig_{w}"]()
        print("drew", w)
