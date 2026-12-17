"""Analysis by synthesis at the pixel level.

The mystery data and our simulations come from the same deterministic specimen (the diffraction speckle and the
STEM lattice line up; see the report), so at the right profile the simulated image differs from the data by
Poisson noise alone. We therefore fit each acquisition by minimising the Poisson deviance between the data
(counts, mean 200 per pixel) and the simulation scaled to the same mean.
"""
import math

import numpy as np
from scipy import optimize

from . import estimate as E
from . import twin as T


def deviance(counts, sim):
    lam = np.clip(sim, 1e-12, None)
    lam = lam / lam.mean() * counts.mean()
    c = counts
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(c > 0, c * np.log(c / lam), 0.0)
    return float(2 * np.sum(t - (c - lam)))


def per_pixel(dev, data):
    return dev / data.size


# ----------------------------------------------------------------------------------------------- STEM
BIG = 1e30  # outside the range TEM-view accepts


def stem_dev(data, profile, q):
    mag, asp, shear, src = q
    if not (0.5 < mag < 2 and 0.7 < asp < 1.3 and -10 < shear < 10 and 0.05 <= src <= 5):
        return BIG
    pr = {**profile, "magCal": float(mag), "scanAspect": float(asp), "scanShear": float(shear), "sourceSize": float(src)}
    return deviance(data, T.sim_stem(pr))


def fit_stem(data, profile, x0=None):
    """The scan geometry and the source size. The specimen holds more than one lattice orientation, so a first guess
    from Fourier peaks is unreliable; instead each parameter is scanned on a coarse grid against the image itself (the
    basin of the right answer is wide: a 1 % scale error moves the edge columns by a tenth of a lattice period), and
    then all four are refined together."""
    if x0 is None:
        x0 = [1.0, 1.0, 0.0, 0.8]
        grids = [np.arange(0.92, 1.0801, 0.01), np.arange(0.95, 1.0501, 0.01), np.arange(-3.0, 3.01, 0.5), np.arange(0.4, 1.51, 0.1)]
        for i, g in enumerate(grids):
            best = min((stem_dev(data, profile, [*x0[:i], float(v), *x0[i + 1:]]), float(v)) for v in g)
            x0[i] = best[1]
    f = lambda q: stem_dev(data, profile, q)
    simplex = [x0, [x0[0] + 0.004, *x0[1:]], [x0[0], x0[1] + 0.004, *x0[2:]], [*x0[:2], x0[2] + 0.2, x0[3]], [*x0[:3], x0[3] + 0.08]]
    sol = optimize.minimize(f, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-3, maxiter=500))
    mag, asp, shear, src = sol.x
    return dict(magCal=float(mag), scanAspect=float(asp), scanShear=float(shear), sourceSize=float(src),
                deviance_per_px=per_pixel(sol.fun, data), nfev=int(sol.nfev))


# ----------------------------------------------------------------------------------------------- diffraction
def diff_dev(data, profile, q):
    cl, e1, e2 = q
    e = math.hypot(e1, e2)
    if not (0.5 < cl < 2 and e <= 0.2):
        return BIG
    ang = math.degrees(0.5 * math.atan2(e2, e1))
    pr = {**profile, "camLCal": float(cl), "ellip": float(e), "ellipAng": float(ang)}
    return deviance(data, T.sim_diffraction(pr))


def fit_diffraction(data, profile):
    best = None
    for cl in np.arange(0.90, 1.1001, 0.005):
        d = diff_dev(data, profile, (cl, 0.0, 0.0))
        if best is None or d < best[0]:
            best = (d, cl)
    cl0 = best[1]
    best = None
    for e in (0.005, 0.015, 0.025, 0.035):
        for a in np.arange(-90, 90, 15):
            q = (cl0, e * math.cos(math.radians(2 * a)), e * math.sin(math.radians(2 * a)))
            d = diff_dev(data, profile, q)
            if best is None or d < best[0]:
                best = (d, q)
    x0 = list(best[1])
    f = lambda q: diff_dev(data, profile, q)
    simplex = [x0, [x0[0] + 0.003, x0[1], x0[2]], [x0[0], x0[1] + 0.004, x0[2]], [x0[0], x0[1], x0[2] + 0.004]]
    sol = optimize.minimize(f, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-6, fatol=1e-3, maxiter=400))
    cl, e1, e2 = sol.x
    e = math.hypot(e1, e2)
    ang = (math.degrees(0.5 * math.atan2(e2, e1)) + 90) % 180 - 90
    return dict(camLCal=float(cl), ellip=float(e), ellipAng=float(ang), deviance_per_px=per_pixel(sol.fun, data), nfev=int(sol.nfev))


# ----------------------------------------------------------------------------------------------- TEM
def tem_profile(profile, q):
    Cs, D, conv = q
    Cc = D / E.focal_spread(1.0, profile["dE"], profile.get("dVV", 1e-6), profile.get("dII", 5e-7))
    return {**profile, "CsUnc": float(Cs), "Cc": float(Cc), "convTEM": float(conv)}


def tem_dev(series, profile, defoci, q):
    pr = tem_profile(profile, q)
    if not (0.01 <= pr["CsUnc"] <= 10 and 0.005 <= pr["convTEM"] <= 2 and 0.1 <= pr["Cc"] <= 10):
        return BIG
    sims = T.sim_tem(pr, defoci)
    return sum(deviance(d, s) for d, s in zip(series, sims))


def fit_tem(series, profile, defoci, grid=True):
    f = lambda q: tem_dev(series, profile, defoci, q)
    best = None
    if grid:
        for Cs in np.arange(0.8, 2.81, 0.1):
            for D in (20.0, 35.0, 50.0, 65.0, 80.0, 95.0):
                for conv in (0.04, 0.09, 0.14):
                    d = f((Cs, D, conv))
                    if best is None or d < best[0]:
                        best = (d, (Cs, D, conv))
    x0 = list(best[1])
    simplex = [x0, [x0[0] + 0.05, *x0[1:]], [x0[0], x0[1] + 5, x0[2]], [x0[0], x0[1], x0[2] + 0.015]]
    sol = optimize.minimize(f, x0, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-3, maxiter=500))
    Cs, D, conv = sol.x
    return dict(CsUnc=float(Cs), focal_spread_A=float(D), convTEM=float(conv),
                deviance_per_px=per_pixel(sol.fun, series), nfev=int(sol.nfev), grid_start=list(map(float, x0)))


def curvature_sd(f, x, steps):
    """1-sigma errors from the curvature of the deviance (Δdeviance = 1 at one sigma for one parameter)."""
    x = np.array(x, float)
    n = len(x)
    Hm = np.zeros((n, n))
    f0 = f(x)
    for i in range(n):
        ei = np.zeros(n); ei[i] = steps[i]
        fp, fm = f(x + ei), f(x - ei)
        Hm[i, i] = (fp - 2 * f0 + fm) / steps[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = steps[j]
            fpp, fpm, fmp, fmm = f(x + ei + ej), f(x + ei - ej), f(x - ei + ej), f(x - ei - ej)
            Hm[i, j] = Hm[j, i] = (fpp - fpm - fmp + fmm) / (4 * steps[i] * steps[j])
    # deviance = -2 log L, so the Fisher matrix is H/2
    cov = np.linalg.pinv(Hm / 2)
    return [float(math.sqrt(max(cov[i, i], 0))) for i in range(n)], Hm.tolist()
