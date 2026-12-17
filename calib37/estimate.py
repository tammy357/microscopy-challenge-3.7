"""Estimators for the eleven parameters of the 3.7 mystery instrument.

Each estimator works in a space that ignores what it does not fit, as the challenge README suggests:
- diffraction: ring radii against azimuth (camera length, projector ellipticity and its axis);
- STEM: reciprocal-lattice peak positions (magnification, scan aspect and shear) and Bragg-peak amplitudes
  against simulations (source size);
- TEM: radially averaged power spectra of the focal series against simulations (Cs, focal spread,
  illumination semi-angle). Cc and dE enter TEM-view only through the focal spread, so only that is fitted
  here; `split_focal_spread` turns it into Cc and dE.
"""
import math

import numpy as np
from scipy import ndimage, optimize

from . import twin as T

KV = 200.0
MC2 = 510998.95  # eV
AU_A = 4.0782
STO_A = 3.905
DIFF_W = 256
K_PER_PX_NOM = 0.006853228094014114  # 1/Å per pixel at the nominal 1000 mm (README.json)
STEM_PX_NOM = 50.0 / 224  # Å
TEM_PX_NOM = 200.0 / 224  # Å


def wavelength(kV=KV):
    E = kV * 1e3
    return 12.2643 / math.sqrt(E * (1 + 0.97845e-6 * E))  # Å


def focal_spread(Cc_mm, dE_eV, dVV=1e-6, dII=5e-7, kV=KV):
    """TEM-view's focal spread in Å (js/profile.js)."""
    E = kV * 1e3
    sE = dE_eV / 2.355 / E
    rel = (1 + E / MC2) / (1 + E / (2 * MC2))
    return Cc_mm * 1e7 * rel * math.sqrt(sE * sE + dVV * dVV + 4 * dII * dII)


# ----------------------------------------------------------------------------------------------- diffraction
AU_RINGS = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1)]


def _ring_g(hkl):
    return math.sqrt(sum(i * i for i in hkl)) / AU_A


def ring_points(pattern, n_az=90, center=(127.5, 127.5), camLCal_guess=1.0, halfwidth=5.0):
    """Sub-pixel ring radius in each azimuthal sector for each gold ring: list of (ring, phi, r, weight)."""
    W = pattern.shape[0]
    cy, cx = center[1], center[0]
    y, x = np.indices(pattern.shape, dtype=float)
    phi = np.arctan2(y - cy, x - cx)
    r = np.hypot(y - cy, x - cx)
    img = np.log1p(np.clip(pattern, 0, None))
    pts = []
    edges = np.linspace(-np.pi, np.pi, n_az + 1)
    for ring in AU_RINGS:
        r0 = _ring_g(ring) * camLCal_guess / K_PER_PX_NOM
        if r0 + 3 * halfwidth > W / 2 - 1:
            continue
        for a0, a1 in zip(edges[:-1], edges[1:]):
            m = (phi >= a0) & (phi < a1) & (np.abs(r - r0) < 3 * halfwidth)
            if m.sum() < 20:
                continue
            rr, vv = r[m], img[m]
            bins = np.arange(r0 - 3 * halfwidth, r0 + 3 * halfwidth + 0.25, 0.5)
            idx = np.digitize(rr, bins)
            prof = np.array([vv[idx == i].mean() if np.any(idx == i) else np.nan for i in range(1, len(bins))])
            rc = 0.5 * (bins[1:] + bins[:-1])
            ok = np.isfinite(prof)
            rc, prof = rc[ok], prof[ok]
            if len(rc) < 8:
                continue
            # Gaussian peak on a linear background
            def f(p, x):
                return p[0] + p[1] * (x - r0) + p[2] * np.exp(-0.5 * ((x - p[3]) / p[4]) ** 2)
            p0 = [np.percentile(prof, 20), 0.0, prof.max() - np.percentile(prof, 20), rc[np.argmax(prof)], 1.5]
            try:
                p, cov = optimize.curve_fit(lambda xx, *q: f(q, xx), rc, prof, p0=p0, maxfev=4000)
            except Exception:
                continue
            if not (abs(p[3] - r0) < 2.5 * halfwidth and 0.3 < abs(p[4]) < 4 * halfwidth and p[2] > 0):
                continue
            err = math.sqrt(max(cov[3, 3], 1e-8)) if np.all(np.isfinite(cov)) else 1.0
            pts.append((ring, 0.5 * (a0 + a1), p[3], 1.0 / max(err, 0.02) ** 2))
    return pts


def _ellipse_r(phi, g_px, e, ang):
    c, s = np.cos(phi - ang), np.sin(phi - ang)
    return g_px / np.sqrt((c / (1 + e / 2)) ** 2 + (s / (1 - e / 2)) ** 2)


def fit_diffraction(pattern):
    """camLCal, ellip, ellipAng (deg) and the ring centre, by least squares on ring radius against azimuth."""
    center = (DIFF_W / 2 - 0.5, DIFF_W / 2 - 0.5)
    camL = 1.0
    for it in range(3):
        pts = ring_points(pattern, center=center, camLCal_guess=camL)
        rings = np.array([_ring_g(p[0]) for p in pts])
        phi0 = np.array([p[1] for p in pts])
        rad = np.array([p[2] for p in pts])
        w = np.sqrt(np.array([p[3] for p in pts]))

        def res(q):
            cl, e1, e2, cx, cy = q  # e1 = e cos 2θ, e2 = e sin 2θ keeps the axis well behaved
            e = math.hypot(e1, e2)
            ang = 0.5 * math.atan2(e2, e1)
            # each measured point sits at (r, phi) about the assumed centre; move it to the fitted centre
            X = center[0] + rad * np.cos(phi0) - cx
            Y = center[1] + rad * np.sin(phi0) - cy
            r = np.hypot(X, Y)
            ph = np.arctan2(Y, X)
            model = _ellipse_r(ph, rings * cl / K_PER_PX_NOM, e, ang)
            return (r - model) * w
        q0 = [camL, 0.005, 0.0, center[0], center[1]]
        sol = optimize.least_squares(res, q0, x_scale=[0.01, 0.01, 0.01, 0.5, 0.5])
        cl, e1, e2, cx, cy = sol.x
        J = sol.jac
        dof = max(len(sol.fun) - len(sol.x), 1)
        cov = np.linalg.pinv(J.T @ J) * (sol.fun @ sol.fun) / dof
        camL, center = cl, (cx, cy)
    e = math.hypot(e1, e2)
    ang = math.degrees(0.5 * math.atan2(e2, e1))
    ang = (ang + 90) % 180 - 90
    # propagate to e and the angle
    g = np.array([[e1 / e, e2 / e], [-e2 / (2 * e * e), e1 / (2 * e * e)]]) if e > 0 else np.eye(2)
    ce = g @ cov[1:3, 1:3] @ g.T
    return dict(camLCal=float(cl), ellip=float(e), ellipAng=float(ang), center=[float(cx), float(cy)],
                sd=dict(camLCal=float(math.sqrt(cov[0, 0])), ellip=float(math.sqrt(max(ce[0, 0], 0))),
                        ellipAng=float(math.degrees(math.sqrt(max(ce[1, 1], 0))))), n_points=len(pts))


# ----------------------------------------------------------------------------------------------- STEM lattice
def _fft_peaks(img, pad=4):
    a = img - img.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    N = a.shape[0] * pad
    F = np.fft.fftshift(np.fft.fft2(a * w, s=(N, N)))
    return np.abs(F), N


def lattice_peaks(img, pad=4, hk_max=4):
    """Measured reciprocal-lattice points (cycles per image pixel) of the strongest square lattice, indexed (h, k),
    with their amplitudes."""
    A, N = _fft_peaks(img, pad)
    c = N // 2
    # first guess of the (1,0) and (0,1) peaks: strongest peaks in the ring around the expected lattice spacing
    k_exp = STEM_PX_NOM / STO_A  # cycles per pixel for magCal = 1
    yy, xx = np.indices(A.shape)
    kr = np.hypot(yy - c, xx - c) / N
    ring = (kr > 0.8 * k_exp) & (kr < 1.2 * k_exp)
    B = np.where(ring, A, 0)
    i1 = np.unravel_index(np.argmax(B), A.shape)
    v1 = np.array([(i1[1] - c) / N, (i1[0] - c) / N])
    # the second basis vector: the strongest peak in the ring roughly perpendicular to v1
    ang = np.arctan2(yy - c, xx - c)
    a1 = math.atan2(v1[1], v1[0])
    perp = ring & (np.abs(np.cos(ang - a1)) < 0.35)
    B2 = np.where(perp, A, 0)
    i2 = np.unravel_index(np.argmax(B2), A.shape)
    v2 = np.array([(i2[1] - c) / N, (i2[0] - c) / N])
    pts = []
    for h in range(-hk_max, hk_max + 1):
        for k in range(-hk_max, hk_max + 1):
            if (h, k) == (0, 0) or h * h + k * k > hk_max * hk_max:
                continue
            g = h * v1 + k * v2
            if abs(g[0]) > 0.45 or abs(g[1]) > 0.45:
                continue
            px, py = c + g[0] * N, c + g[1] * N
            ix, iy = int(round(px)), int(round(py))
            if not (3 <= ix < N - 3 and 3 <= iy < N - 3):
                continue
            win = A[iy - 3:iy + 4, ix - 3:ix + 4]
            j = np.unravel_index(np.argmax(win), win.shape)
            jy, jx = iy - 3 + j[0], ix - 3 + j[1]
            if not (1 <= jx < N - 1 and 1 <= jy < N - 1):
                continue
            # refine with a log-parabola through the 3x3 neighbourhood (Gaussian peak)
            L = np.log(A[jy - 1:jy + 2, jx - 1:jx + 2] + 1e-12)
            dx_ = 0.5 * (L[1, 0] - L[1, 2]) / (L[1, 0] - 2 * L[1, 1] + L[1, 2])
            dy_ = 0.5 * (L[0, 1] - L[2, 1]) / (L[0, 1] - 2 * L[1, 1] + L[2, 1])
            if abs(dx_) > 1 or abs(dy_) > 1:
                continue
            kx, ky = (jx + dx_ - c) / N, (jy + dy_ - c) / N
            # noise level around the peak for a signal-to-noise weight
            ring_noise = np.median(A[max(jy - 12, 0):jy + 13, max(jx - 12, 0):jx + 13])
            snr = A[jy, jx] / max(ring_noise, 1e-12)
            if snr < 4:
                continue
            pts.append(dict(h=h, k=k, kx=kx, ky=ky, amp=float(A[jy, jx]), snr=float(snr)))
    return pts


def fit_lattice(img):
    """magCal, scanAspect, scanShear (deg) and the lattice rotation, from the STEM image of SrTiO3 [001].
    TEM-view draws specimen point s at image pixel d with s - c = M (d - c), M = [[1, tan γ], [0, a]], so an image
    reciprocal vector k is related to the specimen's by k = Mᵀ g."""
    pts = lattice_peaks(img)
    H = np.array([[p["h"], p["k"]] for p in pts], float)
    K = np.array([[p["kx"], p["ky"]] for p in pts])
    w = np.sqrt(np.array([min(p["snr"], 200.0) for p in pts]))

    def model(q):
        mag, a, gam, th = q
        L = STO_A / (STEM_PX_NOM * mag)  # specimen lattice constant in specimen pixels
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        G = (H @ R.T) / L  # specimen reciprocal vectors, cycles per specimen pixel
        t = math.tan(math.radians(gam))
        MT = np.array([[1.0, 0.0], [t, a]])
        return G @ MT.T

    def res(q):
        return ((model(q) - K) * w[:, None]).ravel()
    best = None
    for th0 in np.linspace(-math.pi / 4, math.pi / 4, 7):
        sol = optimize.least_squares(res, [1.0, 1.0, 0.0, th0], x_scale=[0.01, 0.01, 0.5, 0.05])
        if best is None or sol.cost < best.cost:
            best = sol
    J = best.jac
    dof = max(len(best.fun) - 4, 1)
    cov = np.linalg.pinv(J.T @ J) * (best.fun @ best.fun) / dof
    mag, a, gam, th = best.x
    return dict(magCal=float(mag), scanAspect=float(a), scanShear=float(gam), rotation_deg=float(math.degrees(th)),
                sd=dict(magCal=float(math.sqrt(cov[0, 0])), scanAspect=float(math.sqrt(cov[1, 1])),
                        scanShear=float(math.sqrt(cov[2, 2]))), n_peaks=len(pts))


def peak_amplitudes(img, hk_list=None):
    """Bragg-peak amplitudes of the square lattice, normalised by their sum over the low orders."""
    pts = lattice_peaks(img, hk_max=5)
    amp = {}
    for p in pts:
        key = tuple(sorted((abs(p["h"]), abs(p["k"]))))
        amp.setdefault(key, []).append(p["amp"])
    amp = {k: float(np.mean(v)) for k, v in amp.items()}
    return amp


def fit_source_size(img, profile, grid=None, stage=(0.0, 0.0)):
    """Source size by comparing the fall-off of Bragg-peak amplitudes with simulations at trial source sizes."""
    grid = grid if grid is not None else np.round(np.arange(0.3, 1.71, 0.1), 2)
    data = peak_amplitudes(img)
    curves = []
    for s in grid:
        sim = T.sim_stem({**profile, "sourceSize": float(s)}, stage=stage)
        curves.append(peak_amplitudes(sim))
    keys = [k for k in data if all(k in c for c in curves) and k != (0, 0)]
    keys = sorted(keys, key=lambda k: k[0] ** 2 + k[1] ** 2)
    ref = [k for k in keys if k in ((0, 1), (1, 1))] or keys[:2]

    def vec(d):
        n = sum(d[k] for k in ref)
        return np.array([math.log(d[k] / n) for k in keys])
    dv = vec(data)
    cost = np.array([np.sum((vec(c) - dv) ** 2) for c in curves])
    i = int(np.argmin(cost))
    j0, j1 = max(i - 2, 0), min(i + 3, len(grid))
    if j1 - j0 >= 3:
        cc = np.polyfit(grid[j0:j1], cost[j0:j1], 2)
        s_best = float(-cc[1] / (2 * cc[0])) if cc[0] > 0 else float(grid[i])
        s_best = float(np.clip(s_best, grid[0], grid[-1]))
    else:
        s_best = float(grid[i])
    return dict(sourceSize=s_best, grid=list(map(float, grid)), cost=list(map(float, cost)), keys=[list(k) for k in keys])


# ----------------------------------------------------------------------------------------------- TEM focal series
def radial_ps(img, nbins=None):
    a = img / img.mean()
    a = a - a.mean()
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    f = np.abs(np.fft.fftshift(np.fft.fft2(a * w))) ** 2
    y, x = np.indices(f.shape)
    c = f.shape[0] // 2
    r = np.hypot(y - c, x - c).astype(int)
    p = np.bincount(r.ravel(), f.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    nb = nbins or c
    return p[:nb], float((w ** 2).sum())


def tem_cost_factory(series, profile, defoci, kmin=6, kmax=100, stages=((0.0, 0.0),)):
    data = [radial_ps(im) for im in series]
    wsum = data[0][1]

    def ps_sim(q):
        Cs, D, conv = q
        # TEM-view sets the focal spread from Cc and dE; hold dE and move Cc to reach the trial D
        Cc = D / focal_spread(1.0, profile["dE"], profile.get("dVV", 1e-6), profile.get("dII", 5e-7))
        pr = {**profile, "CsUnc": float(Cs), "Cc": float(Cc), "convTEM": float(conv)}
        acc = None
        for st in stages:
            sims = T.sim_tem(pr, defoci, stage=st)
            ps = np.array([radial_ps(s)[0] for s in sims])
            acc = ps if acc is None else acc + ps
        return acc / len(stages)

    def cost(q):
        ps = ps_sim(q)
        tot = 0.0
        for i, (d, _) in enumerate(data):
            floor = wsum / T.COUNTS  # Poisson noise of the data, mean-normalised
            m = np.log(ps[i][kmin:kmax] + floor)
            dd = np.log(d[kmin:kmax])
            r = dd - m
            tot += np.mean((r - r.mean()) ** 2)
        return tot
    return cost, ps_sim


def fit_tem(series, profile, defoci, stages=((0.0, 0.0),), x0=None):
    cost, _ = tem_cost_factory(series, profile, defoci, stages=stages)
    # coarse grid, then Nelder-Mead
    if x0 is None:
        best = None
        for Cs in (0.9, 1.3, 1.8, 2.3, 2.7):
            for D in (25.0, 45.0, 70.0):
                c = cost((Cs, D, 0.08))
                if best is None or c < best[0]:
                    best = (c, (Cs, D, 0.08))
        x0 = best[1]
    sol = optimize.minimize(cost, x0, method="Nelder-Mead",
                            options=dict(xatol=1e-3, fatol=1e-7, maxiter=220, initial_simplex=[
                                x0, (x0[0] + 0.15, x0[1], x0[2]), (x0[0], x0[1] + 8, x0[2]), (x0[0], x0[1], x0[2] + 0.02)]))
    Cs, D, conv = sol.x
    return dict(CsUnc=float(Cs), focal_spread_A=float(D), convTEM=float(conv), cost=float(sol.fun), nfev=int(sol.nfev))


# ----------------------------------------------------------------------------------------------- Cc and dE
def split_focal_spread(D, D_sd, allowed, tol=dict(Cc=0.15, dE=0.08), n=200000, seed=0, on_ridge=True):
    """Only the focal spread D is identifiable. Sample (Cc, dE) uniformly over the allowed box, weight by the
    likelihood of the measured D, and choose the values that maximise the expected challenge score. With
    on_ridge=True the choice is restricted to points that reproduce D exactly, so the profile still makes the
    same images."""
    rng = np.random.default_rng(seed)
    Cc = rng.uniform(*allowed["Cc"], n)
    dE = rng.uniform(*allowed["dE"], n)
    Dm = np.array([focal_spread(c, e) for c, e in zip(Cc, dE)])
    wts = np.exp(-0.5 * ((Dm - D) / D_sd) ** 2)
    wts /= wts.sum()
    keep = wts > 1e-9
    Cc, dE, wts = Cc[keep], dE[keep], wts[keep]

    def exp_score(c, e):
        return float(np.sum(wts * (100 * np.exp(-np.abs(Cc - c) / tol["Cc"]) + 100 * np.exp(-np.abs(dE - e) / tol["dE"])) / 2))
    cands = []
    for e in np.linspace(*allowed["dE"], 181):
        c = D / focal_spread(1.0, e)
        if on_ridge and not (allowed["Cc"][0] <= c <= allowed["Cc"][1]):
            continue
        if on_ridge:
            cands.append((exp_score(c, e), c, e))
    if not on_ridge:
        for c in np.linspace(*allowed["Cc"], 81):
            for e in np.linspace(*allowed["dE"], 46):
                cands.append((exp_score(c, e), c, e))
    s, c, e = max(cands)
    # posterior spread along the ridge, for an honest interval
    q = lambda x: [float(np.interp(p, np.cumsum(wts[np.argsort(x)]), np.sort(x))) for p in (0.16, 0.5, 0.84)]
    return dict(Cc=float(c), dE=float(e), expected_mean_score_of_pair=s, Cc_posterior_16_50_84=q(Cc), dE_posterior_16_50_84=q(dE))
