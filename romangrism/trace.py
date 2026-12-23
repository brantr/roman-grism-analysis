"""Empirical grism trace model from bright isolated stars.

Model (detector frame, dispersion along y):
    trace centre x at row y for a source at (xs, ys):
        x_tr(y) = xs + DX(xs, ys) + TILT(xs, ys) * (y - ys)
    the first-order trace spans rows ys + [LO(xs, ys), HI(xs, ys)]
DX, TILT, LO, HI are low-order 2D polynomials fitted to per-star
measurements.

The wavelength solution is calibrated with the direct-image colours: for
stars approximated as power laws f_lambda ~ lambda^beta, the grism count
rate at row offset r = y - ys satisfies

    ln(C_i(r) / F106_i) = A(r) + b_i * ln(lambda(r) / lambda_F106)

where b_i = ln(F158_i / F106_i) / ln(lambda_F158 / lambda_F106) is beta up
to a constant (absorbed into A). A per-row regression of
ln(C/F106) against b therefore measures ln(lambda(r)/lambda_F106) directly,
independent of the (unknown) grism sensitivity.
"""
import json
import os

import numpy as np
from astropy.table import Table

from . import CALIB_VERSION
from . import io as rio
from .util import nan_ok

# Nominal central wavelengths (microns), Roman WFI reference information
LAMBDA_C = {"F062": 0.620, "F087": 0.869, "F106": 1.060, "F129": 1.293,
            "F146": 1.464, "F158": 1.577, "F184": 1.842, "F213": 2.125}


def bands_in(t):
    """Filters with photometry in a source table, blue to red."""
    b = [c[5:] for c in t.colnames if c.startswith("flux_")]
    return sorted([x for x in b if x in LAMBDA_C], key=LAMBDA_C.get)


def ref_band(t):
    rb = t.meta.get("REFBAND")
    if rb and f"flux_{rb}" in t.colnames:
        return rb
    b = bands_in(t)
    return b[0] if b else None


def stellar_locus(t, top_frac=0.15, min_width=0.025):
    """Concentration range (r=2 / r=4 px aperture flux) of point sources,
    measured from the brightest unsaturated compact sources in the
    detection band (the PSF, and so the locus, depends on the filter:
    ~0.855 in F106, ~0.785 in F158). Cached in t.meta."""
    if "LOCUS_LO" in t.meta:
        return float(t.meta["LOCUS_LO"]), float(t.meta["LOCUS_HI"])
    rb = ref_band(t)
    f = np.asarray(t[f"flux_{rb}"], float)
    c = np.asarray(t["concentration"], float)
    ok = np.isfinite(f) & np.isfinite(c) & (np.asarray(t["nsat"]) == 0)
    br = ok & (f > np.nanpercentile(f[ok], 100 * (1 - top_frac))) & (c > 0.5)
    if br.sum() < 10:
        return 0.84, 0.91
    h, e = np.histogram(c[br], bins=np.arange(0.5, 1.0, 0.005))
    hs = np.convolve(h, np.ones(3) / 3, mode="same")
    pk = 0.5 * (e[np.argmax(hs)] + e[np.argmax(hs) + 1])
    near = br & (np.abs(c - pk) < 0.05)
    mad = 1.4826 * np.median(np.abs(c[near] - pk)) if near.any() else 0.0
    w = max(min_width, 3 * mad)
    lo, hi = pk - w, pk + w
    t.meta["LOCUS_LO"], t.meta["LOCUS_HI"] = float(lo), float(hi)
    return float(lo), float(hi)


def point_like(t, include_saturated=True):
    """Boolean mask of point sources (stellar concentration locus, or
    saturated in any band)."""
    lo, hi = stellar_locus(t)
    c = np.asarray(t["concentration"], float)
    m = (c > lo) & (c < hi)
    if include_saturated:
        m |= saturated_any(t)
    return m


def colour_bands(t, lam_range=(0.95, 2.0), min_ratio=1.15):
    """Two filters inside the grism range with the largest wavelength
    lever arm (for colour-based checks), or None."""
    b = [x for x in bands_in(t) if lam_range[0] <= LAMBDA_C[x]
         <= lam_range[1] and x != "F146"]
    if len(b) < 2:
        b = [x for x in bands_in(t) if lam_range[0] <= LAMBDA_C[x]
             <= lam_range[1]]
    if len(b) < 2:
        return None
    lo, hi = b[0], b[-1]
    if LAMBDA_C[hi] / LAMBDA_C[lo] < min_ratio:
        return None
    return lo, hi
GRISM_RANGE = (1.00, 1.93)

# first-guess geometry from the image cross-correlation (docs/findings.md)
DX0, DY0, LEN0 = -17.0, -96.0, 850.0


# ---------------------------------------------------------------- selection
def saturated_any(t):
    sat = np.asarray(t["nsat"] > 0)
    for c in t.colnames:
        if c.startswith("nsat_"):
            sat |= np.asarray(t[c] > 0)
    return sat


def saturated_in_stamp_band(t):
    """Sources with saturated pixels in the band the direct-image stamps
    are cut from (the reference band, column `nsat`). Only these have a
    clipped stamp; saturation in other bands says nothing about it."""
    return np.asarray(t["nsat"]) > 0


def is_science(t):
    """Science targets (issue #15): sources covered by the group's own
    direct imaging. Sources found only in context imaging (the padding
    around the detector, or gaps the context exposures fill) are modelled
    as contaminants but never used for calibration, extracted or searched
    for lines."""
    if "coverage" not in t.colnames:
        return np.ones(len(t), bool)
    return np.char.strip(np.asarray(t["coverage"]).astype(str)) == "own"


def select_stars(t, conc=None, min_flux=20.0, allow_sat=True,
                 margin=40, ny=4088, nx=4088, exclude=None):
    """Point sources whose whole nominal trace lands on the detector.

    Saturated stars (in the direct image) are kept when allow_sat is True:
    their dispersed traces are not saturated, so they are fine for trace
    geometry, but not for photometry-based wavelength calibration."""
    sat = saturated_any(t)
    rb = ref_band(t)
    if conc is None:
        conc = stellar_locus(t)
    f = np.asarray(t[f"apflux4_{rb}"])
    point = (t["concentration"] > conc[0]) & (t["concentration"] < conc[1])
    if allow_sat:
        point |= (sat & (t["concentration"] > conc[0] - 0.1)
                  & (t["ellipticity"] < 0.3))
    else:
        point &= ~sat
    ok = point & ((f > min_flux) | sat) & (f > 0) & is_science(t)
    cb = colour_bands(t)
    if cb is not None:
        for b in cb:
            ok &= np.asarray(t[f"apflux4_{b}"]) > 0
    lo = t["y"] + DY0 - LEN0 / 2 - 60
    hi = t["y"] + DY0 + LEN0 / 2 + 60
    ok &= (lo > 5) & (hi < ny - 5)
    ok &= (t["x"] > margin + 70) & (t["x"] < nx - margin)
    if exclude is not None:
        for (x0, x1, y0, y1) in exclude:
            inside = ((t["x"] + DX0 > x0) & (t["x"] + DX0 < x1)
                      & (hi > y0) & (lo < y1))
            ok &= ~inside
    return np.where(ok)[0]


def isolation(t, idx, dxwin=12.0, dywin=900.0, band=None):
    """Fraction of a star's flux contributed by other sources whose
    traces overlap its own (same column within dxwin, rows within dywin).
    Uses the broadest available band (F146 if present) else the
    reference band."""
    if band is None:
        band = "F146" if "flux_F146" in t.colnames else ref_band(t)
    x = np.asarray(t["x"])
    y = np.asarray(t["y"])
    f = np.clip(np.asarray(t[f"flux_{band}"]), 0, None)
    frac = np.zeros(len(idx))
    for k, i in enumerate(idx):
        sel = (np.abs(x - x[i]) < dxwin) & (np.abs(y - y[i]) < dywin)
        sel[i] = False
        frac[k] = f[sel].sum() / max(f[i], 1e-6)
    return frac


# -------------------------------------------------------------- measurement
def measure_star(g, bad, xs, ys, dx_search=(-70, 25), half=5, bkg_in=9,
                 bkg_out=24, row_pad=520):
    """Measure one star's trace in the grism image.

    Returns dict with rows (relative to ys), per-row x-centroid,
    per-row flux (sum over +-half columns), or None if not found.
    """
    ny, nx = g.shape
    yc = ys + DY0
    r0 = int(max(0, np.floor(yc - row_pad)))
    r1 = int(min(ny, np.ceil(yc + row_pad)))
    c0 = int(max(0, np.floor(xs + dx_search[0] - bkg_out)))
    c1 = int(min(nx, np.ceil(xs + dx_search[1] + bkg_out)))
    cut = g[r0:r1, c0:c1].astype(np.float64)
    cut[bad[r0:r1, c0:c1]] = np.nan
    # remove per-row level (structured background is mostly per column
    # though; take a robust column-wise background later)
    core = slice(int(yc - LEN0 / 2 + 60) - r0, int(yc + LEN0 / 2 - 60) - r0)
    prof = np.nanmedian(cut[core], axis=0)
    prof = prof - np.nanmedian(prof)
    cols = np.arange(c0, c1) - xs
    win = (cols >= dx_search[0]) & (cols <= dx_search[1])
    if not np.any(np.isfinite(prof[win])):
        return None
    j = np.nanargmax(np.where(win, prof, -np.inf))
    xpk = c0 + j
    # noise of the collapsed profile from outside the peak
    noise = 1.4826 * np.nanmedian(np.abs(prof[win] - np.nanmedian(
        prof[win])))
    snr_peak = prof[j] / max(noise, 1e-9)
    # second-highest peak (> 8 px away) for ambiguity check
    far = win & (np.abs(np.arange(c0, c1) - xpk) > 8)
    second = np.nanmax(np.where(far, prof, -np.inf))

    rel = np.arange(c0, c1) - xpk
    bsel = (np.abs(rel) >= bkg_in) & (np.abs(rel) <= bkg_out)
    tsel = np.abs(rel) <= half
    bkg = np.nanmedian(cut[:, bsel], axis=1)
    sub = cut[:, tsel] - bkg[:, None]
    good = np.isfinite(sub)
    flux = np.nansum(sub, axis=1)
    npix = good.sum(axis=1)
    flux[npix < tsel.sum() - 2] = np.nan
    xx = (np.arange(c0, c1)[tsel])[None, :]
    w = np.clip(sub, 0, None)
    w[~good] = 0
    xcen = np.where(w.sum(1) > 0, (w * xx).sum(1) / np.maximum(w.sum(1),
                                                              1e-12), np.nan)
    rows = np.arange(r0, r1) - ys
    # per-row noise from background columns
    bnoise = 1.4826 * np.nanmedian(np.abs(cut[:, bsel] - bkg[:, None]),
                                   axis=1)
    ferr = bnoise * np.sqrt(tsel.sum())
    return dict(rows=rows, flux=flux, ferr=ferr, xcen=xcen, xpk=xpk,
                snr_peak=float(snr_peak), peak=float(prof[j]),
                second=float(second))


def edges(rows, flux, smooth=5, inner=(8, 30), min_len=500):
    """Sharp throughput edges of a trace (blue and red cutoffs).

    The grism bandpass cuts off sharply at both ends, unlike the stellar
    continuum, so each edge is located at the strongest gradient near the
    trace ends and refined to the half-height crossing between the levels
    just inside and just outside the edge. Returns (r_lo, r_hi) in the same
    units as `rows` (row offset from the source), or NaNs.
    """
    f = np.nan_to_num(np.asarray(flux, float))
    k = np.ones(smooth) / smooth
    fs = np.convolve(f, k, mode="same")
    top = np.nanpercentile(fs, 95)
    if not np.isfinite(top) or top <= 0:
        return np.nan, np.nan
    lit = np.where(fs > 0.15 * top)[0]
    if len(lit) < min_len:
        return np.nan, np.nan
    a, b = lit[0], lit[-1]
    d = np.gradient(fs)
    w = 40
    ilo = a - w + np.argmax(d[max(a - w, 0):a + w])
    ihi = b - w + np.argmin(d[max(b - w, 0):b + w])

    def crossing(i, sign):
        # sign=+1: rising edge (inside is at larger index)
        ins = slice(i + sign * inner[0], i + sign * inner[1], sign)
        out = slice(i - sign * inner[0], i - sign * inner[1], -sign)
        if fs[ins].size == 0 or fs[out].size == 0:
            return np.nan        # edge runs off the measured rows
        lin, lout = np.median(fs[ins]), np.median(fs[out])
        half = 0.5 * (lin + lout)
        j0, j1 = max(i - 15, 1), min(i + 15, len(fs) - 1)
        for j in range(j0, j1):
            if (fs[j - 1] - half) * (fs[j] - half) <= 0 and fs[j] != fs[j - 1]:
                t = (half - fs[j - 1]) / (fs[j] - fs[j - 1])
                return rows[j - 1] + t * (rows[j] - rows[j - 1])
        return np.nan
    try:
        return float(crossing(ilo, +1)), float(crossing(ihi, -1))
    except (IndexError, ValueError):
        return np.nan, np.nan


# ------------------------------------------------------------------ fitting
def poly_design(x, y, order, x0=2044.0, s=2044.0):
    u, v = (np.asarray(x) - x0) / s, (np.asarray(y) - x0) / s
    cols, names = [], []
    for i in range(order + 1):
        for j in range(order + 1 - i):
            cols.append(u ** i * v ** j)
            names.append(f"x{i}y{j}")
    return np.vstack(cols).T, names


def robust_polyfit(x, y, z, order, w=None, nsig=3.0, niter=5):
    A, names = poly_design(x, y, order)
    w = np.ones_like(z) if w is None else w
    keep = np.isfinite(z) & np.isfinite(w)
    for _ in range(niter):
        coef, *_ = np.linalg.lstsq(A[keep] * w[keep, None], z[keep] * w[keep],
                                   rcond=None)
        res = z - A @ coef
        sig = 1.4826 * np.nanmedian(np.abs(res[keep]))
        new = keep & (np.abs(res) < nsig * max(sig, 1e-6))
        if new.sum() == keep.sum():
            break
        keep = new
    return dict(coef=coef.tolist(), names=names, order=order,
                rms=float(np.std(res[keep])), n=int(keep.sum()),
                nall=int(len(z))), keep


def eval_poly(model, x, y):
    A, _ = poly_design(x, y, model["order"])
    return A @ np.asarray(model["coef"])


# -------------------------------------------------------------- wavelength
def colour_wavelength(prof_rows, profs, f106, f158, rows_fit,
                      bands=("F106", "F158")):
    """Per-row regression of ln(C/F_blue) on b to get
    ln(lambda/lambda_blue). (`f106`, `f158` are the blue and red band
    fluxes; `bands` names them.)

    profs: (nstar, nrow) grism count rates on a common row-offset grid.
    Returns rows, L(r) and its error, plus the fitted linear dispersion.
    """
    l1, l2 = LAMBDA_C[bands[0]], LAMBDA_C[bands[1]]
    b = np.log(f158 / f106) / np.log(l2 / l1)
    b = b - np.median(b)
    L = np.full(len(prof_rows), np.nan)
    Le = np.full(len(prof_rows), np.nan)
    for k in range(len(prof_rows)):
        c = profs[:, k]
        ok = np.isfinite(c) & (c > 0)
        if ok.sum() < 6:
            continue
        yv = np.log(c[ok] / f106[ok])
        xv = b[ok]
        for _ in range(3):  # clip outliers
            A = np.vstack([np.ones_like(xv), xv]).T
            coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
            res = yv - A @ coef
            s = 1.4826 * np.median(np.abs(res))
            m = np.abs(res) < 3 * s
            if m.all():
                break
            xv, yv = xv[m], yv[m]
        A = np.vstack([np.ones_like(xv), xv]).T
        coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
        res = yv - A @ coef
        dof = max(len(yv) - 2, 1)
        cov = np.linalg.inv(A.T @ A) * (res @ res) / dof
        L[k], Le[k] = coef[1], np.sqrt(cov[1, 1])
    lam = l1 * np.exp(L)
    lam_err = lam * Le
    sel = np.isin(prof_rows, rows_fit) & np.isfinite(lam) & (lam_err > 0)
    w = 1.0 / lam_err[sel] ** 2
    A = np.vstack([np.ones(sel.sum()), prof_rows[sel]]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    coef = cov @ (A.T @ (w * lam[sel]))
    chi2 = float(np.sum(w * (lam[sel] - A @ coef) ** 2))
    return dict(rows=prof_rows, lam=lam, lam_err=lam_err, b=b,
                lam0=float(coef[0]), disp=float(coef[1]),
                lam0_err=float(np.sqrt(cov[0, 0])),
                disp_err=float(np.sqrt(cov[1, 1])),
                chi2=chi2, nrow=int(sel.sum()))


# ------------------------------------------------------------------ driver
SCATTER_EXCLUDE = [(2850, 3600, 3300, 4088)]


# fewest geometry stars for an exposure's own trace model (the dx model has
# 6 terms); with fewer, a prior model from other exposures of the detector
# is used, shifted to the stars that were measured
MIN_GEO = 6
GEO_KEYS = ("dx", "tilt", "lo", "hi", "length")


def adapt_prior(prior, G):
    """Prior trace models (same detector, other exposures) with their
    constant terms shifted by the median residual of this exposure's
    geometry stars G (if any; with fewer than three only dx is shifted).
    Returns (models, number of stars used)."""
    import copy
    models = copy.deepcopy(prior)
    n = len(G)
    for key in GEO_KEYS:
        if key not in models:
            continue
        # one or two stars locate the trace well (dx) but its ends poorly:
        # shift the edges and length only with three or more
        if n >= 3 or (n and key == "dx"):
            r = (np.asarray(G[key], float)
                 - eval_poly(models[key], G["x"], G["y"]))
            r = r[np.isfinite(r)]
            if len(r):
                models[key]["coef"][0] = float(models[key]["coef"][0]
                                               + np.median(r))
        models[key]["n"] = int(n)
        models[key]["prior"] = True
    return models, n


def median_models(results):
    """Median coefficients of several exposures' trace models (same
    polynomial orders), as a prior for exposures with too few stars."""
    out = {}
    for key in GEO_KEYS:
        ms = [r["models"][key] for r in results if key in r["models"]]
        if not ms:
            continue
        orders = {m["order"] for m in ms}
        if len(orders) != 1:
            continue
        coef = np.median(np.array([m["coef"] for m in ms], float), axis=0)
        out[key] = dict(coef=coef.tolist(), names=ms[0]["names"],
                        order=ms[0]["order"],
                        rms=float(np.median([m["rms"] for m in ms])),
                        n=0, nall=0)
    return out


MAX_DX_CORR = 1.0      # px: warn when the official trace needs more


def official_residuals(t, R, meas, sel, detector, verbose=True):
    """Stars' measured traces against the official optical model (issue
    #14): per-star median cross-dispersion residual (trace centroid -
    model), the cross-dispersion correction dx adopted for the exposure
    (median over the geometry stars), its trend over the detector, and the
    wavelengths the model gives at the stars' measured bandpass edges
    (a check against the per-SCA edge table). None without the model's
    columns."""
    if "om_lam" not in t.colnames:
        return None
    from . import optmodel
    from .geometry import Geometry
    from .refdata import GRISM_EDGES_NM
    geo = Geometry(t)
    by_i = {m["i"]: m for m in meas}
    rx = np.full(len(R), np.nan)
    lb = np.full(len(R), np.nan)
    lr = np.full(len(R), np.nan)
    for k, r in enumerate(R):
        i = int(r["i"])
        m = by_i.get(i)
        if m is None or not geo.valid[i]:
            continue
        rp = m["rows"] - geo.lo[i]
        ok = (np.isfinite(m["xcen"]) & (m["flux"] > 3 * m["ferr"])
              & (m["rows"] > r["lo"] + 20) & (m["rows"] < r["hi"] - 20))
        if ok.sum() >= 50:
            rx[k] = np.median(m["xcen"][ok] - (r["x"] + geo.xoff(i, rp[ok])))
        if np.isfinite(r["lo"]):
            lb[k] = float(geo.lam(i, r["lo"] - geo.lo[i]))
        if np.isfinite(r["hi"]):
            lr[k] = float(geo.lam(i, r["hi"] - geo.lo[i]))
    R["om_dx_resid"] = rx
    R["om_lam_lo_edge"] = lb
    R["om_lam_hi_edge"] = lr
    use = np.asarray(sel, bool) & np.isfinite(rx)
    edges_tab = [10.0 * v for v in GRISM_EDGES_NM.get(detector, (np.nan,
                                                                  np.nan))]
    out = dict(version=optmodel.version(), n_stars=int(use.sum()))
    if use.sum() >= 3:
        dxc = float(np.median(rx[use]))
        res_ = rx[use] - dxc
        A = np.vstack([np.ones(use.sum()), (np.asarray(R["x"])[use]
                                             - 2044) / 2044,
                       (np.asarray(R["y"])[use] - 2044) / 2044]).T
        trend, *_ = np.linalg.lstsq(A, rx[use], rcond=None)
        out.update(
            correction=dict(dx=dxc),
            dx_resid_rms_px=float(1.4826 * np.median(np.abs(res_))),
            dx_trend_px=dict(const=float(trend[0]), per_x=float(trend[1]),
                             per_y=float(trend[2]),
                             note="median residual ~ const + per_x * "
                                  "(x - 2044)/2044 + per_y * (y - 2044)/"
                                  "2044, before the correction"))
        if abs(dxc) > MAX_DX_CORR:
            out["warning"] = (f"the official trace is {dxc:+.2f} px off the "
                              "stars across the dispersion")
    else:
        out.update(correction=dict(dx=0.0),
                   note="fewer than 3 geometry stars: no correction")
    g = use & np.isfinite(lb) & np.isfinite(lr)
    if g.sum() >= 3:
        out["edges_check"] = dict(
            lam_at_measured_blue_edge_A=float(np.median(lb[g])),
            lam_at_measured_red_edge_A=float(np.median(lr[g])),
            table_A=edges_tab,
            note="model wavelength at the rows where the stars' traces "
                 "rise / fall (half-power), against the per-SCA edge table")
    if verbose:
        e = out.get("edges_check", {})
        print(f"  official model: {out['n_stars']} geometry stars, "
              f"dx correction {out['correction']['dx']:+.2f} px"
              + (f" (rms {out['dx_resid_rms_px']:.2f})"
                 if "dx_resid_rms_px" in out else "")
              + (f"; edges at {e['lam_at_measured_blue_edge_A']:.0f} / "
                 f"{e['lam_at_measured_red_edge_A']:.0f} A (table "
                 f"{edges_tab[0]:.0f} / {edges_tab[1]:.0f})" if e else ""))
        if "warning" in out:
            print("  WARNING:", out["warning"])
    return out


def fit_from_files(p, catfile, outdir="outputs", name="trace",
                   max_contam=0.3, max_contam_wl=2.0, min_flux_wl=5.0,
                   rowbin=10, make_plots=True, verbose=True, prior=None,
                   prior_from=None):
    """Fit the trace geometry and a quick wavelength solution of one grism
    exposure from its stars. `prior`: trace models (median_models of other
    exposures of the detector) used when fewer than MIN_GEO geometry stars
    are found."""
    t = Table.read(catfile)
    rb = ref_band(t)
    cb = colour_bands(t)
    g = rio.load(p["grism"]["path"])
    data = g.data.astype(np.float32)
    bad = g.bad | ~np.isfinite(data)

    idx = select_stars(t, min_flux=min_flux_wl, exclude=SCATTER_EXCLUDE)
    contam = isolation(t, idx)
    keep = contam < max(max_contam, max_contam_wl)
    idx, contam = idx[keep], contam[keep]

    meas = []
    for k, i in enumerate(idx):
        m = measure_star(data, bad, float(t["x"][i]), float(t["y"][i]))
        if m is None:
            continue
        m["i"] = int(i)
        m["contam"] = float(contam[k])
        meas.append(m)

    recs = []
    for m in meas:
        i = m["i"]
        xs, ys = float(t["x"][i]), float(t["y"][i])
        lo, hi = edges(m["rows"], m["flux"])
        ok = (np.isfinite(m["xcen"]) & (m["rows"] > lo + 20)
              & (m["rows"] < hi - 20)
              & (m["flux"] > 3 * m["ferr"]))
        if ok.sum() < 100 or not np.isfinite(lo):
            continue
        A = np.vstack([np.ones(ok.sum()), m["rows"][ok]]).T
        wts = np.clip(m["flux"][ok] / m["ferr"][ok], 0, 200)
        coef, *_ = np.linalg.lstsq(A * wts[:, None], m["xcen"][ok] * wts,
                                   rcond=None)
        res = m["xcen"][ok] - A @ coef
        recs.append(dict(i=i, id=int(t["id"][i]), x=xs, y=ys,
                         dx=float(coef[0] - xs), tilt=float(coef[1]),
                         lo=lo, hi=hi, length=hi - lo,
                         xrms=float(np.std(res)),
                         snr=m["snr_peak"], second=m["second"] / m["peak"],
                         contam=m["contam"],
                         sat=bool(saturated_any(t)[i]),
                         fref=float(t[f"apflux4_{rb}"][i]),
                         fa=float(t[f"apflux4_{cb[0]}"][i]) if cb else np.nan,
                         fb=float(t[f"apflux4_{cb[1]}"][i]) if cb else np.nan,
                         gflux=float(np.nansum(m["flux"][
                             (m["rows"] > lo) & (m["rows"] < hi)]))))
    if recs:
        R = Table(rows=recs)
    else:
        R = Table(names=("i", "id", "x", "y", "dx", "tilt", "lo", "hi",
                         "length", "xrms", "snr", "second", "contam", "sat",
                         "fref", "fa", "fb", "gflux"),
                  dtype=(int, int) + (float,) * 11 + (bool,) + (float,) * 4)
    # reject ambiguous / poor detections
    found = ((R["snr"] > 5) & (R["xrms"] < 1.5)
             & (R["dx"] > -68) & (R["dx"] < 23))
    # geometry sample: cleaner and brighter
    geo = (found & (R["contam"] < max_contam) & (R["snr"] > 10)
           & (R["second"] < 0.5) & (R["xrms"] < 1.0))
    G = R[geo]

    meas_wl = {}
    models, keeps = {}, {}
    for key, order in (("dx", 2), ("tilt", 1), ("lo", 1), ("hi", 1),
                       ("length", 1)):
        mdl, keep = robust_polyfit(G["x"], G["y"], np.asarray(G[key],
                                                              float), order)
        models[key], keeps[key] = mdl, keep
    use = keeps["dx"] & keeps["lo"] & keeps["hi"]
    geometry_source = "this exposure"
    if int(use.sum()) < MIN_GEO:
        if prior is not None and all(k in prior for k in GEO_KEYS):
            models, nshift = adapt_prior(prior, G)
            use = np.ones(len(G), bool)
            geometry_source = (
                f"PRIOR: median model of {prior_from or 'other exposures'}"
                f" (only {len(G)} geometry star(s) here, used to shift its "
                "constant terms)")
        else:
            geometry_source = (f"POOR: only {int(use.sum())} geometry "
                               f"star(s); fewer than {MIN_GEO}")
        if verbose:
            print(f"  WARNING: trace geometry {geometry_source}")
        if prior is None:
            # nothing reliable to build on: return what was measured; the
            # trace step retries with the median model of the detector's
            # other exposures
            if verbose:
                print("  (too few stars here: retried below with the median "
                      "trace model of the detector's other exposures)")
            return dict(calib_version=CALIB_VERSION,
                        grism=os.path.basename(p["grism"]["path"]),
                        ref_image=t.meta.get("REFIMG", ""),
                        n_candidates=int(len(idx)), n_measured=int(len(R)),
                        n_good=int(len(G)), n_used=int(use.sum()),
                        geometry_source=geometry_source, models=models,
                        poor=True)
    # wavelength sample: unsaturated stars (may be somewhat contaminated),
    # re-measured in a narrow window around the geometry-model prediction
    wrec = []
    sat_all = saturated_any(t)
    for k, i in enumerate(idx):
        if sat_all[i] or contam[k] >= max_contam_wl:
            continue
        xs, ys = float(t["x"][i]), float(t["y"][i])
        pdx = float(eval_poly(models["dx"], [xs], [ys])[0])
        m = measure_star(data, bad, xs, ys, dx_search=(pdx - 4, pdx + 4))
        if m is None or m["snr_peak"] < 3:
            continue
        m["i"] = int(i)
        wrec.append(dict(i=int(i), id=int(t["id"][i]), x=xs, y=ys,
                         dx=float(m["xpk"] - xs), contam=float(contam[k]),
                         snr=m["snr_peak"],
                         fref=float(t[f"apflux4_{rb}"][i]),
                         fa=float(t[f"apflux4_{cb[0]}"][i]) if cb else np.nan,
                         fb=float(t[f"apflux4_{cb[1]}"][i]) if cb else np.nan))
        meas_wl[int(i)] = m
    W = (Table(rows=wrec) if wrec else
         Table(names=("i", "id", "x", "y", "dx", "contam", "snr", "fref",
                      "fa", "fb"), dtype=(int, int) + (float,) * 8))
    rdx = np.asarray(W["dx"]) - eval_poly(models["dx"], W["x"], W["y"])
    use_wl = np.abs(rdx) < max(3 * models["dx"]["rms"], 2.0)
    if verbose:
        print(f"  candidates {len(idx)}, measured {len(R)}, found "
              f"{int(found.sum())}, geometry {len(G)} (used "
              f"{int(use.sum())}), wavelength sample {len(W)} "
              f"(consistent with model {int(use_wl.sum())})")
        print("  wavelength-sample dx residuals:", np.round(rdx, 1))

    # stack trace profiles on a common row-offset grid, relative to the
    # model edges so that small edge variations don't blur the regression
    grid = np.arange(-700, 401)
    profs = np.full((len(W), len(grid)), np.nan)
    for k, r in enumerate(W):
        m = meas_wl[int(r["i"])]
        f = m["flux"]
        fin = np.isfinite(f)
        if fin.sum() < 10:
            continue
        v = np.interp(grid, m["rows"][fin], f[fin], left=np.nan,
                      right=np.nan)
        # do not interpolate across masked gaps longer than 3 rows
        gap = np.interp(grid, m["rows"], (~fin).astype(float))
        v[gap > 0.5] = np.nan
        profs[k] = v
    gx_, gy_ = ((G["x"], G["y"]) if len(G) else ([2043.5], [2043.5]))
    lo_med = float(np.median(eval_poly(models["lo"], gx_, gy_)))
    hi_med = float(np.median(eval_poly(models["hi"], gx_, gy_)))
    rows_fit = grid[(grid > lo_med + 40) & (grid < hi_med - 40)]
    # bin rows to raise S/N per regression
    nb = len(grid) // rowbin
    gb = grid[:nb * rowbin].reshape(nb, rowbin).mean(1)
    with nan_ok():     # bins with no measured rows stay NaN
        pb = np.nanmean(profs[:, :nb * rowbin].reshape(len(W), nb, rowbin),
                        axis=2)
    rows_fit_b = gb[(gb > lo_med + 40) & (gb < hi_med - 40)]
    wl = None
    if cb is not None and use_wl.sum() >= 6:
        try:
            wl = colour_wavelength(gb, pb[use_wl],
                                   np.asarray(W["fa"])[use_wl],
                                   np.asarray(W["fb"])[use_wl], rows_fit_b,
                                   bands=cb)
        except (np.linalg.LinAlgError, ValueError):
            wl = None
    # colour regression: which end is blue (sign of the dispersion). Without
    # two suitable filters, fall back to the orientation measured on WFI01
    # (blue end at low y) and say so.
    if wl is not None:
        blue_end = "low_y" if wl["disp"] > 0 else "high_y"
        blue_src = f"colour regression {cb[0]}/{cb[1]}"
    else:
        blue_end = "low_y"
        blue_src = ("ASSUMED (no two filters in the grism range for a colour "
                    "check); WFI01 orientation")
        if verbose:
            print(f"  WARNING: blue end {blue_src}")
    # primary wavelength solution: sharp bandpass edges at the nominal
    # grism limits (linear dispersion between them)
    from .refdata import GRISM_EDGES_NM
    edges_um = tuple(v / 1000.0 for v in GRISM_EDGES_NM.get(
        p.get("detector", "WFI01"), (1000.0, 1930.0)))
    lam_b, lam_r = edges_um if blue_end == "low_y" else edges_um[::-1]
    disp_edges = (lam_r - lam_b) / (hi_med - lo_med)
    lam0_edges = lam_b - disp_edges * lo_med
    # predicted lambda from the edge solution on the colour-regression rows
    if wl is not None:
        sel = np.isfinite(wl["lam"]) & (wl["lam_err"] > 0)
        resid = (wl["lam"][sel] - (lam0_edges + disp_edges
                                   * wl["rows"][sel]))
        chi2_edges = float(np.sum((resid / wl["lam_err"][sel]) ** 2))
        colour_check = dict(
            method=f"per-row regression of ln(C/{cb[0]}) on {cb[1]}/{cb[0]} "
                   "colour (power-law stars)",
            lam0_um=wl["lam0"], lam0_err_um=wl["lam0_err"],
            disp_um_per_pix=wl["disp"], disp_err_um_per_pix=wl["disp_err"],
            nrows=wl["nrow"], chi2_linear=wl["chi2"],
            chi2_edge_solution=chi2_edges,
            colour_range_b=float(np.ptp(wl["b"])))
    else:
        colour_check = dict(method="not available")

    res = dict(calib_version=CALIB_VERSION,
               grism=os.path.basename(p["grism"]["path"]),
               ref_image=t.meta.get("REFIMG", ""),
               n_candidates=int(len(idx)), n_measured=int(len(R)),
               n_good=int(len(G)), n_used=int(use.sum()),
               geometry_source=geometry_source,
               n_wavelength_sample=int(len(W)),
               n_used_wavelength=int(use_wl.sum()),
               models=models,
               median_edges=dict(lo=lo_med, hi=hi_med),
               wavelength=dict(
                   method="bandpass edges at official per-SCA edge "
                          "wavelengths (quick estimate; see calibrate step)",
                   lam0_um=float(lam0_edges),
                   disp_um_per_pix=float(disp_edges),
                   blue_end=blue_end,
                   blue_end_source=blue_src,
                   edge_wavelengths_um=[float(lam_b), float(lam_r)],
                   note="lambda(r) = lam0 + disp * r, r = y - ys measured "
                        "from the source row in the direct image; uses "
                        "median edges (field dependence of the edges is in "
                        "models.lo / models.hi)",
                   colour_check=colour_check),
               )
    om = official_residuals(t, R, meas, geo & np.isin(
        np.arange(len(R)), np.where(geo)[0][use]) if len(G) else geo,
        p.get("detector", "WFI01"), verbose=verbose)
    if om is not None:
        res["optmodel"] = om
    R["geometry_sample"] = geo
    R.write(os.path.join(outdir, f"tracestars_{name}.fits"), overwrite=True)
    if wl is not None:
        np.savez(os.path.join(outdir, f"traceprofs_{name}.npz"), grid=grid,
                 profs=profs, wl_ids=np.asarray(W["id"]), use_wl=use_wl,
                 rows_binned=gb, lam=wl["lam"], lam_err=wl["lam_err"],
                 b=wl["b"])
    if make_plots:
        _plots(G, use, W, use_wl, models, gb, pb, wl, res,
               os.path.join(outdir, f"trace_{name}.png"))
    return res


def _plots(G, use, W, use_wl, models, grid, profs, wl, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    for a, key in zip(ax[0], ("dx", "lo", "length")):
        z = np.asarray(G[key])
        pred = eval_poly(models[key], G["x"], G["y"])
        sc = a.scatter(G["x"], G["y"], c=z, s=25, cmap="viridis",
                       edgecolor=np.where(use, "none", "r"))
        plt.colorbar(sc, ax=a)
        a.set_title(f"{key}: model rms {models[key]['rms']:.3g} "
                    f"(n={models[key]['n']})")
        a.set_xlim(0, 4088)
        a.set_ylim(0, 4088)
        a.set_aspect("equal")
    # residuals vs position
    a = ax[1, 0]
    rdx = np.asarray(G["dx"]) - eval_poly(models["dx"], G["x"], G["y"])
    rlo = np.asarray(G["lo"]) - eval_poly(models["lo"], G["x"], G["y"])
    rhi = np.asarray(G["hi"]) - eval_poly(models["hi"], G["x"], G["y"])
    a.plot(G["y"][use], rdx[use], "k.", label="dx resid")
    a.plot(G["y"][use], rlo[use], "b.", label="lo-edge resid")
    a.plot(G["y"][use], rhi[use], "r.", label="hi-edge resid")
    a.set_ylim(-10, 10)
    a.set_xlabel("source y")
    a.legend()
    # normalised, row-binned profiles of the wavelength sample, coloured
    # by F158/F106 colour (red stars should be brighter toward the red end)
    a = ax[1, 1]
    w = res["wavelength"]
    if wl is None:
        for a in ax[1, 1:]:
            a.text(0.5, 0.5, "no colour check\n(fewer than two filters in "
                   "the grism range)", ha="center", va="center",
                   transform=a.transAxes)
        a.set_title(f"edges: disp={w['disp_um_per_pix']*1e4:.2f} A/pix; "
                    f"blue end {w['blue_end']} (assumed)")
        plt.tight_layout()
        plt.savefig(path, dpi=60)
        plt.close(fig)
        return
    b = wl["b"]
    Pu = profs[use_wl]
    with nan_ok():     # plot only: columns without data stay NaN
        P = Pu / np.nanmedian(Pu[:, (grid > -450) & (grid < 250)],
                              axis=1)[:, None]
        Pmed = np.nanmedian(P, axis=0)
    cmap = plt.get_cmap("coolwarm")
    for k in np.argsort(b):
        a.plot(grid, P[k], color=cmap((b[k] - b.min()) / max(np.ptp(b),
                                                              1e-6)),
               lw=0.8)
    a.plot(grid, Pmed, "k", lw=2)
    a.set_ylim(-0.3, 2.5)
    a.set_xlabel("row offset from source y")
    a.set_title("wavelength-sample traces, 10-row bins (blue->red colour)")
    # wavelength from colour regression
    a = ax[1, 2]
    ok = np.isfinite(wl["lam"]) & (wl["lam_err"] < 0.3)
    a.errorbar(wl["rows"][ok], wl["lam"][ok], wl["lam_err"][ok], fmt="o",
               ms=2, alpha=0.6)
    w = res["wavelength"]
    a.plot(grid, w["lam0_um"] + w["disp_um_per_pix"] * grid, "r-",
           label="edge solution")
    c = w["colour_check"]
    a.plot(grid, c["lam0_um"] + c["disp_um_per_pix"] * grid, "c--",
           label="colour-regression fit")
    a.legend()
    a.axvline(res["median_edges"]["lo"], color="k", ls=":")
    a.axvline(res["median_edges"]["hi"], color="k", ls=":")
    for lam in GRISM_RANGE:
        a.axhline(lam, color="g", ls="--", lw=0.7)
    a.set_ylim(0.6, 2.4)
    a.set_xlabel("row offset from source y")
    a.set_ylabel("lambda [um] from colour regression")
    a.set_title(f"edges: disp={w['disp_um_per_pix']*1e4:.2f} A/pix; colour:"
                f" {c['disp_um_per_pix']*1e4:.1f}+-"
                f"{c['disp_err_um_per_pix']*1e4:.1f}; blue end "
                f"{w['blue_end']}")
    plt.tight_layout()
    plt.savefig(path, dpi=60)
    plt.close(fig)


# ------------------------------------------------------------ zeroth order
ZEROTH_MAX_RMS = 2.5   # px: a fit with a larger scatter is unreliable (chance
                       # matches within the +-8 px window give ~5 px)


def fit_zeroth_order(resid, t, counts_total, dx0=(-20.0, -1.0, -24.0),
                     dy0=(-1384.0, -18.0, -2.0), nstar=60, win0=40, win=8,
                     niter=3, ny=4088, nx=4088):
    """Locate zeroth-order images of bright sources in a residual image
    (data - background - first-order model) and fit their offset from the
    direct-image position as a linear function of detector position. The
    search starts from the offsets measured on WFI01 (dx0, dy0: constant, y
    and x terms): from a constant offset, exposures with few bright sources
    converged on chance matches.

    Returns (model dict with 'dx','dy' polynomials, 'frac' median flux
    fraction relative to total first-order counts, per-star table)."""
    from scipy import ndimage
    Rs = ndimage.gaussian_filter(np.clip(np.nan_to_num(resid), -5, 1e4), 1.0)
    order = np.argsort(-np.asarray(counts_total))
    yy, xx = np.mgrid[-8:9, -8:9]
    ap = (xx ** 2 + yy ** 2) <= 36
    ann = (xx ** 2 + yy ** 2) > 49
    mdx = dict(coef=list(dx0), order=1)
    mdy = dict(coef=list(dy0), order=1)
    for it in range(niter):
        w = win0 if it == 0 else win
        rows = []
        for i in order[:nstar * 3]:
            x, y = float(t["x"][i]), float(t["y"][i])
            px = x + float(eval_poly(mdx, [x], [y])[0])
            py = y + float(eval_poly(mdy, [x], [y])[0])
            ix, iy = int(round(px)), int(round(py))
            if not (w + 9 < ix < nx - w - 9 and w + 9 < iy < ny - w - 9):
                continue
            cut = Rs[iy - w:iy + w + 1, ix - w:ix + w + 1]
            j, k = np.unravel_index(np.argmax(cut), cut.shape)
            cx, cy = ix - w + k, iy - w + j
            c = resid[cy - 8:cy + 9, cx - 8:cx + 9]
            b = np.median(c[ann])
            f = float(np.sum(c[ap] - b))
            n = 1.4826 * np.median(np.abs(c[ann] - b)) * np.sqrt(ap.sum())
            # sub-pixel centroid
            cc = np.clip(c - b, 0, None) * ap
            sx = float((cc * xx).sum() / max(cc.sum(), 1e-9))
            sy = float((cc * yy).sum() / max(cc.sum(), 1e-9))
            rows.append((i, x, y, cx + sx - x, cy + sy - y, f, n,
                         f / counts_total[i]))
            if len(rows) >= nstar:
                break
        A = np.array(rows)
        frac_med = np.median(A[A[:, 5] > 5 * A[:, 6], 7])
        ok = ((A[:, 5] > 5 * A[:, 6]) & (A[:, 7] > frac_med / 4)
              & (A[:, 7] < frac_med * 4))
        mdx, kx = robust_polyfit(A[ok, 1], A[ok, 2], A[ok, 3], 1)
        mdy, ky = robust_polyfit(A[ok, 1], A[ok, 2], A[ok, 4], 1)
    use = np.zeros(len(A), bool)
    use[np.where(ok)[0][kx & ky]] = True
    frac = float(np.median(A[use, 7]))
    tab = Table(A, names=("i", "x", "y", "dx", "dy", "flux", "err", "frac"))
    tab["used"] = use
    return dict(dx=mdx, dy=mdy, frac=frac, n=int(use.sum()),
                frac_rms=float(np.std(A[use, 7]))), tab
