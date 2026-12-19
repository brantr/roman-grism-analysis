"""Grism sensitivity and wavelength calibration from stars, using the
direct-image photometry in several filters.

1. Fit each star's photometry in whichever of F106/F129/F146/F158/F184/F213
   are available (>= 2; absolute, via the L2 conversion to MJy/sr) with
   BT-Settl dwarf templates.
2. Predict each star's grism count rate per row from the template, the
   official grism effective area and a wavelength mapping, and fit the
   mapping plus a smooth throughput correction to the measured traces.

Rows within a margin of the trace ends are excluded from step 2, so that
the wavelength mapping is not forced by the (uncertain) edge wavelengths;
it is constrained instead by the stars' broad spectral features.
"""
import numpy as np
from scipy.optimize import least_squares

from . import refdata

H_CGS = 6.62607e-27
C_ANG = 2.99792458e18          # Angstrom / s
BANDS = ("F106", "F146", "F158", "F213")
# filters fully inside the stellar-template coverage (0.8-2.45 um); any
# subset of these (>= 2) can be used for template fits
TEMPLATE_BANDS = ("F106", "F129", "F146", "F158", "F184", "F213")


class Throughputs:
    def __init__(self, detector="WFI01", gain=1.72):
        a = refdata.effective_area(detector)
        self.wave_A = a["Wave"] * 1e4
        self.area = {k: a[k] * 1e4 for k in a if k != "Wave"}   # cm^2
        self.gain = gain
        self.detector = detector

    def counts_per_flam(self, band, wave_A, flam):
        """DN/s for a spectrum f_lambda [erg/s/cm^2/A] through `band`."""
        A = np.interp(wave_A, self.wave_A, self.area[band], left=0, right=0)
        return np.trapezoid(flam * A * wave_A / (H_CGS * C_ANG), wave_A) \
            / self.gain


def implied_gain(thr, conv_mjysr, pixel_area_sr):
    """Gain implied by an L2 imaging conversion and the official area."""
    out = {}
    for b, c in conv_mjysr.items():
        lam = thr.wave_A
        e_per_jy = 1e-23 / H_CGS * np.trapezoid(thr.area[b] / lam, lam)
        out[b] = e_per_jy * c * pixel_area_sr * 1e6
    return out


def synth_grid(thr, tmpl, bands=BANDS):
    """Synthetic DN/s for each template (unit normalisation) and band."""
    w = tmpl["wave_A"].astype(float)
    return np.array([[thr.counts_per_flam(b, w, f.astype(float))
                      for b in bands] for f in tmpl["flam"]])


def fit_photometry(obs, err, grid, sys_frac=0.03, offsets=None):
    """Best template per star (chi^2 with analytic scale).

    obs, err: (nstar, nband) DN/s.  grid: (ntmpl, nband).
    Returns best index, scale, chi2, and the chi2 array.
    """
    if offsets is not None:
        obs = obs * offsets[None, :]
        err = err * offsets[None, :]
    e2 = err ** 2 + (sys_frac * obs) ** 2
    w = 1.0 / e2                                    # (ns, nb)
    num = (obs * w) @ grid.T                        # (ns, nt)
    den = w @ (grid.T ** 2)                         # (ns, nt)
    s = num / den
    chi2 = (w * obs ** 2).sum(1)[:, None] - num ** 2 / den
    best = np.argmin(chi2, axis=1)
    k = np.arange(len(obs))
    return best, s[k, best], chi2[k, best], chi2


def calibrate_offsets(obs, err, grid, niter=4, ref=1):
    """Per-band multiplicative zero-point corrections from the stellar
    locus (median data/model ratio), with band `ref` held fixed."""
    off = np.ones(obs.shape[1])
    for _ in range(niter):
        best, s, _, _ = fit_photometry(obs, err, grid, offsets=off)
        model = s[:, None] * grid[best]
        r = np.median(model / (obs * off[None, :]), axis=0)
        off = off * r / r[ref]
    return off


# ------------------------------------------------------------- grism model
def grism_model_rows(rprime, lam0_A, disp_A, wave_A, flam, thr, kcoef=(),
                     lam_ref=14500.0):
    """Predicted DN/s per row for rows `rprime` (relative to the blue edge)
    for a star with spectrum flam(wave_A): f * A_grism * lambda/hc * D * k."""
    lam = lam0_A + disp_A * rprime
    f = np.interp(lam, wave_A, flam, left=0, right=0)
    A = np.interp(lam, thr.wave_A, thr.area["Grism_1stOrder"], left=0,
                  right=0)
    k = np.ones_like(lam)
    x = (lam - lam_ref) / 5000.0
    for i, c in enumerate(kcoef):
        k = k + c * x ** (i + 1)
    return f * A * lam / (H_CGS * C_ANG) * disp_A / thr.gain * k


def fit_wavelength(stars, thr, lam0_A=10000.0, disp_A=11.0, nk=2,
                   margin=60, length=840.0, fit_scale=True):
    """Joint fit of lambda(r') = lam0 + disp * r' and a smooth correction
    k(lambda) = 1 + sum c_i x^i, plus a free scale per star.

    stars: list of dict(rprime, flux, ferr, wave_A, flam) where flam is
    already scaled to the star's photometry.
    """
    sel = []
    for s in stars:
        m = ((s["rprime"] > margin) & (s["rprime"] < length - margin)
             & np.isfinite(s["flux"]) & np.isfinite(s["ferr"])
             & (s["ferr"] > 0))
        sel.append(m)
    ns = len(stars)

    def resid(p):
        l0, d = p[0], p[1]
        kc = p[2:2 + nk]
        sc = np.exp(p[2 + nk:]) if fit_scale else np.ones(ns)
        out = []
        for s, m, a in zip(stars, sel, sc):
            mod = a * grism_model_rows(s["rprime"][m], l0, d, s["wave_A"],
                                       s["flam"], thr, kc)
            out.append((s["flux"][m] - mod) / s["ferr"][m])
        return np.concatenate(out)

    p0 = np.r_[lam0_A, disp_A, np.zeros(nk), np.zeros(ns if fit_scale
                                                      else 0)]
    res = least_squares(resid, p0, x_scale=np.r_[10.0, 0.05,
                                                 0.1 * np.ones(nk),
                                                 0.1 * np.ones(len(p0) - 2
                                                               - nk)],
                        loss="soft_l1", f_scale=3.0)
    J = res.jac
    dof = max(len(res.fun) - len(p0), 1)
    chi2 = float(np.sum(res.fun ** 2))
    try:
        cov = np.linalg.inv(J.T @ J) * chi2 / dof
        perr = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        perr = np.full(len(p0), np.nan)
    return dict(lam0_A=res.x[0], disp_A=res.x[1], kcoef=res.x[2:2 + nk],
                scales=np.exp(res.x[2 + nk:]) if fit_scale else np.ones(ns),
                lam0_err=perr[0], disp_err=perr[1], chi2=chi2, dof=dof,
                npts=len(res.fun), success=res.success)


def chi2_scan(stars, thr, lam0_grid, disp_grid, nk=2, margin=60,
              length=840.0):
    """chi^2 surface over (lam0, disp) with k and per-star scales
    re-optimised at each point (linear-ish, fast enough for small grids)."""
    out = np.full((len(lam0_grid), len(disp_grid)), np.nan)
    for i, l0 in enumerate(lam0_grid):
        for j, d in enumerate(disp_grid):
            r = _fit_fixed(stars, thr, l0, d, nk, margin, length)
            out[i, j] = r
    return out


def _fit_fixed(stars, thr, l0, d, nk, margin, length):
    ns = len(stars)
    sel = [((s["rprime"] > margin) & (s["rprime"] < length - margin)
            & np.isfinite(s["flux"]) & (s["ferr"] > 0)) for s in stars]

    def resid(p):
        kc = p[:nk]
        sc = np.exp(p[nk:])
        out = []
        for s, m, a in zip(stars, sel, sc):
            mod = a * grism_model_rows(s["rprime"][m], l0, d, s["wave_A"],
                                       s["flam"], thr, kc)
            out.append((s["flux"][m] - mod) / s["ferr"][m])
        return np.concatenate(out)
    res = least_squares(resid, np.zeros(nk + ns), loss="soft_l1",
                        f_scale=3.0)
    return float(np.sum(res.fun ** 2))


# ------------------------------------------------------ adopted solution
def official_wavelength_map(lam_blue_A, nrow=900, step=0.25):
    """lambda(r') from the blue edge using the official (field-centre)
    dispersion table: integrate dr = dlambda / D(lambda)."""
    lam_nm, disp_nm = refdata.grism_dispersion_center()
    lam = np.arange(lam_blue_A, 21000.0, step)
    D = np.interp(lam / 10.0, lam_nm, disp_nm) * 10.0          # A/pix
    pix = np.concatenate([[0.0], np.cumsum(step / D[:-1])])
    return pix, lam


def lambda_of_rprime(rprime, lam_blue_A):
    pix, lam = official_wavelength_map(lam_blue_A)
    return np.interp(rprime, pix, lam, left=np.nan, right=np.nan)


def dlam_drow(rprime, lam_blue_A):
    lam = lambda_of_rprime(rprime, lam_blue_A)
    lam_nm, disp_nm = refdata.grism_dispersion_center()
    return np.interp(lam / 10.0, lam_nm, disp_nm) * 10.0


def zero_point_scan(stars, thr, lam_grid, disp_A, nk=2, margin=60,
                    length=840.0):
    """1D scan of the blue-edge wavelength at fixed dispersion.
    Returns chi2 rescaled so that chi2/dof = 1 at the minimum."""
    c = np.array([_fit_fixed(stars, thr, l, disp_A, nk, margin, length)
                  for l in lam_grid])
    npts = sum(int(((s["rprime"] > margin) & (s["rprime"] < length - margin)
                    & np.isfinite(s["flux"])).sum()) for s in stars)
    return c / (c.min() / max(npts - nk - len(stars), 1))


def response_function(detector, thr, official=True):
    """f(lambda_A) -> DN/s per A per (erg/s/cm2/A): the in-flight absolute
    flux calibration (issue #14; pre-flight curve, rescaled, beyond its
    1003-1907 nm) or, with official=False, the pre-flight effective area /
    gain."""
    def pre(w):
        w = np.asarray(w, float)
        A = np.interp(w, thr.wave_A, thr.area["Grism_1stOrder"], left=0,
                      right=0)
        return A * w / (H_CGS * C_ANG) / thr.gain
    if not official:
        return pre
    from . import optmodel

    def shape(w):
        # pre-flight curve shape only (rescaled to the in-flight one at the
        # ends of its range, so no gain enters)
        w = np.asarray(w, float)
        return np.interp(w, thr.wave_A, thr.area["Grism_1stOrder"], left=0,
                         right=0) * w

    def f(w):
        return optmodel.response_per_A(detector, w, preflight=shape)
    return f


def sensitivity_ratio(stars, thr, lam_blue_A, bin_A=250.0,
                      lam_range=(9750.0, 19500.0), predict=None):
    """Measured / official grism response, per star and combined.

    For each star, ratio = observed DN/s per row / prediction from its
    photometry-scaled template, the official 1st-order effective area and
    the adopted wavelength map. No per-star renormalisation, so the
    combined curve is an absolute throughput ratio (including losses from
    the finite extraction aperture). predict(star) -> (lambda, DN/s per
    row) replaces the legacy prediction (global map, pre-flight area)."""
    edges_A = np.arange(lam_range[0], lam_range[1] + bin_A, bin_A)
    cen = 0.5 * (edges_A[1:] + edges_A[:-1])
    R = np.full((len(stars), len(cen)), np.nan)
    V = np.full((len(stars), len(cen)), np.nan)
    for k, s in enumerate(stars):
        if predict is not None:
            lam, pred = predict(s)
        else:
            lam = lambda_of_rprime(s["rprime"], lam_blue_A)
            D = dlam_drow(s["rprime"], lam_blue_A)
            f = np.interp(lam, s["wave_A"], s["flam"], left=0, right=0)
            A = np.interp(lam, thr.wave_A, thr.area["Grism_1stOrder"],
                          left=0, right=0)
            pred = f * A * lam / (H_CGS * C_ANG) * D / thr.gain
        for j in range(len(cen)):
            m = ((lam >= edges_A[j]) & (lam < edges_A[j + 1])
                 & np.isfinite(s["flux"]) & (pred > 0))
            if m.sum() >= 3:
                sp = np.nansum(pred[m])
                R[k, j] = np.nansum(s["flux"][m]) / sp
                V[k, j] = np.nansum(s["ferr"][m] ** 2) / sp ** 2
    # inverse-variance weighted mean with iterative clipping: faint stars
    # (most affected by background-subtraction errors) get little weight
    ratio = np.full(len(cen), np.nan)
    err = np.full(len(cen), np.nan)
    nuse = np.zeros(len(cen), int)
    for j in range(len(cen)):
        r, v = R[:, j], V[:, j]
        ok = np.isfinite(r) & np.isfinite(v) & (v > 0)
        for _ in range(4):
            if ok.sum() < 2:
                break
            w = 1.0 / v[ok]
            mu = np.sum(w * r[ok]) / np.sum(w)
            z = (r - mu) / np.sqrt(v + (0.05 * mu) ** 2)
            new = ok & (np.abs(z) < 3)
            if new.sum() == ok.sum():
                break
            ok = new
        if ok.sum() >= 2:
            w = 1.0 / (v[ok] + (0.05 * np.abs(r[ok])) ** 2)
            ratio[j] = np.sum(w * r[ok]) / np.sum(w)
            err[j] = 1.0 / np.sqrt(np.sum(w))
            nuse[j] = ok.sum()
    return dict(wave_A=cen, ratio=ratio, ratio_err=err, n=nuse, per_star=R,
                per_star_var=V)
