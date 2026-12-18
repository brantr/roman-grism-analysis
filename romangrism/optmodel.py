"""The official in-flight WFI grism optical model and absolute flux
calibration (SSC GDPS, issue #14).

Package `roman_gdps_optical_model` (RomanSpaceTelescope/GDPS_optical_model,
commit 7a5de6c):

* optical model `roman_wfi_grism_optmodel_20261214.yaml` (pedigree INFLIGHT):
  for a source at focal-plane position (xfpa, yfpa) it gives the 1st-order
  trace in detector pixels, with curvature and per-detector distortion, and
  the wavelength along it, 0.9-2.0 um;
* absolute flux calibration `roman_wfi_grism_absflux_20261214.asdf`: the
  inverse sensitivity of each detector, (DN/s per nm) per (W m^-2 nm^-1),
  1003-1907 nm (GRW+70 5824, checked with AGK+81 266).

Source positions in the focal plane come from their sky coordinates and the
exposure's pointing (not from detector pixels: the grism WCS and the
optical model disagree by up to ~25 px on where a source sits; the trace
offsets stored here are relative to the pipeline's own grism-frame position,
so that disagreement drops out).

Per source the geometry is stored compactly in sources_<grism>.fits:

* `om_lo`: detector row of the blue reference wavelength (the per-SCA
  blue-edge wavelength, as in the rest of the pipeline) minus the source's
  row y;
* `om_lam`: lambda [A] at r' = y_row - y - om_lo, a polynomial of
  u = (r' - R_MID) / R_SCALE (degree 5; reproduces the model to < 0.1 A);
* `om_x`: trace-centre column minus the source's x, a quadratic in u
  (curvature; < 0.1 px on WFI01).

Pixel convention: the package is 1-based (crpix 2044.5 on a 4088-pixel
detector); 1 is subtracted for the pipeline's 0-based pixels.
"""
import os
from functools import lru_cache

import numpy as np

COMMIT = "7a5de6c"
CONFIG = "roman_wfi_grism_optmodel_20261214.yaml"
ABSFLUX = "roman_wfi_grism_absflux_20261214.asdf"
PACKAGE = "roman_gdps_optical_model"
INSTALL = ("pip install git+https://github.com/RomanSpaceTelescope/"
           f"GDPS_optical_model.git@{COMMIT}")

R_MID, R_SCALE = 420.0, 420.0      # u = (r' - R_MID) / R_SCALE
LAM_DEG, X_DEG = 5, 2
WL_FIT_UM = (0.93, 2.0)            # wavelengths sampled for the fits
PIX_ORIGIN = 1.0                   # package pixels are 1-based


def available():
    try:
        import roman_gdps_optical_model  # noqa: F401
        return True
    except ImportError:
        return False


def _config_dir():
    from importlib.resources import files
    return str(files(PACKAGE) / "config")


def version():
    """What to record in the calibration products."""
    return dict(package=PACKAGE, commit=COMMIT, optical_model=CONFIG,
                absflux=ABSFLUX, pedigree="INFLIGHT")


@lru_cache(maxsize=1)
def model():
    try:
        from roman_gdps_optical_model import RomanOpticalModel
    except ImportError as e:
        raise ImportError(
            "the official grism optical model is needed (issue #14): "
            + INSTALL) from e
    om = RomanOpticalModel(config_file=os.path.join(_config_dir(), CONFIG))
    om.wl_grid = np.arange(WL_FIT_UM[0], WL_FIT_UM[1] + 1e-9, 0.002)
    return om


def sca_number(detector):
    return int(str(detector).upper().replace("WFI", ""))


def pointing(grism_path):
    """(ra, dec, pa, va_scale) of WFI_CEN for the exposure."""
    import asdf
    with asdf.open(grism_path, lazy_load=True) as af:
        m = af.tree["roman"]["meta"]
        pt = m["pointing"]
        va = float(m["velocity_aberration"]["scale_factor"])
        ap = str(pt.get("target_aperture", "WFI_CEN")).upper()
        if ap == "WFI_CEN":
            return (float(pt["target_ra"]), float(pt["target_dec"]),
                    float(pt["pa_aperture"]), va)
        from roman_gdps_optical_model import wfi_cen_pointing
        r = wfi_cen_pointing(ra_v1=pt["ra_v1"], dec_v1=pt["dec_v1"],
                             pa_v3=pt["pa_v3"], va_scale_factor=va)
        if isinstance(r, dict):
            return (float(r["ra"]), float(r["dec"]), float(r["pa"]), va)
        return float(r[0]), float(r[1]), float(r[2]), va


def fpa_positions(ra, dec, grism_path):
    ra0, dec0, pa, va = pointing(grism_path)
    xf, yf = model().coords.calculate_fpa_pos(
        ra=np.asarray(ra, float), dec=np.asarray(dec, float),
        pointing_ra=ra0, pointing_dec=dec0, pointing_pa=pa,
        va_scale_factor=va)
    return np.asarray(xf, float), np.asarray(yf, float)


def _u(rp):
    return (np.asarray(rp, float) - R_MID) / R_SCALE


def source_geometry(x, y, xfpa, yfpa, detector, lam_blue_A, chunk=500):
    """Per-source (om_lo, om_lam[n, LAM_DEG+1], om_x[n, X_DEG+1], fit_err)
    from the official model; x, y: the sources' grism-frame positions
    (0-based). Coefficients are for np.polynomial.polynomial (lowest
    first). fit_err: max |lambda fit - model| [A] over 0.93-2.0 um."""
    om = model()
    sca = sca_number(detector)
    n = len(x)
    lo = np.full(n, np.nan)
    cl = np.full((n, LAM_DEG + 1), np.nan)
    cx = np.full((n, X_DEG + 1), np.nan)
    err = np.full(n, np.nan)
    ok = np.isfinite(xfpa) & np.isfinite(yfpa)
    P = np.polynomial.polynomial
    for s in range(0, n, chunk):
        idx = np.where(ok[s:s + chunk])[0] + s
        if not len(idx):
            continue
        T = om.get_beam_trace(xfpa[idx], yfpa[idx], sca=sca, width=1,
                              order="1")
        for k, i in enumerate(idx):
            d = T[k]
            xs = np.asarray(d["trace_sca_x"][0], float) - PIX_ORIGIN
            ys = np.asarray(d["trace_sca_y"][0], float) - PIX_ORIGIN
            wl = np.asarray(d["trace_wvl"][0], float) * 1e4
            if not (np.all(np.isfinite(ys)) and np.all(np.diff(ys) > 0)):
                continue
            yb = np.interp(lam_blue_A, wl, ys)
            lo[i] = yb - y[i]
            u = _u(ys - yb)
            cl[i] = P.polyfit(u, wl, LAM_DEG)
            cx[i] = P.polyfit(u, xs - x[i], X_DEG)
            err[i] = np.max(np.abs(P.polyval(u, cl[i]) - wl))
    return lo, cl, cx, err


def add_geometry(t, grism_path, detector, lam_blue_A):
    """Add xfpa, yfpa, om_lo, om_lam, om_x to a per-exposure source table
    (in place). Returns the max polynomial error [A]."""
    xf, yf = fpa_positions(t["ra"], t["dec"], grism_path)
    lo, cl, cx, err = source_geometry(np.asarray(t["x"], float),
                                      np.asarray(t["y"], float), xf, yf,
                                      detector, lam_blue_A)
    for name, col in (("xfpa", xf), ("yfpa", yf), ("om_lo", lo),
                      ("om_lam", cl), ("om_x", cx)):
        if name in t.colnames:
            t.remove_column(name)
        t[name] = col
    t.meta["OPTMODEL"] = CONFIG
    t.meta["OMCOMMIT"] = COMMIT
    t.meta["OMLBLUE"] = float(lam_blue_A)
    return float(np.nanmax(err)) if np.isfinite(err).any() else np.nan


# ------------------------------------------------------------ sensitivity
@lru_cache(maxsize=32)
def inflight_inverse_sensitivity(detector):
    """(wavelength [A], inverse sensitivity [(DN/s per nm) per
    (W m^-2 nm^-1)]) of one detector."""
    import asdf
    with asdf.open(os.path.join(_config_dir(), ABSFLUX),
                   lazy_load=False) as af:
        a = af["roman"]
        a = a if isinstance(a, dict) else a.model_dump()
        p = a["products"][str(detector).upper()]
        w = np.array(p["wavelength"], float) * 10.0
        s = np.array(p["sensitivity"], float)
    o = np.argsort(w)
    return w[o], s[o]


# DN/s per row = f_lambda [erg/s/cm2/A] * RESP(lambda) * dispersion [A/row];
# 1 erg/s/cm2/A = 1e-2 W m^-2 nm^-1 and per A = per nm / 10, so
# RESP [DN/s per A per (erg/s/cm2/A)] = 1e-3 * inverse sensitivity.
CGS_A_TO_SINV = 1e-3


def response_per_A(detector, wave_A, preflight=None, match_A=300.0):
    """In-flight response [DN/s per A per (erg/s/cm2/A)] on `wave_A`.
    Beyond the calibrated range (1003-1907 nm) the pre-flight curve
    `preflight(wave_A)` (same units) is used, scaled to the in-flight one
    over the `match_A` at each end; without it, zero there."""
    w, s = inflight_inverse_sensitivity(detector)
    r = CGS_A_TO_SINV * s
    wave_A = np.asarray(wave_A, float)
    out = np.interp(wave_A, w, r, left=0.0, right=0.0)
    if preflight is not None:
        pre = np.asarray(preflight(wave_A), float)
        for side in ("blue", "red"):
            if side == "blue":
                m = (w >= w[0]) & (w < w[0] + match_A)
                ext = wave_A < w[0]
            else:
                m = (w > w[-1] - match_A) & (w <= w[-1])
                ext = wave_A > w[-1]
            pm = np.asarray(preflight(w[m]), float)
            k = (np.sum(r[m]) / np.sum(pm)) if np.sum(pm) > 0 else 0.0
            out = np.where(ext, k * pre, out)
    return out
