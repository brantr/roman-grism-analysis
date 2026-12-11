"""Photometric redshifts from the Roman direct images with EAZY (eazy-py),
and their comparison with the grism line redshifts.

Photometry
    EAZY fits colours, so they must be measured the same way in every band.
    The catalog's segment fluxes use the reference-band segment in every
    band; a wider PSF (F213 vs F106) puts more light outside the segment,
    which tilts the colours. Instead colours come from r = 4 px apertures
    corrected to total for a point source in each band (the correction is
    measured on bright, unsaturated stars), and the total flux from the
    reference band's segment flux:

        f_b = ap4_b * c_b * (seg_ref / (ap4_ref * c_ref))

    DN/s are converted to uJy with the L2 photometric keywords
    (conversion_megajanskys * pixel_area).

Filters
    Built from the official per-detector effective areas shipped in
    romangrism/refdata (so F146 and F213 are available, and the curves are
    those of the detector used), written as an EAZY FILTER.RES file.

Templates
    eazy-photoz `templates/sfhz/corr_sfhz_13.param` (redshift-dependent SFH
    templates) by default; F158 ~ F160W is used for the apparent-magnitude
    prior (prior_F160W_TAO).

Fit
    One template at a time, marginalised over templates (see
    `single_template_lnp`): with four bands the usual non-negative
    combination of all templates is unconstrained.
"""
import os
import warnings

import numpy as np
from astropy.table import Table

from . import refdata
from . import trace as tr
from .util import nan_ok

AP = "apflux4"           # aperture used for colours (r = 4 px)
AP_ERR = "apfluxerr4"
TEMPLATES = "templates/sfhz/corr_sfhz_13.param"
PRIOR = "templates/prior_F160W_TAO.dat"
SYS_ERR = 0.05            # fractional error floor added in quadrature


def eazy_data_path():
    """Directory holding eazy-photoz (templates/, filters/); cloned from
    GitHub by eazy-py on first use if missing."""
    import eazy
    path = os.environ.get("EAZYCODE") or eazy.utils.DATA_PATH
    if not os.path.exists(os.path.join(path, "templates")):
        eazy.fetch_eazy_photoz()
        path = eazy.utils.DATA_PATH
    return path


def write_filters(bands, detector, path):
    """EAZY FILTER.RES file with the official effective-area curves of
    `bands` for `detector` (photon-counting response, wavelengths in Å).
    Returns the 1-based filter numbers in `bands` order."""
    ea = refdata.effective_area(detector)
    lam = ea["Wave"] * 1e4
    with open(path, "w") as fh:
        for b in bands:
            r = np.asarray(ea[b], float)
            keep = r > 1e-4 * r.max()
            i0, i1 = np.where(keep)[0][[0, -1]]
            i0, i1 = max(i0 - 1, 0), min(i1 + 1, len(r) - 1)
            ll, rr = lam[i0:i1 + 1], r[i0:i1 + 1] / r.max()
            lc = np.trapezoid(ll * rr, ll) / np.trapezoid(rr, ll)
            fh.write(f"{len(ll)} roman_{b.lower()}_{detector.lower()} "
                     f"lambda_c= {lc:.4e}\n")
            for j, (x, y) in enumerate(zip(ll, rr)):
                fh.write(f"{j + 1:6d} {x:12.4f} {y:.6e}\n")
    return list(range(1, len(bands) + 1))


def aperture_corrections(t, bands, min_snr=100):
    """Point-source correction from the r=4 px aperture to total (taken as
    the segment flux of bright, unsaturated, point-like sources)."""
    ps = tr.point_like(t)
    out = {}
    for b in bands:
        f = np.asarray(t[f"flux_{b}"], float)
        a = np.asarray(t[f"{AP}_{b}"], float)
        e = np.asarray(t[f"fluxerr_{b}"], float)
        nsat = np.asarray(t[f"nsat_{b}"] if f"nsat_{b}" in t.colnames
                          else t["nsat"])
        with nan_ok():
            s = ps & (f / e > min_snr) & (nsat == 0) & (a > 0)
        out[b] = float(np.nanmedian(f[s] / a[s])) if s.sum() >= 5 else 1.0
    return out


def photometry(t, bands, ref, jy_per_dn, apcorr):
    """Total fluxes and errors in uJy (nsrc x nband), PSF-corrected
    aperture colours scaled to the reference band's segment flux."""
    seg = np.asarray(t[f"flux_{ref}"], float)
    ap_ref = np.asarray(t[f"{AP}_{ref}"], float) * apcorr[ref]
    with nan_ok():
        scale = np.where(ap_ref > 0, seg / ap_ref, np.nan)
    # extended sources: aperture captures less than for stars -> scale > 1;
    # keep it physical (and fall back to 1 when the aperture flux is bad)
    scale = np.where(np.isfinite(scale) & (scale > 0.5), scale, 1.0)
    F = np.zeros((len(t), len(bands)))
    E = np.zeros_like(F)
    for j, b in enumerate(bands):
        uj = jy_per_dn[b] * 1e6
        F[:, j] = np.asarray(t[f"{AP}_{b}"], float) * apcorr[b] * scale * uj
        E[:, j] = (np.asarray(t[f"{AP_ERR}_{b}"], float)
                   * apcorr[b] * scale * uj)
    bad = ~np.isfinite(F) | ~np.isfinite(E) | (E <= 0)
    F[bad] = -99.0
    E[bad] = -99.0
    return F, E


def run(t, bands, ref, jy_per_dn, detector, workdir, templates=TEMPLATES,
        prior=True, z_max=7.0, n_proc=0):
    """Fit photometric redshifts; returns a table (one row per source)."""
    from eazy import photoz
    data = eazy_data_path()
    workdir = os.path.abspath(workdir)
    os.makedirs(workdir, exist_ok=True)
    fres = os.path.join(workdir, "FILTER.RES.roman")
    fnum = write_filters(bands, detector, fres)
    apcorr = aperture_corrections(t, bands)
    F, E = photometry(t, bands, ref, jy_per_dn, apcorr)
    cat = Table()
    cat["id"] = np.asarray(t["id"])
    cat["ra"] = np.asarray(t["ra"])
    cat["dec"] = np.asarray(t["dec"])
    cat["z_spec"] = -1.0
    for j, b in enumerate(bands):
        cat[f"f_{b}"] = F[:, j]
        cat[f"e_{b}"] = E[:, j]
    cpath = os.path.join(workdir, "photometry.fits")
    cat.write(cpath, overwrite=True)
    tpath = os.path.join(workdir, "roman.translate")
    with open(tpath, "w") as fh:
        for b, n in zip(bands, fnum):
            fh.write(f"f_{b} F{n}\ne_{b} E{n}\n")
    params = {
        "CATALOG_FILE": cpath, "CATALOG_FORMAT": "fits",
        "FILTERS_RES": fres,
        "TEMPLATES_FILE": os.path.join(data, templates),
        "TEMP_ERR_FILE": os.path.join(data,
                                      "templates/TEMPLATE_ERROR.eazy_v1.0"),
        "TEMP_ERR_A2": 0.20,
        "SYS_ERR": SYS_ERR,
        "APPLY_PRIOR": "y" if prior else "n",
        "PRIOR_FILE": os.path.join(data, PRIOR),
        "PRIOR_ABZP": 23.9,
        "PRIOR_FILTER": fnum[bands.index("F158")] if "F158" in bands
        else fnum[-1],
        "MW_EBV": 0.0, "CAT_HAS_EXTCORR": "y",
        "Z_MIN": 0.01, "Z_MAX": z_max, "Z_STEP": 0.005, "Z_STEP_TYPE": 1,
        "IGM_SCALE_TAU": 1.0, "MAIN_OUTPUT_FILE": os.path.join(
            workdir, "photoz"),
        "FIX_ZSPEC": "n", "N_MIN_COLORS": 2,
    }
    cwd = os.getcwd()
    os.chdir(data)    # template paths in the .param file are relative
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pz = photoz.PhotoZ(param_file=None, translate_file=tpath,
                               zeropoint_file=None, params=params,
                               load_prior=prior, load_products=False,
                               n_proc=n_proc)
    finally:
        os.chdir(cwd)
    zg = pz.zgrid
    lnp, chi2, tbest = single_template_lnp(pz, use_prior=prior)
    p = np.exp(lnp - lnp.max(axis=1)[:, None])
    p /= np.trapezoid(p, zg, axis=1)[:, None]
    cdf = np.cumsum(p * np.gradient(zg)[None, :], axis=1)
    cdf /= cdf[:, -1:]
    q = np.array([[np.interp(v, c, zg) for v in (0.16, 0.5, 0.84)]
                  for c in cdf])
    ibest = np.argmax(p, axis=1)
    out = Table()
    out["id"] = cat["id"]
    out["z_phot"] = zg[ibest]                 # posterior peak
    out["z16"], out["z50"], out["z84"] = q[:, 0], q[:, 1], q[:, 2]
    out["chi2"] = chi2[np.arange(len(zg[ibest])), ibest]
    out["template"] = tbest[np.arange(len(ibest)), ibest] + 1
    out["nusefilt"] = pz.ok_data.sum(axis=1)
    for j, b in enumerate(bands):
        out[f"f_{b}"] = F[:, j]
        out[f"e_{b}"] = E[:, j]
    out.meta["BANDS"] = ",".join(bands)
    out.meta["TEMPLSET"] = templates
    out.meta["FIT"] = "single template, marginalised"
    out.meta["PRIOR"] = PRIOR if prior else "none"
    out.meta["SYS_ERR"] = SYS_ERR
    for b in bands:
        out.meta[f"APC_{b}"] = round(apcorr[b], 4)
    return out, zg, p


def single_template_lnp(pz, use_prior=True):
    """ln p(z) marginalised over templates fitted ONE AT A TIME.

    With only a handful of bands a non-negative combination of many
    templates fits any photometry exactly at almost every redshift (chi2
    -> 0), so p(z) collapses to the prior. Fitting each template singly
    (one free, non-negative amplitude) leaves n_band - 1 colours to
    constrain the redshift. Includes eazy's template-error function and,
    optionally, its apparent-magnitude prior.
    Returns (lnp [nobj, nz], min chi2 over templates, best template)."""
    tf = pz.tempfilt.tempfilt                     # (nz, ntemp, nfilt)
    f = pz.fnu * pz.zp[None, :]
    ok = pz.ok_data
    nz, nt, _ = tf.shape
    chi2 = np.full((nt, f.shape[0], nz), np.inf)
    for j in range(nz):
        tef = pz.TEF(pz.zgrid[j])
        var = pz.efnu ** 2 + (f * tef[None, :]) ** 2
        w = np.where(ok, 1.0 / np.where(var > 0, var, np.inf), 0.0)
        for i in range(nt):
            t = tf[j, i]
            den = (w * t ** 2).sum(1)
            a = np.clip((w * f * t).sum(1) / np.where(den > 0, den, np.inf),
                        0, None)
            chi2[i, :, j] = (w * (f - a[:, None] * t) ** 2).sum(1)
    cmin = chi2.min(axis=(0, 2))
    like = np.exp(-0.5 * (chi2 - cmin[None, :, None])).sum(0)
    with nan_ok():
        lnp = np.log(like)
    if use_prior and hasattr(pz, "full_logprior"):
        lnp = lnp + pz.full_logprior
    lnp[~np.isfinite(lnp)] = -1e30
    return lnp, chi2.min(0), chi2.argmin(0)


def p_at(zg, p, z, dz=0.05):
    """Probability that z_true is within ±dz(1+z) of z, from p(z)."""
    z = np.atleast_1d(z)
    out = np.zeros(len(z))
    for i, zz in enumerate(z):
        w = dz * (1 + zz)
        m = (zg > zz - w) & (zg < zz + w)
        out[i] = np.trapezoid(p[m], zg[m]) if m.sum() > 1 else 0.0
    return out
