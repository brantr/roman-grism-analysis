"""Contamination-subtracted 2D cutouts and optimally weighted 1D spectra.

For source i:
    sci  = data - background - (forward model of all other sources)
    own  = forward model of source i (first order)
    var  = err^2 + (contam_frac * others)^2
Rows follow the trace (x centre from the trace model, integer column
windows on the original pixels, no resampling). The 1D spectrum uses the
source's own model as the cross-dispersion profile at each row (Horne
1986 style weighting):
    f(row) = sum(P * sci / var) / sum(P^2 / var),  P = own / sum(own)
in DN/s per row, converted to f_lambda with the adopted response.
"""
import os

import numpy as np

from . import CALIB_VERSION
from . import forward as fw
from . import io as rio
from . import sensitivity as sv
from . import trace as tr
from .combine import DLAM
from .util import load_json, nan_ok

RP_GRID = np.arange(-20, 860)        # row offsets r' from the blue edge
LAM_GRID = np.arange(9000.0, 20000.0, DLAM)   # wavelengths of the 2D
                                     # stacks (spec2d_<group>), Angstrom
CONTAM_FRAC = 0.10                   # fractional uncertainty of the
                                     # subtracted contamination model


def load_model(p, name, outdir="outputs", features=True):
    """Rebuild the forward model with the fitted amplitudes and shifts, and
    load the data, background and errors. With `features`, the fitted
    zeroth-order / V-pattern image (`mask_<name>.fits`, from the `features`
    step) is subtracted from the data and its masked pixels are marked
    DO_NOT_USE."""
    from astropy.io import fits
    from astropy.table import Table

    from . import detect as det
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    ref, ref_sub, segm = fw.load_reference(outdir, t)
    models = load_json(os.path.join(outdir, f"trace_{name}.json"))[
        "models"]
    cal = load_json(os.path.join(outdir, f"calib_{name}.json"))
    zeroth = load_json(os.path.join(outdir, f"zeroth_{name}.json"))
    jy = fw.band_conversions({b: d["path"] for b, d in p["direct"].items()})
    thr = sv.Throughputs(p["detector"])
    fmh = fits.getheader(os.path.join(outdir, f"fmodel_{name}.fits"))
    from .geometry import load as load_geometry
    geo = load_geometry(outdir, name, t)
    psf_grid = None
    if fmh.get("PSFMODEL", "gaussian") == "stpsf":
        from . import psfgrid
        psf_grid = psfgrid.find_grid(p["detector"])
        if psf_grid is None:
            raise FileNotFoundError(
                f"the forward model of {name} used the STPSF grid "
                f"{fmh.get('PSFGRID')}, which is not found now; put it in "
                "data/psf/ or rerun `model`")
    fm = fw.ForwardModel(t, segm, ref_sub, models, jy,
                         cal["adopted"]["lam_blue_edge_A"], thr,
                         ratio=float(fmh.get("RATIO", 1.0 if geo.official
                                             else 0.95)),
                         zeroth=zeroth, geo=geo, psf_grid=psf_grid,
                         psf_ref=fmh.get("PSFREF", "measured"),
                         satmask=ref.saturated | ~np.isfinite(ref.data))
    fm.scale = np.asarray(t["fm_scale"], float)
    fm.xshift = np.asarray(t["fm_xshift"], float)
    if "fm_shape" in t.colnames:          # bright-source shape fits (#18)
        sh = np.asarray(t["fm_shape"], float)
        for i in np.where(np.any(sh != 0, axis=1))[0]:
            fm.set_shape(i, sh[i])
    fm.build()
    fmf = fits.open(os.path.join(outdir, f"fmodel_{name}.fits"))
    if "STARFIX" in fmf:                  # data-driven bright-star traces
        fm.image += fmf["STARFIX"].data
    g = rio.load(p["grism"]["path"])
    if features:
        from . import features as ft
        ft.apply(g, outdir, name)
    bkg = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                       "BACKGROUND")
    return fm, g, bkg, cal


def cutout(fm, i, data, bkg, err, bad, half=None, col_offset=0,
           subtract_contam=True):
    """Rectified (trace-following) 2D cutout for source i.

    Returns dict with rows (detector y), rprime, xcen, cols (2D detector x),
    sci, own, others, var, good, raw (the data before any background or
    contamination subtraction) and bkg (all nrow x ncol), or None."""
    pieces = fm.source_image(i)
    if not pieces:
        return None
    arr, x0, y0 = pieces[0]
    own_full = fm.scale[i] * arr
    ny, nx = fm.shape
    t = fm.t
    xs, ys = float(t["x"][i]), float(t["y"][i])
    lo = fm.lo[i]
    rows = np.round(ys + lo + RP_GRID).astype(int)
    rprime = rows - ys - lo
    xcen = (xs + fm.geo.xoff(i, rprime) + fm.xshift[i] + col_offset)
    if half is None:
        w = int(t["bbox_xmax"][i] - t["bbox_xmin"][i] + 1)
        half = int(np.clip(np.ceil(0.5 * w) + 3, 5, 25))
    if fm.sat[i]:
        half = max(half, 8)
    offs = np.arange(-half, half + 1)
    cols = np.round(xcen).astype(int)[:, None] + offs[None, :]
    rr = np.repeat(rows[:, None], len(offs), axis=1)
    inside = (rr >= 0) & (rr < ny) & (cols >= 0) & (cols < nx)
    rc, cc = np.clip(rr, 0, ny - 1), np.clip(cols, 0, nx - 1)
    # own model sampled from its piece
    oy, ox = rr - y0, cols - int(round(col_offset)) - x0
    oin = (oy >= 0) & (oy < own_full.shape[0]) & (ox >= 0) & (
        ox < own_full.shape[1])
    own = np.zeros(rr.shape, np.float32)
    own[oin] = own_full[oy[oin], ox[oin]]
    total = fm.image[rc, cc]
    others = total - own
    e = err[rc, cc]
    if subtract_contam:
        sci = data[rc, cc] - bkg[rc, cc] - others
        var = e ** 2 + (CONTAM_FRAC * np.clip(others, 0, None)) ** 2
    else:
        # median-filter mode: `bkg` is the running-median continuum, which
        # already holds every source's continuum (own and neighbours')
        sci = data[rc, cc] - bkg[rc, cc]
        var = e ** 2
    good = inside & ~bad[rc, cc] & np.isfinite(sci) & np.isfinite(var) & (
        var > 0)
    sci = np.where(good, sci, 0.0)
    var = np.where(good, var, np.inf)
    raw = np.where(inside, data[rc, cc], np.nan)
    return dict(rows=rows, rprime=rprime, xcen=xcen, cols=cols, sci=sci,
                own=own, others=np.where(inside, others, 0.0), var=var,
                good=good, half=half, raw=raw,
                bkg=np.where(inside, bkg[rc, cc], np.nan))


def extraction_window(c, frac=0.9):
    """Cross-dispersion offsets (pixels from the trace centre) enclosing
    `frac` of the source's model profile, summed along the trace: the
    region that carries the optimal-extraction weight. The optimal weights
    extend over the whole cutout (+-half) but fall to ~0 outside this."""
    prof = np.clip(np.asarray(c["own"], float), 0, None).sum(0)
    half = c["half"]
    offs = np.arange(-half, half + 1, dtype=float)
    if prof.sum() <= 0:
        return -2.0, 2.0
    cdf = np.cumsum(prof) / prof.sum()
    lo = np.interp(0.5 - frac / 2, cdf, offs + 0.5) - 0.5
    hi = np.interp(0.5 + frac / 2, cdf, offs + 0.5) + 0.5
    return float(lo), float(hi)


def optimal_1d(c, min_profile_frac=0.5):
    """Optimal extraction of a cutout dict. Returns counts per row, error,
    model counts per row, contamination per row, fraction of profile
    covered by good pixels."""
    own = np.clip(c["own"], 0, None)
    tot = own.sum(1)
    P = np.where(tot[:, None] > 0, own / np.maximum(tot[:, None], 1e-30), 0)
    wv = np.where(c["good"], 1.0 / c["var"], 0.0)
    den = np.sum(P * P * wv, 1)
    f = np.where(den > 0, np.sum(P * c["sci"] * wv, 1) / np.maximum(den,
                                                                   1e-30),
                 np.nan)
    fe = np.where(den > 0, 1.0 / np.sqrt(np.maximum(den, 1e-30)), np.nan)
    cov = np.sum(P * c["good"], 1)
    # contamination in the same optimal weighting
    con = np.where(den > 0, np.sum(P * c["others"] * wv, 1)
                   / np.maximum(den, 1e-30), np.nan)
    bad_rows = (cov < min_profile_frac) | (tot <= 0)
    f[bad_rows] = np.nan
    fe[bad_rows] = np.nan
    return f, fe, tot, con, cov


def rectify(fm, i, c):
    """Resample cutout `c` of source i onto LAM_GRID (rows) and integer
    offsets -half..half from the trace centre (columns, sub-pixel trace
    position taken out), in f_lambda per pixel: summed across the trace it
    is FLAM. Bilinear, over good pixels only (a pixel needs half its
    weight from good ones). Returns (first LAM_GRID row, sci, var), or None
    without a wavelength range."""
    rp = c["rprime"]
    lam = np.asarray(fm.geo.lam(i, rp), float)
    R = np.interp(rp, fm.rp, fm.R[i])
    ok = (rp >= 0) & np.isfinite(lam) & (R > 0.02 * fm.R[i].max())
    if ok.sum() < 2:
        return None
    if fm.geo.official:
        R = R / fm.ratio
    R = np.where(ok, R, 1.0)[:, None]
    g = c["good"] & ok[:, None] & (c["var"] > 0) & np.isfinite(c["sci"])
    x = np.where(g, c["sci"] / R, 0.0)
    v = np.where(g, c["var"] / R ** 2, 0.0)
    rows = np.where(ok)[0]
    o = np.argsort(lam[rows])
    k0 = int(np.searchsorted(LAM_GRID, lam[rows][o][0]))
    k1 = int(np.searchsorted(LAM_GRID, lam[rows][o][-1], "right"))
    pos = np.interp(LAM_GRID[k0:k1], lam[rows][o], rows[o].astype(float))
    h = c["half"]
    r0 = np.clip(np.floor(pos).astype(int), 0, len(rp) - 2)
    fr = (pos - r0)[:, None]
    shift = c["xcen"] - np.round(c["xcen"])
    sw, s, sv = (np.zeros((len(pos), 2 * h + 1)) for _ in range(3))
    for r, wr in ((r0, 1 - fr), (r0 + 1, fr)):
        jj = np.arange(2 * h + 1)[None, :] + shift[r][:, None]
        j0 = np.floor(jj).astype(int)
        for j, wc in ((j0, 1 - (jj - j0)), (j0 + 1, jj - j0)):
            jc = np.clip(j, 0, 2 * h)
            a = wr * wc * ((j >= 0) & (j <= 2 * h) & g[r[:, None], jc])
            sw += a
            s += a * x[r[:, None], jc]
            sv += a ** 2 * v[r[:, None], jc]
    keep = sw >= 0.5
    with nan_ok():
        return (k0, np.where(keep, s / sw, np.nan),
                np.where(keep, sv / sw ** 2, np.nan))


SUFFIX = {"model": "", "median": "_mf"}


def resolve_bkg(outdir, bkg="auto"):
    """'auto': 'median' when median-filter spectra (spec1d_*_mf.fits) exist
    in outdir (the pipeline's default since issue #20), else 'model'."""
    if bkg != "auto":
        return bkg
    import glob
    return ("median" if glob.glob(os.path.join(outdir, "spec1d_*_mf.fits"))
            else "model")


def median_params(kw=None):
    """The running-median parameters in use: the medfilt defaults updated
    with `kw` (or, if kw is None, with the environment variable
    ROMANGRISM_MEDIAN=plain|classic, set by grism_extract.py
    --median-params). model=1 (default): the running median is taken of
    the data minus the forward model, which is added back to the
    continuum; model=0 (plain, classic): of the data itself."""
    from . import medfilt as mf
    par = dict(size=mf.SIZE, hole=mf.HOLE, sn=mf.SN, smooth=mf.SMOOTH,
               fill=mf.FILL, hole2=mf.HOLE2, alg=mf.ALG, model=1)
    if kw is None:
        kw = dict(plain=dict(model=0), classic=dict(mf.CLASSIC, model=0)
                  ).get(os.environ.get("ROMANGRISM_MEDIAN"))
    par.update(kw or {})
    return par


_MF_KEYS = dict(alg="MFALG", size="MFSIZE", hole="MFHOLE", sn="MFSN",
                smooth="MFSMOOTH",
                fill="MFFILL", hole2="MFHOLE2", model="MFMODEL")


def median_background(p, name, outdir="outputs", g=None, verbose=True,
                      model=None, **kw):
    """Running-median continuum image of a grism exposure (issues #9, #20),
    cached as mfcont_<name>.fits (recomputed when the cached image was made
    with other parameters). With the parameter model=1, `model` (the
    forward model and its background) is subtracted before the median and
    added back: the median then follows only what the model leaves, and
    the trace ends and sharp features it models are not smeared. Returns
    float32 image."""
    from astropy.io import fits

    from . import medfilt as mf
    par = median_params(kw or None)
    path = os.path.join(outdir, f"mfcont_{name}.fits")
    if os.path.exists(path):
        h = fits.getheader(path)
        if all(k in h and float(h[k]) == float(par[n])
               for n, k in _MF_KEYS.items()):
            return fits.getdata(path).astype(np.float32)
    if g is None:
        g = rio.load(p["grism"]["path"])
    if verbose:
        print(f"  {name}: two-pass running median ({par['size']} px, hole "
              f"{par['hole']} px; pass 2: S/N > {par['sn']} after "
              f"{par['smooth']} px smoothing, fill {par['fill']} px, hole "
              f"{par['hole2']} px)...")
    M = model if par["model"] else 0.0
    cont, line = mf.median_continuum(
        g.data - M, g.err, g.bad | ~np.isfinite(g.data),
        **{k: v for k, v in par.items() if k != "model"})
    cont = cont + M
    h = fits.Header()
    h["MFSIZE"] = (par["size"], "running-median length [px]")
    h["MFHOLE"] = (par["hole"], "pass-1 central hole [px]")
    h["MFSN"] = (par["sn"], "pass-2 mask threshold (S/N)")
    h["MFSMOOTH"] = (par["smooth"], "Gaussian sigma before the S/N cut [px]")
    h["MFFILL"] = (par["fill"], "masked pixels filled: median length [px]")
    h["MFHOLE2"] = (par["hole2"], "pass-2 central hole [px]")
    h["MFALG"] = (par["alg"], "pass-2 mask: 2 smoothed pixel S/N, 1 old")
    h["MFMODEL"] = (par["model"], "1: median of data - forward model")
    h["NMASK"] = (int(line.sum()), "pixels masked in the 2nd pass")
    fits.PrimaryHDU(cont.astype(np.float32), header=h).writeto(
        path, overwrite=True)
    return cont


def median_model_residual(p, name, fm, g, outdir="outputs", verbose=True):
    """What the running median leaves of the forward model: model -
    running_median(model), with the same parameters (and the data's error
    array for the pass-2 mask). The model holds only continua (no lines),
    so this is the median filter's own artefact: chiefly the ends of bright
    traces, which a +-40-row median cannot follow. Cached as
    mfmodel_<name>.fits. Returns float32 image."""
    from astropy.io import fits

    from . import medfilt as mf
    par = median_params()
    path = os.path.join(outdir, f"mfmodel_{name}.fits")
    if os.path.exists(path):
        h = fits.getheader(path)
        if all(k in h and float(h[k]) == float(par[n])
               for n, k in _MF_KEYS.items()):
            return fits.getdata(path).astype(np.float32)
    if verbose:
        print(f"  {name}: running median of the forward model...")
    M = np.asarray(fm.image, np.float32)
    bad = g.bad | ~np.isfinite(g.data)
    if par["model"]:           # the model is subtracted before the median
        R = np.zeros_like(M)
    else:
        cont, _ = mf.median_continuum(
            M, g.err, bad, **{k: v for k, v in par.items() if k != "model"})
        R = np.where(bad, 0.0, M - np.nan_to_num(cont)).astype(np.float32)
    h = fits.Header()
    for n, k in _MF_KEYS.items():
        h[k] = par[n]
    fits.PrimaryHDU(R, header=h).writeto(path, overwrite=True)
    return R


def _sample_1d(c, img):
    """Optimal-weighted (as optimal_1d) value per row of image `img` in
    the cutout `c`."""
    ny, nx = img.shape
    rr = np.repeat(c["rows"][:, None], c["cols"].shape[1], axis=1)
    cc = c["cols"]
    inside = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
    v = np.where(inside, img[np.clip(rr, 0, ny - 1), np.clip(cc, 0, nx - 1)],
                 0.0)
    own = np.clip(c["own"], 0, None)
    tot = own.sum(1)
    P = np.where(tot[:, None] > 0, own / np.maximum(tot[:, None], 1e-30), 0)
    wv = np.where(c["good"], 1.0 / c["var"], 0.0)
    den = np.sum(P * P * wv, 1)
    return np.where(den > 0, np.sum(P * v * wv, 1) / np.maximum(den, 1e-30),
                    np.nan)


def inputs(p, name, outdir="outputs", bkg_mode="model", verbose=True):
    """The forward model and the arrays `cutout` takes for one exposure:
    (fm, grism, cal, data, bkg, err, bad). With bkg_mode "median" the
    background is the running-median continuum (`median_background`)."""
    fm, g, bkg, cal = load_model(p, name, outdir)
    data = np.nan_to_num(g.data).astype(np.float32)
    err = np.where(np.isfinite(g.err) & (g.err > 0), g.err,
                   np.inf).astype(np.float32)
    bad = g.bad | ~np.isfinite(g.data)
    if bkg_mode == "median":
        bkg = np.nan_to_num(median_background(p, name, outdir, g=g,
                                              verbose=verbose,
                                              model=fm.image + bkg))
    return fm, g, cal, data, bkg, err, bad


def run(p, name, outdir="outputs", idx=None, verbose=True, bkg_mode="model"):
    """Extract every source (or `idx`) and write spec1d_<name>.fits.

    bkg_mode "model" (default): background from the forward-model step and
    the neighbours' modelled spectra subtracted. "median" (issue #9): a
    two-pass running median along the dispersion is subtracted instead
    (removing every continuum, so the spectra are emission-line-only), no
    contamination model is used, and the output is spec1d_<name>_mf.fits,
    with a column MFRESID: what the running median leaves of the forward
    model (its artefacts, e.g. at bright trace ends), extracted the same
    way. The optimal-extraction profile is the source's model in both
    modes."""
    from astropy.io import fits
    fm, g, cal, data, bkg, err, bad = inputs(p, name, outdir, bkg_mode,
                                              verbose)
    median = bkg_mode == "median"
    if median:
        mfres = median_model_residual(p, name, fm, g, outdir, verbose)
    t = fm.t
    n = len(t)
    idx = np.arange(n) if idx is None else np.asarray(idx)
    nr = len(RP_GRID)
    lam_blue = cal["adopted"]["lam_blue_edge_A"]
    out = {k: np.full((len(idx), nr), np.nan, np.float32) for k in
           ("COUNTS", "COUNTS_ERR", "MODEL", "CONTAM", "COVERAGE", "WAVE",
            "FLAM", "FLAM_ERR", "FLAM_MODEL", "SIDEBAND", "SIDEBAND_ERR")
           + (("MFRESID",) if median else ())}
    halfw = np.zeros(len(idx), int)
    sci = tr.is_science(t)
    rows2d = []
    for k, i in enumerate(idx):
        if not sci[i]:
            continue          # contaminant only (issue #15): no spectrum
        c = cutout(fm, i, data, bkg, err, bad, subtract_contam=not median)
        if c is None:
            continue
        r2 = rectify(fm, i, c)
        if r2 is not None:
            rows2d.append((int(t["id"][i]), c["half"], r2[0], r2[1],
                           np.sqrt(r2[2]), np.isfinite(r2[2])))
        f, fe, mod, con, cov = optimal_1d(c)
        lam = fm.geo.lam(i, c["rprime"])
        lam = np.where(c["rprime"] < 0, np.nan, lam)
        R = np.interp(c["rprime"], fm.rp, fm.R[i])
        R = np.where(R > 0.02 * fm.R[i].max(), R, np.nan)
        if fm.geo.official:
            # flux calibration: the in-flight response alone (fm.ratio
            # only scales the photometry-predicted model spectra)
            R = R / fm.ratio
        out["COUNTS"][k], out["COUNTS_ERR"][k] = f, fe
        out["MODEL"][k], out["CONTAM"][k] = mod, con
        if median:
            out["MFRESID"][k] = _sample_1d(c, mfres)
        out["COVERAGE"][k], out["WAVE"][k] = cov, lam
        out["FLAM"][k] = f / R
        out["FLAM_ERR"][k] = fe / R
        out["FLAM_MODEL"][k] = mod / R
        halfw[k] = c["half"]
        # sidebands: the same optimal extraction of the full residual
        # (data - background - all models) in column windows beside the
        # trace; source light cannot appear there, structure can
        sb, sbv = [], []
        for off in (-(2 * c["half"] + 3), 2 * c["half"] + 3):
            cs = cutout(fm, i, data, bkg, err, bad, half=c["half"],
                        col_offset=off, subtract_contam=not median)
            if cs is None:
                continue
            if not median:
                cs["sci"] = cs["sci"] - np.where(cs["good"], cs["own"], 0.0)
            fs, fse, _, _, _ = optimal_1d(dict(cs, own=c["own"]))
            sb.append(fs)
            sbv.append(fse ** 2)
        if sb:
            # mean of the sidebands that have data at each row; the error
            # of a mean of n independent values is sqrt(sum var) / n
            sb, sbv = np.array(sb), np.array(sbv)
            ok = np.isfinite(sb) & np.isfinite(sbv)
            n = ok.sum(0)
            with nan_ok():     # rows with no sideband data -> NaN
                out["SIDEBAND"][k] = np.where(ok, sb, 0).sum(0) / n
                out["SIDEBAND_ERR"][k] = (np.sqrt(np.where(ok, sbv, 0)
                                                  .sum(0)) / n)
        if verbose and k % 1000 == 0:
            print(f"    {k}/{len(idx)}")
    # summary columns
    cols = [
        fits.Column("ID", "J", array=np.asarray(t["id"])[idx]),
        fits.Column("RA", "D", array=np.asarray(t["ra"])[idx]),
        fits.Column("DEC", "D", array=np.asarray(t["dec"])[idx]),
        fits.Column("X", "D", array=np.asarray(t["x"])[idx]),
        fits.Column("Y", "D", array=np.asarray(t["y"])[idx]),
        fits.Column("HALF_WIDTH", "J", array=halfw),
    ]
    for key, arr in out.items():
        unit = {"COUNTS": "DN/s/row", "COUNTS_ERR": "DN/s/row",
                "MODEL": "DN/s/row", "CONTAM": "DN/s/row",
                "MFRESID": "DN/s/row",
                "SIDEBAND": "DN/s/row", "SIDEBAND_ERR": "DN/s/row",
                "WAVE": "Angstrom", "FLAM": "erg/s/cm2/A",
                "FLAM_ERR": "erg/s/cm2/A", "FLAM_MODEL": "erg/s/cm2/A"}.get(
            key, "")
        cols.append(fits.Column(key, f"{nr}E", unit=unit, array=arr))
    hdu = fits.BinTableHDU.from_columns(cols, name="SPEC1D")
    hdu.header["CALVER"] = CALIB_VERSION
    hdu.header["BKGMODE"] = (bkg_mode, "model: forward model; median: "
                             "running-median continuum")
    hdu.header["GRISM"] = os.path.basename(p["grism"]["path"])
    hdu.header["CONTAMF"] = (CONTAM_FRAC, "fractional contam-model error")
    hdu.header["LAMBLUE"] = (lam_blue, "adopted blue-edge wavelength [A]")
    hdu.header["FLAMCAL"] = ("in-flight absflux" if fm.geo.official else
                             f"pre-flight x {fm.ratio:.3f}",
                             "flux calibration of FLAM")
    hdu.header["WLMODEL"] = ("official" if fm.geo.official else "legacy",
                             "wavelength map / trace geometry")
    hdu.header["COMMENT"] = ("Rows are r' = y - ys - LO(xs,ys) from "
                             f"{RP_GRID[0]} to {RP_GRID[-1]}; WAVE is per "
                             "source; FLAM uses the grism response "
                             "(in-flight with the official model) x RATIO")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(
        os.path.join(outdir, f"spec1d_{name}{SUFFIX[bkg_mode]}.fits"),
        overwrite=True)
    write_2d(os.path.join(outdir, f"spec2d_{name}{SUFFIX[bkg_mode]}.fits"),
             rows2d, EXPOSURE=name, NEXPOSE=1, BKGMODE=bkg_mode)
    return fm, out, idx


def write_2d(path, rows, **header):
    """Write rectified 2D spectra (`rectify`): one row per source with ID,
    HALF (columns are offsets -HALF..HALF px from the trace), K0 and NROW
    (its rows are LAM_GRID[K0:K0+NROW]: LAM0 + k * DLAM in the header), and
    SCI, ERR (f_lambda per pixel; summed across the trace it is FLAM) and
    NEXP (exposures per pixel), each flattened from (NROW, 2*HALF+1).
    rows: (id, half, k0, sci, err, nexp)."""
    from astropy.io import fits
    cols = [fits.Column(k, "J", array=np.array([r[j] for r in rows],
                                                np.int32))
            for j, k in ((0, "ID"), (1, "HALF"), (2, "K0"))]
    cols.append(fits.Column("NROW", "J", array=np.array(
        [len(r[3]) for r in rows], np.int32)))
    for j, k, fmt in ((3, "SCI", "PE()"), (4, "ERR", "PE()"),
                      (5, "NEXP", "PB()")):
        arr = np.empty(len(rows), dtype=object)
        arr[:] = [np.asarray(r[j], np.uint8 if k == "NEXP"
                             else np.float32).ravel() for r in rows]
        cols.append(fits.Column(k, fmt, array=arr, unit=(
            "erg/s/cm2/A" if k != "NEXP" else None)))
    hdu = fits.BinTableHDU.from_columns(cols, name="SPEC2D")
    hdu.header["LAM0"] = (float(LAM_GRID[0]), "wavelength of grid row 0 [A]")
    hdu.header["DLAM"] = (DLAM, "grid step [A]")
    hdu.header["CALVER"] = CALIB_VERSION
    for k, v in header.items():
        hdu.header[k] = v
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def stack_2d(names, group, outdir="outputs", bkg_mode="model", keep=False):
    """Inverse-variance stack of the rectified 2D spectra that `run` wrote
    for each exposure of one group (one detector and roll angle; exposures
    of different rolls are never stacked in 2D). Writes
    spec2d_<group>[_mf].fits (`write_2d`); the per-exposure files
    spec2d_<exposure>[_mf].fits are deleted unless `keep`."""
    from astropy.io import fits
    sfx = SUFFIX[bkg_mode]
    paths = [os.path.join(outdir, f"spec2d_{n}{sfx}.fits") for n in names]
    paths = [q for q in paths if os.path.exists(q)]
    acc = {}
    for q in paths:
        with fits.open(q) as h:
            T = h[1].data
            for j in range(len(T)):
                r = T[j]
                h_, k0 = int(r["HALF"]), int(r["K0"])
                shp = (int(r["NROW"]), 2 * h_ + 1)
                s, e = r["SCI"].reshape(shp), r["ERR"].reshape(shp)
                a = acc.setdefault(int(r["ID"]), [h_] + [
                    np.zeros((len(LAM_GRID), shp[1]), np.float32)
                    for _ in range(3)])
                if a[0] != h_:      # same catalog: should not happen
                    continue
                ok = np.isfinite(e) & (e > 0)
                w = np.where(ok, 1.0 / np.where(ok, e, 1.0) ** 2, 0.0)
                rows = slice(k0, k0 + shp[0])
                a[1][rows] += np.where(ok, s, 0.0) * w
                a[2][rows] += w
                a[3][rows] += ok
    out = []
    for sid in sorted(acc):
        h_, num, wsum, n = acc[sid]
        cov = np.where(n.max(1) > 0)[0]
        if not len(cov):
            continue
        sl = slice(cov[0], cov[-1] + 1)
        with nan_ok():
            out.append((sid, h_, cov[0],
                        np.where(wsum[sl] > 0, num[sl] / wsum[sl], np.nan),
                        np.where(wsum[sl] > 0, 1.0 / np.sqrt(wsum[sl]),
                                 np.nan), n[sl]))
    path = os.path.join(outdir, f"spec2d_{group}{sfx}.fits")
    write_2d(path, out, GROUP=group, NEXPOSE=(len(paths), "exposures"),
             EXPOSURE=",".join(names), BKGMODE=bkg_mode)
    if not keep:
        for q in paths:
            os.remove(q)
    return path
