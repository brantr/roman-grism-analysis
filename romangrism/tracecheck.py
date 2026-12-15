"""Is each source's spectral trace where the pipeline says it is?

For every catalog source the trace model predicts a trace: a column
(x_source + dx + tilt x rows) and a row range. `check_exposure` measures,
independently of the forward model and of the extraction, what the grism
image has there:

  pred_snr   the continuum S/N the source should have, summed over its
             whole trace: its predicted grism counts (from its direct-image
             fluxes and the calibration) against the image noise in a
             window as wide as the source;
  meas_snr   the same sum measured in the data (background-subtracted, bad
             pixels excluded, a local baseline from the columns 9-12 px on
             either side removed);
  offset     the centroid of the light across the dispersion relative to
             the predicted column (pixels), within the source's width + 3.

A source with pred_snr of a few has no visible trace in one exposure: its
2D cutout and 1D spectrum are noise, however well it is detected in the
direct image. Sources with pred_snr > 10 should show a trace; for those
that are isolated, meas_snr / pred_snr ~ 1 and |offset| < 1 px show that
the assignment of traces to sources is right. A systematic offset, or one
that varies over the detector, means the trace geometry of that exposure
is wrong.
"""
import os

import numpy as np

W = 12                 # half-width (px) of the window examined
EDGE = 60              # rows left out at both trace ends
MIN_ROWS = 300         # at least this many rows of trace on the detector
VISIBLE = 10.0         # pred_snr above which a trace should be visible


def check_exposure(p, name, outdir="outputs", write=True):
    """Table with one row per source whose trace is on the detector."""
    from astropy.io import fits
    from astropy.table import Table

    from . import features as ft
    from . import io as rio
    from . import trace as tr
    from .extract import RP_GRID
    from .trace import eval_poly
    from .util import load_json
    g = rio.load(p["grism"]["path"])
    ft.apply(g, outdir, name)
    bkg = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                       "BACKGROUND")
    bad = g.bad | ~np.isfinite(g.data)
    D = np.where(bad, np.nan, np.nan_to_num(g.data) - bkg)
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    m = load_json(os.path.join(outdir, f"trace_{name}.json"))["models"]
    x, y = np.asarray(t["x"], float), np.asarray(t["y"], float)
    lo = eval_poly(m["lo"], x, y)
    dx = eval_poly(m["dx"], x, y)
    tl = eval_poly(m["tilt"], x, y)
    xsh = (np.nan_to_num(np.asarray(t["fm_xshift"], float))
           if "fm_xshift" in t.colnames else np.zeros(len(t)))
    ya, yb = y + lo + RP_GRID[0], y + lo + RP_GRID[-1]
    cnt = (np.nan_to_num(np.asarray(t["fm_counts_total"], float))
           if "fm_counts_total" in t.colnames else np.zeros(len(t)))
    contam = (np.asarray(t["contam_ratio"], float)
              if "contam_ratio" in t.colnames else np.zeros(len(t)))
    star = tr.point_like(t)
    en = float(np.nanmedian(g.err[np.isfinite(g.err) & (g.err > 0)]))
    ny, nx = D.shape
    rows = []
    for i in range(len(t)):
        a, b = int(max(ya[i] + EDGE, 0)), int(min(yb[i] - EDGE, ny))
        if b - a < MIN_ROWS:
            continue
        xc = x[i] + dx[i] + xsh[i] + tl[i] * (0.5 * (a + b) - y[i])
        ix = int(round(xc))
        if ix - W < 0 or ix + W >= nx:
            continue
        hw = float(np.clip(0.5 * (t["bbox_xmax"][i] - t["bbox_xmin"][i] + 1),
                           2, 8))
        noise = en * np.sqrt((b - a) * 2 * hw)
        pred = cnt[i] / max(yb[i] - ya[i], 1.0) * (b - a) / noise
        cut = D[a:b, ix - W:ix + W + 1]
        with np.errstate(all="ignore"):
            prof = np.nanmean(cut, 0)
            prof = prof - np.nanmedian(np.r_[prof[:4], prof[-4:]])
        cols = np.arange(-W, W + 1) + (ix - xc)
        own = np.abs(cols) <= hw
        meas = float(np.nansum(prof[own]) * (b - a) / noise)
        sel = np.abs(cols) <= hw + 3
        pp = np.clip(np.nan_to_num(prof[sel]), 0, None)
        off = (float((pp * cols[sel]).sum() / pp.sum()) if pp.sum() > 0
               else np.nan)
        rows.append((int(t["id"][i]), x[i], y[i], bool(star[i]),
                     float(pred), meas, off, float(contam[i]), float(xc),
                     a, b))
    names = ("id", "x", "y", "star", "pred_snr", "meas_snr", "offset",
             "contam_ratio", "x_trace", "row0", "row1")
    R = Table(rows=rows, names=names) if rows else Table(
        names=names, dtype=(int, float, float, bool, float, float, float,
                            float, float, int, int))
    R.meta["EXPOSURE"] = name
    R.meta["NSRC"] = len(t)
    for k, v in summarise(R).items():
        R.meta[k.upper()[:8]] = v
    if write:
        R.write(os.path.join(outdir, f"tracecheck_{name}.fits"),
                overwrite=True)
    return R


def summarise(R):
    """Numbers that say whether the exposure's trace geometry is right."""
    out = dict(nvis=0, niso=0, found=np.nan, ratio=np.nan, off_med=np.nan,
               off_sig=np.nan, off_grad=np.nan, verdict="no bright sources")
    if not len(R):
        return out
    vis = R[R["pred_snr"] >= VISIBLE]
    iso = vis[(vis["contam_ratio"] < 0.3)]
    out["nvis"], out["niso"] = len(vis), len(iso)
    if len(iso) < 5:
        out["verdict"] = "too few isolated bright sources to judge"
        return out
    o = np.asarray(iso["offset"], float)
    ok = np.isfinite(o)
    out["found"] = float(np.mean((iso["meas_snr"] > 5)
                                 & (np.abs(np.nan_to_num(o, nan=99)) < 2)))
    out["ratio"] = float(np.nanmedian(iso["meas_snr"] / iso["pred_snr"]))
    out["off_med"] = float(np.nanmedian(o))
    out["off_sig"] = float(1.4826 * np.nanmedian(np.abs(o - out["off_med"])))
    # largest difference between the median offsets of detector quadrants
    q = []
    for xs in (iso["x"] < 2044, iso["x"] >= 2044):
        for ys in (iso["y"] < 2044, iso["y"] >= 2044):
            s = o[np.asarray(xs & ys) & ok]
            if len(s) >= 4:
                q.append(np.median(s))
    out["off_grad"] = float(np.ptp(q)) if len(q) > 1 else 0.0
    bad = []
    if out["found"] < 0.7:
        bad.append("traces missing where predicted")
    if abs(out["off_med"]) > 1.0:
        bad.append(f"traces offset by {out['off_med']:+.1f} px")
    if out["off_grad"] > 1.5:
        bad.append(f"offset varies by {out['off_grad']:.1f} px over the "
                   "detector")
    if out["ratio"] < 0.5 or out["ratio"] > 2.0:
        bad.append(f"measured/predicted flux {out['ratio']:.2f}")
    out["verdict"] = "; ".join(bad) if bad else "ok"
    return out
