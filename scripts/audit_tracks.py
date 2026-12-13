#!/usr/bin/env python
"""Find every bright spectral track in a grism exposure and say which
catalog source makes it, or why no source does.

    python scripts/audit_tracks.py -i data/L2 -o outputs [--exposure NAME]

For each grism exposure of the first group (or --group), writes
  tracks_<grism>.fits  one row per track: position, length, S/N, the
                       matched source(s), the fraction of its light the
                       forward model explains, and a verdict;
  tracks_<grism>.png   the exposure with the tracks outlined by verdict.

How tracks are found. The background-subtracted data, divided by the
error, is averaged in boxes 41 rows long (along the dispersion) and 3
columns wide, which brings out continuum traces several times below the
per-pixel noise. Connected regions above S/N 5 that are at least 60 rows
long are tracks. Their x position is followed row by row.

How a track is matched. Every catalog source's trace is predicted from the
trace model (its x at each row and its row range). A source matches a
track if its predicted trace is within max(3 px, half the source's width)
of the track's centre line over at least half of the track's length.

Verdicts:
  modelled           matched, and the forward model explains 50-200 % of the
                     track's light;
  under-modelled     matched, but the model explains < 50 % (the source is
                     brighter in the grism than its direct-image colours
                     predict: strong lines, a red SED beyond F213, or a
                     poor model scale);
  over-modelled      matched, model > 200 %;
  no source - ...    unmatched. The source position implied by the track
                     (from the track's start and the trace model) is then
                     examined:
      off detector          the implied position is off the detector:
                            the light disperses in from outside the field;
      no direct coverage    on the detector but outside the direct-image
                            coverage (or masked there);
      in segment N          there is direct-image light, inside source N's
                            segment: blended into a neighbour, whose trace
                            model does not reach this far;
      undetected            direct-image light (> 3 sigma in a 5x5 box)
                            but no catalog source: below the detection
                            threshold or in a masked region;
      nothing in direct     no direct-image light: a transient,
                            persistence, or a bright star's diffraction
                            spike / ghost / other order (the nearest
                            bright star is given).
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

BOX_ROWS, BOX_COLS, NSIG, MIN_LEN = 41, 3, 5.0, 60
CHUNK = 120


def find_tracks(D, err, bad):
    """Connected regions of the box-averaged S/N map above NSIG that are
    long along the dispersion (y). Returns a list of dicts."""
    from scipy.ndimage import find_objects, label, uniform_filter
    good = ~bad & np.isfinite(D) & np.isfinite(err) & (err > 0)
    z = np.where(good, D / np.where(good, err, 1.0), 0.0).astype(np.float32)
    n = uniform_filter(good.astype(np.float32), (BOX_ROWS, BOX_COLS))
    m = uniform_filter(z, (BOX_ROWS, BOX_COLS))
    # snr = mean(z) * sqrt(number of good pixels in the box)
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.where(n > 0.3, m / np.maximum(n, 1e-6)
                       * np.sqrt(n * BOX_ROWS * BOX_COLS), 0.0)
    lab, nl = label(snr > NSIG)
    out = []
    for i, sl in enumerate(find_objects(lab), start=1):
        if sl is None:
            continue
        y0, y1 = sl[0].start, sl[0].stop
        x0, x1 = sl[1].start, sl[1].stop
        if y1 - y0 < MIN_LEN:
            continue
        reg = lab[sl] == i
        sub = np.where(reg, np.clip(D[sl], 0, None), 0.0)
        rows = np.arange(y0, y1)
        xs = np.arange(x0, x1)
        w = sub.sum(1)
        xc = np.where(w > 0, (sub * xs).sum(1) / np.maximum(w, 1e-30),
                      np.nan)
        out.append(dict(label=i, y0=int(y0), y1=int(y1), x0=int(x0),
                        x1=int(x1), rows=rows, xc=xc,
                        width=int(np.median(reg.sum(1))),
                        snr=float(snr[sl][reg].max()),
                        flux=float(np.nansum(np.where(reg, D[sl], 0.0)))))
    return out, lab, snr


def predicted_traces(t, models, xshift):
    """Per source: (x0 at its source row, slope dx/dy, first row, last
    row) of its trace."""
    from romangrism.extract import RP_GRID
    from romangrism.trace import eval_poly
    x, y = np.asarray(t["x"], float), np.asarray(t["y"], float)
    lo = eval_poly(models["lo"], x, y)
    dx = eval_poly(models["dx"], x, y)
    tl = eval_poly(models["tilt"], x, y)
    ya = y + lo + RP_GRID[0]
    yb = y + lo + RP_GRID[-1]
    return x + dx + xshift, y, tl, ya, yb, lo, dx


def audit(p, name, gname, outdir, plot=True):
    from astropy.io import fits
    from astropy.table import Table

    from romangrism import io as rio
    from romangrism import frames as fr
    from romangrism import trace as tr
    from romangrism.util import load_json
    g = rio.load(p["grism"]["path"])
    bkg = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                       "BACKGROUND")
    M = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"), "MODEL")
    D = np.nan_to_num(g.data) - bkg
    bad = g.bad | ~np.isfinite(g.data)
    tracks, lab, snr = find_tracks(D, g.err, bad)
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    models = load_json(os.path.join(outdir, f"trace_{name}.json"))["models"]
    xt0, ys, tl, ya, yb, lo, dx = predicted_traces(
        t, models, np.asarray(t["fm_xshift"], float))
    halfw = np.clip(0.5 * (np.asarray(t["bbox_xmax"], float)
                           - np.asarray(t["bbox_xmin"], float) + 1), 3, 15)
    star = tr.point_like(t)
    rb = "flux_" + tr.ref_band(t)
    flux = np.nan_to_num(np.asarray(t[rb], float))
    # grism frame -> reference frame (affine, from the source table)
    X = np.c_[t["x"], t["y"], np.ones(len(t))]
    Ax = np.linalg.lstsq(X, np.asarray(t["x_ref"], float), rcond=None)[0]
    Ay = np.linalg.lstsq(X, np.asarray(t["y_ref"], float), rcond=None)[0]
    ref = fr.load_direct(outdir, gname, tr.ref_band(t))
    rdat, rbad = np.nan_to_num(ref.data), ref.bad
    segm = fits.getdata(os.path.join(outdir, f"segm_{gname}.fits"))
    _, rmed, rsig = _stats(rdat, rbad)
    ids = np.asarray(t["id"], int)
    bright = np.argsort(-flux)[:30]
    rows = []
    ny, nx = D.shape
    from romangrism.extract import RP_GRID
    lo_m, dx_m = float(np.median(lo)), float(np.median(dx))
    for T in tracks:
        r, xc = T["rows"], T["xc"]
        reg_all = lab[T["y0"]:T["y1"], T["x0"]:T["x1"]] == T["label"]
        column = (T["y1"] - T["y0"] > 1500 and T["width"] <= 2)
        # a component can chain the traces of several sources along a
        # column: judge it in chunks of CHUNK rows, then merge neighbouring
        # chunks with the same verdict and source
        chunks = []
        for c0 in range(T["y0"], T["y1"], CHUNK):
            c1 = min(c0 + CHUNK, T["y1"])
            if c1 - c0 < 20:
                continue
            sel = (r >= c0) & (r < c1) & np.isfinite(xc)
            if sel.sum() < 10:
                continue
            xm = float(np.median(xc[sel]))
            ym = 0.5 * (c0 + c1)
            reg = reg_all[c0 - T["y0"]:c1 - T["y0"]]
            dsub = D[c0:c1, T["x0"]:T["x1"]]
            msub = M[c0:c1, T["x0"]:T["x1"]]
            fD = float(np.nansum(np.where(reg, dsub, 0)))
            fM = float(np.nansum(np.where(reg, msub, 0)))
            frac = fM / fD if fD > 0 else np.nan
            csnr = float(snr[c0:c1, T["x0"]:T["x1"]][reg].max()) \
                if reg.any() else 0.0
            pred = xt0 + tl * (ym - ys)
            m = np.where((ya <= ym) & (yb >= ym)
                         & (np.abs(pred - xm) < np.maximum(3.0, halfw)))[0]
            m = m[np.argsort(np.abs(pred[m] - xm))]
            if column:
                verdict, src, why = ("detector column", "",
                                     "a 1-2 px wide feature along "
                                     f"{T['y1'] - T['y0']} rows: a column "
                                     "artefact, not a spectrum")
            elif len(m):
                src = ",".join(str(ids[k]) for k in m[:4])
                verdict = ("modelled" if not np.isfinite(frac)
                           or 0.5 <= frac <= 2.0 else
                           "under-modelled" if frac < 0.5
                           else "over-modelled")
                why = "star" if star[m[0]] else ""
            else:
                src = ""
                verdict, why = _explain(xm, ym, c0, c1, nx, ny, lo_m, dx_m,
                                        RP_GRID, Ax, Ay, rdat, rbad, segm,
                                        rmed, rsig, xt0, ys, bright, ids,
                                        star, flux, rb)
            chunks.append(dict(y0=c0, y1=c1, x=xm, fD=fD, fM=fM,
                               snr=csnr, verdict=verdict, src=src,
                               why=why))
        # merge
        for ch in chunks:
            last = rows[-1] if rows and rows[-1]["track"] == T["label"] \
                else None
            key = (ch["verdict"], ch["src"].split(",")[0])
            if last is not None and last["_key"] == key and \
                    last["y1"] == ch["y0"]:
                last["y1"] = ch["y1"]
                last["length"] = last["y1"] - last["y0"]
                last["_fD"] += ch["fD"]
                last["_fM"] += ch["fM"]
                last["snr"] = max(last["snr"], ch["snr"])
                last["_x"].append(ch["x"])
                continue
            rows.append(dict(track=T["label"], y0=ch["y0"], y1=ch["y1"],
                             length=ch["y1"] - ch["y0"], width=T["width"],
                             snr=ch["snr"], sources=ch["src"],
                             verdict=ch["verdict"], note=ch["why"],
                             _key=key, _fD=ch["fD"], _fM=ch["fM"],
                             _x=[ch["x"]]))
    for r_ in rows:
        r_["x"] = float(np.median(r_.pop("_x")))
        r_["flux"] = r_.pop("_fD")
        fm_ = r_.pop("_fM")
        r_["model_frac"] = fm_ / r_["flux"] if r_["flux"] > 0 else np.nan
        r_.pop("_key")
        if r_["verdict"] == "under-modelled" and r_["model_frac"] >= 0.5:
            r_["verdict"] = "modelled"
    out = Table(rows=rows) if rows else Table()
    out.meta["EXPOSURE"] = name
    out.write(os.path.join(outdir, f"tracks_{name}.fits"), overwrite=True)
    if plot and rows:
        _plot(D, g.err, out, os.path.join(outdir, f"tracks_{name}.png"),
              name)
    return out


def _explain(xm, ym, c0, c1, nx, ny, lo_m, dx_m, RP_GRID, Ax, Ay, rdat,
             rbad, segm, rmed, rsig, xt0, ys, bright, ids, star, flux, rb):
    """Why a track chunk has no catalog source. Its source must lie in the
    column x - dx, between the rows from which a trace reaches this chunk
    (row r' of the trace: y = y_source + lo + r')."""
    xs = xm - dx_m
    ylo = c0 - lo_m - RP_GRID[-1]
    yhi = c1 - lo_m - RP_GRID[0]
    on = (0 <= xs < nx) and (yhi >= 0) and (ylo < ny)
    if not on:
        return ("no source - off detector",
                f"its source would be at x {xs:.0f}, y {ylo:.0f}-{yhi:.0f}"
                ": off the detector, dispersed in from outside the field")
    best, cover = None, 0
    for yy in np.arange(max(ylo, 0), min(yhi, ny - 1), 40.0):
        xr = Ax[0] * xs + Ax[1] * yy + Ax[2]
        yr = Ay[0] * xs + Ay[1] * yy + Ay[2]
        ix, iy = int(round(xr)), int(round(yr))
        if not (0 <= ix < rdat.shape[1] and 0 <= iy < rdat.shape[0]) or \
                rbad[iy, ix]:
            continue
        cover += 1
        pk = _direct_peak(rdat, rbad, xr, yr, rmed, rsig, dy=22, dx=4)
        if pk is not None and (best is None or pk[2] > best[2]):
            best = pk
    part_off = ylo < 0 or yhi >= ny
    if best is None:
        if cover == 0:
            return ("no source - no direct coverage",
                    "no direct-image data where its source would be")
        d = np.hypot(xt0[bright] - xm, ys[bright] - ym)
        j = bright[int(np.argmin(d))]
        if part_off:
            return ("no source - off detector",
                    "nothing in the direct image along the column where "
                    "its source would be; part of that range is off the "
                    "detector, so the source is probably outside the "
                    "field")
        return ("no source - nothing in direct",
                "no direct-image light where its source would be: "
                "transient, persistence, or a bright source's spike / "
                f"ghost / other order; nearest bright source {ids[j]} "
                f"({'star' if star[j] else 'galaxy'}, {rb[5:]} "
                f"{flux[j]:.0f}) {d.min():.0f} px away")
    bx, by, bs = best
    lb = int(segm[by, bx])
    if lb > 0:
        return (f"no source - in a segment",
                f"direct-image peak (S/N {bs:.0f}) at ref ({bx}, {by}) "
                f"inside source {lb}'s segment: a blended or deblended "
                "piece whose light the model puts elsewhere")
    return ("no source - undetected",
            f"direct-image peak (S/N {bs:.0f}) at ref ({bx}, {by}) outside "
            "every segment: below the detection threshold or masked")


def _stats(img, bad):
    v = img[~bad & (img != 0)][::37]
    med = float(np.median(v))
    sig = 1.4826 * float(np.median(np.abs(v - med)))
    return None, med, sig


def _direct_peak(rdat, rbad, xr, yr, med, sig, dy=40, dx=4):
    """Brightest 5x5-box S/N in the reference image within +-dx columns,
    +-dy rows of (xr, yr); None if below 3 sigma."""
    from scipy.ndimage import uniform_filter
    ny, nx = rdat.shape
    x0, x1 = max(int(xr) - dx - 2, 0), min(int(xr) + dx + 3, nx)
    y0, y1 = max(int(yr) - dy - 2, 0), min(int(yr) + dy + 3, ny)
    if x1 <= x0 or y1 <= y0:
        return None
    sub = np.where(rbad[y0:y1, x0:x1], med, rdat[y0:y1, x0:x1]) - med
    s = uniform_filter(sub, 5) * 25 / (5 * sig)
    j = np.unravel_index(np.argmax(s), s.shape)
    if s[j] < 3:
        return None
    return int(x0 + j[1]), int(y0 + j[0]), float(s[j])


def _plot(D, err, T, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    z = np.arcsinh(np.nan_to_num(D / np.where(err > 0, err, np.inf)) / 3)
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(z[::2, ::2], origin="lower", cmap="gray_r", vmin=-0.5,
              vmax=2.5, extent=[-0.5, D.shape[1] - 0.5, -0.5,
                                D.shape[0] - 0.5])
    col = {"modelled": "#2b8a3e", "under-modelled": "#e67700",
           "over-modelled": "#7048e8"}
    for r in T:
        c = col.get(str(r["verdict"]), "#e03131")
        ax.add_patch(Rectangle((r["x"] - 8, r["y0"]), 16, r["length"],
                               fill=False, ec=c, lw=0.8))
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, lw=2) for c in
          list(col.values()) + ["#e03131"]]
    ax.legend(hs, list(col) + ["no source"], loc="upper right",
              fontsize=9)
    ax.set_title(f"{name}: {len(T)} tracks", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    import collections

    import grism_extract as ge
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--group", default=None)
    ap.add_argument("--exposure", default=None)
    a = ap.parse_args()
    groups = ge.groups_of(ge.plan(a.datadir))
    for gname, ps in groups.items():
        if a.group and gname != a.group:
            continue
        for p in ps:
            name = ge.tag(p["grism"], p)
            if a.exposure and name != a.exposure:
                continue
            T = audit(p, name, gname, a.outdir)
            c = collections.Counter(str(v) for v in T["verdict"]) if len(T) \
                else {}
            print(f"{name}: {len(T)} tracks: "
                  + ", ".join(f"{v} {n}" for v, n in sorted(
                      c.items(), key=lambda kv: -kv[1])))
            print(f"  -> {os.path.join(a.outdir, f'tracks_{name}.fits')}")


if __name__ == "__main__":
    main()
