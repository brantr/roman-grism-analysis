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

NSIG = 5.0          # S/N of a 3-column x CHUNK-row sum
CHUNK = 40          # rows per chunk
MIN_CHUNKS = 3      # a track is at least 3 chunks (120 rows) long


def find_tracks(D, err, bad):
    """Spectral tracks as centre lines.

    The data / error is summed over chunks of CHUNK rows (along the
    dispersion) and 3 columns; in each chunk the columns where this S/N
    peaks above NSIG with a prominence of at least 3 (and at least 15 % of
    the peak, so that bumps in the wings of a bright trace are not taken
    for traces of their own) are trace centres. Centres in consecutive
    chunks within 1.5 px of each other are linked into tracks (one gap
    allowed). Tracks at least MIN_CHUNKS chunks long are kept.

    Each trace is found on its own, so neighbouring traces are never
    merged and the centre line follows the trace's peak."""
    from scipy.signal import find_peaks, peak_widths
    ny, nx = D.shape
    good = ~bad & np.isfinite(D) & np.isfinite(err) & (err > 0)
    z = np.where(good, D / np.where(good, err, 1.0), 0.0).astype(np.float32)
    k3 = np.ones(3) / np.sqrt(3)
    pts = []                                   # per chunk: list of peaks
    for ci, c0 in enumerate(range(0, ny, CHUNK)):
        c1 = min(c0 + CHUNK, ny)
        n = good[c0:c1].sum(0)
        p = z[c0:c1].sum(0) / np.sqrt(np.maximum(n, 1))
        p[n < 0.5 * (c1 - c0)] = 0.0
        p3 = np.convolve(p, k3, mode="same")
        pk, pr = find_peaks(p3, height=NSIG, distance=3, prominence=3.0)
        keep = pr["prominences"] >= 0.15 * pr["peak_heights"]
        pk = pk[keep]
        if not len(pk):
            pts.append([])
            continue
        wid = peak_widths(p3, pk, rel_height=0.5)[0]
        out = []
        for j, w in zip(pk, wid):
            sl = slice(max(j - 2, 0), min(j + 3, nx))
            q = np.clip(p[sl], 0, None)
            xc = (float((q * np.arange(sl.start, sl.stop)).sum() / q.sum())
                  if q.sum() > 0 else float(j))
            out.append(dict(chunk=ci, y0=c0, y1=c1, x=xc, snr=float(p3[j]),
                            width=float(w)))
        pts.append(out)
    tracks = []
    active = []
    for ci, peaks in enumerate(pts):
        used = set()
        for pk_ in sorted(peaks, key=lambda d: -d["snr"]):
            best, bd = None, 1.5
            for ti in active:
                T = tracks[ti]
                if ti in used or ci - T[-1]["chunk"] > 2:
                    continue
                d = abs(T[-1]["x"] - pk_["x"])
                if d < bd:
                    best, bd = ti, d
            if best is None:
                tracks.append([pk_])
                active.append(len(tracks) - 1)
                used.add(len(tracks) - 1)
            else:
                tracks[best].append(pk_)
                used.add(best)
        active = [ti for ti in active if ci - tracks[ti][-1]["chunk"] <= 1]
    return [T for T in tracks if len(T) >= MIN_CHUNKS]


def predicted_traces(t, models, xshift):
    """Per source: (x0 at its source row, slope dx/dy, first row, last
    row) of its trace."""
    from romangrism.extract import RP_GRID
    from romangrism.geometry import Geometry
    x, y = np.asarray(t["x"], float), np.asarray(t["y"], float)
    geo = models if isinstance(models, Geometry) else Geometry(
        t, models=models)
    lo, dx, tl = geo.lo, geo.dx, geo.tilt
    ya = y + lo + RP_GRID[0]
    yb = y + lo + RP_GRID[-1]
    return x + dx + xshift, y, tl, ya, yb, lo, dx


def audit(p, name, gname, outdir, plot=True):
    from astropy.io import fits
    from astropy.table import Table

    from romangrism import artefacts as af
    from romangrism import io as rio
    from romangrism import frames as fr
    from romangrism import trace as tr
    from romangrism.extract import RP_GRID
    from romangrism.util import load_json
    from romangrism import features as ft
    g = rio.load(p["grism"]["path"])
    # fitted zeroth orders / V patterns (features step) subtracted
    fimg, fmask = ft.apply(g, outdir, name)
    fm = os.path.join(outdir, f"fmodel_{name}.fits")
    bkg = fits.getdata(fm, "BACKGROUND")
    M = fits.getdata(fm, "MODEL")
    R = fits.getdata(fm, "RESIDUAL")
    R0 = R.copy()              # before the fitted features: their zones
    if fimg is not None:
        R = R - fimg
    D = np.nan_to_num(g.data) - bkg
    bad = g.bad | ~np.isfinite(g.data)
    ny, nx = D.shape
    tracks = find_tracks(D, g.err, bad)
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    from romangrism.geometry import load as load_geometry
    tm = load_geometry(outdir, name, t)
    xt0, ys, tl, ya, yb, lo, dx = predicted_traces(
        t, tm, np.asarray(t["fm_xshift"], float))
    halfw = np.clip(0.5 * (np.asarray(t["bbox_xmax"], float)
                           - np.asarray(t["bbox_xmin"], float) + 1), 1, 15)
    tol = np.maximum(MATCH_PX, MATCH_FRAC * halfw)
    star = tr.point_like(t)
    rb = "flux_" + tr.ref_band(t)
    flux = np.nan_to_num(np.asarray(t[rb], float))
    X = np.c_[t["x"], t["y"], np.ones(len(t))]
    Ax = np.linalg.lstsq(X, np.asarray(t["x_ref"], float), rcond=None)[0]
    Ay = np.linalg.lstsq(X, np.asarray(t["y_ref"], float), rcond=None)[0]
    ref = fr.load_direct(outdir, gname, tr.ref_band(t))
    rdat, rbad = np.nan_to_num(ref.data), ref.bad
    segm = fits.getdata(os.path.join(outdir, f"segm_{gname}.fits"))
    _, rmed, rsig = _stats(rdat, rbad)
    ids = np.asarray(t["id"], int)
    # spurious catalog sources (streaks, saturated-star halos)
    if "artefact" in t.colnames:
        art = af.read_flags(t["artefact"])
    else:
        cat = Table.read(os.path.join(outdir, f"catalog_{gname}.fits"))
        fl, _ = af.flag_catalog(cat, tr.point_like(cat),
                                cat.meta.get("REFBAND"))
        amap = {int(i): f for i, f in zip(cat["id"], fl)}
        art = np.array([amap.get(int(i), "") for i in ids])
    bright = np.argsort(-flux)[:30]
    lo_m, dx_m = float(np.median(lo)), float(np.median(dx))
    bad0 = (bad & ~((fmask & ft.MASKED) > 0)) if fmask is not None else bad
    feat = af.bright_features(R0, g.err, bad0)

    # 1. each chunk of each track: the source whose trace it is
    segs = []
    for ti, T in enumerate(tracks):
        # sources whose predicted trace matches each chunk; where several
        # do, the chunk goes to the one that matches most of the track
        # (then the brightest), so a trace is not cut into pieces that
        # alternate between sources stacked along the same column
        cands = []
        for c in T:
            ym = 0.5 * (c["y0"] + c["y1"])
            pred = xt0 + tl * (ym - ys)
            d = np.abs(pred - c["x"]) / tol
            cands.append(set(np.where((ya <= ym) & (yb >= ym)
                                      & (d <= 1.0))[0].tolist()))
        votes = {}
        for cs in cands:
            for k_ in cs:
                votes[k_] = votes.get(k_, 0) + 1
        cur = None
        for c, cs in zip(T, cands):
            k = (max(cs, key=lambda q: (votes[q], flux[q])) if cs else -1)
            hw = max(1, int(np.ceil(c["width"] / 2)))
            xs_ = slice(max(int(round(c["x"])) - hw, 0),
                        min(int(round(c["x"])) + hw + 1, nx))
            fD = float(np.nansum(np.where(bad[c["y0"]:c["y1"], xs_], 0,
                                          D[c["y0"]:c["y1"], xs_])))
            fM = float(np.nansum(M[c["y0"]:c["y1"], xs_]))
            if cur is not None and cur["k"] == k and \
                    c["chunk"] - cur["last"] <= 2:
                cur["y1"] = c["y1"]
                cur["xs"].append(c["x"])
                cur["fD"] += fD
                cur["fM"] += fM
                cur["snr"] = max(cur["snr"], c["snr"])
                cur["widths"].append(c["width"])
                cur["last"] = c["chunk"]
            else:
                cur = dict(track=ti, k=k, y0=c["y0"], y1=c["y1"],
                           xs=[c["x"]], fD=fD, fM=fM, snr=c["snr"],
                           widths=[c["width"]], last=c["chunk"])
                segs.append(cur)
    # 2. verdicts
    rows = []
    for sg_ in segs:
        xm = float(np.median(sg_["xs"]))
        ym = 0.5 * (sg_["y0"] + sg_["y1"])
        frac = sg_["fM"] / sg_["fD"] if sg_["fD"] > 0 else np.nan
        length = sg_["y1"] - sg_["y0"]
        width = float(np.median(sg_["widths"]))
        k = sg_["k"]
        src, why = "", ""
        fz = 0.0
        if fmask is not None:
            xi = int(np.clip(round(xm), 0, nx - 1))
            col_ = fmask[sg_["y0"]:sg_["y1"], max(xi - 1, 0):xi + 2]
            fz = float(((col_ & (ft.FITTED_V | ft.FITTED_ZEROTH
                                 | ft.MASKED)) > 0).mean())
        if length > 1500 and width <= 2.5:
            verdict = "detector column"
            why = (f"a {width:.0f} px wide feature along {length} rows: a "
                   "column artefact, not a spectrum")
        elif fz >= 0.5 and (k < 0 or not 0.5 <= frac <= 2.0):
            verdict = "zeroth-order pattern"
            why = (f"{100 * fz:.0f} % of it on fitted or masked zeroth-"
                   "order / V-pattern pixels (features step)")
        elif k >= 0 and art[k]:
            src = str(ids[k])
            verdict = "spurious source"
            why = (f"source {ids[k]} is a spurious detection "
                   + ("on a straight streak in the direct image"
                      if art[k] == "streak" else
                      "in a saturated star's halo"))
        elif k >= 0:
            src = str(ids[k])
            verdict = ("modelled" if not np.isfinite(frac)
                       or 0.5 <= frac <= 2.0 else
                       "under-modelled" if frac < 0.5 else "over-modelled")
            why = "star" if star[k] else ""
        elif _beyond(xm, ym, xt0, tl, ys, ya, yb, tol, flux) >= 0:
            kb = _beyond(xm, ym, xt0, tl, ys, ya, yb, tol, flux)
            src = str(ids[kb])
            verdict = "beyond trace end"
            why = (f"on the column of source {ids[kb]}'s trace, "
                   f"{min(abs(ym - ya[kb]), abs(ym - yb[kb])):.0f} rows "
                   "beyond the end the model gives it: a bright source's "
                   "spectrum (PSF wings) reaches further than modelled")
        else:
            verdict, why = _explain(xm, ym, sg_["y0"], sg_["y1"], nx, ny,
                                    lo_m, dx_m, RP_GRID, Ax, Ay, rdat, rbad,
                                    segm, rmed, rsig, xt0, ys, bright, ids,
                                    star, flux, rb)
        rows.append(dict(track=sg_["track"], x=xm, y0=sg_["y0"],
                         y1=sg_["y1"], length=length, width=width,
                         snr=sg_["snr"], flux=sg_["fD"], model_frac=frac,
                         sources=src, verdict=verdict, note=why))
    # 3. the patterns around very bright features (a saturated star's
    #    spikes, ghosts and their echoes): unexplained tracks that cluster
    #    near such a feature, or cluster strongly anywhere
    flag_patterns(rows, feat)
    out = Table(rows=rows) if rows else Table()
    out.meta["EXPOSURE"] = name
    out.write(os.path.join(outdir, f"tracks_{name}.fits"), overwrite=True)
    # 4. suspected zeroth orders of sources above (or beside) the field
    zf = os.path.join(outdir, f"zeroth_{name}.json")
    dy0 = (float(load_json(zf)["dy"]["coef"][0]) if os.path.exists(zf)
           else -1384.0)
    Z = af.zeroth_suspects(R, g.err, bad, feat, dy0, M=M)
    Z.meta["EXPOSURE"] = name
    Z.write(os.path.join(outdir, f"zeroth_suspects_{name}.fits"),
            overwrite=True)
    if plot and rows:
        _plot(D, g.err, out, Z, feat,
              os.path.join(outdir, f"tracks_{name}.png"), name, fmask)
    return out, Z


MATCH_PX = 1.5      # a source's predicted trace within max(1.5 px,
MATCH_FRAC = 0.35   # 0.35 x its half-width) of the track's centre


def flag_patterns(rows, feat, near_px=800, axis_px=200, axis_len=2500,
                  box=(150, 400), nmin=5):
    """Re-label unexplained or under-modelled track pieces that belong to
    a bright feature's pattern: within `near_px` of the feature (its
    spikes' echoes) or within `axis_px` of its symmetry axis up to
    `axis_len` rows beyond it along the dispersion (the braided pattern
    along the axis), and in a cluster of >= `nmin` such pieces within
    +-box[0] px across and +-box[1] rows along the dispersion. Elsewhere,
    a tight cluster of >= 3 nmin unexplained pieces is a 'clustered
    artefact'."""
    cand = [i for i, r in enumerate(rows)
            if r["verdict"].startswith(("no source", "under-modelled",
                                        "beyond trace end"))]
    if not cand:
        return
    xy = np.array([(rows[i]["x"], 0.5 * (rows[i]["y0"] + rows[i]["y1"]))
                   for i in cand])
    dist = feat["dist"]
    for j, i in enumerate(cand):
        n = int(((np.abs(xy[:, 0] - xy[j, 0]) < box[0])
                 & (np.abs(xy[:, 1] - xy[j, 1]) < box[1])).sum())
        yi = int(np.clip(xy[j, 1] / 4, 0, dist.shape[0] - 1))
        xi = int(np.clip(xy[j, 0] / 4, 0, dist.shape[1] - 1))
        d = float(dist[yi, xi])
        on_axis = any(abs(xy[j, 0] - f["axis"]) < axis_px
                      and f["y0"] - axis_len < xy[j, 1] < f["y1"] + axis_len
                      for f in feat["features"])
        r = rows[i]
        was = r["verdict"] + (f" ({r['sources']})" if r["sources"] else "")
        if n >= nmin and (d < near_px or on_axis):
            r["note"] = (f"one of {n} unexplained traces clustered "
                         + ("along the symmetry axis of" if on_axis and
                            d >= near_px else f"{d:.0f} px from")
                         + " a very bright feature (saturated star's "
                         "spikes, ghosts and their echoes); was: " + was)
            r["verdict"] = "bright-feature pattern"
        elif n >= 3 * nmin:
            r["note"] = (f"one of {n} unexplained traces in a tight "
                         "cluster; was: " + was)
            r["verdict"] = "clustered artefact"


def _beyond(xm, ym, xt0, tl, ys, ya, yb, tol, flux, reach=400):
    """Index of the brightest source whose trace column matches but whose
    modelled row range ends within `reach` rows of ym (-1 if none)."""
    pred = xt0 + tl * (ym - ys)
    ok = ((np.abs(pred - xm) <= tol)
          & (((ym < ya) & (ya - ym < reach)) | ((ym > yb) & (ym - yb < reach))))
    if not ok.any():
        return -1
    i = np.where(ok)[0]
    return int(i[np.argmax(flux[i])])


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


def _plot(D, err, T, Z, feat, path, name, fmask=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    z = np.arcsinh(np.nan_to_num(D / np.where(err > 0, err, np.inf)) / 3)
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(z[::2, ::2], origin="lower", cmap="gray_r", vmin=-0.5,
              vmax=2.5, extent=[-0.5, D.shape[1] - 0.5, -0.5,
                                D.shape[0] - 0.5])
    col = {"modelled": "#2b8a3e", "under-modelled": "#e67700",
           "over-modelled": "#7048e8", "bright-feature pattern": "#1c7ed6",
           "clustered artefact": "#1c7ed6", "detector column": "#868e96",
           "spurious source": "#f08c00", "beyond trace end": "#e67700",
           "zeroth-order pattern": "#ae3ec9"}
    for r in T:
        c = col.get(str(r["verdict"]), "#e03131")
        hw = max(3.0, 0.5 * float(r["width"]) + 1)
        ax.add_patch(Rectangle((r["x"] - hw, r["y0"]), 2 * hw, r["length"],
                               fill=False, ec=c, lw=0.7))
    if len(Z):
        o = np.asarray(Z["out_of_field"], bool)
        ax.scatter(Z["x"][o], Z["y"][o], s=60, facecolors="none",
                   edgecolors="#d6336c", lw=1.2)
        ax.scatter(Z["x"][~o], Z["y"][~o], s=40, facecolors="none",
                   edgecolors="#d6336c", lw=0.8, ls=":")
    if fmask is not None:
        from romangrism import features as ft
        fm4 = fmask[::4, ::4]
        xs4 = np.arange(fm4.shape[1]) * 4
        ys4 = np.arange(fm4.shape[0]) * 4
        ax.contour(xs4, ys4, (fm4 & ft.FITTED_V) > 0, levels=[0.5],
                   colors="#ae3ec9", linewidths=0.6)
        ax.contourf(xs4, ys4, (fm4 & ft.MASKED) > 0, levels=[0.5, 1.5],
                    colors=["#ae3ec9"], alpha=0.25)
    ax.contour(np.arange(feat["mask"].shape[1]) * 4,
               np.arange(feat["mask"].shape[0]) * 4, feat["mask"],
               levels=[0.5], colors="#1c7ed6", linewidths=0.6)
    labs = ["modelled", "under-modelled", "over-modelled", "no source",
            "bright-feature pattern", "zeroth-order pattern",
            "spurious source", "detector column"]
    cs = [col.get(l, "#e03131") for l in labs]
    hs = [Line2D([], [], color=c, lw=2) for c in cs] + [
        Line2D([], [], marker="o", ls="", mfc="none", mec="#d6336c")]
    ax.legend(hs, labs + ["suspected zeroth order"], title=(
        "purple outline / shading: V-pattern footprint / masked"
        if fmask is not None else None), title_fontsize=7,
              loc="upper right",
              fontsize=8, framealpha=0.85)
    ax.set_title(f"{name}: {len(T)} track pieces, {len(Z)} zeroth-order "
                 "suspects", fontsize=11)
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
            T, Z = audit(p, name, gname, a.outdir)
            c = collections.Counter(str(v) for v in T["verdict"]) if len(T) \
                else {}
            print(f"{name}: {len(T)} tracks: "
                  + ", ".join(f"{v} {n}" for v, n in sorted(
                      c.items(), key=lambda kv: -kv[1])))
            nz = int(np.sum(Z["out_of_field"])) if len(Z) else 0
            print(f"  {len(Z)} zeroth-order-shaped features, {nz} where "
                  "out-of-field zeroth orders land")
            print(f"  -> {os.path.join(a.outdir, f'tracks_{name}.fits')}, "
                  f"zeroth_suspects_{name}.fits, tracks_{name}.png")


if __name__ == "__main__":
    main()
