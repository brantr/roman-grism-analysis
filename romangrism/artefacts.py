"""Spurious sources and bright artefacts.

Two kinds of catalog source that are not astronomical objects:

  streak  sources strung along a straight line in the direct image. Long
          straight streaks (scattered light from a bright star outside the
          field, or a satellite trail) are deblended into chains of faint
          "sources" at regular intervals.
  halo    faint compact detections inside the halo of a saturated star:
          its PSF rings, spikes and scattered light.

Their grism "traces" are noise or the artefact's own dispersed light, and
lines found in them are not real. `flag_catalog` marks them.

In the grism images, `bright_features` finds very bright extended features
the forward model does not explain (a saturated star's diffraction pattern
and ghosts, often from a star outside the field) and `in_feature_zone`
tells whether a position is in the zone where their faint echoes and
braided patterns appear.
"""
import numpy as np

STREAK_MIN = 15          # sources on a line
STREAK_PX = 2.5          # within 2.5 px of it
STREAK_GAP = 400.0       # a streak is a run with gaps < 400 px
STREAK_EXCESS = 5.0      # x the number expected by chance
HALO_AREA = 5000         # saturated stars with segments >= 5000 px ...
HALO_RADII = 2.5         # ... flag faint compact detections within 2.5 x
HALO_FRAC = 1e-3         # their radius that are < 1e-3 x the star's flux
HALO_MAX_AREA = 150      # and have segments < 150 px


def read_flags(col):
    """The `artefact` column as plain strings, '' for real sources. Empty
    strings written to FITS come back masked (printing as '--'), which
    would otherwise read as a flag."""
    v = np.ma.filled(np.ma.asarray(col).astype(str), "")
    v = np.char.strip(v.astype(str))
    return np.where((v == "--") | (v == "None"), "", v)


def _streaks(x, y, max_lines=8):
    """Straight lines with many sources: [(indices, angle_deg, rho)]."""
    n = len(x)
    out = []
    if n < STREAK_MIN:
        return out
    alive = np.ones(n, bool)
    th = np.radians(np.arange(0, 180, 0.2))
    c, s = np.cos(th), np.sin(th)
    span = float(np.hypot(np.ptp(x), np.ptp(y))) or 1.0
    for _ in range(max_lines):
        idx = np.where(alive)[0]
        if len(idx) < STREAK_MIN:
            break
        rho = np.outer(x[idx], c) + np.outer(y[idx], s)
        best = (0, 0, 0.0)
        for a in range(len(th)):
            r = rho[:, a]
            lo = np.floor(r.min()) - 3
            h, e = np.histogram(r, bins=np.arange(lo, r.max() + 6, 3.0))
            j = int(np.argmax(h))
            if h[j] > best[0]:
                best = (int(h[j]), a, 0.5 * (e[j] + e[j + 1]))
        cnt, a, r0 = best
        # sources expected in a 3-px strip by chance
        expect = len(idx) * 3.0 / span
        if cnt < max(STREAK_MIN, STREAK_EXCESS * expect):
            break
        d = np.abs(rho[:, a] - r0)
        on = idx[d < STREAK_PX + 1.5]
        # refine the line (total least squares) and keep the longest run
        # of sources along it with gaps < STREAK_GAP
        P = np.c_[x[on], y[on]]
        m = P.mean(0)
        u = np.linalg.svd(P - m)[2][0]
        nrm = np.array([-u[1], u[0]])
        dd = np.abs((np.c_[x[idx], y[idx]] - m) @ nrm)
        on = idx[dd < STREAK_PX]
        tpos = (np.c_[x[on], y[on]] - m) @ u
        o = np.argsort(tpos)
        on, tpos = on[o], tpos[o]
        runs, start = [], 0
        for i in range(1, len(on) + 1):
            if i == len(on) or tpos[i] - tpos[i - 1] > STREAK_GAP:
                runs.append((start, i))
                start = i
        s0, s1 = max(runs, key=lambda r: r[1] - r[0])
        sel = on[s0:s1]
        alive[on] = False
        if len(sel) >= STREAK_MIN:
            ang = float(np.degrees(np.arctan2(u[1], u[0])) % 180)
            out.append((sel, ang, float(m @ nrm)))
    return out


def flag_catalog(t, point_like=None, refband=None):
    """Mark spurious sources. Returns (flags, notes): flags is an array of
    '' / 'streak' / 'halo'; notes describe each streak found."""
    x = np.asarray(t["x"], float)
    y = np.asarray(t["y"], float)
    area = np.asarray(t["area"], float)
    fcol = None
    for c in ([f"flux_{refband}"] if refband else []) + [
            c for c in t.colnames if c.startswith("flux_")]:
        if c in t.colnames:
            fcol = c
            break
    flux = np.nan_to_num(np.asarray(t[fcol], float)) if fcol else area
    flags = np.array([""] * len(t), dtype="U8")
    notes = []
    for sel, ang, rho in _streaks(x, y):
        # a real galaxy can sit on a streak: flag only faint, small ones
        faint = (area[sel] < HALO_MAX_AREA) & (
            flux[sel] < np.nanpercentile(flux, 90))
        flags[sel[faint]] = "streak"
        notes.append(f"streak at {ang:.1f} deg through "
                     f"({x[sel].mean():.0f}, {y[sel].mean():.0f}): "
                     f"{len(sel)} sources, {int(faint.sum())} flagged")
    if point_like is None:
        point_like = np.zeros(len(t), bool)
    nsat = (np.asarray(t["nsat"], float) if "nsat" in t.colnames
            else np.zeros(len(t)))
    big = np.where(point_like & (area >= HALO_AREA) & (nsat > 0))[0]
    for k in big:
        r = HALO_RADII * np.sqrt(area[k] / np.pi)
        d = np.hypot(x - x[k], y - y[k])
        m = ((d < r) & (d > 0) & (flux < HALO_FRAC * flux[k])
             & (area < HALO_MAX_AREA) & (flags == ""))
        flags[m] = "halo"
        if m.any():
            notes.append(f"halo of star {int(t['id'][k])}: {int(m.sum())} "
                         f"detections within {r:.0f} px flagged")
    return flags, notes


def bright_features(R, err, bad, thr=5.0, min_area=30000, min_wide=300):
    """Very bright extended features the model does not explain: a
    saturated star's diffraction pattern, ghosts and their echoes. The
    residual / error is averaged in 18 x 18 px boxes (on a 2x binned
    grid); connected regions above `thr` that cover >= `min_area` pixels
    and are >= `min_wide` px wide across the dispersion are features
    (under-modelled traces are long but narrow). Returns the mask (4x
    binned), the distance (px) to the nearest feature, and per feature its
    bounding box and symmetry axis (flux-weighted x)."""
    from scipy.ndimage import (distance_transform_edt, find_objects, label,
                               uniform_filter)
    z = np.where(bad | ~np.isfinite(R), 0.0,
                 R / np.where(err > 0, err, np.inf)).astype(np.float32)
    zs = uniform_filter(z[::2, ::2], 9) * 9
    lab, n = label(zs > thr)
    keep = np.zeros(zs.shape, bool)
    feats = []
    for i, sl in enumerate(find_objects(lab), start=1):
        if sl is None:
            continue
        reg = lab[sl] == i
        x0, x1 = 2 * sl[1].start, 2 * sl[1].stop
        if reg.sum() * 4 < min_area or x1 - x0 < min_wide:
            continue
        keep[sl] |= reg
        w = np.where(reg, zs[sl], 0).sum(0)
        xa = float((w * (np.arange(sl[1].start, sl[1].stop) * 2)).sum()
                   / w.sum())
        feats.append(dict(x0=x0, x1=x1, y0=2 * sl[0].start,
                          y1=2 * sl[0].stop, axis=xa))
    mask = keep[::2, ::2]
    dist = distance_transform_edt(~mask) * 4
    return dict(mask=mask, dist=dist, features=feats)


def feature_distance(feat, x, y):
    """Distance (px) from (x, y) to the nearest bright feature."""
    d = feat["dist"]
    return float(d[int(np.clip(y / 4, 0, d.shape[0] - 1)),
                   int(np.clip(x / 4, 0, d.shape[1] - 1))])


def on_feature_axis(feat, x, y, axis_px=200, axis_len=2500):
    """Within `axis_px` of a bright feature's symmetry axis and within
    `axis_len` rows of the feature along the dispersion (its braided
    pattern)."""
    return any(abs(x - f["axis"]) < axis_px
               and f["y0"] - axis_len < y < f["y1"] + axis_len
               for f in feat["features"])


def zeroth_suspects(R, err, bad, feat, dy0=-1384.0, nsig=8.0, M=None):
    """Compact residual features shaped like a zeroth-order image: 10-25
    rows long along the dispersion, <= 6 px wide, with a slow rise and a
    sharp end (rise >= 2 x fall). Those in the band of the detector where
    zeroth orders of sources outside the field can land (within |dy0| of
    the edge the zeroth order is offset towards) are flagged as suspected
    zeroth orders of out-of-field sources."""
    from astropy.table import Table
    from scipy.ndimage import uniform_filter, maximum_filter
    ny, nx = R.shape
    good = ~bad & np.isfinite(R) & (err > 0)
    z = np.where(good, R / np.where(good, err, 1.0), 0.0).astype(np.float32)
    zz = uniform_filter(z, (11, 3)) * np.sqrt(33)
    pk = (zz == maximum_filter(zz, (25, 7))) & (zz > nsig)
    rows = []
    for y, x in zip(*np.nonzero(pk)):
        # the cutouts below reach 30 rows and 8 columns from the peak; a
        # negative start would wrap round to the far edge of the detector
        if y < 30 or y > ny - 31 or x < 8 or x > nx - 9:
            continue
        if feat["dist"][min(y // 4, feat["dist"].shape[0] - 1),
                        min(x // 4, feat["dist"].shape[1] - 1)] < 20:
            continue                  # inside a bright feature
        col = np.where(bad[y - 30:y + 31, x - 2:x + 3], 0,
                       R[y - 30:y + 31, x - 2:x + 3]).sum(1)
        j = int(np.argmax(col))
        if col[j] <= 0:
            continue
        lo_, hi_ = j, j
        while lo_ > 0 and col[lo_ - 1] > 0.2 * col[j]:
            lo_ -= 1
        while hi_ < len(col) - 1 and col[hi_ + 1] > 0.2 * col[j]:
            hi_ += 1
        L = hi_ - lo_ + 1
        rise, fall = j - lo_, hi_ - j
        prof = np.where(bad[y - 3:y + 4, x - 8:x + 9], 0,
                        R[y - 3:y + 4, x - 8:x + 9]).sum(0)
        wid = (int((prof > 0.5 * prof.max()).sum())
               if prof.size and prof.max() > 0 else 99)
        if not (10 <= L <= 25 and wid <= 6
                and max(rise, fall) >= 2 * max(min(rise, fall), 1)):
            continue
        # isolated: not a bump on a trace (the residual 6-20 rows beyond
        # both ends is < 15 % of the peak, and the model there is fainter
        # than the feature)
        out_ = np.r_[col[max(lo_ - 20, 0):max(lo_ - 6, 0)],
                     col[hi_ + 6:hi_ + 21]]
        if len(out_) and np.median(np.abs(out_)) > 0.15 * col[j]:
            continue
        if M is not None:
            mcol = M[y - 30:y + 31, x - 2:x + 3].sum(1)
            if np.nanmax(mcol[lo_:hi_ + 1]) > col[j]:
                continue
        rows.append(dict(x=float(x), y=float(y - 30 + j), length=int(L),
                         width=wid, snr=float(zz[y, x]),
                         rise=int(rise), fall=int(fall)))
    Z = Table(rows=rows) if rows else Table(
        names=("x", "y", "length", "width", "snr", "rise", "fall"))
    # zeroth-order offset (dy0 < 0: the zeroth order lies below its
    # source): features within |dy0| of the top edge may come from sources
    # above the field
    if len(Z):
        Z["out_of_field"] = (Z["y"] > ny + dy0) if dy0 < 0 else (Z["y"] < dy0)
        Z["note"] = ["suspected zeroth order of a source "
                     + ("above" if dy0 < 0 else "below") + " the field"
                     if o else "zeroth-order shape; no source predicted"
                     for o in Z["out_of_field"]]
    return Z


def parent_covered(p, x, y, outdir, zeroth=None, dy0=-1384.0):
    """For zeroth-order-like features at grism pixels (x, y): whether the
    position of the source that would put its zeroth order there is
    covered by direct imaging (issue #15). Such a source is in the
    catalogue (in the padded reference frame) and its zeroth order is
    modelled, so a residual there is not from an uncatalogued source
    outside the field. Returns all False when the coverage map is not
    available."""
    import asdf
    from . import frames as fr
    from .trace import eval_poly
    x, y = np.asarray(x, float), np.asarray(y, float)
    try:
        own, ctx, _ = fr.load_coverage(outdir, p["group"], p["ref"])
        ref = fr.load_direct(outdir, p["group"], p["ref"])
    except (OSError, KeyError):
        return np.zeros(len(x), bool)
    # the parent's grism position: invert x_z = x_s + dx(x_s, y_s) by a
    # fixed-point iteration from the constant offset
    if zeroth is not None:
        xs, ys = x.copy(), y - dy0
        for _ in range(3):
            xs = x - eval_poly(zeroth["dx"], xs, ys)
            ys = y - eval_poly(zeroth["dy"], xs, ys)
    else:
        xs, ys = x, y - dy0
    with asdf.open(p["grism"]["path"], lazy_load=True) as af:
        gw = af.tree["roman"]["meta"]["wcs"]
        xr, yr = fr.map_positions(xs, ys, gw, ref.wcs)
    return fr.coverage_label(own, ctx, xr, yr) != "none"


def mark_covered_parents(Zs, p, outdir, zeroth=None, dy0=-1384.0):
    """Clear `out_of_field` for suspects whose parent position is covered
    by direct imaging (see parent_covered); notes say why."""
    if not len(Zs) or "out_of_field" not in Zs.colnames:
        return Zs
    cov = parent_covered(p, Zs["x"], Zs["y"], outdir, zeroth, dy0)
    hit = np.asarray(Zs["out_of_field"], bool) & cov
    if hit.any():
        Zs["out_of_field"] = np.asarray(Zs["out_of_field"], bool) & ~cov
        Zs["note"] = [("zeroth-order shape; parent position covered by "
                       "direct imaging" if h else n)
                      for h, n in zip(hit, Zs["note"])]
    return Zs

