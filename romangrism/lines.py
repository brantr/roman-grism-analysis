"""Emission-line candidate search on extracted 1D spectra.

Continuum: running median of the spectrum (default 41 rows, ~450 A).
Lines: Gaussian matched filter on (flux - continuum) with a width set by
the source's extent along the dispersion direction (an extended source's
line is as wide as its image along y), S/N from the per-row errors.
Candidates found in two exposures at the same wavelength are kept as
confirmed; candidates at the position of another source's zeroth order
are flagged.
"""
import numpy as np
from .util import load_json, nan_ok
from scipy.ndimage import median_filter

# vacuum rest wavelengths (Angstrom)
LINES = {
    "Lya": 1215.67, "[OII]": 3728.5, "Hb": 4862.7, "[OIII]4959": 4960.3,
    "[OIII]": 5008.2, "Ha": 6564.6, "[SII]": 6725.0, "[SIII]9069": 9071.1,
    "[SIII]9531": 9533.2, "HeI10830": 10833.3, "Pab": 12821.6,
}
# line pairs commonly seen together, (stronger first)
PAIRS = [("Ha", "[OIII]"), ("[OIII]", "Hb"), ("[OIII]", "[OII]"),
         ("Ha", "[SII]"), ("Ha", "Hb"), ("[SIII]9531", "Ha"),
         ("[SIII]9069", "Ha"), ("Ha", "[OII]")]


def continuum(flux, width=41):
    f = np.where(np.isfinite(flux), flux, np.nan)
    ok = np.isfinite(f)
    if ok.sum() < width:
        return np.full_like(f, np.nan)
    fi = np.interp(np.arange(len(f)), np.where(ok)[0], f[ok])
    c = median_filter(fi, size=width, mode="nearest")
    c[~ok] = np.nan
    return c


def matched_filter(flux, err, cont, sigma_rows):
    """Returns line flux estimate (sum over profile) and S/N per row; NaN
    where good pixels cover less than half of the profile (at a gap the
    filter would otherwise measure the gap's edge as a line)."""
    r = flux - cont
    good = np.isfinite(err) & (err > 0) & np.isfinite(r)
    w = 1.0 / np.where(good, err, np.inf) ** 2
    r = np.where(good, r, 0.0)
    h = int(np.ceil(3 * sigma_rows))
    x = np.arange(-h, h + 1)
    k = np.exp(-0.5 * (x / sigma_rows) ** 2)
    k /= k.sum()
    num = np.convolve(r * w, k[::-1], mode="same")
    den = np.convolve(w, (k ** 2)[::-1], mode="same")
    use = (den > 0) & (np.convolve(good, (k ** 2)[::-1], mode="same")
                       >= 0.5 * np.sum(k ** 2))
    amp = np.where(use, num / np.maximum(den, 1e-30), np.nan)
    snr = np.where(use, num / np.sqrt(np.maximum(den, 1e-30)), np.nan)
    return amp, snr


def find_lines(wave, flux, err, sigma_rows=1.5, nsig=5.0, edge_A=150.0,
               lam_range=(10000.0, 19300.0), min_sep_rows=6,
               side=None, side_err=None, broad_factor=4.0, contam=None,
               empirical=True, mfresid=None, rows=None):
    """Line candidates. With `rows`, the same quantities are evaluated at
    those rows instead, whatever their S/N (a line found in the stack,
    measured in one exposure). If sideband spectra are given, each candidate also
    gets the sideband S/N at its position (`side_snr`) and the ratio of
    sideband to line amplitude; `broad` marks features more significant
    with a kernel `broad_factor` x wider (not line-like).

    With `empirical`, the S/N is divided by the spectrum's own robust
    matched-filter scatter when that exceeds 1 (`noise_scale`): a spectrum
    whose residuals (continuum mismatch, neighbours' light, detector
    structure) fluctuate more than its error array says cannot claim a
    high S/N from one of those fluctuations. `snr_formal` keeps the
    error-array value.

    mfresid (median-filter mode): the running median's residual of the
    forward model, extracted like the data; `mf_residual_ratio` is its
    matched-filter amplitude near the candidate over the line's."""
    cont = continuum(flux)
    amp, snr = matched_filter(flux, err, cont, sigma_rows)
    scale = 1.0
    if empirical:
        scale = noise_scale(snr, wave, lam_range, edge_A)
        snr = snr / scale
    _, snr_b = matched_filter(flux, err, cont, broad_factor * sigma_rows)
    if side is not None:
        cs = continuum(side)
        samp, ssnr = matched_filter(side, side_err, cs, sigma_rows)
    if contam is not None:
        # features in the subtracted contamination (edges of bright
        # neighbours' traces, zeroth orders): same filter, no noise weighting
        cc = continuum(contam)
        camp, _ = matched_filter(contam, np.ones_like(contam), cc,
                                 sigma_rows)
        # a sharp step (trace edge) shows up as a large local gradient
        cgrad = np.abs(np.gradient(np.nan_to_num(contam)))
    if mfresid is not None:
        mr = np.nan_to_num(np.asarray(mfresid, float))
        mamp, _ = matched_filter(mr, np.ones_like(mr), continuum(mr),
                                 sigma_rows)
        mamp = np.nan_to_num(mamp)
    ok = (np.isfinite(snr) & np.isfinite(wave)
          & (wave > lam_range[0] + edge_A) & (wave < lam_range[1] - edge_A))
    s = np.where(ok, snr, -np.inf)
    out = []
    for j in (np.argsort(-s) if rows is None else rows):
        if rows is not None and not np.isfinite(s[j]):
            continue
        if rows is None and s[j] < nsig:
            break
        if rows is None and any(abs(j - o["row"]) < min_sep_rows
                                for o in out):
            continue
        # a peak, not the wing of a stronger line beyond min_sep_rows
        # (its centroid would also be extrapolated far off)
        if rows is None and ((j > 0 and s[j - 1] > s[j]) or (
                j < len(s) - 1 and s[j + 1] > s[j])):
            continue
        # sub-row centroid from the S/N peak
        if rows is None and 0 < j < len(s) - 1 and np.isfinite(
                s[j - 1]) and np.isfinite(s[j + 1]):
            d = s[j - 1] - 2 * s[j] + s[j + 1]
            dj = 0.5 * (s[j - 1] - s[j + 1]) / d if d != 0 else 0.0
        else:
            dj = 0.0
        lam = float(np.interp(j + dj, np.arange(len(wave)), wave))
        if not np.isfinite(lam):          # neighbour row without a wavelength
            lam = float(wave[j])
        d = dict(row=int(j), wave=lam, snr=float(s[j]), amp=float(amp[j]),
                 cont=float(cont[j]), snr_broad=float(snr_b[j] / scale),
                 broad=bool(snr_b[j] / scale > BROAD_RATIO * s[j]),
                 snr_formal=float(s[j] * scale), noise_scale=float(scale))
        if contam is not None:
            lo_, hi_ = max(j - 4, 0), min(j + 5, len(contam))
            ca = np.nanmax(np.abs(camp[lo_:hi_])) if np.isfinite(
                camp[lo_:hi_]).any() else 0.0
            # a neighbour's trace edge (its sharp blue/red cutoff) leaves a
            # residual ~ (trace offset) x (contamination gradient) wherever
            # the edge is within a line width plus a few rows: allow the
            # model a 2-row offset
            hw = int(np.ceil(2 * sigma_rows)) + 4
            lg, hg = max(j - hw, 0), min(j + hw + 1, len(contam))
            cg = max(np.nanmax(cgrad[lo_:hi_]) * 2 * sigma_rows,
                     np.nanmax(cgrad[lg:hg]) * EDGE_SHIFT_ROWS)
            # a neighbour's trace switching on/off near the line: the
            # contamination steps from ~0 to a plateau; models rarely get
            # a trace end right, so the line must dwarf the step
            hw2 = int(np.ceil(2 * sigma_rows)) + 6
            a_ = np.nan_to_num(contam[max(j - hw2, 0):j + 1])
            b_ = np.nan_to_num(contam[j:j + hw2 + 1])
            ce = 0.0
            if len(a_) and len(b_):
                hi, lo = max(a_.max(), b_.max()), (
                    a_.min() if a_.max() < b_.max() else b_.min())
                if hi > 0 and lo < 0.25 * hi:
                    ce = 2.0 * (hi - lo)
            d["contam_feature_ratio"] = (float(max(ca, cg, ce) / amp[j])
                                         if amp[j] > 0 else np.inf)
        if mfresid is not None:
            lo_, hi_ = max(j - 4, 0), min(j + 5, len(mamp))
            d["mf_residual_ratio"] = (float(np.max(mamp[lo_:hi_]) / amp[j])
                                      if amp[j] > 0 else np.inf)
        if side is not None:
            d["side_snr"] = float(ssnr[j]) if np.isfinite(ssnr[j]) else 0.0
            d["side_ratio"] = (float(samp[j] / amp[j])
                               if np.isfinite(samp[j]) and amp[j] > 0
                               else 0.0)
        out.append(d)
    # a narrow peak on the flank of a stronger broad feature is part of it
    for d in out:
        if d["broad"]:
            continue
        for b in out:
            if b["broad"] and b["snr_broad"] > d["snr"] and abs(
                    b["row"] - d["row"]) <= (
                    min_sep_rows + 3 * broad_factor * sigma_rows / 2):
                d["broad"] = True
                d["near_broad"] = True
                break
    return out


EDGE_SHIFT_ROWS = 2.0   # trace-position error allowed for neighbours' edges
BROAD_RATIO = 1.2       # broad: S/N with a 4x wider kernel > 1.2 x S/N


def noise_scale(snr, wave, lam_range, edge_A=150.0):
    """Robust width (1.4826 x MAD) of a spectrum's matched-filter S/N over
    the searched rows, floored at 1. Real lines occupy a few rows and
    barely move the median absolute deviation."""
    ok = (np.isfinite(snr) & np.isfinite(wave)
          & (wave > lam_range[0] + edge_A) & (wave < lam_range[1] - edge_A))
    if ok.sum() < 30:
        return 1.0
    v = snr[ok]
    w = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    return max(1.0, w) if np.isfinite(w) else 1.0


def source_sigma_rows(t, i, floor=1.3):
    """Line width along the dispersion ~ the source's rms extent in y."""
    h = float(t["bbox_ymax"][i] - t["bbox_ymin"][i] + 1)
    fw = float(t["fwhm"][i]) if np.isfinite(t["fwhm"][i]) else 2.0
    return max(floor, min(0.5 * fw / 1.18, h / 4.0))


def pair_redshifts(waves, tol=0.004):
    """For a list of observed line wavelengths, all pair identifications
    from PAIRS whose wavelength ratio matches within `tol` (fractional).
    Returns list of (z, line1, line2, w1, w2, ratio_obs/ratio_rest - 1)."""
    out = []
    for a in range(len(waves)):
        for b in range(len(waves)):
            if a == b:
                continue
            for l1, l2 in PAIRS:
                r_rest = LINES[l1] / LINES[l2]
                r_obs = waves[a] / waves[b]
                d = r_obs / r_rest - 1
                if abs(d) < tol:
                    z = 0.5 * (waves[a] / LINES[l1] + waves[b] / LINES[l2]) - 1
                    out.append((z, l1, l2, waves[a], waves[b], d))
    return out


def structure_map(resid, err, bad, box=31):
    """Local robust residual scatter relative to the expected noise, from
    the forward-model residual. Values >> 1 mark unmodelled structure
    (dispersed diffraction spikes, halos, bright-source residuals)."""
    from scipy.ndimage import median_filter, uniform_filter
    z = np.where(bad | ~np.isfinite(resid) | ~np.isfinite(err) | (err <= 0),
                 0.0, resid / np.where(err > 0, err, 1.0))
    a = np.abs(z)
    # median of |z| (robust) at reduced resolution, then expand
    s = 4
    small = median_filter(a[::s, ::s], size=max(box // s, 3))
    from scipy.ndimage import zoom
    big = zoom(small, s, order=1)[:resid.shape[0], :resid.shape[1]]
    _ = uniform_filter
    return big / 0.6745          # ~1 for pure Gaussian noise


def trace_xy(t, i, geo, rprime, xshift=0.0):
    """Detector (x, y) of row offset(s) r' on source i's trace (geo: the
    exposure's geometry.Geometry)."""
    xs, ys = float(t["x"][i]), float(t["y"][i])
    rp = np.asarray(rprime, float)
    y = ys + geo.lo[i] + rp
    x = xs + geo.xoff(i, rp) + xshift
    return x, y


# ---------------------------------------------------------------- driver
def search_exposure(p, name, outdir="outputs", nsig=5.0, nsig_shared=4.0,
                    suffix="", forced=None):
    """Line candidates in one exposure, with all rejection diagnostics.
    suffix "" uses the forward-model spectra; "_mf" the median-filter ones
    (and the median-filter residual for the structure map). forced:
    {source ID: [wavelength, ...]} of lines found in the group's stack
    (`search_stack`), measured here too whatever their S/N (`forced`)."""
    import os

    from astropy.io import fits
    from astropy.table import Table

    from . import io as rio
    A = fits.getdata(os.path.join(outdir, f"spec1d_{name}{suffix}.fits"))
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    # search only inside the adopted bandpass edges (the trace ends are
    # sharp cutoffs that imperfect models turn into line-like residuals)
    cal = load_json(os.path.join(outdir, f"calib_{name}.json"))
    lam_range = (float(cal["adopted"]["lam_blue_edge_A"]),
                 float(cal["adopted"]["lam_red_edge_predicted_A"]))
    from .geometry import load as load_geometry
    mdl = load_geometry(outdir, name, t)
    g = rio.load(p["grism"]["path"])
    # fitted zeroth orders / V patterns subtracted, their masked pixels bad
    from . import features as ft
    feat_img, feat_mask = ft.apply(g, outdir, name)
    Ldiff = None
    mp = os.path.join(outdir, f"mask_{name}.fits")
    if os.path.exists(mp):
        with fits.open(mp) as h_:
            if "DIFFUSE" in h_:
                Ldiff = np.asarray(h_["DIFFUSE"].data, np.float32)
    if suffix == "_mf":
        R = (np.nan_to_num(g.data) - fits.getdata(os.path.join(
            outdir, f"mfcont_{name}.fits"))).astype(np.float32)
    else:
        R = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                         "RESIDUAL")
        if feat_img is not None:
            R = (R - feat_img).astype(np.float32)
    bad = g.bad | ~np.isfinite(g.data)
    S = structure_map(R, g.err, bad)
    Rm = np.where(bad | ~np.isfinite(R), 0.0, R).astype(np.float32)
    sp = os.path.join(outdir, f"segm_{p.get('group', '')}.fits")
    frag = find_fragments(t, A, segm=fits.getdata(sp)
                          if os.path.exists(sp) else None)
    id_row = {int(v): i for i, v in enumerate(t["id"])}
    # artefacts: spurious catalog sources, very bright unexplained features
    # (a saturated star's pattern) and suspected zeroth orders of sources
    # outside the field
    from . import artefacts as af
    if "artefact" in t.colnames:
        art = {int(i): f for i, f in zip(t["id"],
                                          af.read_flags(t["artefact"]))}
    else:
        art = {}
        cp = os.path.join(outdir, f"catalog_{p.get('group', '')}.fits")
        if os.path.exists(cp):
            from .trace import point_like
            cat = Table.read(cp)
            fl, _ = af.flag_catalog(cat, point_like(cat),
                                    cat.meta.get("REFBAND"))
            art = {int(i): str(f) for i, f in zip(cat["id"], fl)}
    feat = af.bright_features(R, g.err, bad)
    zf = os.path.join(outdir, f"zeroth_{name}.json")
    dy0 = (float(load_json(zf)["dy"]["coef"][0]) if os.path.exists(zf)
           else -1384.0)
    Mfm = (fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                        "MODEL") if suffix != "_mf" else None)
    Zs = af.zeroth_suspects(R, g.err, bad, feat, dy0, M=Mfm)
    Zs = af.mark_covered_parents(
        Zs, p, outdir, load_json(zf) if os.path.exists(zf) else None, dy0)
    if len(Zs):
        Zs = Zs[np.asarray(Zs["out_of_field"], bool)]
    zxy = (np.c_[Zs["x"], Zs["y"]] if len(Zs) else np.zeros((0, 2)))
    # predicted zeroth orders of catalog sources (where the forward model
    # puts them; the real zeroth order is a short spectrum ending there,
    # with a compact knot ~30 rows below)
    zx0 = zy0 = zc0 = np.zeros(0)
    if os.path.exists(zf) and "fm_counts_total" in t.colnames:
        from .trace import eval_poly
        zj = load_json(zf)
        xs_, ys_ = np.asarray(t["x"], float), np.asarray(t["y"], float)
        zx0 = xs_ + eval_poly(zj["dx"], xs_, ys_)
        zy0 = ys_ + eval_poly(zj["dy"], xs_, ys_)
        zc0 = float(zj.get("frac", 0.0)) * np.nan_to_num(
            np.asarray(t["fm_counts_total"], float))
        sel = zc0 >= ZEROTH_MIN_COUNTS
        zx0, zy0, zc0, zid0 = zx0[sel], zy0[sel], zc0[sel], np.asarray(
            t["id"], int)[sel]
    ny_det = g.data.shape[0]
    res = []
    for k in range(len(A)):
        sg = source_sigma_rows(t, k)
        wk = trace_halfwidth(t, k)
        kw = dict(sigma_rows=sg, side=A["SIDEBAND"][k],
                  side_err=A["SIDEBAND_ERR"][k], contam=A["CONTAM"][k],
                  lam_range=lam_range, edge_A=200.0,
                  mfresid=(A["MFRESID"][k] if "MFRESID" in A.dtype.names
                           else None))
        cs = find_lines(A["WAVE"][k], A["COUNTS"][k], A["COUNTS_ERR"][k],
                        nsig=nsig_shared, **kw)
        # lines found in the group's stack: measured here at their
        # wavelength, whatever their S/N in this exposure
        fw = (forced or {}).get(int(A["ID"][k]), [])
        wv = np.asarray(A["WAVE"][k], float)
        if fw and np.isfinite(wv).any():
            at = {int(np.nanargmin(np.abs(wv - w))): w for w in fw}
            cs += [dict(c, forced=True, stack_wave=at[c["row"]])
                   for c in find_lines(wv, A["COUNTS"][k],
                                       A["COUNTS_ERR"][k], rows=list(at),
                                       **kw)]
        for c in cs:
            x, y = trace_xy(t, k, mdl, c["row"] - 20,
                            float(t["fm_xshift"][k]))
            xi, yi = int(round(float(x))), int(round(float(y)))
            c["struct"] = (float(S[yi, xi]) if (0 <= xi < S.shape[1]
                                                and 0 <= yi < S.shape[0])
                           else np.inf)
            c.update(k=k, contam=float(A["CONTAM"][k][c["row"]]),
                     model=float(A["MODEL"][k][c["row"]]), sig=sg,
                     xdet=float(x), ydet=float(y))
            c.update(profile_test(Rm, bad, float(x), float(y), sg, wk,
                                  err=g.err, diffuse=Ldiff))
            c["coverage"] = line_coverage(A["COVERAGE"][k], c["row"], sg)
            c["halfwidth"] = wk
            if c.get("forced"):
                # the residual around the line, inverse-variance weighted,
                # for `confirm_stack` to measure the shape tests on the
                # stack of the exposures (`profile_test`'s window)
                hy = int(np.ceil(4 * sg)) + 10
                hx = 3 * int(np.ceil(wk)) + 2
                ys_, xs_ = np.arange(yi - hy, yi + hy + 1), np.arange(
                    xi - hx, xi + hx + 1)
                iy = (ys_ >= 0) & (ys_ < ny_det)
                ix = (xs_ >= 0) & (xs_ < Rm.shape[1])
                w_, r_, d_ = (np.zeros((len(ys_), len(xs_)), np.float32)
                              for _ in range(3))
                sub = np.ix_(ys_[iy], xs_[ix])
                with nan_ok():
                    w_[np.ix_(iy, ix)] = np.where(
                        bad[sub] | ~(g.err[sub] > 0), 0.0,
                        1.0 / g.err[sub] ** 2)
                r_[np.ix_(iy, ix)] = Rm[sub] * w_[np.ix_(iy, ix)]
                if Ldiff is not None:
                    d_[np.ix_(iy, ix)] = Ldiff[sub] * w_[np.ix_(iy, ix)]
                c["patch"] = (r_, w_, d_ if Ldiff is not None else None)
            c["artefact"] = art.get(int(A["ID"][k]), "")
            c["feature_dist"] = af.feature_distance(feat, float(x), float(y))
            c["feature_axis"] = af.on_feature_axis(feat, float(x), float(y))
            dzy = (zxy[:, 1] - y) if len(zxy) else np.zeros(0)
            near_s = bool(len(zxy) and ((np.abs(zxy[:, 0] - x) < 4)
                                        & (dzy > -ZEROTH_BELOW[1])
                                        & (dzy < ZEROTH_BELOW[0])).any())
            mz = ((np.abs(zx0 - x) < max(4.0, wk)) & (zy0 - y > -ZEROTH_BELOW[1])
                  & (zy0 - y < ZEROTH_BELOW[0])) if len(zx0) else []
            c["near_zeroth"] = near_s or bool(np.any(mz))
            c["zeroth_of"] = (int(zid0[np.where(mz)[0][np.argmax(
                zc0[mz])]]) if np.any(mz) else 0)
            c["zeroth_zone"] = bool(y > ny_det + dy0 if dy0 < 0
                                    else y < dy0)
            c["src_h"] = float(t["bbox_ymax"][k] - t["bbox_ymin"][k] + 1)
            c["fragment_of"] = frag.get(k, 0)
            if c["fragment_of"]:
                # a piece of a larger object keeps a line only where the
                # line is clearly on its own trace, not the parent's
                kp = id_row.get(c["fragment_of"])
                fx = c.get("feat_x", np.nan)
                if kp is not None and np.isfinite(fx):
                    xp, _ = trace_xy(t, kp, mdl,
                                     float(y) - float(t["y"][kp])
                                     - _lo(t, kp, mdl),
                                     float(t["fm_xshift"][kp]))
                    d_own, d_par = abs(fx - float(x)), abs(fx - float(xp))
                    c["parent_dx"] = float(d_par)
                    if d_own <= max(SHARED_OWN_PX, 0.4 * wk) and \
                            d_par - d_own >= SHARED_MARGIN_PX:
                        c["in_parent"] = c["fragment_of"]
                        c["fragment_of"] = 0
            res.append(c)
    # candidates are found down to S/N 4 for the shared-position test only
    flag_shared(res, ids=A["ID"])
    res = [r for r in res if r["snr"] >= nsig or r.get("forced")]
    return res, A, t


def _lo(t, i, geo):
    """Row offset of the trace's r' = 0 from the source row."""
    return float(geo.lo[i])


def trace_halfwidth(t, i):
    """Half-width (pixels, across the dispersion) of source i's trace: half
    its segment's extent in x, at least 2 pixels."""
    w = 0.5 * float(t["bbox_xmax"][i] - t["bbox_xmin"][i] + 1)
    return float(min(max(w, 2.0), 15.0))


def profile_test(Rm, bad, x, y, sigma_rows, w, err=None, diffuse=None):
    """Where the line light sits across the dispersion.

    The forward-model residual (bad pixels zeroed) is summed over the
    line's rows (+-1.5 sigma along the dispersion) and the resulting
    cross-dispersion profile split into the source's own window
    (|dx| <= w about its trace) and the two windows of the same width on
    either side. Line emission from the source is centred in its own
    window; a fluctuation of the blank sky or light from a neighbour's
    trace is not. Returns own_frac (own-window flux / (own + brighter
    side window); >= 2/3 means the own window holds at least twice the
    line light of either side), line_offset (flux-weighted
    centroid in units of w) and masked_frac (bad-pixel fraction of the
    own window)."""
    ny, nx = Rm.shape
    h = max(2, int(np.ceil(1.5 * sigma_rows)))
    wi = int(np.ceil(w))
    yi, xi = int(round(y)), int(round(x))
    y0, y1 = max(yi - h, 0), min(yi + h + 1, ny)
    x0, x1 = xi - 3 * wi - 1, xi + 3 * wi + 2
    out = dict(own_frac=np.nan, line_offset=np.nan, masked_frac=1.0)
    if y1 <= y0 or x1 <= 0 or x0 >= nx:
        return out
    cols = np.arange(x0, x1)
    inside = (cols >= 0) & (cols < nx)
    prof = np.zeros(len(cols))
    nbad = np.zeros(len(cols))
    prof[inside] = Rm[y0:y1, cols[inside]].sum(0)
    nbad[inside] = bad[y0:y1, cols[inside]].sum(0)
    nbad[~inside] = y1 - y0
    dx = cols - x
    own = np.abs(dx) <= w
    left = (dx < -w) & (dx >= -3 * w)
    right = (dx > w) & (dx <= 3 * w)
    f_own = prof[own].sum()
    # side windows scaled to the own window's width
    f_l = prof[left].sum() * own.sum() / max(left.sum(), 1)
    f_r = prof[right].sum() * own.sum() / max(right.sum(), 1)
    side = max(f_l, f_r, 0.0)
    out["own_frac"] = (float(f_own / (f_own + side)) if f_own > 0
                       else 0.0)
    pos = np.clip(prof, 0, None) * (np.abs(dx) <= 2 * w)
    out["line_offset"] = (float((pos * dx).sum() / pos.sum() / w)
                          if pos.sum() > 0 else np.nan)
    out["masked_frac"] = float(nbad[own].sum() / (own.sum() * (y1 - y0)))
    # the feature's own position across the dispersion (detector x),
    # independent of which trace it is measured on: centroid of the
    # positive light within 3 px of the brightest column near the trace
    near = np.abs(dx) <= w + 2
    if near.any() and np.isfinite(prof[near]).any():
        jc = np.where(near)[0][int(np.argmax(prof[near]))]
        sel = np.abs(cols - cols[jc]) <= 3
        pp = np.clip(prof[sel], 0, None)
        out["feat_x"] = (float((pp * cols[sel]).sum() / pp.sum())
                         if pp.sum() > 0 else float(cols[jc]))
    # extent along the dispersion: the line image has the source's own
    # size; a zeroth order (compact but spread ~15 rows by the prism) or a
    # trace edge is much longer. rms (rows) of the light in the own window
    # above 20 % of its peak, within +-(4 sigma + 10) rows
    hy = int(np.ceil(4 * sigma_rows)) + 10
    ya2, yb2 = max(yi - hy, 0), min(yi + hy + 1, ny)
    xo0, xo1 = max(int(np.floor(x - w)), 0), min(int(np.ceil(x + w)) + 1, nx)
    if yb2 > ya2 and xo1 > xo0:
        py_ = Rm[ya2:yb2, xo0:xo1].sum(1).astype(float)
        if py_.max() > 0:
            jp = int(np.argmax(py_))
            # contiguous run around the peak above 20 % of it
            lo_, hi_ = jp, jp
            while lo_ > 0 and py_[lo_ - 1] > 0.2 * py_[jp]:
                lo_ -= 1
            while hi_ < len(py_) - 1 and py_[hi_ + 1] > 0.2 * py_[jp]:
                hi_ += 1
            seg = py_[lo_:hi_ + 1]
            yy = np.arange(lo_, hi_ + 1)
            mu = float((seg * yy).sum() / seg.sum())
            out["extent_rows"] = float(np.sqrt((seg * (yy - mu) ** 2).sum()
                                               / seg.sum()))
            out["extent_len"] = int(hi_ - lo_ + 1)
            # diffuse light (subtracted) changing along the trace near the
            # line: its subtraction is only as good as a ~50 px smooth
            # model, so a line must dwarf the change. Range of the diffuse
            # light summed over the source's window, over the same rows,
            # against the line's peak (same units)
            if diffuse is not None:
                dcol = diffuse[ya2:yb2, xo0:xo1].sum(1)
                out["diffuse_ratio"] = float(np.ptp(dcol) / py_[jp])
            # asymmetry of the run about its peak: a line image is roughly
            # symmetric; a zeroth order (slow rise, sharp cut-off) or a
            # trace edge is not
            out["asym"] = (float(abs((jp - lo_) - (hi_ - jp)) / (hi_ - lo_))
                           if hi_ > lo_ else 0.0)
    # a crossing trace: the light joined to the line (smoothed, > 2.5
    # sigma) reaching far across the dispersion (cross_ext, in own-window
    # widths) along a tilted axis (tilt, degrees from the dispersion); a
    # line has its source's size, and a tilted galaxy's stays in its window
    if err is not None and yb2 > ya2:
        from scipy import ndimage as nd
        xa2, xb2 = max(x0, 0), min(x1, nx)
        sub = nd.gaussian_filter(Rm[ya2:yb2, xa2:xb2].astype(float), 1.0)
        e2 = err[ya2:yb2, xa2:xb2].astype(float) ** 2
        e2 = np.where(bad[ya2:yb2, xa2:xb2] | ~np.isfinite(e2), 0.0, e2)
        lab, _ = nd.label(sub > 2.5 * np.sqrt(nd.gaussian_filter(e2, 1.0))
                          / (2 * np.sqrt(np.pi)))
        ids = set(lab[max(yi - h - ya2, 0):yi + h + 1 - ya2,
                      max(xi - 2 - xa2, 0):xi + 3 - xa2].ravel()) - {0}
        if ids:
            yy, xx = np.nonzero(np.isin(lab, list(ids)))
            wt = sub[yy, xx]
            dx_, dy_ = xx - np.average(xx, weights=wt), yy - np.average(
                yy, weights=wt)
            out["cross_ext"] = float((np.ptp(xx) + 1) / (2 * w + 1))
            out["tilt"] = float(np.degrees(0.5 * np.arctan2(
                2 * np.average(dx_ * dy_, weights=wt),
                np.average(dy_ ** 2 - dx_ ** 2, weights=wt))))
    # sharpness: the brightest pixel near the line over the mean of its
    # four neighbours. The PSF spreads a real line over several pixels
    # (ratio ~1.5-3); an unflagged hot pixel or a cosmic ray is a single
    # pixel (ratio >> 3)
    ya, yb = max(yi - 2, 1), min(yi + 3, ny - 1)
    xa, xb = max(int(np.floor(x - w)), 1), min(int(np.ceil(x + w)) + 1,
                                                nx - 1)
    if yb > ya and xb > xa:
        sub = Rm[ya:yb, xa:xb]
        py, px = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = py + ya, px + xa
        nb = [Rm[py - 1, px], Rm[py + 1, px], Rm[py, px - 1], Rm[py, px + 1]]
        okn = [v for v, b in zip(nb, [bad[py - 1, px], bad[py + 1, px],
                                       bad[py, px - 1], bad[py, px + 1]])
               if not b]
        pk = float(Rm[py, px])
        # masked pixels within 2 px of the peak: hot pixels' halos extend
        # beyond the flagged pixels
        touch = bool(bad[max(py - 1, 0):py + 2, max(px - 1, 0):px + 2].any())
        out["bad_near_peak"] = (int(bad[max(py - 2, 0):py + 3,
                                        max(px - 2, 0):px + 3].sum())
                                if touch else 0)
        mn = max(float(np.mean(okn)) if okn else 0.0, 0.0)
        e = (float(err[py, px]) if err is not None
             and np.isfinite(err[py, px]) and err[py, px] > 0 else np.inf)
        # only a pixel significant on its own (> 6 sigma) can be judged
        out["sharpness"] = ((pk / mn if mn > 0 else np.inf)
                            if pk > SPIKE_PIX_SNR * e else 0.0)
    return out


def line_coverage(cov, row, sigma_rows):
    """Smallest good-pixel coverage of the source profile over the line's
    rows (+-1.5 sigma): 0 = fully masked, 1 = no bad pixels."""
    h = max(2, int(np.ceil(1.5 * sigma_rows)))
    v = np.asarray(cov[max(row - h, 0):row + h + 1], float)
    v = v[np.isfinite(v)]
    return float(v.min()) if len(v) else 0.0


def find_fragments(t, A, segm=None, dom=0.5):
    """Sources that are pieces of a larger object whose trace cannot be
    told apart from that object's: {spectrum row k: parent id}.

    A source is a piece of a neighbour when its segment touches the
    neighbour's (segmentation map in the catalog frame; without it,
    bounding boxes within 1 px) and the neighbour is brighter. The piece
    is a fragment, and its lines are not attributed to it, when its trace
    overlaps the neighbour's across the dispersion (|dx| < the sum of the
    trace half-widths) or its own model light is less than `dom` of the
    model light in its extraction window (median along the trace)."""
    out = {}
    n = len(t)
    if n == 0:
        return out
    ids = np.asarray(t["id"], int)
    rb = None
    for c in t.colnames:
        if c.startswith("flux_") and c[5:] == t.meta.get("REFBAND"):
            rb = c
    if rb is None:
        rb = next((c for c in t.colnames if c.startswith("flux_")), None)
    fl = (np.nan_to_num(np.asarray(t[rb], float)) if rb
          else np.asarray(t["area"], float))
    row_of = {int(v): i for i, v in enumerate(ids)}
    neigh = touching_segments(t, segm)
    xg = np.asarray(t["x"], float)
    w = np.array([trace_halfwidth(t, i) for i in range(n)])
    id2k = {int(v): k for k, v in enumerate(A["ID"])}
    for i in range(n):
        sid = int(ids[i])
        k = id2k.get(sid)
        if k is None:
            continue
        par = [row_of[j] for j in neigh.get(sid, ()) if j in row_of
               and fl[row_of[j]] > fl[i]]
        if not par:
            continue
        j = max(par, key=lambda q: fl[q])
        m = np.asarray(A["MODEL"][k], float)
        c = np.clip(np.asarray(A["CONTAM"][k], float), 0, None)
        with np.errstate(all="ignore"):
            f = m / (m + c)
        f = f[np.isfinite(f) & (m > 0)]
        own = float(np.median(f)) if len(f) else 1.0
        if abs(xg[i] - xg[j]) < w[i] + w[j] or own < dom:
            out[k] = int(ids[j])
    return out


def touching_segments(t, segm=None):
    """{id: set of ids whose segments touch it}."""
    from scipy.ndimage import find_objects, grey_dilation
    out = {}
    if segm is None:
        x0 = np.asarray(t["bbox_xmin"], float) - 1
        x1 = np.asarray(t["bbox_xmax"], float) + 1
        y0 = np.asarray(t["bbox_ymin"], float) - 1
        y1 = np.asarray(t["bbox_ymax"], float) + 1
        ids = np.asarray(t["id"], int)
        for i in range(len(t)):
            m = (x0 <= x1[i]) & (x1 >= x0[i]) & (y0 <= y1[i]) & (y1 >= y0[i])
            m[i] = False
            out[int(ids[i])] = set(int(v) for v in ids[m])
        return out
    segm = np.asarray(segm)
    for lab, sl in enumerate(find_objects(segm), start=1):
        if sl is None:
            continue
        ys = slice(max(sl[0].start - 1, 0), sl[0].stop + 1)
        xs = slice(max(sl[1].start - 1, 0), sl[1].stop + 1)
        cut = segm[ys, xs]
        me = cut == lab
        ring = grey_dilation(me.astype(np.uint8), size=3).astype(bool) & ~me
        nb = set(int(v) for v in np.unique(cut[ring])) - {0, lab}
        if nb:
            out[lab] = nb
    return out


def passes(r, side_snr=3.0, side_ratio=0.3, struct=2.0, contam_feat=0.15):
    return not failed_tests(r, side_snr, side_ratio, struct, contam_feat)


# tests that a neighbour's light or a detector feature can fail; a line
# failing only these in one roll angle can be vindicated by another roll,
# where the dispersion direction (and so the contamination) differs
CONTAM_TESTS = ("sideband", "structure", "contam_feature", "shared",
                "fragment", "masked", "off_trace", "spike", "elongated",
                "zeroth", "bright_feature", "diffuse", "tilted")


def failed_tests(r, side_snr=3.0, side_ratio=0.3, struct=2.0,
                 contam_feat=0.15, off_frac=0.4, extra_len=None,
                 max_cross=None):
    """Names of the rejection tests a candidate fails ([] = passes).
    off_frac: largest offset of the line light from the trace centre, in
    trace half-widths; extra_len: largest length beyond the source's
    height (rows; default MAX_EXTRA_LEN); max_cross: largest extent across
    the dispersion of tilted light (own-window widths; None: not tested)."""
    extra_len = MAX_EXTRA_LEN if extra_len is None else extra_len
    out = []
    if r["broad"]:
        out.append("broad")
    if not (abs(r["side_snr"]) < side_snr and r["side_ratio"] < side_ratio):
        out.append("sideband")
    if not r["struct"] < struct:
        out.append("structure")
    if not r.get("contam_feature_ratio", 0.0) < contam_feat:
        out.append("contam_feature")
    if r.get("mf_residual_ratio", 0.0) > MAX_MF_RESIDUAL:
        out.append("mf_residual")
    if r.get("n_shared", 0) != 0:
        out.append("shared")
    if r.get("fragment_of", 0):
        out.append("fragment")
    if r.get("coverage", 1.0) < MIN_COVERAGE or \
            r.get("bad_near_peak", 0) >= MAX_BAD_NEAR_PEAK:
        out.append("masked")
    if r.get("sharpness", 0.0) > MAX_SHARPNESS:
        out.append("spike")
    if r.get("artefact"):
        out.append("artefact")
    if r.get("diffuse_ratio", 0.0) > MAX_DIFFUSE_RATIO:
        out.append("diffuse")
    if r.get("near_zeroth") or (
            r.get("extent_len", 0) - r.get("src_h", np.inf) > extra_len
            and r.get("zeroth_zone")):
        out.append("zeroth")
    elif r.get("extent_len", 0) - r.get("src_h", np.inf) > extra_len:
        out.append("elongated")
    # near a very bright unexplained feature (a saturated star's spikes,
    # ghosts and their echoes) a line must be clearly this source's: not
    # shared with other traces, even ambiguously
    if r.get("feature_dist", np.inf) < FEATURE_NEAR_PX and \
            r.get("alt_sources"):
        out.append("bright_feature")
    if max_cross is not None and r.get("cross_ext", 0.0) > max_cross \
            and abs(r.get("tilt", 0.0)) > MIN_TILT_DEG:
        out.append("tilted")
    of = r.get("own_frac", 1.0)
    fdx = abs(r.get("feat_x", r.get("xdet", 0.0)) - r.get("xdet", 0.0))
    if not (np.isfinite(of) and of >= MIN_OWN_FRAC and np.isfinite(fdx)
            and fdx <= max(SHARED_OWN_PX,
                           off_frac * r.get("halfwidth", 0.0))):
        out.append("off_trace")
    return out


MAX_MF_RESIDUAL = 0.3  # median-filter mode: the filter's residual of the
                       # forward model (continua only) near the line / the
                       # line's amplitude; larger = a filter artefact (trace
                       # ends of bright sources)
MIN_COVERAGE = 0.5     # good-pixel fraction of the profile at the line
MAX_BAD_NEAR_PEAK = 3  # masked pixels within 2 px of the line's peak
                       # (one of them touching it): a hot-pixel cluster
FEATURE_NEAR_PX = 400  # zone around very bright unexplained features
MAX_DIFFUSE_RATIO = 0.5  # change of the subtracted diffuse light along the
                         # trace near the line / the line's peak
ZEROTH_MIN_COUNTS = 5.0    # zeroth orders brighter than 5 DN/s are avoided
ZEROTH_BELOW = (45, 8)     # from 45 rows below to 8 rows above the
                           # zeroth-order position (its spectrum and knot)
MIN_TILT_DEG = 20.0    # crossing traces: tilted from the dispersion by
                       # more (7 exposures of WFI01, inspected by eye)
MAX_EXTRA_LEN = 5      # line longer (rows) than its source's height + 5:
                       # a zeroth order (~15 rows) or a trace edge
MIN_OWN_FRAC = 0.5     # own window holds at least as much line light as
                       # either side window
MAX_SHARPNESS = 5.0    # peak pixel / mean of its 4 neighbours
SPIKE_PIX_SNR = 6.0    # ... tested only where that pixel alone is > 6 sigma


def candidates_table(res, A, name):
    """Every S/N >= 5 candidate of one exposure with its test results
    (written by `lines` as candidates_<grism>.fits, read by `combine`)."""
    from astropy.table import Table
    rows = []
    for r in res:
        f = failed_tests(r)
        rows.append(dict(id=int(A["ID"][r["k"]]), wave=float(r["wave"]),
                         snr=float(r["snr"]), row=int(r["row"]),
                         xdet=float(r["xdet"]), ydet=float(r["ydet"]),
                         side_snr=float(r["side_snr"]),
                         side_ratio=float(r["side_ratio"]),
                         structure=float(r["struct"]),
                         contam_feature_ratio=float(
                             r.get("contam_feature_ratio", 0.0)),
                         mf_residual_ratio=float(
                             r.get("mf_residual_ratio", 0.0)),
                         n_shared=int(r.get("n_shared", 0)),
                         snr_formal=float(r.get("snr_formal", r["snr"])),
                         noise_scale=float(r.get("noise_scale", 1.0)),
                         own_frac=float(r.get("own_frac", np.nan)),
                         line_offset=float(r.get("line_offset", np.nan)),
                         coverage=float(r.get("coverage", 1.0)),
                         fragment_of=int(r.get("fragment_of", 0)),
                         in_parent=int(r.get("in_parent", 0)),
                         extent_rows=float(r.get("extent_rows", np.nan)),
                         extent_len=int(r.get("extent_len", 0)),
                         asym=float(r.get("asym", np.nan)),
                         artefact=str(r.get("artefact", "")),
                         near_zeroth=bool(r.get("near_zeroth", False)),
                         zeroth_of=int(r.get("zeroth_of", 0)),
                         bad_near_peak=int(r.get("bad_near_peak", 0)),
                         diffuse_ratio=float(r.get("diffuse_ratio", 0.0)),
                         feature_dist=float(r.get("feature_dist", np.inf)),
                         sharpness=float(r.get("sharpness", np.nan)),
                         feat_dx=float(r.get("feat_x", np.nan) - r["xdet"]),
                         alt_sources=",".join(str(v) for v in
                                              r.get("alt_sources", [])),
                         broad=bool(r["broad"]), passes=not f,
                         failed=",".join(f)))
    T = Table(rows=rows) if rows else Table(names=("id", "wave", "snr",
                                                   "passes", "failed"),
                                            dtype=(int, float, float, bool,
                                                   str))
    T.meta["EXPOSURE"] = name
    return T


def rejected_table(found, names, C):
    """Per source without a confirmed line, its strongest rejected
    candidate and why it failed (the GUI lists these, flagged, after the
    confirmed sources)."""
    from astropy.table import Table
    have = set(int(v) for v in C["id"]) if len(C) else set()
    best = {}
    for e, (res, A, t) in enumerate(found):
        for r in res:
            sid = int(A["ID"][r["k"]])
            if sid in have:
                continue
            f = failed_tests(r)
            if not f:
                f = ["unconfirmed"]
            b = best.get(sid)
            # the candidate closest to passing: fewest failed tests, then
            # the highest S/N
            if b is None or (len(f), -r["snr"]) < (b["n_failed"],
                                                   -b["snr"]):
                best[sid] = dict(id=sid, wave=float(r["wave"]),
                                 snr=float(r["snr"]), exposure=names[e],
                                 failed=",".join(f), n_failed=len(f),
                                 fragment_of=int(r.get("fragment_of", 0)))
    rows = sorted(best.values(), key=lambda d: (d["n_failed"], -d["snr"]))
    if not rows:
        return Table(names=("id", "wave", "snr", "exposure", "failed",
                            "n_failed", "fragment_of"),
                     dtype=(int, float, float, str, str, int, int))
    return Table(rows=rows)


def empty_line_table():
    """A line-candidate table with no rows but the columns other steps
    read, so that a group without lines does not break them."""
    from astropy.table import Table
    cols = [("id", int), ("ra", float), ("dec", float), ("x_ref", float),
            ("y_ref", float), ("wave", float), ("dwave", float),
            ("n_exp", int), ("n_cover", int), ("snr_line", float),
            ("snr_min", float), ("snr_max", float), ("noise_scale", float),
            ("exposures", str), ("single_exposure", bool),
            ("alt_sources", str), ("shared_id", int), ("primary", bool),
            ("in_parent", int),
            ("xdet_first", float), ("ydet_first", float),
            ("flux_ref", float), ("is_star", bool), ("z_if_Ha", float),
            ("z_if_OIII", float), ("pair_id", str)]
    return Table(names=[c for c, _ in cols], dtype=[d for _, d in cols])


def link_shared(rows, dx=4.0, dy=8.0):
    """Lines of different sources at the same detector position (same
    first exposure, within dx, dy px) are one feature on overlapping traces.
    With one roll angle it cannot be told whose it is, so every row is
    kept and they are linked: `shared_id` (common to the group, 0 when
    alone), `alt_sources` (the group's other sources) and `primary` (one per
    group, to count each feature once: the source whose trace it is
    closest to, then the highest S/N). Another roll angle can decide."""
    gid = [0] * len(rows)
    n = 0
    for i, r in enumerate(rows):
        if gid[i]:
            continue
        e = str(r.get("exposures", "")).split(",")[0]
        grp = [i] + [j for j, q in enumerate(rows) if j > i and not gid[j]
                     and q["id"] != r["id"]
                     and str(q.get("exposures", "")).split(",")[0] == e
                     and abs(q["xdet_first"] - r["xdet_first"]) < dx
                     and abs(q["ydet_first"] - r["ydet_first"]) < dy]
        if len(grp) < 2:
            continue
        n += 1
        for j in grp:
            gid[j] = n
    for g in set(gid) - {0}:
        grp = [j for j in range(len(rows)) if gid[j] == g]
        ids = {rows[j]["id"] for j in grp}
        def key(j):
            fd = rows[j].get("feat_dist", np.nan)
            return (fd if np.isfinite(fd) else 99.0, -rows[j]["snr_line"])
        best = min(grp, key=key)
        for j in grp:
            alts = {int(v) for v in str(rows[j].get("alt_sources", "")
                                        ).split(",") if v} | ids
            rows[j]["alt_sources"] = ",".join(
                str(v) for v in sorted(alts - {rows[j]["id"]}))
            rows[j]["primary"] = j == best
    for j, r in enumerate(rows):
        r["shared_id"] = gid[j]
        r.setdefault("primary", True)
    return rows


def flag_shared(res, dx=8.0, dy=8.0, min_snr=4.0, ids=None):
    """Count, for each candidate, the candidates of *other* sources at the
    same detector position (|dx| < dx, |dy| < dy). A real line belongs to
    one source; a feature fixed on the detector (dispersed diffraction
    spikes, persistence, unmodelled zeroth orders) shows up in every source
    whose trace crosses it."""
    from scipy.spatial import cKDTree
    if not res:
        return res
    xy = np.array([[r["xdet"] / dx, r["ydet"] / dy] for r in res])
    ks = np.array([r["k"] for r in res])
    ok = np.array([r["snr"] >= min_snr for r in res])
    tree = cKDTree(xy[ok])
    idx_ok = np.where(ok)[0]
    def dist(r):
        """Distance (px, across the dispersion) of the feature from the
        candidate's own trace."""
        fx = r.get("feat_x", np.nan)
        return abs(fx - r["xdet"]) if np.isfinite(fx) else np.inf

    for i, r in enumerate(res):
        nb = [idx_ok[j] for j in tree.query_ball_point(xy[i], r=1.0)]
        others = [res[j] for j in nb if ks[j] != ks[i]]
        r["n_shared"] = len(others)
        if not others:
            continue
        # a real line lies on every trace that overlaps it; it belongs to
        # the source whose trace it is centred on, provided that trace is
        # clearly closer to it than any other (the traces are
        # distinguishable). Otherwise it cannot be attributed.
        d0 = dist(r)
        d1 = min(dist(o) for o in others)
        if d0 > max(SHARED_OWN_PX, 0.4 * r.get("halfwidth", 0.0)):
            continue                      # centred on another trace
        if d1 - d0 >= SHARED_MARGIN_PX:
            r["n_shared"] = 0             # clearly this trace's
            r["owner_of_shared"] = len(others)
            continue
        # traces that overlap within the margin cannot be told apart with
        # one roll angle: each such source keeps the line, linked to the
        # others (`link_shared`); a second roll resolves it.
        close = [o for o in others if dist(o) - d0 < SHARED_MARGIN_PX]
        r["n_shared"] = 0
        if ids is not None:
            r["alt_sources"] = sorted({int(ids[o["k"]]) for o in close}
                                      - {int(ids[r["k"]])})
    return res


SHARED_OWN_PX = 1.5      # feature within 1.5 px of the owner's trace ...
SHARED_MARGIN_PX = 1.0   # ... and >= 1 px closer to it than to any other


def line_row(sid, cl, found, names, id2k, t0, star_mask, snr_line=None):
    """One row of the line table: source `sid`'s line measured in the
    exposures `cl` [(exposure index, candidate), ...] of `found`. snr_line
    (default: the exposures' S/N added in quadrature) is the stack's S/N
    in `search_stack` mode."""
    from .trace import point_like
    N = len(found)
    w = np.array([c[1]["wave"] for c in cl])
    snr = np.array([c[1]["snr"] for c in cl])
    # exposures where this wavelength is covered by the spectrum
    ncov = 0
    for e3, (_, A3, _) in enumerate(found):
        k3 = id2k[e3].get(sid)
        if k3 is None:
            continue
        ww = A3["WAVE"][k3]
        ff = A3["COUNTS"][k3]
        j3 = np.nanargmin(np.abs(ww - w.mean())) if np.isfinite(
            ww).any() else None
        if j3 is not None and np.isfinite(ff[j3]):
            ncov += 1
    k = id2k[0].get(sid, None)
    src = t0 if k is not None else found[cl[0][0]][2]
    k = k if k is not None else cl[0][1]["k"]
    xr = src["x_ref"][k] if "x_ref" in src.colnames else src["x"][k]
    yr = src["y_ref"][k] if "y_ref" in src.colnames else src["y"][k]
    rb = None
    for c in src.colnames:
        if c.startswith("flux_") and c[5:] == src.meta.get("REFBAND"):
            rb = c
    return dict(
        id=sid, ra=float(src["ra"][k]), dec=float(src["dec"][k]),
        x_ref=float(xr), y_ref=float(yr), wave=float(w.mean()),
        dwave=float(np.ptp(w)), n_exp=len(cl), n_cover=ncov,
        snr_line=float(np.sqrt(np.sum(snr ** 2)) if snr_line is None
                       else snr_line),
        snr_min=float(snr.min()), snr_max=float(snr.max()),
        noise_scale=float(max(c[1].get("noise_scale", 1.0)
                              for c in cl)),
        own_frac=float(min(c[1].get("own_frac", 1.0) for c in cl)),
        line_offset=float(max(abs(c[1].get("line_offset", 0.0))
                              for c in cl)),
        coverage=float(min(c[1].get("coverage", 1.0) for c in cl)),
        alt_sources=",".join(str(v) for v in sorted(set().union(
            *[set(c[1].get("alt_sources", [])) for c in cl]))),
        feat_dist=float(np.mean([abs(c[1].get("feat_x", np.nan)
                                     - c[1]["xdet"]) for c in cl])),
        in_parent=int(max(c[1].get("in_parent", 0) for c in cl)),
        exposures=",".join(names[c[0]] for c in cl),
        single_exposure=bool(N == 1),
        width_rows=float(cl[0][1]["sig"]),
        contam_over_model=float(max(c[1]["contam"]
                                    / max(c[1]["model"], 1e-6)
                                    for c in cl)),
        contam_feature_ratio=float(max(c[1].get(
            "contam_feature_ratio", 0.0) for c in cl)),
        xdet_first=float(cl[0][1]["xdet"]),
        ydet_first=float(cl[0][1]["ydet"]),
        structure=float(max(c[1]["struct"] for c in cl)),
        concentration=float(src["concentration"][k]),
        flux_ref=float(src[rb][k]) if rb else np.nan,
        is_star=bool(star_mask[k]) if src is t0 else bool(
            point_like(src)[k]),
        z_if_Ha=float(w.mean() / LINES["Ha"] - 1),
        z_if_OIII=float(w.mean() / LINES["[OIII]"] - 1))


def confirm_multi(found, names, dwave=25.0, single_snr=7.0):
    """Cross-exposure confirmation for any number of exposures sharing one
    catalog (common IDs).

    found: list of (candidates, spec1d table, source table), one per
    exposure. A line is kept if it passes all tests in >= 2 exposures at
    the same wavelength (|dlambda| < dwave); with a single exposure, it
    must pass all tests with S/N >= single_snr and is flagged."""
    from astropy.table import Table
    N = len(found)
    need = 2 if N >= 2 else 1
    t0 = found[0][2]
    id2k = [{int(v): k for k, v in enumerate(A["ID"])} for _, A, _ in found]
    by_id = {}
    for e, (res, A, t) in enumerate(found):
        for r in res:
            if not passes(r):
                continue
            if N == 1 and r["snr"] < single_snr:
                continue
            by_id.setdefault(int(A["ID"][r["k"]]), []).append((e, r))
    from .trace import point_like
    star_mask = point_like(t0)
    rows = []
    for sid, lst in by_id.items():
        lst = sorted(lst, key=lambda er: -er[1]["snr"])
        used = set()
        for j, (e, r) in enumerate(lst):
            if j in used:
                continue
            cl = [(e, r)]
            used.add(j)
            for j2, (e2, r2) in enumerate(lst):
                if j2 in used or e2 in [c[0] for c in cl]:
                    continue
                if abs(r2["wave"] - r["wave"]) < dwave:
                    cl.append((e2, r2))
                    used.add(j2)
            if len(cl) < need:
                continue
            rows.append(line_row(sid, cl, found, names, id2k, t0,
                                 star_mask))
    return line_table(rows)


def line_table(rows):
    """The line table from `line_row` rows: lines on traces that cannot be
    told apart linked (`link_shared`), and line pairs noted."""
    from astropy.table import Table
    rows = link_shared(rows)
    C = Table(rows=rows) if rows else empty_line_table()
    if len(C):
        pz = {}
        for sid in set(C["id"]):
            w = list(C["wave"][C["id"] == sid])
            if len(w) > 1:
                ps = pair_redshifts(w, tol=0.006)
                if ps:
                    best = min(ps, key=lambda q: abs(q[5]))
                    pz[sid] = f"{best[1]}+{best[2]} z={best[0]:.4f}"
        C["pair_id"] = [pz.get(int(i), "") for i in C["id"]]
    return C


# tests measured on the stacked spectrum itself (`search_stack`), and those
# that need the line to be visible in a single exposure (counted only where
# it is, S/N >= STACK_EXP_SNR)
SPECTRUM_TESTS = ("broad", "sideband", "contam_feature", "mf_residual")
LIGHT_TESTS = ("fragment", "shared")
# tests of where the line light sits, measured on the stack of the
# exposures' residual images around the line (`confirm_stack`)
STACK_SHAPE_TESTS = ("off_trace", "elongated", "diffuse", "tilted")
# their limits on the stack: a stack shows a line's offset from the trace
# centre (a clump, a trace error) and its faint wings, which one noisy
# exposure does not; crossing traces still lie further out (7 exposures of
# WFI01, inspected by eye)
STACK_SHAPE_LIM = dict(off_frac=0.8, extra_len=7, max_cross=2.2)
STACK_EXP_SNR = 3.0
STACK_PASS_FRAC = 0.5  # fraction of the covering exposures that must pass
STACK_CHI2_P = 1e-3    # line fluxes of the exposures inconsistent with
                       # each other at this p-value: one exposure's artefact
STACK_FLUX_SYS = 0.05  # flux calibration scatter between exposures


def search_stack(outdir, names, suffix="", nsig=5.0):
    """Line candidates in the stacked 1D spectra of one group's exposures
    (same detector and roll, common catalog IDs): each source's spectra
    (and sidebands, contamination and median-filter residual) are resampled
    onto extract.LAM_GRID and averaged with inverse-variance weights (the
    contamination: median), then searched as one spectrum (`find_lines`). Returns {source ID: [candidate,
    ...]}; the candidates' rows are LAM_GRID rows."""
    import os

    from astropy.io import fits
    from astropy.table import Table

    from .combine import resample
    from .extract import LAM_GRID
    As = [fits.getdata(os.path.join(outdir, f"spec1d_{n}{suffix}.fits"))
          for n in names]
    t = Table.read(os.path.join(outdir, f"sources_{names[0]}.fits"))
    cals = [load_json(os.path.join(outdir, f"calib_{n}.json"))["adopted"]
            for n in names]
    lam_range = (max(float(c["lam_blue_edge_A"]) for c in cals),
                 min(float(c["lam_red_edge_predicted_A"]) for c in cals))
    rowof = [{int(v): k for k, v in enumerate(A["ID"])} for A in As]
    mf = "MFRESID" in As[0].dtype.names
    out = {}
    for i, sid in enumerate(np.asarray(t["id"], int)):
        acc, cons = {}, []
        for A, ro in zip(As, rowof):
            k = ro.get(int(sid))
            if k is None:
                continue
            w = A["WAVE"][k]
            f, e = resample(w, A["COUNTS"][k], A["COUNTS_ERR"][k], LAM_GRID)
            sf, se = resample(w, A["SIDEBAND"][k], A["SIDEBAND_ERR"][k],
                              LAM_GRID)
            one = np.ones(len(w))
            cons.append(resample(w, A["CONTAM"][k], one, LAM_GRID)[0])
            mr = (resample(w, A["MFRESID"][k], one, LAM_GRID)[0] if mf
                  else None)
            for key, val, err in (("f", f, e), ("s", sf, se),
                                  ("m", mr, e)):
                if val is None:
                    continue
                ok = np.isfinite(val) & np.isfinite(err) & (err > 0)
                wt = np.where(ok, 1.0 / np.where(ok, err, 1.0) ** 2, 0.0)
                a = acc.setdefault(key, [0.0, 0.0])
                a[0] = a[0] + np.where(ok, val, 0.0) * wt
                a[1] = a[1] + wt
        if "f" not in acc:
            continue
        with nan_ok():
            mean = {k: np.where(d > 0, n / d, np.nan)
                    for k, (n, d) in acc.items()}
            err = {k: np.where(d > 0, 1.0 / np.sqrt(d), np.nan)
                   for k, (n, d) in acc.items()}
        # contamination: median over exposures, so that a neighbour's
        # feature in a minority of dithers does not veto the line (one
        # crossing it in every dither still does)
        with nan_ok():
            mean["c"] = np.nanmedian(cons, axis=0)
        cs = find_lines(LAM_GRID, mean["f"], err["f"],
                        sigma_rows=source_sigma_rows(t, i), nsig=nsig,
                        side=mean.get("s"), side_err=err.get("s"),
                        contam=mean.get("c"), lam_range=lam_range,
                        edge_A=200.0, mfresid=mean.get("m"))
        if cs:
            out[int(sid)] = cs
    return out


def confirm_stack(stack, found, names, nsig=5.0):
    """Lines of one group from its stack (`search_stack`), each measured in
    every exposure (`search_exposure` with forced=). A line is kept if

    - it passes the spectrum tests (SPECTRUM_TESTS) in the stack;
    - it passes the other tests in a fraction STACK_PASS_FRAC of the
      exposures that cover it (LIGHT_TESTS only where the exposure sees it
      at S/N >= STACK_EXP_SNR);
    - its flux in the exposures is consistent (chi^2 p > STACK_CHI2_P), so
      one exposure's hot pixel or cosmic ray cannot make it. If only one
      exposure disagrees and the others detect the line at S/N >= nsig,
      the line is kept with that exposure in `outlier_exposure`.

    Same table as `confirm_multi`, with the stack's S/N as snr_line."""
    from scipy.stats import chi2

    from .trace import point_like
    t0 = found[0][2]
    star_mask = point_like(t0)
    id2k = [{int(v): k for k, v in enumerate(A["ID"])} for _, A, _ in found]
    meas = {}
    for e, (res, A, _) in enumerate(found):
        for r in res:
            if r.get("forced"):
                meas.setdefault((int(A["ID"][r["k"]]), r["stack_wave"]),
                                []).append((e, r))
    rows = []
    for sid, cs in stack.items():
        for c in cs:
            cl = meas.get((sid, c["wave"]), [])
            if not cl:
                continue
            # the sideband S/N limit is for one exposure: in a stack of n it
            # grows as sqrt(n) for the same fraction of the line's light
            if [f for f in failed_tests(dict(c, struct=0.0),
                                        side_snr=3.0 * np.sqrt(len(cl)))
                    if f in SPECTRUM_TESTS]:
                continue
            # where the line light sits on the detector (off_trace,
            # elongated, diffuse), measured on the stack of the exposures'
            # residuals around it: a faint line is too noisy in each one
            r0 = cl[0][1]
            num, wsum, dif = (sum(r["patch"][j] for _, r in cl)
                              if r0["patch"][j] is not None else None
                              for j in range(3))
            with nan_ok():
                shape = profile_test(
                    np.where(wsum > 0, num / wsum, 0.0), wsum <= 0,
                    float(num.shape[1] // 2), float(num.shape[0] // 2),
                    r0["sig"], r0["halfwidth"], err=1.0 / np.sqrt(wsum),
                    diffuse=None if dif is None else np.where(
                        wsum > 0, dif / wsum, 0.0))
            shape = {k: v for k, v in shape.items() if k in (
                "own_frac", "line_offset", "feat_x", "extent_len",
                "diffuse_ratio", "cross_ext", "tilt")}
            shape["xdet"] = float(num.shape[1] // 2)
            if [f for f in failed_tests(dict(r0, **shape), **STACK_SHAPE_LIM)
                    if f in STACK_SHAPE_TESTS]:
                continue
            ok = [not [f for f in failed_tests(dict(r, **shape),
                                               **STACK_SHAPE_LIM)
                       if f not in SPECTRUM_TESTS + STACK_SHAPE_TESTS
                       and (f not in LIGHT_TESTS
                            or r["snr"] >= STACK_EXP_SNR)]
                  for _, r in cl]
            if sum(ok) < STACK_PASS_FRAC * len(cl):
                continue
            a = np.array([r["amp"] for _, r in cl])
            s = np.array([abs(r["amp"]) * r["noise_scale"]
                          / max(abs(r["snr_formal"]), 1e-6)
                          for _, r in cl])
            s = np.hypot(s, STACK_FLUX_SYS * abs(c["amp"]))
            # inconsistent fluxes: drop the most discrepant exposure (named
            # in outlier_exposure) if the others agree and still detect the
            # line; a cosmic ray or hot pixel leaves nothing behind
            use = np.ones(len(cl), bool)
            for _ in range(2):
                w = use / s ** 2
                x2 = w * (a - np.sum(w * a) / w.sum()) ** 2
                if use.sum() < 2 or chi2.sf(x2.sum(), use.sum() - 1) \
                        >= STACK_CHI2_P:
                    break
                use[np.argmax(x2)] = False
            else:
                continue
            if not use.all() and np.sum(w * a) / np.sqrt(w.sum()) < nsig:
                continue
            row = line_row(sid, cl, found, names, id2k, t0, star_mask,
                           snr_line=c["snr"])
            row["wave"] = float(c["wave"])
            row["own_frac"] = float(shape.get("own_frac", np.nan))
            row["line_offset"] = float(shape.get("line_offset", np.nan))
            row["outlier_exposure"] = ",".join(
                names[e] for (e, _), u in zip(cl, use) if not u)
            rows.append(row)
    return line_table(rows)
