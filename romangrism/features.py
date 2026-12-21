"""Zeroth-order images: fitted out where they can be, masked where not.

Every source's zeroth order lands ~1384 rows below it (`zeroth_<grism>.json`).
The forward model draws it as the source's direct-image stamp scaled by a
throughput fraction. The real zeroth order is not that: it is a short
low-dispersion spectrum (~25 rows, rising slowly, ending sharply at the
modelled position) with a compact knot ~30 rows below it. For a very bright
star it is a large V-shaped pattern: the apex at the zeroth-order position,
two arms opening away from the source at ~47 deg to the columns, and a faint
braided pattern along the axis on the other side. The residuals of all of
these look like emission lines or contaminate the spectra that cross them.

`fit_exposure` replaces the modelled zeroth orders with empirical ones:

  small   an empirical template of the zeroth order with K modes, from a
          non-negative matrix factorisation (NMF) of the zeroth-order
          images of moderately bright, isolated sources (normalised by
          their predicted zeroth-order flux). Each source's zeroth order is
          fitted with non-negative amplitudes of the modes (a small shift
          allowed) where it is significant, or set to its predicted flux
          times the mean template where it is not.
  V       a template of the V pattern, built from the brightest instance
          in the exposure, made symmetric about its column of symmetry (the
          smaller of each pixel and its mirror image, which removes
          unrelated light on one side), and fitted (amplitude and a small
          shift) at every very bright star's zeroth-order position and at
          apexes of V patterns from stars outside the field (where the two
          arms intersect).

The fitted images minus the modelled zeroth orders are the FEATURE image,
which `extract` and `lines` subtract from the data. Where the fit leaves a
residual above MASK_SIGMA x the noise (3x3 box mean), the pixels are
masked. Per-exposure output `mask_<grism>.fits`:

  MASK     (uint8) bit 1: zeroth order fitted; bit 2: inside a fitted V
           pattern's footprint (symmetric about its axis); bit 4: masked
           (fit residual too large) - treated as DO_NOT_USE downstream;
           bit 8: diffuse light above 0.2 x the noise subtracted.
  DIFFUSE  (float32) the diffuse-light part of FEATURE.
  FEATURE  (float32) image subtracted from the data.
  FITS     table: one row per fitted feature.
"""
import os

import numpy as np

FITTED_ZEROTH, FITTED_V, MASKED, DIFFUSE = 1, 2, 4, 8
DIFFUSE_BLOCK = 16        # diffuse light: masked medians in 16x16 px blocks
DIFFUSE_SMOOTH = 3        # ... smoothed over 3x3 blocks (~48 px)
DIFFUSE_SIG = 0.2         # bit 8 where it exceeds 0.2 x the pixel noise
MASK_SIGMA = 1.0          # mask where |3x3 mean residual| > 1 x noise
MASK_GROW = 2             # ... grown by 2 px
Z_ROWS = (-55, 20)        # zeroth-order cutout: rows around its position
Z_COLS = 10               # ... and +-10 columns
Z_MIN = 1.0               # zeroth orders with predicted flux >= 1 DN/s
Z_FIT_SNR = 5.0           # fitted with free amplitudes above this S/N
Z_TEMPLATE_RANGE = (10.0, 3000.0)   # sources used to build the template
N_MODES = 3
V_MIN = 1000.0            # zeroth orders brighter than this (DN/s) are V patterns
V_ROWS = (-2000, 720)     # V template: rows around the apex
V_COLS = 800              # ... and +-800 columns
V_ARM_DEG = 47.0          # arm angle to the columns (measured)
V_FIT_SNR = 5.0
FOOT_SMOOTH = 4.0         # V footprint from the model smoothed by 4 px more
FOOT_MIN_AREA = 2000      # ... without islands smaller than this
SYM_MIN = 0.3             # ... whose mirror sides agree to >= 30 %
RES_SMOOTH = 1.5          # residual smoothed by 1.5 px (Gaussian) to judge
MASK_MIN_AREA = 150       # masked regions: no islands smaller than this
Z_MASK_MIN = 10           # a zeroth order is masked (its whole support) if
                          # >= 10 of its pixels exceed the threshold


def _robust_sigma(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return np.nan
    m = np.median(v)
    return 1.4826 * float(np.median(np.abs(v - m)))


def _cut(img, x0, y0, rows, cols):
    """Cutout of img with rows y0+rows[0] .. y0+rows[1] and columns
    x0-cols .. x0+cols (zero-padded at the edges), and the valid mask."""
    ny, nx = img.shape
    h, w = rows[1] - rows[0] + 1, 2 * cols + 1
    out = np.zeros((h, w), np.float32)
    ok = np.zeros((h, w), bool)
    ya, xa = y0 + rows[0], x0 - cols
    a0, b0 = max(ya, 0), max(xa, 0)
    a1, b1 = min(ya + h, ny), min(xa + w, nx)
    if a1 > a0 and b1 > b0:
        out[a0 - ya:a1 - ya, b0 - xa:b1 - xa] = img[a0:a1, b0:b1]
        ok[a0 - ya:a1 - ya, b0 - xa:b1 - xa] = True
    return out, ok


def _add(img, arr, x0, y0, rows, cols, sign=1.0):
    ny, nx = img.shape
    h, w = arr.shape
    ya, xa = y0 + rows[0], x0 - cols
    a0, b0 = max(ya, 0), max(xa, 0)
    a1, b1 = min(ya + h, ny), min(xa + w, nx)
    if a1 > a0 and b1 > b0:
        img[a0:a1, b0:b1] += sign * arr[a0 - ya:a1 - ya, b0 - xa:b1 - xa]


def zeroth_positions(fm):
    """Per source: zeroth-order position (x, y; float), its modelled image
    piece (array, x0, y0) or None, and its predicted flux (DN/s)."""
    out = []
    for i in range(len(fm.t)):
        pieces = fm.source_image(i)
        if len(pieces) < 2:
            out.append(None)
            continue
        arr, x0, y0 = pieces[1]
        arr = fm.scale[i] * arr
        f = float(arr.sum())
        if f <= 0:
            out.append(None)
            continue
        yy, xx = np.indices(arr.shape)
        out.append(dict(i=i, x=float((arr * xx).sum() / f + x0),
                        y=float((arr * yy).sum() / f + y0), flux=f,
                        piece=(arr, x0, y0)))
    return out


def _piece_cut(piece, xc, yc, rows, cols, shape):
    img = np.zeros(shape, np.float32)
    arr, x0, y0 = piece
    sub = np.zeros((rows[1] - rows[0] + 1, 2 * cols + 1), np.float32)
    ya, xa = yc + rows[0], xc - cols
    h, w = arr.shape
    a0, b0 = max(y0, ya), max(x0, xa)
    a1, b1 = min(y0 + h, ya + sub.shape[0]), min(x0 + w, xa + sub.shape[1])
    if a1 > a0 and b1 > b0:
        sub[a0 - ya:a1 - ya, b0 - xa:b1 - xa] = arr[a0 - y0:a1 - y0,
                                                    b0 - x0:b1 - x0]
    return sub


def build_zeroth_modes(R, err, bad, others, zpos, k=N_MODES):
    """NMF modes of the zeroth order from moderately bright, isolated
    sources. Returns (modes [k, h, w] normalised to unit sum overall, mean
    template [h, w] with unit sum)."""
    from sklearn.decomposition import NMF
    rows, cols = Z_ROWS, Z_COLS
    stack = []
    for z in zpos:
        if z is None or not (Z_TEMPLATE_RANGE[0] <= z["flux"]
                             <= Z_TEMPLATE_RANGE[1]):
            continue
        xc, yc = int(round(z["x"])), int(round(z["y"]))
        r, ok = _cut(R, xc, yc, rows, cols)
        b, _ = _cut(bad.astype(np.float32), xc, yc, rows, cols)
        o, _ = _cut(others, xc, yc, rows, cols)
        if not ok.all() or b.mean() > 0.05:
            continue
        zm = _piece_cut(z["piece"], xc, yc, rows, cols, R.shape)
        # isolated: other sources' light in the cutout small next to it
        if np.abs(o - zm).sum() > 0.5 * z["flux"]:
            continue
        real = np.where(b > 0, 0.0, r + zm) / z["flux"]
        stack.append(real)
    if len(stack) < 8:
        return None, None
    S = np.array(stack)
    mean = np.median(S, 0)
    mean = np.clip(mean, 0, None)
    mean /= mean.sum() if mean.sum() > 0 else 1.0
    X = np.clip(S.reshape(len(S), -1), 0, None)
    nmf = NMF(n_components=k, init="nndsvda", max_iter=600, random_state=0)
    nmf.fit(X)
    modes = nmf.components_.reshape(k, *mean.shape)
    # keep the modes to the template's support (where the median zeroth
    # order has light), which removes their noise elsewhere
    from scipy.ndimage import binary_dilation, uniform_filter
    sup = binary_dilation(uniform_filter(mean, 3) > 0.01 * mean.max(),
                          iterations=2)
    modes = np.where(sup, modes, 0.0)
    mean = np.where(sup, mean, 0.0)
    mean /= mean.sum()
    modes = modes / np.maximum(modes.sum(axis=(1, 2), keepdims=True), 1e-12)
    return modes, mean


def _nnls_fit(data, w, modes):
    from scipy.optimize import nnls
    A = (modes.reshape(len(modes), -1) * w.ravel()).T
    b = data.ravel() * w.ravel()
    a, rn = nnls(A, b)
    return a, rn ** 2


def fit_small_zeroths(Rw, err, bad, zpos, modes, mean, feat, mask, rows_out,
                      skip=(), offfield=False, places=None):
    """Fit every significant zeroth order; Rw (residual) is updated. With
    `offfield`, zpos are suspected zeroth orders of sources outside the
    field (no modelled piece, flux unknown): always fitted."""
    rows, cols = Z_ROWS, Z_COLS
    if offfield:
        order = [z for z in zpos if z is not None]
    else:
        order = sorted([z for z in zpos if z is not None
                        and z["flux"] >= Z_MIN and z["i"] not in skip],
                       key=lambda z: -z["flux"])
    ny, nx = Rw.shape
    for z in order:
        xc, yc = int(round(z["x"])), int(round(z["y"]))
        if not (0 <= xc < nx and -rows[0] <= yc + 0 < ny + rows[1] + 60):
            continue
        zm = _piece_cut(z["piece"], xc, yc, rows, cols, Rw.shape)
        e, ok = _cut(err, xc, yc, rows, cols)
        b, _ = _cut(bad.astype(np.float32), xc, yc, rows, cols)
        good = ok & (b == 0) & (e > 0)
        if good.sum() < 50:
            continue
        w = np.where(good, 1.0 / np.where(e > 0, e, 1.0), 0.0)
        # predicted peak S/N of the zeroth order
        snr = (np.inf if offfield else
               z["flux"] * mean.max() / float(np.median(e[good])))
        best = None
        if snr >= Z_FIT_SNR and modes is not None:
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-1, 0, 1):
                    r, _ = _cut(Rw, xc + dx, yc + dy, rows, cols)
                    zm_s = (0.0 if offfield else
                            _piece_cut(z["piece"], xc + dx, yc + dy, rows,
                                       cols, Rw.shape))
                    real = r + zm_s
                    a, chi2 = _nnls_fit(real, w, modes)
                    if best is None or chi2 < best[0]:
                        best = (chi2, dx, dy, a)
            _, dx, dy, a = best
            model = np.tensordot(a, modes, 1)
            kind = ("zeroth, source outside the field (fitted)"
                    if offfield else "zeroth (fitted)")
            amp = float(a.sum())
        else:
            dx = dy = 0
            model = z["flux"] * mean
            kind = "zeroth (predicted)"
            amp = z["flux"]
        zm_s = (0.0 if offfield else
                _piece_cut(z["piece"], xc + dx, yc + dy, rows, cols,
                           Rw.shape))
        corr = (model - zm_s).astype(np.float32)
        _add(feat, corr, xc + dx, yc + dy, rows, cols)
        _add(Rw, corr, xc + dx, yc + dy, rows, cols, sign=-1.0)
        if places is not None:
            places.append((xc + dx, yc + dy))
        sig = np.abs(model) > 0.3 * np.where(e > 0, e, np.inf)
        if sig.any():
            m = np.zeros(model.shape, np.float32)
            m[sig] = 1.0
            sub = np.zeros_like(feat)
            _add(sub, m, xc + dx, yc + dy, rows, cols)
            mask[sub > 0] |= FITTED_ZEROTH
        rows_out.append(dict(kind=kind, source=int(z["src"]),
                             x=z["x"] + dx, y=z["y"] + dy,
                             flux_pred=float(z["flux"]), amplitude=amp,
                             snr_pred=float(snr) if np.isfinite(snr)
                             else -1.0))


def v_apexes_offfield(Rw, err, bad, feats, known, tol=150):
    """Apexes of V patterns not explained by an in-field source: for each
    bright feature without a known apex inside it, the intersection of
    the two arms (straight ridges at +-V_ARM_DEG to the columns)."""
    from scipy.ndimage import uniform_filter
    z = np.where(bad | ~np.isfinite(Rw), 0.0,
                 Rw / np.where(err > 0, err, np.inf)).astype(np.float32)
    out = []
    for f in feats["features"]:
        if any(f["x0"] - tol <= kx <= f["x1"] + tol
               and f["y0"] - tol <= ky <= f["y1"] + tol for kx, ky in known):
            continue
        sub = uniform_filter(z[f["y0"]:f["y1"], f["x0"]:f["x1"]], 7) * 7
        yy, xx = np.nonzero(sub > 8)
        if len(xx) < 300:
            continue
        xx = xx + f["x0"]
        yy = yy + f["y0"]
        lines = []
        for d0 in (90 - V_ARM_DEG, 90 + V_ARM_DEG):
            best = (0, 0, 0)
            for d in np.arange(d0 - 6, d0 + 6, 0.25):
                nrm = np.radians(d + 90)
                r = xx * np.cos(nrm) + yy * np.sin(nrm)
                h, e = np.histogram(r, bins=np.arange(r.min() - 4,
                                                      r.max() + 8, 4))
                j = int(np.argmax(h))
                if h[j] > best[0]:
                    best = (int(h[j]), d, 0.5 * (e[j] + e[j + 1]))
            lines.append(best)
        if min(l[0] for l in lines) < 100:
            continue
        A = np.array([[np.cos(np.radians(d + 90)), np.sin(np.radians(d + 90))]
                      for _, d, _ in lines])
        b = np.array([r for _, _, r in lines])
        try:
            xa, ya = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            continue
        out.append(dict(x=float(xa), y=float(ya), arms=[l[1] for l in lines],
                        npix=[l[0] for l in lines]))
    return out


def build_v_template(Rw, err, bad, apex, smooth=2.0, nsig=3.0):
    """Model of one V pattern: its part symmetric about the apex column.
    Each pixel and its mirror image: the smaller of the two (which drops
    light present on one side only: real sources, unrelated features),
    smoothed with a Gaussian of `smooth` px (the arms are faint per pixel
    but extended). The footprint is where this exceeds `nsig` times the
    noise of the smoothed map, opened, grown by 3 px and made symmetric.
    Returns (model, footprint), both symmetric about the axis."""
    from scipy.ndimage import (binary_dilation, binary_opening,
                               gaussian_filter)
    xc, yc = int(round(apex["x"])), int(round(apex["y"]))
    r, ok = _cut(Rw, xc, yc, V_ROWS, V_COLS)
    b, _ = _cut(bad.astype(np.float32), xc, yc, V_ROWS, V_COLS)
    e, _ = _cut(err, xc, yc, V_ROWS, V_COLS)
    good = ok & (b == 0) & np.isfinite(e) & (e > 0)
    w = good.astype(np.float32)
    rs = gaussian_filter(np.where(good, r, 0.0), smooth)
    ws = gaussian_filter(w, smooth)
    sm = np.where(ws > 0.3, rs / np.maximum(ws, 1e-6), np.nan)
    mir = sm[:, ::-1]
    sym = np.where(np.isfinite(sm) & np.isfinite(mir), np.fmin(sm, mir),
                   np.where(np.isfinite(sm), sm, mir))
    sym = np.nan_to_num(sym)
    en = float(np.nanmedian(np.where(good, e, np.nan)))
    foot = smooth_region(gaussian_filter(sym, FOOT_SMOOTH),
                         nsig * en / (2 * np.sqrt(np.pi) * np.hypot(
                             smooth, FOOT_SMOOTH)), FOOT_MIN_AREA)
    foot = foot | foot[:, ::-1]
    # a piece of the footprint belongs to the pattern only if its two
    # mirror sides are alike: two unrelated traces that happen to sit at
    # mirror positions are not (the fainter one sets the 'symmetric part')
    from scipy.ndimage import label
    big = gaussian_filter(np.nan_to_num(sm), FOOT_SMOOTH)
    lo_ = np.fmin(big, big[:, ::-1])
    hi_ = np.fmax(big, big[:, ::-1])
    lab, n = label(foot)
    for i in range(1, n + 1):
        reg = lab == i
        ratio = float(np.median(lo_[reg] / np.maximum(hi_[reg], 1e-12)))
        if ratio < SYM_MIN:
            foot[reg] = False
    foot = foot & foot[:, ::-1]
    model = np.where(foot, np.clip(sym, 0, None), 0.0).astype(np.float32)
    return model, foot


def smooth_region(img, thr, min_area, close=6, grow=4):
    """A clean region from a smooth map: above `thr`, gaps closed
    (`close` px), holes filled, islands smaller than `min_area` px
    dropped, grown by `grow` px."""
    from scipy.ndimage import (binary_closing, binary_dilation,
                               binary_fill_holes, label)
    m = img > thr
    if not m.any():
        return m
    m = binary_closing(np.pad(m, close), iterations=close)[
        close:-close, close:-close]
    m = binary_fill_holes(m)
    lab, n = label(m)
    if n:
        sz = np.bincount(lab.ravel())
        keep = sz >= min_area
        keep[0] = False
        m = keep[lab]
    return binary_dilation(m, iterations=grow) if grow else m


def _add_piece(img, arr, x0, y0, sign=1.0):
    ny, nx = img.shape
    h, w = arr.shape
    a0, b0 = max(y0, 0), max(x0, 0)
    a1, b1 = min(y0 + h, ny), min(x0 + w, nx)
    if a1 > a0 and b1 > b0:
        img[a0:a1, b0:b1] += sign * arr[a0 - y0:a1 - y0, b0 - x0:b1 - x0]


def refine_axis(Rv, err, bad, v, search=12, nmax=10):
    """Column of symmetry: the shift (+-search px) maximising the
    correlation of the cutout with its mirror image, searched again from
    the edge while the best shift is at the edge of the range (the
    detected position of an out-of-field pattern can be > `search` off)."""
    xc, yc = int(round(v["x"])), int(round(v["y"]))
    for _ in range(nmax):
        best = (-np.inf, 0)
        for dx in range(-search, search + 1):
            c, ok = _cut(Rv, xc + dx, yc, (-400, 400), 400)
            b, _ = _cut(bad.astype(np.float32), xc + dx, yc, (-400, 400),
                        400)
            e, _ = _cut(err, xc + dx, yc, (-400, 400), 400)
            z = np.where(ok & (b == 0), c / np.where(e > 0, e, np.inf), 0.0)
            z = np.clip(z, -5, 50)
            sc = float((z * z[:, ::-1]).sum())
            if sc > best[0]:
                best = (sc, dx)
        xc += best[1]
        if abs(best[1]) < search:
            break
    return float(xc)


def fit_v(Rw, err, bad, T, foot, apex, search=(3, 3)):
    """Amplitude (and integer shift) of template T at apex. Returns
    (amp, snr, dx, dy)."""
    xc, yc = int(round(apex["x"])), int(round(apex["y"]))
    best = None
    for dy in range(-search[1], search[1] + 1):
        for dx in range(-search[0], search[0] + 1):
            r, ok = _cut(Rw, xc + dx, yc + dy, V_ROWS, V_COLS)
            b, _ = _cut(bad.astype(np.float32), xc + dx, yc + dy, V_ROWS,
                        V_COLS)
            e, _ = _cut(err, xc + dx, yc + dy, V_ROWS, V_COLS)
            g = foot & ok & (b == 0) & (e > 0)
            if g.sum() < 100:
                continue
            w = 1.0 / e[g] ** 2
            tt = T[g]
            den = float((w * tt * tt).sum())
            if den <= 0:
                continue
            a = float((w * tt * r[g]).sum() / den)
            chi2 = float((w * (r[g] - a * tt) ** 2).sum())
            if best is None or chi2 < best[0]:
                best = (chi2, a, a * np.sqrt(den), dx, dy)
    if best is None:
        return 0.0, 0.0, 0, 0
    return best[1], best[2], best[3], best[4]


def fit_exposure(p, name, outdir="outputs", log=print):
    """Fit the zeroth orders (and V patterns) of one exposure and write
    mask_<name>.fits. Returns the FITS table."""
    from astropy.io import fits
    from astropy.table import Table
    from scipy.ndimage import binary_dilation, uniform_filter

    from . import artefacts as af
    from . import extract as ex
    fm, g, bkg, cal = ex.load_model(p, name, outdir, features=False)
    D = np.nan_to_num(g.data) - bkg
    bad = g.bad | ~np.isfinite(g.data)
    err = np.where(np.isfinite(g.err) & (g.err > 0), g.err, np.inf)
    R = (D - fm.image).astype(np.float32)
    zpos = zeroth_positions(fm)
    for z in zpos:
        if z is not None:
            z["src"] = int(fm.t["id"][z["i"]])
    feat = np.zeros(R.shape, np.float32)
    mask = np.zeros(R.shape, np.uint8)
    rows_out = []
    # 1. V patterns: very bright stars in the field, and apexes outside it
    vinst = [dict(x=z["x"], y=z["y"], src=z["src"], piece=z["piece"],
                  flux=z["flux"])
             for z in zpos if z is not None and z["flux"] >= V_MIN]
    feats = af.bright_features(R, err, bad)
    off = v_apexes_offfield(R, err, bad, feats,
                            [(v["x"], v["y"]) for v in vinst])
    for o in off:
        vinst.append(dict(x=o["x"], y=o["y"], src=0, piece=None, flux=np.nan,
                          arms=o["arms"]))
    vskip = set()
    vplaces, zplaces = [], []
    if vinst:
        # the real image = residual + the modelled zeroth order
        Rv = R.copy()
        for v in vinst:
            if v["piece"] is not None:
                arr, x0, y0 = v["piece"]
                _add_piece(Rv, arr, x0, y0)
        for v in vinst:
            # each V is modelled by its own part that is symmetric about
            # its axis (refined by mirror correlation): the shapes of
            # different V patterns differ (curved arms, opening angle
            # depending on position), so one template does not fit all
            v["x"] = refine_axis(Rv, err, bad, v)
            T, foot = build_v_template(Rv, err, bad, v)
            if not foot.any():
                log(f"  V at ({v['x']:.0f}, {v['y']:.0f}): nothing symmetric "
                    "above the noise")
                continue
            xc, yc = int(round(v["x"])), int(round(v["y"]))
            zm = (_piece_cut(v["piece"], xc, yc, V_ROWS, V_COLS, R.shape)
                  if v["piece"] is not None else 0.0)
            corr = (T - zm).astype(np.float32)
            _add(feat, corr, xc, yc, V_ROWS, V_COLS)
            _add(R, corr, xc, yc, V_ROWS, V_COLS, sign=-1.0)
            m = np.zeros(T.shape, np.float32)
            m[foot] = 1.0
            sub = np.zeros_like(feat)
            _add(sub, m, xc, yc, V_ROWS, V_COLS)
            mask[sub > 0] |= FITTED_V
            vplaces.append((xc, yc, foot))
            if v["src"]:
                vskip.add(next(z["i"] for z in zpos if z is not None
                               and z["src"] == v["src"]))
            rows_out.append(dict(kind="V pattern", source=int(v["src"]),
                                 x=float(v["x"]), y=float(v["y"]),
                                 flux_pred=float(v["flux"]),
                                 amplitude=float(T.sum()),
                                 snr_pred=float(foot.sum())))
    # 2. the other zeroth orders
    modes, mean = build_zeroth_modes(R, err, bad, fm.image, zpos)
    if mean is None:
        log("  too few isolated zeroth orders for a template; "
            "zeroth orders left as modelled")
    else:
        fit_small_zeroths(R, err, bad, zpos, modes, mean, feat, mask,
                          rows_out, skip=vskip, places=zplaces)
        # zeroth orders of sources outside the field (no predicted
        # position): fit the modes at the suspected ones
        zf = os.path.join(outdir, f"zeroth_{name}.json")
        from .util import load_json
        dy0 = (float(load_json(zf)["dy"]["coef"][0]) if os.path.exists(zf)
               else -1384.0)
        Zs = af.zeroth_suspects(R, err, bad, feats, dy0, M=fm.image)
        Zs = af.mark_covered_parents(
            Zs, p, outdir, load_json(zf) if os.path.exists(zf) else None,
            dy0)
        if len(Zs):
            Zs = Zs[np.asarray(Zs["out_of_field"], bool)]
        # the suspect's peak row -> the template's reference position
        jpk = int(np.argmax(mean.sum(1))) + Z_ROWS[0]
        ext = []
        for zz in Zs:
            ext.append(dict(i=-1, src=0, x=float(zz["x"]),
                            y=float(zz["y"]) - jpk, flux=np.nan,
                            piece=(np.zeros((1, 1), np.float32),
                                   int(zz["x"]), int(zz["y"]))))
        fit_small_zeroths(R, err, bad, ext, modes, mean, feat, mask,
                          rows_out, offfield=True, places=zplaces)
    # 3. mask what the fits leave behind, as clean regions
    mask_leftovers(R, err, bad, mask, vplaces, zplaces, mean)
    # 4. diffuse light: what is left on large scales once every source's
    #    trace is masked (the arms and halo of bright-star patterns beyond
    #    their fitted footprints, scattered light, dark wedges); the
    #    background model follows only columns
    vfoot = (mask & FITTED_V) > 0
    L = diffuse_light(R, err, bad | ((mask & MASKED) > 0) | vfoot, fm.image)
    L[vfoot] = 0.0          # the V patterns have their own model
    feat += L
    R -= L
    mask[np.abs(L) > DIFFUSE_SIG * np.where(np.isfinite(err), err,
                                            np.inf)] |= DIFFUSE
    T = Table(rows=rows_out) if rows_out else Table(
        names=("kind", "source", "x", "y", "flux_pred", "amplitude",
               "snr_pred"), dtype=(str, int, float, float, float, float,
                                   float))
    hdr = fits.Header()
    hdr["BITS"] = "1 zeroth fitted, 2 V footprint, 4 masked"
    hdr["MASKSIG"] = (MASK_SIGMA, "mask |3x3 mean residual| > this x noise")
    hdr["NMODES"] = (0 if modes is None else len(modes), "zeroth NMF modes")
    hl = fits.HDUList([fits.PrimaryHDU(mask, header=hdr),
                       fits.ImageHDU(feat, name="FEATURE"),
                       fits.BinTableHDU(T, name="FITS"),
                       fits.ImageHDU(L.astype(np.float32), name="DIFFUSE")])
    if modes is not None:
        hl.append(fits.ImageHDU(modes.astype(np.float32), name="MODES"))
        hl.append(fits.ImageHDU(mean.astype(np.float32), name="ZTEMPLATE"))
    hl.writeto(os.path.join(outdir, f"mask_{name}.fits"), overwrite=True)
    n0 = int(np.sum([r["kind"].startswith("zeroth") for r in rows_out]))
    nv = int(np.sum([r["kind"].startswith("V") for r in rows_out]))
    log(f"  {n0} zeroth orders and {nv} V patterns fitted; "
        f"{100 * (mask & MASKED > 0).mean():.2f} % of pixels masked")
    return T


def mask_leftovers(R, err, bad, mask, vplaces, zplaces, mean):
    """Mark MASKED where a fit leaves more than MASK_SIGMA x the noise.

    The residual / noise is smoothed (Gaussian, RES_SMOOTH px, bad pixels
    excluded), so single noisy pixels do not count; its smoothed noise is
    ~0.2, so the threshold of 1 is a > 5-sigma excess. Then, per feature:
      V pattern  the excess pixels inside its footprint (grown by 5 px)
                 that have an excess at their mirror position too (the
                 pattern is symmetric; a one-sided excess is a source's)
                 are closed, filled and cleaned of islands < MASK_MIN_AREA
                 px, grown by MASK_GROW px, within the footprint;
      zeroth     if >= Z_MASK_MIN of its pixels exceed the threshold, its
                 whole support (where its template has light, symmetric
                 about its column, grown by MASK_GROW px) is masked;
                 otherwise none of it.
    """
    from scipy.ndimage import binary_dilation, gaussian_filter
    good = (~bad & np.isfinite(R) & np.isfinite(err)).astype(np.float32)
    z = np.where(good > 0, R / np.where(np.isfinite(err), err, 1.0), 0.0)
    zs = gaussian_filter(z.astype(np.float32), RES_SMOOTH)
    ws = gaussian_filter(good, RES_SMOOTH)
    zs = np.where(ws > 0.3, zs / np.maximum(ws, 1e-6), 0.0)
    hot = np.abs(zs) > MASK_SIGMA
    for xc, yc, foot in vplaces:
        h, ok = _cut(hot.astype(np.float32), xc, yc, V_ROWS, V_COLS)
        region = binary_dilation(foot, iterations=5)
        # the pattern is symmetric, so is what its fit leaves: an excess on
        # one side only belongs to something else (a source's trace)
        hh = (h > 0) & region
        hh = hh & hh[:, ::-1]
        m = smooth_region(hh, 0.5, MASK_MIN_AREA, close=4, grow=MASK_GROW)
        m = (m | m[:, ::-1]) & binary_dilation(foot, iterations=7) & ok
        sub = np.zeros(mask.shape, np.float32)
        _add(sub, m.astype(np.float32), xc, yc, V_ROWS, V_COLS)
        mask[sub > 0] |= MASKED
    if mean is None or not zplaces:
        return
    sup = mean > 0
    sup = binary_dilation(sup | sup[:, ::-1], iterations=MASK_GROW)
    for xc, yc in zplaces:
        h, ok = _cut(hot.astype(np.float32), xc, yc, Z_ROWS, Z_COLS)
        if int(((h > 0) & sup).sum()) < Z_MASK_MIN:
            continue
        sub = np.zeros(mask.shape, np.float32)
        _add(sub, (sup & ok).astype(np.float32), xc, yc, Z_ROWS, Z_COLS)
        mask[sub > 0] |= MASKED


def diffuse_light(R, err, bad, model, block=DIFFUSE_BLOCK,
                  smooth=DIFFUSE_SMOOTH):
    """Smooth image of the light that neither the forward model nor the
    column background explains, on scales of ~50 px. Pixels on any
    source's trace (model > 0.3 x noise, grown by 3 px), bad and masked
    pixels are left out; the rest is medianed in `block` x `block` boxes
    (at least a quarter of each box unmasked; empty boxes filled from
    their neighbours), smoothed over `smooth` x `smooth` boxes and
    interpolated back to every pixel. Compact things (lines, faint traces
    a few px wide) barely change a box's median."""
    import warnings

    from scipy.ndimage import binary_dilation, map_coordinates, median_filter
    ny, nx = R.shape
    on = model > 0.3 * np.where(np.isfinite(err), err, np.inf)
    on = binary_dilation(on, iterations=3)
    m = bad | on | ~np.isfinite(R)
    nby, nbx = ny // block, nx // block
    r = np.where(m, np.nan, R)[:nby * block, :nbx * block]
    r = r.reshape(nby, block, nbx, block).swapaxes(1, 2).reshape(
        nby, nbx, block * block)
    frac = np.isfinite(r).mean(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(r, axis=2)
    med[frac < 0.25] = np.nan
    # fill empty boxes from their neighbours (growing outwards)
    for _ in range(8):
        hole = ~np.isfinite(med)
        if not hole.any():
            break
        pad = np.pad(med, 1, mode="edge")
        nb = np.stack([pad[1 + dy:1 + dy + nby, 1 + dx:1 + dx + nbx]
                       for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            fill = np.nanmedian(nb, axis=0)
        med = np.where(hole, fill, med)
    med = np.nan_to_num(med)
    med = median_filter(med, size=smooth, mode="nearest")
    yy = (np.arange(ny) + 0.5) / block - 0.5
    xx = (np.arange(nx) + 0.5) / block - 0.5
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    out = map_coordinates(med, [Y, X], order=1, mode="nearest")
    return out.astype(np.float32)


def apply(g, outdir, name):
    """Subtract the fitted FEATURE image from a loaded grism exposure and
    mark the masked pixels DO_NOT_USE (if mask_<name>.fits exists).
    Returns (feature image, mask) or (None, None)."""
    from astropy.io import fits

    from .io import DQ
    path = os.path.join(outdir, f"mask_{name}.fits")
    if not os.path.exists(path):
        return None, None
    with fits.open(path) as h:
        mask = np.asarray(h[0].data)
        feat = np.asarray(h["FEATURE"].data, np.float32)
    g.data = np.asarray(g.data, np.float32) - feat
    g.dq = np.asarray(g.dq) | np.where((mask & MASKED) > 0,
                                       int(DQ.DO_NOT_USE), 0).astype(
                                           np.asarray(g.dq).dtype)
    return feat, mask
