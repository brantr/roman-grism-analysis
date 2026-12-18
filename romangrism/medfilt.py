"""Median-filter continuum ("background") subtraction of grism images.

An alternative to the forward model (issue #9): less powerful, because it
removes the continuum of every source (so the 1D spectra become emission-
line-only), but robust, because it needs no model of the neighbours.

Following the two-pass running-median method used for JWST/NIRCam slitless
surveys (EIGER, Kashino et al. 2023; FRESCO, Oesch et al. 2023; Matthee et
al. 2024; Meyer et al. 2024; the fengwusun/nircam_grism code):

  1. Along the dispersion direction (detector y for the Roman grism), the
     continuum at each pixel is the median of the pixels within +-size/2,
     excluding a central hole of `hole` pixels so that an emission line
     does not subtract itself.
  2. Pixels of the first-pass residual that are significant (emission
     lines, and anything else compact and bright) are masked, and the
     median is recomputed without them, which improves the continuum next
     to lines.

Defaults (issue #20, A. L. Danhaive): a +-40-row window (81 px, ~880 A);
pass-1 hole +-12 rows; pass 2 masks pixels where the per-pixel S/N map of
the first-pass residual, (data - c1) / err, smoothed with a 1 px Gaussian,
exceeds 2, fills the masked pixels with a +-100-row median, and has no
hole. The earlier defaults (issue #9, as
used for FRESCO: 71 px, a 10 px hole, pass-2 mask S/N > 3 grown by one row,
the same hole in pass 2) are CLASSIC. Known limitation (EIGER): a long
kernel over-smooths the continuum where it changes quickly, notably at the
ends of each trace and around very bright, saturated stars.
"""
import numpy as np

from .util import nan_ok

SIZE = 81          # running-median length [px]: +-40 rows
HOLE = 25          # pass-1 central hole [px]: rows within +-12 are skipped
SN = 2.0           # pass-2 mask: S/N of the smoothed residual
SMOOTH = 1.0       # Gaussian sigma [px] of that smoothing
FILL = 201         # masked pixels filled with a +-100-row median
HOLE2 = 0          # pass-2 hole [px]
ALG = 2            # pass-2 mask: 2 = smoothed per-pixel S/N map (issue #20);
                   # 1 = S/N of the smoothed residual (first version of #20,
                   # kept for comparisons)
CLASSIC = dict(size=71, hole=10, sn=3.0, smooth=0.0, fill=0, hole2=10,
               alg=ALG)


def _offsets(size, hole):
    h = size // 2
    d = np.arange(-h, h + 1)
    return d[np.abs(d) > hole // 2] if hole > 0 else d


def running_median(img, size=SIZE, hole=HOLE, mask=None, block=192):
    """Holed running median along axis 0 (columns are independent).
    Masked/NaN pixels are ignored. Returns float32 image (NaN where no
    pixel in the window is usable)."""
    a = np.asarray(img, np.float32).copy()
    if mask is not None:
        a[mask] = np.nan
    ny, nx = a.shape
    offs = _offsets(size, hole)
    h = size // 2
    pad = np.full((ny + 2 * h, nx), np.nan, np.float32)
    pad[h:h + ny] = a
    out = np.empty((ny, nx), np.float32)
    for x0 in range(0, nx, block):
        x1 = min(x0 + block, nx)
        stack = np.stack([pad[h + o:h + o + ny, x0:x1] for o in offs], 0)
        out[:, x0:x1] = _nanmedian0(stack)
    return out


def running_median_at(img, size, where, mask=None, chunk=200000):
    """running_median(img, size, hole=0, mask) evaluated only at the pixels
    `where` (NaN elsewhere): much cheaper when they are few."""
    a = np.asarray(img, np.float32).copy()
    if mask is not None:
        a[mask] = np.nan
    ny, nx = a.shape
    h = size // 2
    pad = np.full((ny + 2 * h, nx), np.nan, np.float32)
    pad[h:h + ny] = a
    out = np.full((ny, nx), np.nan, np.float32)
    ys, xs = np.nonzero(where)
    offs = np.arange(-h, h + 1)
    for i in range(0, len(ys), chunk):
        y, x = ys[i:i + chunk], xs[i:i + chunk]
        stack = pad[h + y[None, :] + offs[:, None], x[None, :]]
        out[y, x] = _nanmedian0(stack)
    return out


def _nanmedian0(stack):
    """Median along axis 0 ignoring NaN (NaN where all are NaN): sort (NaN
    go last), then take the middle of the n valid values. Several times
    faster than np.nanmedian for this shape."""
    n = np.isfinite(stack).sum(0)
    srt = np.sort(stack, axis=0)
    lo = np.clip((n - 1) // 2, 0, stack.shape[0] - 1)
    hi = np.clip(n // 2, 0, stack.shape[0] - 1)
    a = np.take_along_axis(srt, lo[None], 0)[0]
    b = np.take_along_axis(srt, hi[None], 0)[0]
    with nan_ok():
        med = 0.5 * (a + b)
    med[n == 0] = np.nan
    return med


def median_continuum(data, err, bad, size=SIZE, hole=HOLE, sn=SN,
                     smooth=SMOOTH, fill=FILL, hole2=HOLE2, alg=ALG):
    """Two-pass continuum estimate (see module docstring). Returns
    (continuum, line_mask) where line_mask flags the pixels excluded in the
    second pass.

    smooth > 0 (alg 2): the per-pixel S/N map of the first-pass residual,
    (data - c1) / err, is smoothed with a Gaussian of that sigma and cut at
    `sn` (A. L. Danhaive, PR #23; smoothing a unit-variance map lowers its
    noise to ~0.28, so the cut picks out coherent features only); alg 1:
    the cut is on the S/N of the smoothed residual itself (its own
    variance); smooth = 0: the cut is on single pixels and the mask is
    grown by one row along the dispersion.
    fill > 0: masked pixels are replaced by a running median of length
    `fill` (masked pixels excluded) before the second pass, instead of
    being left out of it."""
    data = np.asarray(data, np.float32)
    err = np.asarray(err, np.float32)
    badm = np.asarray(bad, bool) | ~np.isfinite(data)
    c1 = running_median(data, size, hole, mask=badm)
    res = np.where(badm | ~np.isfinite(c1), 0.0, data - c1)
    with nan_ok():
        var = np.where(badm | ~np.isfinite(err), 0.0, err.astype(np.float64)
                       ** 2)
    if smooth > 0 and alg == 2:
        from scipy.ndimage import gaussian_filter
        with nan_ok():
            s1 = np.where(badm | ~(var > 0), 0.0,
                          res / np.sqrt(np.where(var > 0, var, 1.0)))
        snr = gaussian_filter(s1, smooth, mode="constant")
        line = (snr > sn) & ~badm
    elif smooth > 0:
        from scipy.ndimage import gaussian_filter
        r = np.arange(-int(np.ceil(4 * smooth)), int(np.ceil(4 * smooth)) + 1)
        k = np.exp(-0.5 * (r / smooth) ** 2)
        k /= k.sum()
        w = (~badm).astype(np.float64)
        sw = gaussian_filter(w, smooth, mode="constant")
        with nan_ok():
            # normalised (bad pixels left out) smoothing of the residual,
            # and the variance of that weighted mean
            rs = gaussian_filter(res.astype(np.float64), smooth,
                                 mode="constant") / sw
            from scipy.ndimage import convolve1d
            vs = convolve1d(convolve1d(var, k ** 2, axis=0, mode="constant"),
                            k ** 2, axis=1, mode="constant") / sw ** 2
            snr = rs / np.sqrt(vs)
        line = np.isfinite(snr) & (snr > sn) & ~badm
    else:
        with nan_ok():
            snr = res / np.sqrt(var)
        line = np.isfinite(snr) & (snr > sn) & ~badm
        # grow the mask by one pixel along the dispersion (line wings)
        line[1:] |= line[:-1].copy()
        line[:-1] |= line[1:].copy()
    if fill > 0:
        cf = running_median_at(data, fill, line, mask=badm | line)
        filled = np.where(line & np.isfinite(cf), cf, data)
        c2 = running_median(filled, size, hole2,
                            mask=badm | (line & ~np.isfinite(cf)))
    else:
        c2 = running_median(data, size, hole2, mask=badm | line)
    # where masking removed everything, fall back to the first pass
    c2 = np.where(np.isfinite(c2), c2, c1)
    return c2, line
