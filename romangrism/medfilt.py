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
  2. Pixels of the first-pass residual with S/N > `sn` (emission lines,
     and anything else compact and bright) are masked, and the median is
     recomputed without them, which improves the continuum next to lines.

Defaults 71 px and a 10 px hole (~770 A and ~110 A on the Roman grism) as
used for FRESCO. Known limitation (EIGER): a long kernel over-smooths the
continuum where it changes quickly, notably at the ends of each trace.
"""
import numpy as np

from .util import nan_ok

SIZE = 71
HOLE = 10
SN = 3.0


def _offsets(size, hole):
    h = size // 2
    d = np.arange(-h, h + 1)
    return d[np.abs(d) > hole // 2]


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


def median_continuum(data, err, bad, size=SIZE, hole=HOLE, sn=SN):
    """Two-pass continuum estimate (see module docstring). Returns
    (continuum, line_mask) where line_mask flags the pixels excluded in the
    second pass."""
    data = np.asarray(data, np.float32)
    badm = np.asarray(bad, bool) | ~np.isfinite(data)
    c1 = running_median(data, size, hole, mask=badm)
    with nan_ok():
        snr = (data - c1) / np.asarray(err, np.float32)
    line = np.isfinite(snr) & (snr > sn)
    # grow the mask by one pixel along the dispersion (line wings)
    line[1:] |= line[:-1].copy()
    line[:-1] |= line[1:].copy()
    c2 = running_median(data, size, hole, mask=badm | line)
    # where masking removed everything, fall back to the first pass
    c2 = np.where(np.isfinite(c2), c2, c1)
    return c2, line
