"""Combining spectra and line measurements across exposures and roll
angles.

Within one exposure group (detector + roll) all exposures share a source
catalog. Across groups (different roll angles, or detectors), sources are
associated on the sky (`associate`), giving a field-level ID; their 1D
spectra are resampled onto a common wavelength grid and stacked with
inverse-variance weights (`stack_spectra`).
"""
import numpy as np

from .util import nan_ok

DLAM = 10.87          # Å; mean grism dispersion, the stack's pixel size


def common_grid(waves, dlam=DLAM):
    """Regular wavelength grid spanning all finite input wavelengths."""
    lo = min(np.nanmin(w) for w in waves if np.isfinite(w).any())
    hi = max(np.nanmax(w) for w in waves if np.isfinite(w).any())
    return np.arange(np.floor(lo / dlam) * dlam, hi + dlam, dlam)


def resample(wave, flam, err, grid):
    """Linear resampling of a spectrum and its 1-sigma errors onto `grid`.
    Error is interpolated as a standard deviation (neighbouring output
    pixels become correlated, as for any resampling). Points outside the
    input's coverage, or next to its gaps, are NaN."""
    w = np.asarray(wave, float)
    f = np.asarray(flam, float)
    e = np.asarray(err, float)
    ok = np.isfinite(w) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    if ok.sum() < 2:
        nan = np.full(len(grid), np.nan)
        return nan, nan.copy()
    o = np.argsort(w[ok])
    wo, fo, eo = w[ok][o], f[ok][o], e[ok][o]
    fi = np.interp(grid, wo, fo, left=np.nan, right=np.nan)
    ei = np.interp(grid, wo, eo, left=np.nan, right=np.nan)
    # do not bridge gaps (masked rows) wider than 2.5 input pixels
    d = np.diff(wo)
    step = np.median(d) if d.size else DLAM
    j = np.clip(np.searchsorted(wo, grid), 1, len(wo) - 1)
    gap = (wo[j] - wo[j - 1]) > 2.5 * step
    fi[gap] = np.nan
    ei[gap] = np.nan
    return fi, ei


def stack_spectra(spectra, grid=None, dlam=DLAM):
    """Inverse-variance weighted mean of several spectra.

    spectra: list of (wave, flam, err) [observed Å, f_lambda, 1-sigma].
    Returns dict(wave, flam, err, n) on a common grid; n = number of input
    spectra contributing to each pixel."""
    spectra = [s for s in spectra if np.isfinite(np.asarray(s[0], float)
                                                 ).any()]
    if not spectra:
        return None
    if grid is None:
        grid = common_grid([np.asarray(s[0], float) for s in spectra], dlam)
    num = np.zeros(len(grid))
    den = np.zeros(len(grid))
    n = np.zeros(len(grid), int)
    for w, f, e in spectra:
        fi, ei = resample(w, f, e, grid)
        ok = np.isfinite(fi) & np.isfinite(ei) & (ei > 0)
        wt = np.where(ok, 1.0 / np.where(ok, ei, 1.0) ** 2, 0.0)
        num += np.where(ok, fi, 0.0) * wt
        den += wt
        n += ok
    with nan_ok():
        flam = num / den
        err = 1.0 / np.sqrt(den)
    flam[den <= 0] = np.nan
    err[den <= 0] = np.nan
    return dict(wave=grid, flam=flam, err=err, n=n)
