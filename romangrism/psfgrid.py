"""Wavelength-dependent grism PSF from an STPSF grid (issue #17).

The forward model disperses each source's direct-image stamp, which is an
image in the reference band (F106 by default) and so carries that band's
PSF. The grism PSF is narrower or wider than that at each wavelength
(STPSF on WFI01: FWHM 1.0 px at 1 um, 1.65 px at 1.9 um; 80 % energy within
2.1 and 3.2 px). Here, for a few basis wavelengths, a matching kernel M
turns the reference-band PSF into the grism PSF (M = P_grism / P_ref in
Fourier space, Tikhonov-regularised); a stamp convolved with M looks as the
source would through the grism at that wavelength. Between basis
wavelengths the forward model interpolates linearly.

The grid comes from scripts/build_psf_grid.py (STPSF, run once per
detector): data/psf/stpsf_grid_<detector>.npz, looked for in
$ROMANGRISM_PSF_DIR, ./data/psf and <repo>/data/psf. Without it the forward
model keeps its Gaussian approximation.

On the WFI01 grid (detector centre) the kernels reproduce the grism PSF to
about 1 % (r.m.s. relative to it) at every wavelength, and linear
interpolation between basis wavelengths 0.25 um apart adds at most 1 %;
the Gaussian approximation they replace was off by 6 % at 1 um and 35 % at
2 um. The kernels do not amplify noise (sqrt(sum M^2) <= 1.04).
"""
import os
from functools import lru_cache

import numpy as np

BASIS_STEP_UM = 0.25     # basis wavelengths 0.95, 1.20, ... 2.00 um
REG = 1e-3               # regularisation, relative to max |P_ref|^2
KERNEL_PX = 31           # matching-kernel size [detector px]
FFT_PX = 64


def search_dirs():
    d = []
    if os.environ.get("ROMANGRISM_PSF_DIR"):
        d.append(os.environ["ROMANGRISM_PSF_DIR"])
    d.append(os.path.join("data", "psf"))
    d.append(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "data", "psf"))
    return d


def find_grid(detector):
    for d in search_dirs():
        p = os.path.join(d, f"stpsf_grid_{detector}.npz")
        if os.path.exists(p):
            return p
    return None


def _bin(a, ov):
    n = a.shape[-1] // ov
    return a.reshape(*a.shape[:-2], n, ov, n, ov).sum((-1, -3))


def matching_kernel(pr, pg, reg=REG, n=FFT_PX, crop=KERNEL_PX):
    """Kernel M (crop x crop, sum 1) with pr * M ~ pg; both PSFs
    detector-sampled and centred alike."""
    P = np.zeros((n, n))
    Q = np.zeros((n, n))
    m = pr.shape[0]
    P[:m, :m] = pr
    Q[:m, :m] = pg
    Fp = np.fft.fft2(P)
    Fq = np.fft.fft2(Q)
    K = np.real(np.fft.ifft2(Fq * np.conj(Fp)
                             / (np.abs(Fp) ** 2 + reg * np.abs(Fp).max() ** 2)))
    K = np.fft.fftshift(K)
    c, h = n // 2, crop // 2
    K = K[c - h:c + h + 1, c - h:c + h + 1]
    return K / K.sum()


@lru_cache(maxsize=8)
def kernels(path, ref_band):
    """dict(pos=(npos, 2) detector x, y; waves_A=(nb,) basis wavelengths;
    K=(npos, nb, KERNEL_PX, KERNEL_PX) matching kernels; meta)."""
    z = np.load(path)
    bands = [str(b) for b in z["bands"]]
    if ref_band not in bands:
        raise ValueError(f"{path} has no PSF for the reference band "
                         f"{ref_band} (it has {', '.join(bands)})")
    ov = int(z["oversample"])
    waves = np.asarray(z["waves_um"], float)
    base = np.round(np.unique(np.r_[np.arange(waves[0], waves[-1] + 1e-9,
                                              BASIS_STEP_UM), waves[-1]]), 4)
    idx = [int(np.argmin(np.abs(waves - b))) for b in base]
    G = _bin(np.asarray(z["grism"][:, idx], float), ov)
    I = _bin(np.asarray(z["imaging"][:, bands.index(ref_band)], float), ov)
    G /= G.sum((2, 3), keepdims=True)
    I /= I.sum((1, 2), keepdims=True)
    npos, nb = G.shape[:2]
    K = np.zeros((npos, nb, KERNEL_PX, KERNEL_PX), np.float32)
    for p in range(npos):
        for b in range(nb):
            K[p, b] = matching_kernel(I[p], G[p, b])
    meta = {k: str(z[k]) for k in ("detector", "grism_filter",
                                   "stpsf_version", "created") if k in z}
    return dict(pos=np.asarray(z["positions"], float),
                waves_A=waves[idx] * 1e4, K=K, meta=meta,
                path=os.path.abspath(path))


def with_reference(pk, pr):
    """The kernels of `pk` rebuilt against a measured reference-band PSF
    `pr` (odd size, centred, e.g. forward.empirical_psf of the stamps'
    image) instead of STPSF's: the stamps then keep no trace of how their
    own PSF differs from the ideal one."""
    z = np.load(pk["path"])
    ov = int(z["oversample"])
    waves = np.asarray(z["waves_um"], float)
    idx = [int(np.argmin(np.abs(waves - w / 1e4))) for w in pk["waves_A"]]
    G = _bin(np.asarray(z["grism"][:, idx], float), ov)
    G /= G.sum((2, 3), keepdims=True)
    n = G.shape[-1]
    P = np.zeros((n, n))
    h, c = pr.shape[0] // 2, n // 2
    m = min(h, c)
    P[c - m:c + m + 1, c - m:c + m + 1] = pr[h - m:h + m + 1, h - m:h + m + 1]
    P /= P.sum()
    K = np.zeros_like(pk["K"])
    for p in range(G.shape[0]):
        for b in range(G.shape[1]):
            K[p, b] = matching_kernel(P, G[p, b])
    out = dict(pk)
    out["K"] = K
    out["reference"] = "measured"
    return out


def hat_weights(lam, waves):
    """(nb, len(lam)) linear-interpolation weights of `lam` on the basis
    wavelengths (constant beyond the ends); they sum to 1."""
    lam = np.clip(np.asarray(lam, float), waves[0], waves[-1])
    W = np.zeros((len(waves), len(lam)))
    k = np.clip(np.searchsorted(waves, lam), 1, len(waves) - 1)
    t = (lam - waves[k - 1]) / (waves[k] - waves[k - 1])
    np.add.at(W, (k - 1, np.arange(len(lam))), 1 - t)
    np.add.at(W, (k, np.arange(len(lam))), t)
    return W


def nearest_position(pos, x, y):
    d = (np.asarray(x, float)[:, None] - pos[None, :, 0]) ** 2 + \
        (np.asarray(y, float)[:, None] - pos[None, :, 1]) ** 2
    return np.argmin(d, axis=1)
