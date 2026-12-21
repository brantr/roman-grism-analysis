"""Forward model of a full grism exposure as the sum of all detected
sources' dispersed images, plus a structured background.

Each source:
  * spectrum f_lambda from its direct-image photometry (log-linear
    interpolation of f_nu between the F106, F158 and F213 band centres,
    in absolute units via the L2 conversions), optionally replaced later by
    a fitted spectrum;
  * morphology from its F106 segmentation stamp (saturated stars: an
    empirical PSF built from bright unsaturated stars);
  * dispersed along its own trace with its own wavelength map lambda(r')
    (geometry.Geometry: the official in-flight optical model per source,
    issue #14, or the legacy empirical trace and global map), through the
    in-flight grism response (legacy: pre-flight effective area x a global
    throughput ratio).
"""
import os

import asdf
import numpy as np
from scipy.signal import fftconvolve

from . import CALIB_VERSION
from . import refdata
from . import sensitivity as sv
from . import trace as tr
from .util import load_json, nan_ok

NROW = 880          # rows of each dispersed kernel (trace ~840 + margin)
RPAD = 20           # rows before the blue edge included in the kernel


# ------------------------------------------------------------ photometry
def band_conversions(paths):
    """Jy per data unit (per DN/s, or per MJy/sr when the L2 data have
    been flux-calibrated by the pipeline) for each band, from the L2
    photometry metadata."""
    from . import io as rio_
    out = {}
    for el, path in paths.items():
        with asdf.open(path, lazy_load=True) as af:
            ph = af.tree["roman"]["meta"]["photometry"]
            c = ph["conversion_megajanskys"]
            pa = ph["pixel_area"]
        if pa is None:
            continue
        if rio_.data_units(path) == "MJy/sr":
            out[el] = float(pa) * 1e6
        elif c is not None:
            out[el] = float(c) * float(pa) * 1e6
    return out


def source_flam(t, jy_per_dn, wave_A, floor_frac=0.02):
    """f_lambda [erg/s/cm2/A] on `wave_A` for every source (nsrc x nw).

    log-linear interpolation of f_nu in ln(lambda) between the centres of
    whatever filters are available (the wide F146 is used as an anchor only
    if fewer than two other filters exist), flat f_nu beyond the outermost
    bands; a single filter gives a flat f_nu spectrum. Non-positive band
    fluxes are set to a small floor relative to the source's F146 (or
    brightest) flux."""
    bands = [b for b in tr.bands_in(t) if b in jy_per_dn]
    if not bands:
        raise ValueError("no filter with a flux conversion for the SEDs")
    narrow = [b for b in bands if b != "F146"]
    use = narrow if len(narrow) >= 2 else bands
    lc = np.array([tr.LAMBDA_C[b] * 1e4 for b in use])
    fnu = np.vstack([np.asarray(t["flux_" + b], float) * jy_per_dn[b]
                     for b in use]).T                          # Jy
    if "F146" in bands:
        ref = np.asarray(t["flux_F146"], float) * jy_per_dn["F146"]
    else:
        ref = np.full(len(t), np.nan)
    with np.errstate(all="ignore"):
        best = np.nanmax(np.clip(fnu, 0, None), axis=1)
    ref = np.where(np.isfinite(ref) & (ref > 0), ref, best)
    ref = np.clip(np.nan_to_num(ref), 1e-12, None)
    fnu = np.where(np.isfinite(fnu) & (fnu > floor_frac * ref[:, None]),
                   fnu, floor_frac * ref[:, None])
    wave_A = np.asarray(wave_A, float)
    w2 = wave_A if wave_A.ndim == 2 else np.broadcast_to(
        wave_A, (len(t), len(wave_A)))
    out = np.empty(w2.shape)
    if len(use) == 1:
        out[:] = fnu[:, :1]
    else:
        lnl = np.log(lc)
        lnw = np.log(np.clip(w2, lc[0], lc[-1]))
        lnf = np.log(fnu)
        for k in range(len(t)):
            out[k] = np.exp(np.interp(lnw[k], lnl, lnf[k]))
    # Jy -> erg/s/cm2/Hz -> erg/s/cm2/A
    return out * 1e-23 * sv.C_ANG / w2 ** 2


def ref_xy(t):
    """Source positions in the reference (direct-image) frame."""
    if "x_ref" in t.colnames:
        return np.asarray(t["x_ref"], float), np.asarray(t["y_ref"], float)
    return np.asarray(t["x"], float), np.asarray(t["y"], float)


def load_reference(outdir, t):
    """(reference image, background-subtracted reference, segmentation)
    for a per-exposure source table (group coadd if available)."""
    from astropy.io import fits

    from . import detect as det
    from . import frames as fr
    group = t.meta.get("GROUP")
    band = tr.ref_band(t)
    ref = fr.load_direct(outdir, group, band)
    segm = fits.getdata(os.path.join(outdir, f"segm_{group}.fits"))
    bkg, _ = det.background(ref, mask=segm > 0)
    return ref, np.nan_to_num(ref.data - bkg), segm


def row_response(lam_blue_A, thr, ratio=0.95, nrow=NROW, rpad=RPAD):
    """Rows r' (relative to the blue edge), their wavelengths, and the
    grism response R(r') such that DN/s per row = f_lambda(lambda) * R."""
    rp = np.arange(nrow, dtype=float) - rpad
    lam = sv.lambda_of_rprime(np.clip(rp, 0, None), lam_blue_A)
    lam = np.where(rp < 0, lam_blue_A + rp * 10.8, lam)    # extrapolate
    D = np.interp(lam / 10.0, *refdata.grism_dispersion_center()) * 10.0
    A = np.interp(lam, thr.wave_A, thr.area["Grism_1stOrder"], left=0,
                  right=0)
    R = A * lam / (sv.H_CGS * sv.C_ANG) * D / thr.gain * ratio
    R[~np.isfinite(R)] = 0.0
    return rp, lam, R


# --------------------------------------------------------------- stamps
def empirical_psf(ref_sub, t, size=41, nmax=40):
    """Median normalised stamp of bright, unsaturated, isolated stars."""
    sat = tr.saturated_any(t)
    fr_ = np.asarray(t["flux_" + tr.ref_band(t)])
    sel = np.where(tr.point_like(t, include_saturated=False)
                   & ~sat & (fr_ > 150))[0]
    sel = sel[np.argsort(-fr_[sel])][:nmax]
    h = size // 2
    stack = []
    ny, nx = ref_sub.shape
    xr, yr = ref_xy(t)
    for i in sel:
        xc, yc = int(round(xr[i])), int(round(yr[i]))
        if h <= xc < nx - h and h <= yc < ny - h:
            s = ref_sub[yc - h:yc + h + 1, xc - h:xc + h + 1].astype(float)
            tot = np.nansum(s)
            if tot > 0:
                stack.append(s / tot)
    psf = np.nanmedian(np.array(stack), axis=0)
    psf = np.clip(np.nan_to_num(psf), 0, None)
    return psf / psf.sum(), len(stack)


def source_stamp(i, t, segm, ref_sub, psf, saturated, satmask=None,
                 grow=2, ring=4):
    """(stamp normalised to sum 1, x0, y0) for source index i.

    Saturated sources: with `satmask` (saturated pixels of the reference
    image), the stamp is the source's own segment, as for any other
    source, with only the saturated core (grown by `grow` px) replaced by
    the empirical PSF, centred on each saturated blob and scaled to the
    unsaturated pixels in a `ring` px band around it; so the halo and any
    light outside the PSF stamp stay in the model. Without `satmask`, or if
    no unsaturated ring is left, the PSF stamp replaces the whole source."""
    from scipy.ndimage import binary_dilation, label
    y0, y1 = int(t["bbox_ymin"][i]), int(t["bbox_ymax"][i]) + 1
    x0, x1 = int(t["bbox_xmin"][i]), int(t["bbox_xmax"][i]) + 1
    lab = int(t["id"][i])
    seg = segm[y0:y1, x0:x1] == lab
    s = np.clip(np.where(seg, np.nan_to_num(ref_sub[y0:y1, x0:x1]), 0.0),
                0, None)
    if saturated and satmask is not None:
        cores, n = label(binary_dilation(satmask[y0:y1, x0:x1] & seg,
                                         iterations=grow))
        h = psf.shape[0] // 2
        for k in range(1, n + 1):           # one PSF per saturated blob
            core = cores == k
            band = binary_dilation(core, iterations=ring) & ~core & seg & (
                cores == 0)
            yy, xx = np.nonzero(core)
            yc, xc = int(round(yy.mean())), int(round(xx.mean()))
            P = np.zeros(s.shape)
            ya, yb = max(yc - h, 0), min(yc + h + 1, s.shape[0])
            xa, xb = max(xc - h, 0), min(xc + h + 1, s.shape[1])
            P[ya:yb, xa:xb] = psf[ya - yc + h:yb - yc + h,
                                  xa - xc + h:xb - xc + h]
            den = float(np.sum(P[band] ** 2))
            if band.sum() > 10 and den > 0:
                s = np.where(core, max(np.sum(s[band] * P[band]) / den, 0)
                             * P, s)
        if n and s.sum() > 0:
            return s / s.sum(), x0, y0
    if saturated:
        h = psf.shape[0] // 2
        xr, yr = ref_xy(t[i:i + 1])
        return psf, int(round(xr[0])) - h, int(round(yr[0])) - h
    tot = s.sum()
    if tot <= 0:
        return None
    return s / tot, x0, y0


# ----------------------------------------------------------- dispersion
# extra cross-dispersion blur relative to the F106 morphology: the PSF
# core grows ~ lambda; sigma_extra = SIGMA0 * sqrt((lambda/1.06um)^2 - 1),
# measured from bright-star traces (docs/findings.md)
SIGMA0_PX = 0.44
LANCZOS_A = 3          # taps on each side of the sub-pixel trace shift
LAMBDA_REF_A = 10600.0


def dispersion_kernel(counts, dx, tilt, lo, lam=None, sigma0=SIGMA0_PX,
                      xgrid=None):
    """2D kernel placing the dispersed 1D spectrum relative to a direct-
    image pixel. counts[k] are DN/s for kernel row k, i.e. r' = k - RPAD;
    lam[k] (Angstrom) sets the extra cross-dispersion blur. The trace
    centre is dx + tilt * (row offset), or, with `xgrid` (the trace-centre
    offset at each kernel row, curvature included), xgrid + dx.

    Returns (kernel, kx0, ky0): kernel[j, i] is added at detector offset
    (kx0 + i, ky0 + j) from the source pixel."""
    nrow = len(counts)
    ky0 = int(np.floor(lo)) - RPAD
    # counts at integer detector rows: r' = (ky0 + j) - lo
    rp_needed = (ky0 + np.arange(nrow + 1)) - lo
    rp_grid = np.arange(nrow) - RPAD
    c = np.interp(rp_needed, rp_grid, counts, left=0, right=0)
    if xgrid is not None:
        xoff = dx + np.interp(rp_needed, rp_grid, xgrid)
    else:
        xoff = dx + tilt * (ky0 + np.arange(nrow + 1))
    if lam is not None and sigma0 > 0:
        lr = np.interp(rp_needed, rp_grid, lam)
        sig = sigma0 * np.sqrt(np.clip((lr / LAMBDA_REF_A) ** 2 - 1, 0,
                                       None))
    else:
        sig = np.zeros(nrow + 1)
    hw = max(int(np.ceil(3 * sig.max())) + 1, LANCZOS_A)
    kx0 = int(np.floor(xoff.min())) - hw
    width = int(np.floor(xoff.max())) - kx0 + hw + 2
    cols = np.arange(width) + kx0                      # column offsets
    # pixel-integrated Gaussian, or, when sig ~ 0, a Lanczos sub-pixel shift
    # (linear 2-tap interpolation would blur the core by up to 0.5 px rms)
    K = np.zeros((nrow + 1, width))
    small = sig < 0.15
    rows = np.arange(nrow + 1)
    if small.any():
        xi = np.floor(xoff[small]).astype(int) - kx0
        fx = xoff[small] - np.floor(xoff[small])
        taps = np.arange(1 - LANCZOS_A, LANCZOS_A + 1)
        w = np.sinc(taps[None, :] - fx[:, None]) * np.sinc(
            (taps[None, :] - fx[:, None]) / LANCZOS_A)
        w /= w.sum(1, keepdims=True)
        for k, tp in enumerate(taps):
            K[rows[small], xi + tp] += c[small] * w[:, k]
    if (~small).any():
        from scipy.special import erf
        xo = xoff[~small][:, None]
        sg = sig[~small][:, None] * np.sqrt(2)
        lo_e = erf((cols[None, :] - 0.5 - xo) / sg)
        hi_e = erf((cols[None, :] + 0.5 - xo) / sg)
        w = 0.5 * (hi_e - lo_e)
        w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
        K[rows[~small]] = c[~small][:, None] * w
    return K, kx0, ky0


def add_to_image(img, arr, x0, y0):
    ny, nx = img.shape
    h, w = arr.shape
    xa, ya = max(x0, 0), max(y0, 0)
    xb, yb = min(x0 + w, nx), min(y0 + h, ny)
    if xa >= xb or ya >= yb:
        return False
    img[ya:yb, xa:xb] += arr[ya - y0:yb - y0, xa - x0:xb - x0]
    return True


# Smooth spectral-shape correction of the bright (refined) sources, issue
# #18: up to a 3rd-order polynomial in wavelength (scaled to [-1, 1] over
# SHAPE_LAM_A), as grizli's refine step (poly_order=3). The order drops for
# sources whose amplitude S/N cannot support it.
SHAPE_ORDER = 3
SHAPE_LAM_A = (9800.0, 19300.0)
SHAPE_SNR_MIN = {1: 30.0, 3: 100.0}


class ForwardModel:
    def __init__(self, t, segm, ref_sub, models, jy_per_dn, lam_blue_A,
                 thr, ratio=None, shape=(4088, 4088), zeroth=None, geo=None,
                 resp=None, psf_grid=None, psf_ref="measured", satmask=None):
        """geo: geometry.Geometry (default: legacy, from `models` and
        `lam_blue_A`); resp: f(lambda) -> DN/s per A per flam (default: the
        in-flight response with the official geometry, else pre-flight).
        ratio: throughput ratio applied to it (default 1 with the in-flight
        response, which needs no extra factor; 0.95 with the pre-flight
        one). psf_grid: path of an STPSF grid (psfgrid.py, issue #17); the
        grism PSF at each wavelength then replaces the Gaussian
        cross-dispersion blur. psf_ref: the reference-band PSF the
        matching kernels start from, 'measured' (default: the stars of the
        stamps' own image, which is broader than STPSF's ideal PSF) or
        'stpsf'."""
        from .geometry import Geometry
        self.t = t
        self.segm = segm
        self.ref_sub = ref_sub
        self.satmask = satmask        # saturated pixels of the reference
        self.models = models
        self.shape = shape
        # the empirical PSF replaces a source's own stamp only where that
        # stamp is clipped: saturated in the stamp (reference) band. A
        # source saturated only in another band, such as a bright galaxy
        # saturated in F146, keeps its own shape (issue #19)
        self.sat = tr.saturated_in_stamp_band(t)
        self.psf, self.npsf = empirical_psf(ref_sub, t)
        self.pk = None
        if psf_grid is not None:
            from . import psfgrid
            self.pk = psfgrid.kernels(psf_grid, tr.ref_band(t))
            if psf_ref == "measured":
                self.pk = psfgrid.with_reference(self.pk, self.psf)
            self.kpos = psfgrid.nearest_position(
                self.pk["pos"], np.asarray(t["x"], float),
                np.asarray(t["y"], float))
        if geo is None:
            geo = Geometry(t, models=models, lam_blue_A=lam_blue_A)
        self.geo = geo
        if resp is None:
            resp = sv.response_function(getattr(thr, "detector", "WFI01"),
                                        thr, official=geo.official)
        if ratio is None:
            ratio = 1.0 if geo.official else 0.95
        self.ratio = float(ratio)
        # per source, on the common kernel rows r' = k - RPAD
        self.rp = np.arange(NROW, dtype=float) - RPAD
        self.lam = geo.lam_grid(self.rp).astype(np.float32)      # (n, nrow)
        D = geo.disp_grid(self.rp)
        self.R = (resp(self.lam) * D * self.ratio).astype(np.float32)
        self.R[~np.isfinite(self.R)] = 0.0
        self.xgrid = geo.xoff_grid(self.rp).astype(np.float32)
        self.flam = source_flam(t, jy_per_dn, self.lam).astype(np.float32)
        self.counts = self.flam * self.R          # DN/s per row (nsrc, nrow)
        # smooth spectral-shape correction of bright sources (issue #18):
        # counts = counts0 * (1 + sum_k shape[k-1] * x^k), x the wavelength
        # scaled to [-1, 1] over SHAPE_LAM_A
        self.counts0 = self.counts.copy()
        self.xlam = np.clip((self.lam - 0.5 * (SHAPE_LAM_A[0] + SHAPE_LAM_A[1]))
                            / (0.5 * (SHAPE_LAM_A[1] - SHAPE_LAM_A[0])),
                            -1.0, 1.0).astype(np.float32)
        self.shape_coef = np.zeros((len(t), SHAPE_ORDER), np.float32)
        self.shape_order = np.zeros(len(t), np.int16)
        self.scale = np.ones(len(t))
        self.xshift = np.zeros(len(t))      # cross-dispersion re-centring
        x, y = np.asarray(t["x"]), np.asarray(t["y"])
        # offset of each source between the reference (stamp) frame and this
        # grism exposure's frame: integer part moves the stamp, the fraction
        # goes into the dispersion kernel
        xr, yr = ref_xy(t)
        self.oxi = np.round(x - xr).astype(int)
        self.oyi = np.round(y - yr).astype(int)
        self.ofx = (x - xr) - self.oxi
        self.ofy = (y - yr) - self.oyi
        self.dx = geo.dx
        self.tilt = geo.tilt
        self.lo = geo.lo
        self.cache = {}
        # zeroth order: dict(dx, dy polynomial models, frac) or None
        self.zeroth = zeroth
        if zeroth is not None:
            self.z_dx = tr.eval_poly(zeroth["dx"], x, y)
            self.z_dy = tr.eval_poly(zeroth["dy"], x, y)

    def source_image(self, i):
        """List of (array, x0, y0) pieces for source i at unit scale:
        the first-order trace and (if modelled) the zeroth-order image."""
        st = source_stamp(i, self.t, self.segm, self.ref_sub, self.psf,
                          bool(self.sat[i]), self.satmask)
        if st is None:
            return []
        stamp, sx0, sy0 = st
        sx0 += int(self.oxi[i])               # reference -> grism frame
        sy0 += int(self.oyi[i])
        # DX, LO, TILT are evaluated at the source centroid and applied to
        # every stamp pixel
        if self.pk is not None:
            arr, ox, oy = self._dispersed_psf(i, stamp)
            pieces = [(arr, sx0 + ox, sy0 + oy)]
            self._add_zeroth(i, stamp, sx0, sy0, pieces)
            return pieces
        if self.geo.official:
            K, kx0, ky0 = dispersion_kernel(
                self.counts[i], self.xshift[i] + self.ofx[i], 0.0,
                self.lo[i] + self.ofy[i], lam=self.lam[i],
                xgrid=self.xgrid[i])
        else:
            K, kx0, ky0 = dispersion_kernel(self.counts[i],
                                            self.dx[i] + self.xshift[i]
                                            + self.ofx[i], self.tilt[i],
                                            self.lo[i] + self.ofy[i],
                                            lam=self.lam[i])
        arr = fftconvolve(stamp, K, mode="full")
        arr[np.abs(arr) < 1e-12] = 0.0
        pieces = [(arr.astype(np.float32), sx0 + kx0, sy0 + ky0)]
        self._add_zeroth(i, stamp, sx0, sy0, pieces)
        return pieces

    def _dispersed_psf(self, i, stamp):
        """First-order image of source i with the STPSF grism PSF: the stamp
        convolved with the matching kernel of each basis wavelength,
        dispersed over the rows weighted to that wavelength (linear
        interpolation between basis wavelengths). Returns (array, x0, y0)
        offsets relative to the stamp origin."""
        from . import psfgrid
        pk = self.pk
        W = psfgrid.hat_weights(self.lam[i], pk["waves_A"])
        M = pk["K"][self.kpos[i]]
        h = M.shape[-1] // 2
        arr = None
        for b in range(len(pk["waves_A"])):
            if not np.any(W[b] > 0):
                continue
            cb = self.counts[i] * W[b]
            if self.geo.official:
                K, kx0, ky0 = dispersion_kernel(
                    cb, self.xshift[i] + self.ofx[i], 0.0,
                    self.lo[i] + self.ofy[i], lam=None, sigma0=0.0,
                    xgrid=self.xgrid[i])
            else:
                K, kx0, ky0 = dispersion_kernel(
                    cb, self.dx[i] + self.xshift[i] + self.ofx[i],
                    self.tilt[i], self.lo[i] + self.ofy[i], lam=None,
                    sigma0=0.0)
            sb = fftconvolve(stamp, M[b], mode="full")
            a = fftconvolve(sb, K, mode="full")
            arr = a if arr is None else arr + a
        arr[np.abs(arr) < 1e-12] = 0.0
        return arr.astype(np.float32), kx0 - h, ky0 - h

    def _add_zeroth(self, i, stamp, sx0, sy0, pieces):
        if self.zeroth is not None:
            f0 = self.zeroth["frac"] * self.counts[i].sum()
            zx = self.z_dx[i] + self.xshift[i] + self.ofx[i]
            zy = self.z_dy[i] + self.ofy[i]
            ix, iy = int(np.floor(zx)), int(np.floor(zy))
            fx, fy = zx - ix, zy - iy
            z = np.zeros((stamp.shape[0] + 1, stamp.shape[1] + 1))
            z[:-1, :-1] += stamp * (1 - fx) * (1 - fy)
            z[:-1, 1:] += stamp * fx * (1 - fy)
            z[1:, :-1] += stamp * (1 - fx) * fy
            z[1:, 1:] += stamp * fx * fy
            pieces.append(((f0 * z).astype(np.float32), sx0 + ix, sy0 + iy))

    def shape_factor(self, i, coef=None):
        """1 + sum_k coef[k-1] x^k on source i's kernel rows."""
        c = self.shape_coef[i] if coef is None else coef
        x = self.xlam[i]
        f = np.ones_like(x)
        for k, ck in enumerate(c, start=1):
            f = f + ck * x ** k
        return f

    def set_shape(self, i, coef, order=None):
        """Apply a shape correction to source i's model spectrum (the cached
        image, if any, must be rebuilt by the caller)."""
        c = np.zeros(SHAPE_ORDER, np.float32)
        c[:len(coef)] = coef
        self.shape_coef[i] = c
        self.shape_order[i] = (int(np.max(np.nonzero(c)[0]) + 1)
                               if np.any(c) else 0) if order is None else order
        self.counts[i] = self.counts0[i] * self.shape_factor(i)

    def _basis(self, i, order):
        """Unit-scale images of source i for counts0 * x^k, k = 0..order:
        list over k of pieces [(array, x0, y0), ...] (first order, then the
        zeroth order if modelled)."""
        keep = self.counts[i].copy()
        out = []
        try:
            for k in range(order + 1):
                self.counts[i] = self.counts0[i] * self.xlam[i] ** k
                out.append(self.source_image(i))
        finally:
            self.counts[i] = keep
        return out

    def refine_shapes(self, data, bkg, ivar, idx, order=None,
                      snr_min=None, fmin=0.3, fmax=3.0):
        """Fit each source's amplitude and a smooth correction to its model
        spectrum, a polynomial in wavelength of up to `order` (grizli's
        refine step with poly_order=3; issue #18), by weighted least squares
        against the data minus background and all other sources. The order
        drops (3 -> 1 -> 0) for sources whose amplitude S/N is below
        snr_min[order], or whose correction leaves [fmin, fmax] over the
        bandpass. Sources `idx` must be cached. Returns the order used per
        source in idx."""
        order = SHAPE_ORDER if order is None else order
        snr_min = SHAPE_SNR_MIN if snr_min is None else snr_min
        img = self.image
        ny, nx = self.shape
        used = np.zeros(len(idx), int)
        for n_, i in enumerate(idx):
            if not self.cache.get(i):
                continue
            B = self._basis(i, order)
            if not B or not B[0]:
                continue
            # pixel sets: each piece's footprint on the detector
            regs = []
            for (arr, x0, y0) in B[0]:
                h, w = arr.shape
                xa, ya = max(x0, 0), max(y0, 0)
                xb, yb = min(x0 + w, nx), min(y0 + h, ny)
                regs.append(None if xa >= xb or ya >= yb else
                            ((slice(ya, yb), slice(xa, xb)),
                             (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))))
            # current contribution of source i
            cur = [self.scale[i] * a for (a, _, _) in self.cache[i]]
            cols, rhs_parts, w_parts, others = [], [], [], []
            for p_, reg in enumerate(regs):
                if reg is None or p_ >= len(cur):
                    continue
                sl, ls = reg
                o = img[sl] - cur[p_][ls]
                others.append((p_, sl, ls, o))
                m0 = B[0][p_][0][ls]
                wv = ivar[sl] * (m0 > 1e-3 * max(float(m0.max()), 1e-30))
                w_parts.append(wv.ravel())
                rhs_parts.append((data[sl] - bkg[sl] - o).ravel())
                cols.append(np.stack([B[k][p_][0][ls].ravel()
                                      for k in range(order + 1)], 1))
            if not cols:
                continue
            A = np.concatenate(cols, 0).astype(np.float64)
            r = np.concatenate(rhs_parts).astype(np.float64)
            w = np.concatenate(w_parts).astype(np.float64)
            sel = w > 0
            A, r, w = A[sel], r[sel], w[sel]
            if len(r) < 50:
                continue
            for o_ in [o_ for o_ in (order, 1, 0) if o_ <= order]:
                Ao = A[:, :o_ + 1]
                N = Ao.T @ (Ao * w[:, None])
                try:
                    cov = np.linalg.inv(N)
                except np.linalg.LinAlgError:
                    continue
                a = cov @ (Ao.T @ (w * r))
                if not a[0] > 0:
                    continue
                snr = a[0] / np.sqrt(cov[0, 0])
                if o_ > 0 and snr < snr_min.get(o_, np.inf):
                    continue
                c = a[1:] / a[0]
                f = self.shape_factor(i, np.pad(c, (0, SHAPE_ORDER - len(c))))
                inband = self.R[i] > 0.05 * self.R[i].max()
                if o_ > 0 and (f[inband].min() < fmin
                               or f[inband].max() > fmax):
                    continue
                break
            else:
                continue
            a0 = float(np.clip(a[0], 0.05, 20.0))
            self.set_shape(i, c, order=o_)
            new = self.source_image(i)
            for p_, sl, ls, o in others:
                img[sl] = o + a0 * new[p_][0][ls]
            self.cache[i] = new
            self.scale[i] = a0
            used[n_] = o_
        return used

    def build(self, keep=None, progress=False):
        """Sum all sources. `keep`: indices whose images are cached for
        later refinement."""
        img = np.zeros(self.shape, np.float32)
        keep = set() if keep is None else set(int(k) for k in keep)
        n = len(self.t)
        for i in range(n):
            pieces = self.source_image(i)
            for arr, x0, y0 in pieces:
                add_to_image(img, self.scale[i] * arr, x0, y0)
            if i in keep:
                self.cache[i] = pieces
            if progress and i % 500 == 0:
                print(f"    {i}/{n}")
        self.image = img
        return img

    def refine_scales(self, data, bkg, ivar, idx, npass=3, clip=(0.05, 20)):
        """Gauss-Seidel least-squares update of per-source amplitudes for
        sources `idx` (must be cached), holding the others fixed. All of a
        source's pieces (first and zeroth order) share one amplitude."""
        img = self.image
        ny, nx = self.shape
        for _ in range(npass):
            for i in idx:
                parts = []
                for arr, x0, y0 in self.cache[i]:
                    h, w = arr.shape
                    xa, ya = max(x0, 0), max(y0, 0)
                    xb, yb = min(x0 + w, nx), min(y0 + h, ny)
                    if xa >= xb or ya >= yb:
                        continue
                    m = arr[ya - y0:yb - y0, xa - x0:xb - x0]
                    parts.append(((slice(ya, yb), slice(xa, xb)), m))
                if not parts:
                    continue
                num = den = 0.0
                others = []
                for sl, m in parts:
                    o = img[sl] - self.scale[i] * m
                    others.append(o)
                    r = data[sl] - bkg[sl] - o
                    wv = ivar[sl] * (m > 1e-3 * m.max())
                    num += float(np.sum(wv * m * r))
                    den += float(np.sum(wv * m * m))
                if den <= 0:
                    continue
                a = float(np.clip(num / den, clip[0], clip[1]))
                for (sl, m), o in zip(parts, others):
                    img[sl] = o + a * m
                self.scale[i] = a
        return img


    def recentre(self, data, bkg, idx, half=4, maxshift=3.0):
        """Measure each source's cross-dispersion offset between the data
        (minus background and all other sources) and its own first-order
        model, shift the model, and update the image and cache."""
        ny, nx = self.shape
        shifts = np.zeros(len(idx))
        for k, i in enumerate(idx):
            pieces = self.cache[i]
            if not pieces:      # no image (e.g. off a borrowed frame)
                continue
            arr, x0, y0 = pieces[0]
            own = self.scale[i] * arr
            h, w = own.shape
            xa, ya = max(x0, 0), max(y0, 0)
            xb, yb = min(x0 + w, nx), min(y0 + h, ny)
            if xa >= xb or ya >= yb:
                continue
            m = own[ya - y0:yb - y0, xa - x0:xb - x0]
            sl = (slice(ya, yb), slice(xa, xb))
            clean = data[sl] - bkg[sl] - (self.image[sl] - m)
            rs = m.sum(1)
            rows = np.where(rs > 0.2 * rs.max())[0]
            if len(rows) < 30:
                continue
            xx = np.arange(m.shape[1])
            d_all, wts = [], []
            for r in rows:
                cm = (m[r] * xx).sum() / m[r].sum()
                win = np.abs(xx - cm) <= half
                c = np.clip(clean[r, win], 0, None)
                if c.sum() <= 0:
                    continue
                cd = (c * xx[win]).sum() / c.sum()
                mm = m[r, win]
                cmw = (mm * xx[win]).sum() / mm.sum()
                d_all.append(cd - cmw)
                wts.append(rs[r])
            if len(d_all) < 30:
                continue
            d_all, wts = np.array(d_all), np.array(wts)
            # windowed centroids are biased toward the window centre:
            # scale up by ~1.5 (calibrated on a Gaussian of sigma ~1.3 px)
            sft = float(np.clip(1.5 * np.average(d_all, weights=wts),
                                -maxshift, maxshift))
            if abs(sft) < 0.05:
                continue
            for arr_, px0, py0 in pieces:            # remove old
                add_to_image(self.image, -self.scale[i] * arr_, px0, py0)
            self.xshift[i] += sft
            new = self.source_image(i)
            for arr_, px0, py0 in new:
                add_to_image(self.image, self.scale[i] * arr_, px0, py0)
            self.cache[i] = new
            shifts[k] = sft
        return shifts


# ----------------------------------------------------------- background
def column_background(resid, mask, block=128, xsmooth=3):
    """Background with vertical (column) structure: masked median per
    column in blocks of rows, smoothed slightly in x and interpolated in y.
    """
    ny, nx = resid.shape
    nb = int(np.ceil(ny / block))
    med = np.full((nb, nx), np.nan, np.float32)
    r = np.where(mask, np.nan, resid)
    for b in range(nb):
        sl = slice(b * block, min((b + 1) * block, ny))
        with nan_ok():     # fully masked columns -> NaN, filled below
            med[b] = np.nanmedian(r[sl], axis=0)
    # fill gaps along y with neighbours, then smooth in x
    for j in range(nx):
        col = med[:, j]
        ok = np.isfinite(col)
        if ok.sum() == 0:
            med[:, j] = 0.0
        elif ok.sum() < nb:
            med[:, j] = np.interp(np.arange(nb), np.where(ok)[0], col[ok])
    if xsmooth > 1:
        k = np.ones(xsmooth) / xsmooth
        med = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"),
                                  1, med)
    yc = (np.arange(nb) + 0.5) * block
    out = np.empty((ny, nx), np.float32)
    yy = np.arange(ny)
    for j in range(nx):
        out[:, j] = np.interp(yy, yc, med[:, j])
    return out


# ---------------------------------------------------------------- driver
def run(p, name, outdir="outputs", nrefine=400, ratio=None, niter=2,
        shape_order=None, psf="auto",
        use_zeroth=True, verbose=True):
    """Build the forward model for one grism exposure, fit the background
    and refine bright-source amplitudes. Writes model / background /
    residual images and per-source scales."""
    from astropy.io import fits
    from astropy.table import Table

    from . import detect as det
    from . import io as rio

    if shape_order is None:
        shape_order = SHAPE_ORDER
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    ref, ref_sub, segm = load_reference(outdir, t)
    from .geometry import load as load_geometry
    models = load_json(os.path.join(outdir, f"trace_{name}.json"))[
        "models"]
    cal = load_json(os.path.join(outdir, f"calib_{name}.json"))
    lam_blue = cal["adopted"]["lam_blue_edge_A"]
    jy = band_conversions({b: d["path"] for b, d in p["direct"].items()})
    thr = sv.Throughputs(p["detector"])
    geo = load_geometry(outdir, name, t)
    if verbose:
        print(f"  geometry: {geo.describe()}")

    zfile = os.path.join(outdir, f"zeroth_{name}.json")
    zeroth = load_json(zfile) if (use_zeroth and os.path.exists(
        zfile)) else None
    from . import psfgrid
    if psf in ("auto", "stpsf"):
        psf_grid = psfgrid.find_grid(p["detector"])
        if psf_grid is None and psf == "stpsf":
            raise FileNotFoundError(
                f"no STPSF grid for {p['detector']} in "
                f"{', '.join(psfgrid.search_dirs())}; run "
                "scripts/build_psf_grid.py")
    elif psf == "gaussian":
        psf_grid = None
    else:
        psf_grid = psf
    if verbose:
        print("  grism PSF: " + (f"STPSF grid {psf_grid}" if psf_grid else
                                 "Gaussian approximation (no STPSF grid "
                                 "found; scripts/build_psf_grid.py)"))
    psf_ref = os.environ.get("ROMANGRISM_PSF_REF", "measured")
    fm = ForwardModel(t, segm, ref_sub, models, jy, lam_blue, thr,
                      ratio=ratio, zeroth=zeroth, geo=geo,
                      psf_grid=psf_grid, psf_ref=psf_ref,
                      satmask=ref.saturated | ~np.isfinite(ref.data))
    ratio = fm.ratio
    tot = fm.counts.sum(1)
    bright = np.argsort(-tot)[:nrefine]
    refine = np.union1d(bright, np.where(fm.sat)[0]).astype(int)
    refine = refine[np.argsort(-tot[refine])]
    fm.build(keep=refine)

    g = rio.load(p["grism"]["path"])
    data = np.nan_to_num(g.data).astype(np.float32)
    bad = g.bad | ~np.isfinite(g.data)
    err = np.where(np.isfinite(g.err) & (g.err > 0), g.err, np.inf)
    ivar = np.where(bad, 0.0, 1.0 / err ** 2).astype(np.float32)

    sky_rms = 1.4826 * np.nanmedian(np.abs(data[~bad] - np.median(
        data[~bad])))
    for it in range(niter + 1):
        mask = bad | (fm.image > 0.5 * sky_rms)
        bkg = column_background(data - fm.image, mask)
        if it < niter:
            fm.refine_scales(data, bkg, ivar, refine)
            sh = fm.recentre(data, bkg, refine)
            fm.refine_scales(data, bkg, ivar, refine)
            if shape_order > 0:
                used = fm.refine_shapes(data, bkg, ivar, refine,
                                        order=shape_order)
                if verbose:
                    print(f"  iter {it}: spectral-shape correction: order "
                          f"3 for {np.sum(used == 3)}, 1 for "
                          f"{np.sum(used == 1)}, amplitude only for "
                          f"{np.sum(used == 0)} of {len(refine)} sources")
            if verbose:
                print(f"  iter {it}: recentred {np.sum(sh != 0)} sources, "
                      f"median |shift| {np.median(np.abs(sh[sh != 0])):.2f}"
                      f" px, max {np.max(np.abs(sh)):.2f}")
        if verbose:
            res = (data - bkg - fm.image)[~mask]
            print(f"  iter {it}: masked-sky residual rms "
                  f"{np.std(res):.4f} (sky rms {sky_rms:.4f}); "
                  f"median bright scale "
                  f"{np.median(fm.scale[refine]):.3f}")
    point = tr.point_like(t, include_saturated=True)
    stars = refine[point[refine] & (fm.sat[refine] | (
        tot[refine] * fm.scale[refine] > STAR_MIN_COUNTS))]
    starfix = star_traces(fm, data, bkg, ivar, stars)
    fm.image += starfix
    if verbose:
        print(f"  data-driven traces for {len(stars)} bright stars")
    resid = data - bkg - fm.image

    hdr = fits.Header()
    hdr["CALVER"] = CALIB_VERSION
    hdr["GRISM"] = os.path.basename(p["grism"]["path"])
    hdr["RATIO"] = (ratio, "throughput ratio applied to the response")
    hdr["PSFMODEL"] = ("stpsf" if psf_grid else "gaussian",
                       "grism PSF in the forward model")
    if psf_grid:
        hdr["PSFGRID"] = (os.path.basename(psf_grid), "STPSF grid file")
        hdr["PSFVERS"] = (fm.pk["meta"].get("stpsf_version", ""),
                          "STPSF version")
        hdr["PSFREF"] = (psf_ref, "reference-band PSF of the kernels")
    hdr["WLMODEL"] = ("official" if geo.official else "legacy",
                      "wavelength map / trace geometry")
    if geo.official:
        from . import optmodel
        hdr["OPTMODEL"] = optmodel.CONFIG
        hdr["OMCOMMIT"] = optmodel.COMMIT
        hdr["ABSFLUX"] = optmodel.ABSFLUX
    hdr["NREFINE"] = len(refine)
    hdr["SHAPEORD"] = (shape_order, "max order of the bright-source shape fit")
    hdr["ZEROTH"] = (zeroth is not None, "zeroth orders modelled")
    hdul = fits.HDUList([
        fits.PrimaryHDU(header=hdr),
        fits.ImageHDU(fm.image.astype(np.float32), name="MODEL"),
        fits.ImageHDU(bkg.astype(np.float32), name="BACKGROUND"),
        fits.ImageHDU(resid.astype(np.float32), name="RESIDUAL"),
        fits.ImageHDU(mask.astype(np.uint8), name="MASK"),
        fits.ImageHDU(starfix, name="STARFIX"),
    ])
    hdul.writeto(os.path.join(outdir, f"fmodel_{name}.fits"), overwrite=True)
    t["fm_scale"] = fm.scale
    t["fm_shape"] = fm.shape_coef
    t["fm_shape_order"] = fm.shape_order
    t["fm_refined"] = np.isin(np.arange(len(t)), refine)
    t["fm_counts_total"] = tot * fm.scale
    t["fm_xshift"] = fm.xshift
    on, con, z_on = source_diagnostics(fm)
    t["frac_on_detector"] = on
    t["contam_ratio"] = con
    t["zeroth_on_detector"] = z_on
    t["flag_edge"] = on < 0.9
    t.write(os.path.join(outdir, f"sources_{name}.fits"), overwrite=True)
    feats = unmodelled_features(resid, g.err, bad)
    feats.meta["NOTE"] = ("positive dispersion-aligned residuals with no "
                          "modelled source: off-image or missed sources")
    feats.write(os.path.join(outdir, f"unmodelled_{name}.fits"),
                overwrite=True)
    if verbose:
        print(f"  {np.sum(on < 0.9)} sources with >10% of trace off the "
              f"detector; median contam_ratio {np.nanmedian(con):.3f}; "
              f"{np.sum(con > 0.5)} with contam_ratio > 0.5; "
              f"{len(feats)} unmodelled trace-like features")
    return fm, data, bkg, resid, mask, refine


# ------------------------------------------------- bright-star traces
STAR_MIN_COUNTS = 1e4    # DN/s: point-like sources this bright, or saturated,
                         # get a data-driven first-order trace


def star_traces(fm, data, bkg, ivar, idx, half=25, smooth=41, niter=3,
                clip=5.0, sys=0.02):
    """Data-driven first-order traces of bright stars (optimal-extraction
    profile, Horne 1986), replacing their stamp-based models, which a
    saturated or undersampled direct image cannot get right to better than
    ~10 %. Stars whose traces overlap (centres within `half` / 2 columns
    over common rows) are fitted together, as one profile holding all their
    cores. For each star or group (brightest first), in a box of rows along
    the traces and columns within `half` of the trace centres: the data
    minus background and every other source's model; a cross-dispersion
    profile per detector column, the normalised data median-smoothed over
    `smooth` rows; the spectrum, row by row, its weighted least-squares
    amplitude (the stamp model's where a row has too few usable pixels, and
    at most 3x its peak). Pixels where other sources' models are
    significant, and > `clip` sigma outliers (cosmic rays, neighbours'
    lines; the noise includes a fraction `sys` of the model, so a bright
    core is not clipped for a small profile error), are left out of the
    fit. Returns the image to add to fm.image
    (data-driven minus stamp model)."""
    from scipy.ndimage import median_filter

    from .geometry import RP_VALID
    fix = np.zeros(fm.shape, np.float32)
    ny, nx = fm.shape
    rp = np.arange(*RP_VALID)
    rows = {i: fm.geo.y[i] + fm.geo.lo[i] + rp for i in idx}
    xc = {i: fm.geo.x_at_row(i, rows[i]) + fm.xshift[i] for i in idx}
    groups = []
    for i in idx:
        for gr in groups:
            j = gr[0]
            common = (rows[i] >= rows[j][0]) & (rows[i] <= rows[j][-1])
            if common.mean() > 0.5 and np.median(np.abs(
                    xc[i][common] - fm.geo.x_at_row(j, rows[i][common])
                    - fm.xshift[j])) < half / 2:
                gr.append(i)
                break
        else:
            groups.append([i])
    for gr in groups:
        r0 = max(int(min(rows[i][0] for i in gr)), 0)
        r1 = min(int(max(rows[i][-1] for i in gr)) + 1, ny)
        c0 = max(int(np.floor(min(xc[i].min() for i in gr))) - half, 0)
        c1 = min(int(np.ceil(max(xc[i].max() for i in gr))) + half + 1, nx)
        if r1 - r0 < smooth or c1 - c0 < 2 * half:
            continue
        box = (slice(r0, r1), slice(c0, c1))
        own = np.zeros((r1 - r0, c1 - c0), np.float32)
        for i in gr:
            arr, x0, y0 = fm.source_image(i)[0]
            add_to_image(own, fm.scale[i] * arr, x0 - c0, y0 - r0)
        others = fm.image[box] + fix[box] - own
        D = data[box] - bkg[box] - others
        w0 = ivar[box] * ~((others > 0.3 * np.clip(own, 0, None))
                           & (others ** 2 * ivar[box] > 9))
        w, M = w0, own
        for _ in range(niter):
            F = np.where(w > 0, D, M)
            P = median_filter(F / np.maximum(F.sum(1, keepdims=True), 1e-6),
                              (smooth, 1), mode="nearest")
            P = np.clip(P, 0, None)
            P /= np.maximum(P.sum(1, keepdims=True), 1e-12)
            den = (P ** 2 * w).sum(1)
            fit = den > 0.1 * np.median(den[den > 0]) if np.any(den > 0) \
                else den > 0
            f = np.where(fit, (P * D * w).sum(1) / np.maximum(den, 1e-30),
                         own.sum(1))
            f = np.clip(f, 0, 3 * max(own.sum(1).max(), 0))
            M = f[:, None] * P
            w = w0 * ((D - M) ** 2 * w0 <= clip ** 2 * (
                1 + (sys * M) ** 2 * w0))
        fix[box] += M - own
    return fix


# ---------------------------------------------------------- diagnostics
def source_diagnostics(fm, thresh=0.1):
    """Per-source flags from the forward model.

    frac_on_detector : fraction of the source's first-order model flux that
                       lands on the detector (traces running off an edge).
    contam_ratio     : model flux from all *other* sources (and zeroth
                       orders) within the source's own first-order
                       footprint (pixels > thresh x its peak), divided by
                       its own flux there.
    zeroth_on_detector : whether its zeroth order lands on the detector.
    """
    n = len(fm.t)
    ny, nx = fm.shape
    on = np.zeros(n)
    con = np.full(n, np.nan)
    z_on = np.zeros(n, bool)
    for i in range(n):
        pieces = fm.source_image(i)
        if not pieces:
            continue
        arr, x0, y0 = pieces[0]
        a = fm.scale[i] * arr
        tot = a.sum()
        h, w = a.shape
        xa, ya = max(x0, 0), max(y0, 0)
        xb, yb = min(x0 + w, nx), min(y0 + h, ny)
        if tot <= 0 or xa >= xb or ya >= yb:
            continue
        sub = a[ya - y0:yb - y0, xa - x0:xb - x0]
        on[i] = sub.sum() / tot
        fp = sub > thresh * a.max()
        own = sub[fp].sum()
        if own > 0:
            others = fm.image[ya:yb, xa:xb][fp] - sub[fp]
            con[i] = float(np.clip(others, 0, None).sum() / own)
        if len(pieces) > 1:
            _, zx, zy = pieces[1]
            z_on[i] = (0 <= zx < nx) and (0 <= zy < ny)
    return on, con, z_on


def unmodelled_features(resid, err, mask_bad, box=(301, 3), nsig=5.0,
                        min_len=150):
    """Long, positive, dispersion-aligned residual features (traces with
    no matching source: off-image sources, missed detections).
    Returns a Table of features with column, row range and mean excess."""
    from astropy.table import Table
    from scipy import ndimage
    z = np.where(mask_bad | ~np.isfinite(resid), 0.0, resid)
    sm = ndimage.uniform_filter(z, size=box)
    noise = 1.4826 * np.median(np.abs(sm[~mask_bad] - np.median(
        sm[~mask_bad])))
    det = sm > nsig * noise
    lab, nlab = ndimage.label(det)
    rows = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        ylen = sl[0].stop - sl[0].start
        xlen = sl[1].stop - sl[1].start
        if ylen < min_len or xlen > 25:
            continue
        m = lab[sl] == k
        rows.append(dict(x=float(0.5 * (sl[1].start + sl[1].stop - 1)),
                         y_min=int(sl[0].start), y_max=int(sl[0].stop - 1),
                         length=int(ylen),
                         mean_excess=float(sm[sl][m].mean()),
                         snr=float(sm[sl][m].mean() / noise)))
    return Table(rows=rows) if rows else Table(
        names=("x", "y_min", "y_max", "length", "mean_excess", "snr"))
