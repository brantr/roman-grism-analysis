"""Source detection, segmentation and multiband photometry on the direct
images, without any input catalog."""
import warnings

import numpy as np
from astropy.convolution import convolve
from astropy.stats import SigmaClip
from astropy.table import Table
from astropy.utils.exceptions import AstropyUserWarning
from packaging.version import Version
import photutils
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import (SourceCatalog, deblend_sources,
                                    detect_sources, make_2dgaussian_kernel)

# photutils 3.0 renamed npixels/nlevels -> n_pixels/n_levels and the
# catalog attributes xcentroid/ycentroid/segment_fluxerr -> x_centroid/
# y_centroid/segment_flux_err; 3.1 deprecated progress_bar. Use whichever
# this installation expects.
_PU = Version(photutils.__version__)
_NPIX = "n_pixels" if _PU >= Version("3.0") else "npixels"
_NLEV = "n_levels" if _PU >= Version("3.0") else "nlevels"
_DEBLEND_EXTRA = {} if _PU >= Version("3.1") else {"progress_bar": False}


def _attr(cat, new, old):
    return getattr(cat, new) if _PU >= Version("3.0") else getattr(cat, old)


def _smooth(sub, kern, bad):
    """Convolve the background-subtracted image with the detection kernel,
    interpolating over bad pixels. Bad regions larger than the kernel
    (detector gaps, saturated cores) have no good pixels to interpolate
    from and come back NaN; astropy warns about that. Those pixels are set
    to 0 and are excluded from detection through `mask=bad` anyway, so the
    warning carries no information here and is silenced."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=AstropyUserWarning,
                                message="nan_treatment='interpolate'")
        return np.nan_to_num(convolve(sub, kern, mask=bad))


def background(img, box=64, filt=5, mask=None):
    """2D background and RMS, masking bad pixels (and optional sources)."""
    m = img.bad | ~np.isfinite(img.data)
    if mask is not None:
        m = m | mask
    bkg = Background2D(np.nan_to_num(img.data), box, filter_size=filt,
                       mask=m, sigma_clip=SigmaClip(3.0),
                       bkg_estimator=MedianBackground())
    return bkg.background.astype(np.float32), bkg.background_rms.astype(
        np.float32)


DEBLEND_CONTRAST = 0.005   # photutils default; a lower contrast splits more
DEBLEND_LEVELS = 32        # extended galaxies (PR #22 review)


def detect(img, nsigma=2.5, npixels=7, fwhm=2.0, deblend=True,
           contrast=DEBLEND_CONTRAST):
    """Detect and deblend sources. Returns (segm, data_sub, rms, conv)."""
    bkg, rms = background(img)
    # second pass with detected sources masked gives a cleaner background
    sub = np.nan_to_num(img.data - bkg)
    kern = make_2dgaussian_kernel(fwhm, size=5)
    conv = _smooth(sub, kern, img.bad)
    segm0 = detect_sources(conv, nsigma * rms, mask=img.bad,
                           **{_NPIX: npixels})
    if segm0 is not None:
        grow = segm0.make_source_mask(size=11)
        bkg, rms = background(img, mask=grow)
        sub = np.nan_to_num(img.data - bkg)
        conv = _smooth(sub, kern, img.bad)
    segm = detect_sources(conv, nsigma * rms, mask=img.bad,
                          **{_NPIX: npixels})
    if deblend:
        segm = deblend_sources(conv, segm, contrast=contrast,
                               **{_NPIX: npixels, _NLEV: DEBLEND_LEVELS},
                               **_DEBLEND_EXTRA)
    return segm, sub, rms, conv


def detect_multi(images, jy, nsigma=2.5, npixels=7, fwhm=2.0, deblend=True,
                 contrast=DEBLEND_CONTRAST):
    """Detect and deblend on a combination of every band (issue #16).

    images: {band: L2Image} on the same pixel grid; jy: {band: Jy per data
    unit}. Each band's background is removed as in `detect` (two passes,
    sources masked in the second), and the bands are added in flux units
    (f_nu) with weights c_b / rms_b^2, where c_b = 1 / jy[b] converts f_nu
    to the band's data units: the optimal weighting for a flat-f_nu source,
    as grizli's detection image does with inverse-variance weights. A
    pixel that is bad in a band gets no weight from it; it is bad in the
    detection image only where it is bad in every band.

    Returns (segm, det, rms_det, conv, per_band) where det is the
    combined image (f_nu units, Jy), rms_det its noise, and per_band
    {band: (sub, rms)} the background-subtracted band images and their
    noise, reused for the photometry."""
    kern = make_2dgaussian_kernel(fwhm, size=5)
    per = {}
    num = den = var = None
    allbad = None
    for b, img in images.items():
        if b not in jy:
            continue
        bkg, rms = background(img)
        sub = np.nan_to_num(img.data - bkg)
        conv = _smooth(sub, kern, img.bad)
        s0 = detect_sources(conv, nsigma * rms, mask=img.bad,
                            **{_NPIX: npixels})
        if s0 is not None:
            bkg, rms = background(img, mask=s0.make_source_mask(size=11))
            sub = np.nan_to_num(img.data - bkg)
        per[b] = (sub, rms)
        c = 1.0 / jy[b]                       # data units per Jy
        good = ~(img.bad | ~np.isfinite(img.data)) & (rms > 0)
        w = np.where(good, c / np.where(rms > 0, rms, np.inf) ** 2, 0.0)
        if num is None:
            num = np.zeros(sub.shape)
            den = np.zeros(sub.shape)
            var = np.zeros(sub.shape)
            allbad = np.ones(sub.shape, bool)
        num += w * sub
        den += w * c
        var += w ** 2 * rms ** 2
        allbad &= ~good
    if num is None:
        raise ValueError("no band with a flux conversion to detect on")
    with np.errstate(invalid="ignore", divide="ignore"):
        det = np.where(den > 0, num / den, 0.0)
        rms_det = np.where(den > 0, np.sqrt(var) / den, np.inf)
    rms_det = np.where(np.isfinite(rms_det), rms_det,
                       np.nanmax(rms_det[np.isfinite(rms_det)]))
    conv = _smooth(det, kern, allbad)
    segm = detect_sources(conv, nsigma * rms_det, mask=allbad,
                          **{_NPIX: npixels})
    if deblend and segm is not None:
        # Same deblending as for a single band. A lower contrast separates
        # more neighbours that the deeper combined image joins (contrast
        # 0.001, 64 levels: 136 more of the F106-only sources on the test
        # field, 107 of them unflagged) but splits more extended galaxies
        # into large pieces (32 against 21 of 643), so the default stays
        # 0.005 (PR #22 review); --deblend-contrast changes it.
        segm = deblend_sources(conv, segm, contrast=contrast,
                               **{_NPIX: npixels, _NLEV: DEBLEND_LEVELS},
                               **_DEBLEND_EXTRA)
    return segm, det.astype(np.float32), rms_det.astype(np.float32), \
        conv.astype(np.float32), per


def catalog(ref, segm, sub, rms, conv, others=None, radii=(2.0, 4.0)):
    """Source table on the reference (detection) image, with forced
    photometry in other bands using the same segmentation.

    others: dict element -> (L2Image, sub, rms) on the same pixel grid.
    Fluxes are in DN/s (not flux calibrated).
    """
    err = np.sqrt(rms ** 2 + np.clip(sub, 0, None) / max(ref.exptime, 1.0))
    cat = SourceCatalog(sub, segm, convolved_data=conv, error=err,
                        mask=ref.bad, wcs=ref.wcs)
    t = Table()
    t["id"] = cat.labels
    t["x"] = _attr(cat, "x_centroid", "xcentroid")
    t["y"] = _attr(cat, "y_centroid", "ycentroid")
    sky = ref.wcs(np.asarray(t["x"]), np.asarray(t["y"]))
    t["ra"], t["dec"] = sky[0], sky[1]
    t["area"] = cat.area.value
    t["fwhm"] = cat.fwhm.value
    t["ellipticity"] = cat.ellipticity.value
    t["theta"] = cat.orientation.value
    t["bbox_ymin"] = cat.bbox_ymin
    t["bbox_ymax"] = cat.bbox_ymax
    t["bbox_xmin"] = cat.bbox_xmin
    t["bbox_xmax"] = cat.bbox_xmax
    band = ref.element
    t[f"flux_{band}"] = cat.segment_flux
    t[f"fluxerr_{band}"] = _attr(cat, "segment_flux_err", "segment_fluxerr")
    for r in radii:
        f, fe = cat.circular_photometry(r)
        t[f"apflux{r:g}_{band}"] = f
        t[f"apfluxerr{r:g}_{band}"] = fe
    # concentration: flux within r=2 over r=4 (stars ~ high)
    t["concentration"] = (t[f"apflux{radii[0]:g}_{band}"]
                          / t[f"apflux{radii[1]:g}_{band}"])
    # saturation / bad pixels inside each segment
    labels = segm.data
    sat = np.bincount(labels.ravel(), weights=ref.saturated.ravel(),
                      minlength=segm.max_label + 1)
    t["nsat"] = sat[t["id"]].astype(int)
    t["peak"] = cat.max_value

    for el, (img, osub, orms) in (others or {}).items():
        oerr = np.sqrt(orms ** 2
                       + np.clip(osub, 0, None) / max(img.exptime, 1.0))
        oc = SourceCatalog(osub, segm, error=oerr, mask=img.bad)
        t[f"flux_{el}"] = oc.segment_flux
        t[f"fluxerr_{el}"] = _attr(oc, "segment_flux_err",
                                   "segment_fluxerr")
        for r in radii:
            f, fe = oc.circular_photometry(r)
            t[f"apflux{r:g}_{el}"] = f
            t[f"apfluxerr{r:g}_{el}"] = fe
        osat = np.bincount(labels.ravel(), weights=img.saturated.ravel(),
                           minlength=segm.max_label + 1)
        t[f"nsat_{el}"] = osat[t["id"]].astype(int)
    return t
