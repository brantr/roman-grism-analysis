"""Source detection, segmentation and multiband photometry on the direct
images, without any input catalog."""
import numpy as np
from astropy.convolution import convolve
from astropy.stats import SigmaClip
from astropy.table import Table
from photutils.background import Background2D, MedianBackground
from photutils.segmentation import (SourceCatalog, deblend_sources,
                                    detect_sources, make_2dgaussian_kernel)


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


def detect(img, nsigma=2.5, npixels=7, fwhm=2.0, deblend=True):
    """Detect and deblend sources. Returns (segm, data_sub, rms, conv)."""
    bkg, rms = background(img)
    # second pass with detected sources masked gives a cleaner background
    sub = np.nan_to_num(img.data - bkg)
    kern = make_2dgaussian_kernel(fwhm, size=5)
    conv = np.nan_to_num(convolve(sub, kern, mask=img.bad))
    segm0 = detect_sources(conv, nsigma * rms, npixels=npixels,
                           mask=img.bad)
    if segm0 is not None:
        grow = segm0.make_source_mask(size=11)
        bkg, rms = background(img, mask=grow)
        sub = np.nan_to_num(img.data - bkg)
        conv = np.nan_to_num(convolve(sub, kern, mask=img.bad))
    segm = detect_sources(conv, nsigma * rms, npixels=npixels, mask=img.bad)
    if deblend:
        segm = deblend_sources(conv, segm, npixels=npixels, nlevels=32,
                               contrast=0.005, progress_bar=False)
    return segm, sub, rms, conv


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
    t["x"] = cat.xcentroid
    t["y"] = cat.ycentroid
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
    t[f"fluxerr_{band}"] = cat.segment_fluxerr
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
        t[f"fluxerr_{el}"] = oc.segment_fluxerr
        for r in radii:
            f, fe = oc.circular_photometry(r)
            t[f"apflux{r:g}_{el}"] = f
            t[f"apfluxerr{r:g}_{el}"] = fe
        osat = np.bincount(labels.ravel(), weights=img.saturated.ravel(),
                           minlength=segm.max_label + 1)
        t[f"nsat_{el}"] = osat[t["id"]].astype(int)
    return t
