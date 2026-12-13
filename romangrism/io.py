"""Reading Roman WFI L2 ASDF products and organising them into
grism / direct-image sets."""
import glob
import os
import warnings
from dataclasses import dataclass, field

import asdf
import numpy as np

warnings.filterwarnings("ignore", module="asdf")

# DQ bits we treat as unusable: they are masked in detection, the coadds,
# trace fitting, the forward model, extraction and the line search.
# Besides DO_NOT_USE and the dead/hot/non-science classes this includes
# WARM pixels (the inter-pixel-capacitance cross around a hot pixel is
# flagged WARM, and in the grism data it looks like a compact emission
# line), TELEGRAPH (unstable), missing gain/linearity calibration,
# PERSISTENCE and OUTLIER.
from roman_datamodels.dqflags import pixel as DQ


def _bits(*names):
    v = 0
    for n in names:
        if hasattr(DQ, n):
            v |= int(getattr(DQ, n))
    return v


BAD_DQ = _bits("DO_NOT_USE", "DEAD", "HOT", "WARM", "TELEGRAPH",
               "NON_SCIENCE", "REFERENCE_PIXEL", "OTHER_BAD_PIXEL",
               "NO_GAIN_VALUE", "NO_LIN_CORR", "PERSISTENCE", "OUTLIER")
SAT_DQ = DQ.SATURATED


@dataclass
class L2Image:
    path: str
    element: str
    detector: str
    exposure: int
    visit_id: str
    exptime: float
    roll: float
    data: np.ndarray = field(repr=False)
    err: np.ndarray = field(repr=False)
    dq: np.ndarray = field(repr=False)
    wcs: object = field(repr=False)

    @property
    def bad(self):
        return (self.dq & BAD_DQ) != 0

    @property
    def saturated(self):
        return (self.dq & SAT_DQ) != 0


def read_meta(path):
    """Metadata only (fast; arrays are not loaded)."""
    with asdf.open(path, lazy_load=True) as af:
        m = af.tree["roman"]["meta"]
        return dict(
            path=path,
            element=str(m["instrument"]["optical_element"]).upper(),
            detector=str(m["instrument"]["detector"]),
            exposure=int(m["observation"]["exposure"]),
            visit_id=str(m["observation"]["visit_id"]),
            exptime=float(m["exposure"]["exposure_time"]),
            roll=float(m["wcsinfo"]["roll_ref"]),
        )


def load(path):
    with asdf.open(path, lazy_load=False) as af:
        r = af.tree["roman"]
        m = read_meta(path)
        return L2Image(
            data=np.array(r["data"], dtype=np.float32),
            err=np.array(r["err"], dtype=np.float32),
            dq=np.array(r["dq"], dtype=np.uint32),
            wcs=r["meta"]["wcs"],
            **m,
        )


def data_units(path):
    """Units of an L2 file's data: "MJy/sr" when the pipeline's flux step
    has been applied (newer romancal), else "DN/s"."""
    with asdf.open(path, lazy_load=True) as af:
        cs = af.tree["roman"]["meta"].get("cal_step", {}) or {}
        try:
            flux = str(cs.get("flux", "")).upper()
        except AttributeError:
            flux = ""
    return "MJy/sr" if flux == "COMPLETE" else "DN/s"


def find_cal_files(datadir):
    files = sorted(glob.glob(os.path.join(datadir, "**", "*_cal.asdf"),
                             recursive=True))
    return [read_meta(f) for f in files]


def pair_exposures(metas):
    """Group exposures into sets that share a detector and orientation.

    Returns a list of dicts: {"roll", "detector", "grism": [meta...],
    "direct": {element: [meta...]}}. Within each set the direct exposure
    closest in dither position to a given grism exposure is found later
    with `match_direct`.
    """
    sets = {}
    for m in metas:
        key = (m["detector"], round(m["roll"], 1))
        s = sets.setdefault(key, {"detector": m["detector"],
                                  "roll": key[1], "grism": [],
                                  "direct": {}})
        if m["element"].startswith("GRISM") or m["element"] == "PRISM":
            s["grism"].append(m)
        else:
            s["direct"].setdefault(m["element"], []).append(m)
    return list(sets.values())


def pixel_offset(img_from, img_to):
    """Pixel shift (dx, dy) of img_from's centre in img_to's frame."""
    ny, nx = img_from.data.shape
    c = ((nx - 1) / 2.0, (ny - 1) / 2.0)
    ra, dec = img_from.wcs(*c)
    x, y = img_to.wcs.invert(ra, dec)
    return float(x - c[0]), float(y - c[1])


def wcs_offset_from_meta(path_from, path_to):
    """As pixel_offset, but reads only the WCS (no arrays)."""
    with asdf.open(path_from, lazy_load=True) as a, \
            asdf.open(path_to, lazy_load=True) as b:
        wa = a.tree["roman"]["meta"]["wcs"]
        wb = b.tree["roman"]["meta"]["wcs"]
        c = (2043.5, 2043.5)
        ra, dec = wa(*c)
        x, y = wb.invert(ra, dec)
        return float(x - c[0]), float(y - c[1])


def match_direct(grism_meta, direct_metas):
    """Direct exposure whose WCS centre is closest to the grism's."""
    best, bestd = None, np.inf
    for d in direct_metas:
        dx, dy = wcs_offset_from_meta(d["path"], grism_meta["path"])
        r = np.hypot(dx, dy)
        if r < bestd:
            best, bestd = (d, dx, dy), r
    return best
