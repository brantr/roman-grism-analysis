"""Pixel frames, resampling and coadding of direct images.

Exposures are grouped by detector and roll angle. Within a group, one
direct exposure defines the *reference frame*: every direct exposure (any
filter, any dither) is resampled onto it through the WCS and the exposures
of each filter are coadded with inverse-variance weights. Sources are
detected once per group on the reference-filter coadd, so all grism
exposures of the group share one catalog (and one set of IDs); source
positions are then mapped into each grism exposure's own pixel frame
through the WCS (reference pixel -> sky -> grism pixel).
"""
import os

import numpy as np
from scipy.ndimage import map_coordinates, zoom

from . import io as rio
from roman_datamodels.dqflags import pixel as DQ

# preferred detection filters, best first (middle of the grism band first
# would be ideal for morphology, but F106 is the planned default)
REF_PREFERENCE = ["F106", "F129", "F146", "F158", "F087", "F184", "F213",
                  "F062"]


def choose_ref_filter(available, requested=None):
    if requested and requested in available:
        return requested
    for f in REF_PREFERENCE:
        if f in available:
            return f
    return sorted(available)[0] if available else None


def make_groups(datadir, ref_filter=None):
    """Group L2 exposures by detector and roll.

    Returns a list of dicts: name, detector, roll, grism (list of metas),
    direct ({filter: [metas]}), ref_filter, ref_meta (reference-frame
    exposure).
    """
    metas = rio.find_cal_files(datadir)
    groups = {}
    for m in metas:
        key = (m["detector"], round(m["roll"], 1))
        g = groups.setdefault(key, dict(detector=m["detector"],
                                        roll=key[1], grism=[], direct={}))
        if m["element"].startswith("GRISM"):
            g["grism"].append(m)
        elif m["element"] == "PRISM":
            continue
        else:
            g["direct"].setdefault(m["element"], []).append(m)
    out = []
    for (det, roll), g in sorted(groups.items()):
        if not g["grism"]:
            continue
        g["name"] = f"{det.lower()}_pa{roll:05.1f}".replace(".", "p")
        ref = choose_ref_filter(list(g["direct"]), ref_filter)
        g["ref_filter"] = ref
        if ref is None:
            g["ref_meta"] = None
        else:
            # reference frame: the ref-filter exposure closest to the grism
            # exposures (best overlap)
            best, bestd = None, np.inf
            for d in g["direct"][ref]:
                dist = np.mean([np.hypot(*rio.wcs_offset_from_meta(
                    d["path"], gm["path"])) for gm in g["grism"]])
                if dist < bestd:
                    best, bestd = d, dist
            g["ref_meta"] = best
        out.append(g)
    return out


# -------------------------------------------------------------- mapping
def pixel_map(src_wcs, dst_wcs, shape, step=64):
    """For each pixel of the destination frame, the corresponding (x, y) in
    the source frame. Evaluated on a coarse grid through the sky (without
    the WCS bounding boxes, so the mapping extrapolates smoothly beyond the
    detector edges) and interpolated (the mapping is smooth)."""
    ny, nx = shape
    nyg = int(np.ceil((ny - 1) / step)) + 1
    nxg = int(np.ceil((nx - 1) / step)) + 1
    gy = np.linspace(0, ny - 1, nyg)
    gx = np.linspace(0, nx - 1, nxg)
    GX, GY = np.meshgrid(gx, gy)
    ra, dec = dst_wcs(GX, GY, with_bounding_box=False)
    sx, sy = src_wcs.invert(ra, dec, with_bounding_box=False)
    sx, sy = np.asarray(sx, float), np.asarray(sy, float)
    YY, XX = np.meshgrid(np.arange(ny) * (nyg - 1) / (ny - 1),
                         np.arange(nx) * (nxg - 1) / (nx - 1), indexing="ij")
    mx = map_coordinates(sx, [YY, XX], order=1, mode="nearest")
    my = map_coordinates(sy, [YY, XX], order=1, mode="nearest")
    return mx.astype(np.float32), my.astype(np.float32)


def map_positions(x, y, src_wcs, dst_wcs):
    """Pixel positions in one frame -> another, through the sky (positions
    outside either detector are extrapolated, not set to NaN)."""
    ra, dec = src_wcs(np.asarray(x, float), np.asarray(y, float),
                      with_bounding_box=False)
    xd, yd = dst_wcs.invert(ra, dec, with_bounding_box=False)
    return np.asarray(xd, float), np.asarray(yd, float)


def offset_summary(src_wcs, dst_wcs, shape=(4088, 4088)):
    """(median dx, median dy, max |deviation from a pure shift|) of the
    mapping from destination pixels to source pixels."""
    ny, nx = shape
    gx, gy = np.meshgrid(np.linspace(0, nx - 1, 9), np.linspace(0, ny - 1, 9))
    sx, sy = map_positions(gx.ravel(), gy.ravel(), dst_wcs, src_wcs)
    dx, dy = sx - gx.ravel(), sy - gy.ravel()
    ok = np.isfinite(dx) & np.isfinite(dy)
    if not ok.any():
        return np.nan, np.nan, np.inf
    dx, dy = dx[ok], dy[ok]
    dev = np.hypot(dx - np.median(dx), dy - np.median(dy)).max()
    return float(np.median(dx)), float(np.median(dy)), float(dev)


def resample(img, ref_wcs, shape, identity_tol=1e-3):
    """Resample an L2Image onto the reference frame (bilinear).

    Returns (data, var, bad, sat) arrays in the reference frame. Pixels
    with no coverage are bad."""
    dx, dy, dev = offset_summary(img.wcs, ref_wcs, shape)
    data = np.where(img.bad, np.nan, img.data).astype(np.float32)
    var = np.where(img.bad, np.nan, img.err.astype(np.float32) ** 2)
    if abs(dx) < identity_tol and abs(dy) < identity_tol and dev < \
            identity_tol:
        return data, var, ~np.isfinite(data), img.saturated.copy()
    mx, my = pixel_map(img.wcs, ref_wcs, shape)
    # normalised (masked) bilinear interpolation: bad pixels get zero
    # weight instead of spreading NaNs to their neighbours
    good = np.isfinite(data) & np.isfinite(var)
    w = good.astype(np.float32)
    kw = dict(order=1, cval=0.0, prefilter=False)
    wr = map_coordinates(w, [my, mx], **kw)
    dr = map_coordinates(np.where(good, data, 0), [my, mx], **kw)
    vr = map_coordinates(np.where(good, var, 0), [my, mx], **kw)
    ok = wr > 0.5
    d = np.where(ok, dr / np.where(ok, wr, 1), np.nan).astype(np.float32)
    # variance of a weighted mean of ~1/wr pixels (bilinear correlation is
    # ignored: errors are approximate)
    v = np.where(ok, vr / np.where(ok, wr, 1) ** 2 * wr,
                 np.nan).astype(np.float32)
    s = map_coordinates(img.saturated.astype(np.float32), [my, mx],
                        **kw) > 0
    return d, v, ~ok, s


def coadd(layers):
    """Inverse-variance mean of resampled (data, var, bad, sat) layers."""
    num = None
    for d, v, bad, s in layers:
        w = np.where(bad | ~(v > 0), 0.0, 1.0 / np.where(v > 0, v, 1.0))
        dd = np.where(bad, 0.0, d)
        if num is None:
            num, den = w * dd, w.copy()
            nexp = (w > 0).astype(np.int16)
            sat = s.copy()
        else:
            num += w * dd
            den += w
            nexp += (w > 0)
            sat |= s
    data = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
    err = np.where(den > 0, 1.0 / np.sqrt(np.where(den > 0, den, 1)), np.inf)
    return (data.astype(np.float32), err.astype(np.float32), nexp,
            sat & (nexp > 0))


def build_direct(group, outdir, verbose=True):
    """Resample and coadd every direct filter of a group onto the
    reference frame; write direct_<group>_<filter>.fits. Returns
    {filter: path}."""
    from astropy.io import fits
    ref = rio.load(group["ref_meta"]["path"])
    shape = ref.data.shape
    paths = {}
    for filt, metas in sorted(group["direct"].items()):
        layers, info = [], []
        for m in metas:
            img = ref if m["path"] == ref.path else rio.load(m["path"])
            dx, dy, dev = offset_summary(img.wcs, ref.wcs, shape)
            layers.append(resample(img, ref.wcs, shape))
            info.append((os.path.basename(m["path"]), dx, dy))
        data, err, nexp, sat = coadd(layers)
        dq = np.zeros(shape, np.uint32)
        dq[nexp == 0] |= np.uint32(DQ.DO_NOT_USE)
        dq[sat] |= np.uint32(DQ.SATURATED)
        hdr = fits.Header()
        hdr["GROUP"] = group["name"]
        hdr["FILTER"] = filt
        # long paths leave no room for an inline comment on the card
        hdr["REFPATH"] = group["ref_meta"]["path"]
        hdr.add_comment("REFPATH: reference-frame exposure")
        hdr["NCOMBINE"] = len(metas)
        hdr["EXPTIME"] = float(sum(m["exptime"] for m in metas))
        for k, (fn, dx, dy) in enumerate(info):
            hdr[f"IN{k:03d}"] = fn
            hdr[f"DX{k:03d}"] = (round(dx, 3), "pixel offset to ref frame")
            hdr[f"DY{k:03d}"] = round(dy, 3)
        path = os.path.join(outdir, f"direct_{group['name']}_{filt}.fits")
        fits.HDUList([fits.PrimaryHDU(header=hdr),
                      fits.ImageHDU(data, name="SCI"),
                      fits.ImageHDU(err, name="ERR"),
                      fits.ImageHDU(nexp, name="NEXP"),
                      fits.ImageHDU(dq, name="DQ")]).writeto(path,
                                                             overwrite=True)
        paths[filt] = path
        if verbose:
            offs = ", ".join(f"({dx:+.2f},{dy:+.2f})" for _, dx, dy in info)
            print(f"  {filt}: coadded {len(metas)} exposure(s), offsets to "
                  f"ref frame {offs} px")
    return paths


def load_direct(outdir, group_name, filt):
    """A coadded direct image as an L2Image (WCS of the reference frame)."""
    from astropy.io import fits
    path = os.path.join(outdir, f"direct_{group_name}_{filt}.fits")
    with fits.open(path) as h:
        hdr = h[0].header
        data = h["SCI"].data.astype(np.float32)
        err = h["ERR"].data.astype(np.float32)
        dq = h["DQ"].data.astype(np.uint32)
    import asdf
    with asdf.open(hdr["REFPATH"], lazy_load=True) as af:
        wcs = af.tree["roman"]["meta"]["wcs"]
        det = str(af.tree["roman"]["meta"]["instrument"]["detector"])
        roll = float(af.tree["roman"]["meta"]["wcsinfo"]["roll_ref"])
    return rio.L2Image(path=path, element=filt, detector=det, exposure=-1,
                       visit_id=group_name, exptime=float(hdr["EXPTIME"]),
                       roll=roll, data=data, err=err, dq=dq, wcs=wcs)


def direct_filters(outdir, group_name):
    import glob
    pre = os.path.join(outdir, f"direct_{group_name}_")
    return sorted(p[len(pre):-5] for p in glob.glob(pre + "*.fits"))
