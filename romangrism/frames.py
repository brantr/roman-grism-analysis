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


# exposures of one detector whose roll angles agree within this many degrees
# share a group (a rotation of 0.5 deg moves a stamp's edge by < 0.15 px)
ROLL_TOL = 0.5


def cluster_rolls(rolls, tol=ROLL_TOL):
    """Labels grouping roll angles [deg] that chain within tol (on the
    circle). Rounding instead would split, e.g., 164.94 and 164.96."""
    r = np.mod(np.asarray(rolls, float), 360.0)
    if len(r) == 0:
        return np.zeros(0, int)
    o = np.argsort(r)
    lab = np.zeros(len(r), int)
    cur = 0
    for a, b in zip(o[:-1], o[1:]):
        if r[b] - r[a] > tol:
            cur += 1
        lab[b] = cur
    # wrap-around: the last cluster joins the first across 360 -> 0
    if cur > 0 and (r[o[0]] + 360.0) - r[o[-1]] <= tol:
        lab[lab == cur] = 0
    return lab


def _circmean(deg):
    a = np.radians(np.asarray(deg, float))
    return float(np.mod(np.degrees(np.arctan2(np.sin(a).mean(),
                                               np.cos(a).mean())), 360.0))


def overlap_fraction(src_wcs, dst_wcs, shape=(4088, 4088), n=9):
    """Fraction of a grid over the destination detector that falls on the
    source detector."""
    ny, nx = shape
    gx, gy = np.meshgrid(np.linspace(0, nx - 1, n), np.linspace(0, ny - 1, n))
    sx, sy = map_positions(gx.ravel(), gy.ravel(), dst_wcs, src_wcs)
    return float(np.mean((sx > -0.5) & (sx < nx - 0.5) & (sy > -0.5)
                         & (sy < ny - 0.5)))


def choose_donor(g, candidates):
    """The group with direct images that best covers g's grism exposures:
    (group, mean overlap fraction), or (None, 0)."""
    import asdf

    def wcs_of(path):
        with asdf.open(path, lazy_load=True) as af:
            return af.tree["roman"]["meta"]["wcs"]
    gw = [wcs_of(m["path"]) for m in g["grism"]]
    best, bestf = None, 0.0
    for c in candidates:
        rw = wcs_of(c["ref_meta"]["path"])
        f = float(np.mean([overlap_fraction(rw, w) for w in gw]))
        # prefer the same detector at equal coverage
        f_eff = f + (1e-3 if c["detector"] == g["detector"] else 0.0)
        if f_eff > bestf:
            best, bestf = c, f_eff
    return best, (bestf if best is None else
                  bestf - (1e-3 if best["detector"] == g["detector"] else 0))


def make_groups(datadir, ref_filter=None, roll_tol=ROLL_TOL,
                direct_only=False):
    """Group L2 exposures by detector and roll angle (rolls within roll_tol
    degrees are one group).

    Returns a list of dicts: name, detector, roll, grism (list of metas),
    direct ({filter: [metas]}), ref_filter, ref_meta (reference-frame
    exposure), donor (None, or the name of the group whose direct images
    and catalog this group borrows because it has no direct images of its
    own; its reference frame is then its first grism exposure's).
    Groups without grism exposures are left out unless direct_only (they
    can still serve as context imaging, issue #15).
    """
    metas = [m for m in rio.find_cal_files(datadir)
             if m["element"] != "PRISM"]
    groups = []
    for det in sorted({m["detector"] for m in metas}):
        md = [m for m in metas if m["detector"] == det]
        lab = cluster_rolls([m["roll"] for m in md], roll_tol)
        for c in sorted(set(lab)):
            ms = [m for m, l_ in zip(md, lab) if l_ == c]
            roll = round(_circmean([m["roll"] for m in ms]), 1)
            g = dict(detector=det, roll=roll, grism=[], direct={},
                     rolls=sorted({round(m["roll"], 2) for m in ms}))
            for m in ms:
                if m["element"].startswith("GRISM"):
                    g["grism"].append(m)
                else:
                    g["direct"].setdefault(m["element"], []).append(m)
            groups.append(g)
    out, need = [], []
    names = set()
    for g in sorted(groups, key=lambda g: (g["detector"], g["roll"])):
        if not g["grism"] and not g["direct"]:
            continue
        name = f"{g['detector'].lower()}_pa{g['roll']:05.1f}".replace(".", "p")
        while name in names:              # two clusters rounding alike
            name += "b"
        names.add(name)
        g["name"] = name
        g["donor"] = None
        ref = choose_ref_filter(list(g["direct"]), ref_filter)
        g["ref_filter"] = ref
        g["ref_meta"] = None
        if ref is not None:
            # reference frame: the ref-filter exposure closest to the grism
            # exposures (best overlap)
            best, bestd = None, np.inf
            for d in g["direct"][ref]:
                dist = (np.mean([np.hypot(*rio.wcs_offset_from_meta(
                    d["path"], gm["path"])) for gm in g["grism"]])
                    if g["grism"] else 0.0)
                if dist < bestd:
                    best, bestd = d, dist
            g["ref_meta"] = best
        elif g["grism"]:
            need.append(g)
        out.append(g)
    # grism exposures without direct images of their roll: borrow the direct
    # images (and the catalog) of the group that covers them best
    have = [g for g in out if g["ref_meta"] is not None]
    for g in need:
        d, f = choose_donor(g, have)
        if d is None or f <= 0:
            continue
        g["donor"] = d["name"]
        g["donor_overlap"] = f
        g["ref_filter"] = d["ref_filter"]
        g["direct"] = d["direct"]
        # its own frame: the first grism exposure's WCS (direct-image
        # equivalent pixel frame of this pointing and roll)
        g["ref_meta"] = sorted(g["grism"], key=lambda m: (
            m["visit_id"], m["exposure"]))[0]
    # groups with their own direct images first (donors are processed
    # before the groups that borrow from them); only groups with grism data
    return sorted([g for g in out if g["grism"] or direct_only],
                  key=lambda g: (g["donor"] is not None, g["detector"],
                                 g["roll"]))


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
            identity_tol and img.data.shape == tuple(shape):
        return data, var, ~np.isfinite(data), img.saturated.copy()
    ix, iy = int(round(dx)), int(round(dy))
    if (abs(dx - ix) < identity_tol and abs(dy - iy) < identity_tol
            and dev < identity_tol):
        # a whole-pixel shift (the reference exposure in a padded frame):
        # copy, without interpolating
        ny, nx = shape
        h, w = img.data.shape
        d = np.full(shape, np.nan, np.float32)
        v = np.full(shape, np.nan, np.float32)
        s = np.zeros(shape, bool)
        # frame pixel (X, Y) = exposure pixel (X + ix, Y + iy)
        X0, Y0 = max(0, -ix), max(0, -iy)
        X1, Y1 = min(nx, w - ix), min(ny, h - iy)
        if X1 > X0 and Y1 > Y0:
            src = (slice(Y0 + iy, Y1 + iy), slice(X0 + ix, X1 + ix))
            d[Y0:Y1, X0:X1] = data[src]
            v[Y0:Y1, X0:X1] = var[src]
            s[Y0:Y1, X0:X1] = img.saturated[src]
        return d, v, ~np.isfinite(d), s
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


# ------------------------------------------------------------ padding
# Issue #15: sources just off the detector still put light on it (the
# first order of a source up to ~570 rows above or ~440 rows below the
# field, the zeroth order of a source up to ~1400 rows above it). The
# reference frame is therefore padded so that such sources can be detected
# and modelled as contaminants wherever direct imaging covers them (other
# exposures of the group, or "context" exposures: other detectors at the
# same roll, or a --context folder). Offsets of the light from its source,
# in detector pixels (official optical model, order 1 between 0.95 and
# 1.95 um; zeroth-order offsets from the calibrate fits, -1365..-1404
# rows):
#   order 1:  dx -98 .. 0,   dy -573 .. +439
#   order 0:  dx -45 .. +5,  dy -1404 .. -1365
# plus a margin for the source's own size and the zeroth order's length.
PAD_MARGIN = 40
# a trimmed pad narrower than this is dropped (the strip a few-pixel
# dither adds is not worth resampling every exposure for)
PAD_MIN = 32
PAD_STEP = 64
PAD_AUTO = dict(top=1404 + PAD_MARGIN, bottom=439 + PAD_MARGIN,
                left=5 + PAD_MARGIN, right=98 + PAD_MARGIN)


class PaddedWCS:
    """The reference exposure's WCS on a frame offset by (x0, y0) pixels:
    pixel (x, y) of the padded frame is pixel (x - x0, y - y0) of the
    reference detector. Positions beyond the detector are extrapolated
    through the reference WCS (its distortion polynomial; beyond ~1400 px
    of the edge this is an extrapolation, see README)."""

    def __init__(self, base, x0, y0):
        self.base = base
        self.x0 = int(x0)
        self.y0 = int(y0)

    def __call__(self, x, y, with_bounding_box=False, **kw):
        return self.base(np.asarray(x, float) - self.x0,
                         np.asarray(y, float) - self.y0,
                         with_bounding_box=False, **kw)

    def invert(self, ra, dec, with_bounding_box=False, **kw):
        x, y = self.base.invert(ra, dec, with_bounding_box=False, **kw)
        return np.asarray(x, float) + self.x0, np.asarray(y, float) + self.y0


def parse_pad(spec):
    """--pad value -> dict(top, bottom, left, right) or None.
    'auto' (PAD_AUTO, trimmed to the imaging that exists), 'none', or
    'T,B,L,R' pixels (a trailing '!' keeps the full pad even where no
    imaging covers it)."""
    if spec is None or spec == "none":
        return None
    keep = spec.endswith("!")
    spec = spec.rstrip("!")
    if spec == "auto":
        d = dict(PAD_AUTO)
    else:
        v = [int(s) for s in spec.split(",")]
        if len(v) != 4 or min(v) < 0:
            raise ValueError(f"--pad: expected auto, none or T,B,L,R; got "
                             f"{spec!r}")
        d = dict(top=v[0], bottom=v[1], left=v[2], right=v[3])
    d["keep"] = keep
    return d


def footprint(meta_path, dst_wcs, n=9):
    """Corners and edge points of an exposure in another frame."""
    import asdf
    with asdf.open(meta_path, lazy_load=True) as af:
        w = af.tree["roman"]["meta"]["wcs"]
        ny, nx = af.tree["roman"]["data"].shape
    e = np.linspace(0, 1, n)
    ex = np.r_[e * (nx - 1), np.full(n, nx - 1.0), e * (nx - 1), np.zeros(n)]
    ey = np.r_[np.zeros(n), e * (ny - 1), np.full(n, ny - 1.0), e * (ny - 1)]
    return map_positions(ex, ey, w, dst_wcs)


def padded_frame(ref, pad, metas, shape=None):
    """(wcs, shape, (x0, y0), pads) of the padded reference frame: the
    detector plus `pad` pixels on each side, trimmed (unless pad['keep'])
    to the part any of `metas` covers."""
    ny, nx = ref.data.shape if shape is None else shape
    if not pad:
        return ref.wcs, (ny, nx), (0, 0), dict(top=0, bottom=0, left=0,
                                               right=0)
    L, R, B, T = pad["left"], pad["right"], pad["bottom"], pad["top"]
    if not pad.get("keep"):
        xs, ys = [0.0, nx - 1.0], [0.0, ny - 1.0]
        for m in metas:
            fx, fy = footprint(m["path"], ref.wcs)
            ok = np.isfinite(fx) & np.isfinite(fy)
            xs += list(fx[ok])
            ys += list(fy[ok])
        xs, ys = np.array(xs), np.array(ys)
        L = int(np.clip(np.ceil(-xs.min()), 0, L))
        R = int(np.clip(np.ceil(xs.max() - (nx - 1)), 0, R))
        B = int(np.clip(np.ceil(-ys.min()), 0, B))
        T = int(np.clip(np.ceil(ys.max() - (ny - 1)), 0, T))
        L, R, B, T = [v if v >= PAD_MIN else 0 for v in (L, R, B, T)]
    # whole background meshes (detect.background boxes of 64 px start at
    # the array's origin): the detector's own pixels then see the same
    # mesh as without padding
    L, R, B, T = [int(np.ceil(v / PAD_STEP) * PAD_STEP) for v in (L, R, B, T)]
    pads = dict(top=T, bottom=B, left=L, right=R)
    if L == R == B == T == 0:
        return ref.wcs, (ny, nx), (0, 0), pads
    return (PaddedWCS(ref.wcs, L, B), (ny + B + T, nx + L + R), (L, B),
            pads)


def overlaps(meta_path, dst_wcs, shape):
    """Whether an exposure's footprint reaches the frame."""
    fx, fy = footprint(meta_path, dst_wcs)
    ok = np.isfinite(fx) & np.isfinite(fy)
    if not ok.any():
        return False
    ny, nx = shape
    return not (fx[ok].max() < -0.5 or fx[ok].min() > nx - 0.5
                or fy[ok].max() < -0.5 or fy[ok].min() > ny - 0.5)


def context_metas(group, groups, extra=None):
    """Direct exposures that may cover a group's padding, by filter: those
    of other detectors' groups at the same roll, and every direct exposure
    of `extra` (the groups of a --context folder)."""
    own = {m["path"] for ms in group["direct"].values() for m in ms}

    def droll(g):
        return abs((g["roll"] - group["roll"] + 180.0) % 360.0 - 180.0)

    cands = [g for g in groups if g is not group
             and g["detector"] != group["detector"]
             and droll(g) <= ROLL_TOL] + list(extra or [])
    out = {}
    for g in cands:
        for filt, ms in g["direct"].items():
            out.setdefault(filt, []).extend(m for m in ms
                                            if m["path"] not in own)
    return out


def build_direct(group, outdir, verbose=True, pad=None, context=None):
    """Resample and coadd every direct filter of a group onto the
    reference frame; write direct_<group>_<filter>.fits. Returns
    {filter: path}.

    pad (issue #15; see parse_pad): pad the frame so that sources off the
    detector can be catalogued where imaging covers them. context:
    {filter: [metas]} of other direct exposures (other detectors, or a
    --context folder); they only fill pixels the group's own exposures
    leave uncovered (coverage map NCTX), so the detector itself is always
    built from the group's own imaging."""
    from astropy.io import fits
    ref = rio.load(group["ref_meta"]["path"])
    det_shape = ref.data.shape
    context = context or {}
    allm = [m for ms in group["direct"].values() for m in ms]
    if pad:
        ctx_all = [m for ms in context.values() for m in ms]
        allm = allm + ctx_all
    wcs, shape, (x0, y0), pads = padded_frame(ref, pad, allm)
    padded = shape != det_shape
    if pad and verbose:
        print(f"  padded frame: {shape[1]} x {shape[0]} px (pads top "
              f"{pads['top']}, bottom {pads['bottom']}, left "
              f"{pads['left']}, right {pads['right']})")
    paths = {}
    for filt, metas in sorted(group["direct"].items()):
        layers, info = [], []
        for m in metas:
            img = ref if m["path"] == ref.path else rio.load(m["path"])
            dx, dy, dev = offset_summary(img.wcs, wcs, shape)
            layers.append(resample(img, wcs, shape))
            info.append((os.path.basename(m["path"]), dx, dy))
        data, err, nexp, sat = coadd(layers)
        nctx = np.zeros(shape, np.int16)
        cinfo = []
        if pad:
            clay = []
            for m in context.get(filt, []):
                if not overlaps(m["path"], wcs, shape):
                    continue
                img = rio.load(m["path"])
                clay.append(resample(img, wcs, shape))
                cinfo.append(os.path.basename(m["path"]))
            if clay:
                cd, ce, cn, cs = coadd(clay)
                fill = (nexp == 0) & (cn > 0)
                data = np.where(fill, cd, data)
                err = np.where(fill, ce, err)
                sat = np.where(fill, cs, sat)
                nctx = np.where(fill, cn, 0).astype(np.int16)
        dq = np.zeros(shape, np.uint32)
        dq[(nexp == 0) & (nctx == 0)] |= np.uint32(DQ.DO_NOT_USE)
        dq[sat] |= np.uint32(DQ.SATURATED)
        hdr = fits.Header()
        hdr["GROUP"] = group["name"]
        hdr["FILTER"] = filt
        # long paths leave no room for an inline comment on the card
        hdr["REFPATH"] = group["ref_meta"]["path"]
        hdr.add_comment("REFPATH: reference-frame exposure")
        hdr["NCOMBINE"] = len(metas)
        hdr["EXPTIME"] = float(sum(m["exptime"] for m in metas))
        hdr["PADX0"] = (x0, "ref-detector pixel 0 is frame pixel PADX0")
        hdr["PADY0"] = (y0, "ref-detector pixel 0 is frame pixel PADY0")
        hdr["DETNX"] = (det_shape[1], "reference detector size")
        hdr["DETNY"] = det_shape[0]
        for k_, v_ in pads.items():
            hdr["PAD" + k_[:3].upper()] = v_
        hdr["NCONTEXT"] = (len(cinfo), "context exposures (fill only)")
        for k, (fn, dx, dy) in enumerate(info):
            hdr[f"IN{k:03d}"] = fn
            hdr[f"DX{k:03d}"] = (round(dx, 3), "pixel offset to ref frame")
            hdr[f"DY{k:03d}"] = round(dy, 3)
        for k, fn in enumerate(cinfo):
            hdr[f"CTX{k:03d}"] = fn
        path = os.path.join(outdir, f"direct_{group['name']}_{filt}.fits")
        hdus = [fits.PrimaryHDU(header=hdr),
                fits.ImageHDU(data, name="SCI"),
                fits.ImageHDU(err, name="ERR"),
                fits.ImageHDU(nexp, name="NEXP"),
                fits.ImageHDU(dq, name="DQ")]
        if pad:
            hdus.append(fits.ImageHDU(nctx, name="NCTX"))
        fits.HDUList(hdus).writeto(path, overwrite=True)
        paths[filt] = path
        if verbose:
            offs = ", ".join(f"({dx:+.2f},{dy:+.2f})" for _, dx, dy in info)
            print(f"  {filt}: coadded {len(metas)} exposure(s), offsets to "
                  f"ref frame {offs} px"
                  + (f"; {len(cinfo)} context exposure(s) fill "
                     f"{int((nctx > 0).sum())} px" if cinfo else "")
                  + ("" if not padded else
                     f"; {int(((nexp > 0) | (nctx > 0)).sum())} of "
                     f"{shape[0] * shape[1]} frame px covered"))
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
    x0, y0 = int(hdr.get("PADX0", 0)), int(hdr.get("PADY0", 0))
    if x0 or y0 or data.shape != (hdr.get("DETNY", data.shape[0]),
                                  hdr.get("DETNX", data.shape[1])):
        wcs = PaddedWCS(wcs, x0, y0)
    return rio.L2Image(path=path, element=filt, detector=det, exposure=-1,
                       visit_id=group_name, exptime=float(hdr["EXPTIME"]),
                       roll=roll, data=data, err=err, dq=dq, wcs=wcs)


def load_coverage(outdir, group_name, filt):
    """(own, context) exposure-count maps of a coadd and its frame
    (x0, y0, detector shape): own = the group's exposures, context =
    other exposures filling the padding (zeros if none)."""
    from astropy.io import fits
    path = os.path.join(outdir, f"direct_{group_name}_{filt}.fits")
    with fits.open(path) as h:
        hdr = h[0].header
        own = h["NEXP"].data.astype(np.int16)
        ctx = (h["NCTX"].data.astype(np.int16) if "NCTX" in h
               else np.zeros_like(own))
    det = (int(hdr.get("DETNY", own.shape[0])),
           int(hdr.get("DETNX", own.shape[1])))
    return own, ctx, (int(hdr.get("PADX0", 0)), int(hdr.get("PADY0", 0)),
                      det)


def coverage_label(own, ctx, x, y):
    """Per position (frame pixels): 'own' (the group's imaging), 'context'
    (context imaging only) or 'none'."""
    from scipy.ndimage import binary_dilation, binary_fill_holes
    ny, nx = own.shape
    # the footprints, not the good pixels: holes in the coverage (bad or
    # saturated pixels) inside a footprint do not take a source out of it
    own = binary_dilation(binary_fill_holes(own > 0), iterations=8)
    ctx = binary_dilation(binary_fill_holes(ctx > 0), iterations=8)
    ix = np.clip(np.round(np.asarray(x, float)).astype(int), 0, nx - 1)
    iy = np.clip(np.round(np.asarray(y, float)).astype(int), 0, ny - 1)
    inb = ((np.asarray(x) > -0.5) & (np.asarray(x) < nx - 0.5)
           & (np.asarray(y) > -0.5) & (np.asarray(y) < ny - 0.5))
    o = inb & (own[iy, ix] > 0)
    c = inb & ~o & (ctx[iy, ix] > 0)
    return np.where(o, "own", np.where(c, "context", "none"))


def direct_filters(outdir, group_name):
    import glob
    pre = os.path.join(outdir, f"direct_{group_name}_")
    return sorted(p[len(pre):-5] for p in glob.glob(pre + "*.fits"))
