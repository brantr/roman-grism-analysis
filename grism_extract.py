#!/usr/bin/env python
"""Roman grism extraction pipeline driver.

Steps (run in order; each writes to the output directory):
    detect  - detect sources in the reference direct image (default F106),
              build a segmentation map and forced multiband photometry.
    trace   - fit an empirical trace model from bright isolated stars.
    calibrate - check the wavelength zero point with stellar SED features
              and measure the grism sensitivity against the official curve,
              using template fits to the multiband photometry.
    model   - forward-model the whole grism image (all sources' first and
              zeroth orders + structured background); fits the zeroth-order
              offsets from a first pass if needed.
    features - fit the zeroth orders with empirical (NMF) templates and the
              V patterns of very bright stars' zeroth orders with their own
              symmetric parts; mask what the fits leave behind
              (mask_<name>.fits, applied by extract and lines). Optional:
              without it, extract and lines run as before.
    extract - optimal 1D spectra of all sources: median-filtered,
              emission-line-only (spec1d_<name>_mf.fits; --bkg median, the
              default) and forward-model, contamination-subtracted
              (spec1d_<name>.fits).
    lines   - emission-line candidates, confirmed across exposures
              (line_candidates_mf.fits / .csv; without _mf with --bkg
              model).
    limits  - emission-line flux sensitivity: 1-sigma line-flux errors of
              every source vs wavelength, the noise calibration of the
              line search, and its completeness from injected lines
              (line_limits_<group>_mf.fits, line_completeness_<group>_mf
              .fits; without _mf with --bkg model).
    combine - several roll angles (exposure groups): associate sources on
              the sky, merge each roll's confirmed lines, re-measure them on
              the stack of all exposures, and stack the 1D spectra
              (field_assoc.fits, field_lines.fits/.csv, field_spec1d.fits).
    photoz  - photometric redshifts of every source from the direct-image
              photometry with EAZY (needs only `detect`); if `lines` has
              been run, compares them with the grism line redshifts
              (photoz_<group>.fits, photoz_specz_<group>.fits/.csv).

Example:
    python grism_extract.py detect -i data/L2 -o outputs
    python grism_extract.py trace  -i data/L2 -o outputs
    python grism_extract.py calibrate -i data/L2 -o outputs
    python grism_extract.py model -i data/L2 -o outputs
    python grism_extract.py features -i data/L2 -o outputs
    python grism_extract.py extract -i data/L2 -o outputs
    python grism_extract.py lines -i data/L2 -o outputs
    python grism_extract.py limits -i data/L2 -o outputs
    python grism_extract.py combine -i data/L2 -o outputs   # >1 roll
    python grism_extract.py photoz -i data/L2 -o outputs

The line products come from the median-filtered spectra (suffix _mf) by
default; --bkg model gives the forward-model ones (no suffix). The forward
model (model, features) always runs: it supplies the extraction profiles,
the contamination and zeroth-order flags, and the continuum spectra.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from astropy.io import fits

from romangrism import CALIB_VERSION
from romangrism import io as rio



# ------------------------------------------------------- terminal output
# Without --verbose, each stage shows a progress bar and a few summary lines
# on the terminal; everything else goes to <outdir>/logs/<step>.log.
VERBOSE = True
_TERM = sys.stdout


def say(*parts):
    """A summary line: always on the terminal (and in the log)."""
    msg = " ".join(str(x) for x in parts)
    if not VERBOSE:
        _TERM.write(msg + "\n")
        _TERM.flush()
    print(msg)


def _hms(sec):
    sec = int(round(sec))
    return (f"{sec // 3600}h{sec % 3600 // 60:02d}m" if sec >= 3600 else
            f"{sec // 60}m{sec % 60:02d}s" if sec >= 60 else f"{sec}s")


class Progress:
    """A progress bar with elapsed time and an estimate of the time left
    (terminal only, and only without --verbose)."""

    def __init__(self, label, total):
        self.label, self.total, self.n = label, max(int(total), 1), 0
        self.t0 = time.time()
        self.on = not VERBOSE
        self.tty = self.on and hasattr(_TERM, "isatty") and _TERM.isatty()
        self._last = -1
        self.draw()

    def update(self, k=1):
        self.n = min(self.n + k, self.total)
        self.draw()

    def draw(self):
        if not self.on:
            return
        el = time.time() - self.t0
        left = (f" · ~{_hms(el / self.n * (self.total - self.n))} left"
                if 0 < self.n < self.total else "")
        w = 28
        fill = int(round(w * self.n / self.total))
        line = (f"{self.label} [{'█' * fill}{'░' * (w - fill)}] "
                f"{self.n}/{self.total} · {_hms(el)}{left}")
        if self.tty:
            _TERM.write("\r" + line + "\033[K")
            _TERM.flush()
        elif self.n == self.total or self.n * 10 // self.total != self._last:
            self._last = self.n * 10 // self.total    # every 10 % in a log
            _TERM.write(line + "\n")
            _TERM.flush()

    def iter(self, items, close=True):
        """Iterate, advancing the bar as each item is finished (also when
        the loop body ends with `continue`)."""
        for it in items:
            yield it
            self.update()
        if close:
            self.close()

    def close(self):
        if self.on and self.tty:
            _TERM.write("\r\033[K")
            _TERM.flush()


def plan(datadir, ref_filter="F106"):
    """One entry per grism exposure, grouped by detector and roll.

    Each entry carries its group (name, reference filter and the direct
    exposures of every filter in the group); see romangrism.frames. Direct
    images of a group are resampled onto one reference frame and coadded per
    filter, so the number of filters and dithers may vary."""
    from romangrism import frames as fr
    out = []
    for g in fr.make_groups(datadir, ref_filter):
        for gm in sorted(g["grism"], key=lambda m: (m["visit_id"],
                                                     m["exposure"])):
            direct = {el: dict(path=ms[0]["path"], exposure=ms[0]["exposure"],
                               n=len(ms))
                      for el, ms in g["direct"].items()}
            out.append(dict(grism=gm, group=g["name"], groupobj=g,
                            direct=direct, ref=g["ref_filter"],
                            roll=g["roll"], detector=g["detector"]))
    # unique short names: add the visit if exposure numbers repeat, with as
    # many of its trailing digits as it takes to tell the exposures apart
    # (9 digits are not always enough: visits of different passes share
    # them, e.g. 0106101001001002001 and 0106102002001002001)
    keys = [(p["detector"], p["grism"]["exposure"]) for p in out]
    vlen = max((len(p["grism"]["visit_id"]) for p in out), default=9)
    for n in (9, 12, 15, vlen):
        names = [(p["detector"], p["grism"]["visit_id"][-n:],
                  p["grism"]["exposure"]) for p in out]
        if len(set(names)) == len(names):
            break
    for p in out:
        gm = p["grism"]
        dup = keys.count((p["detector"], gm["exposure"])) > 1
        p["name"] = (f"{p['detector'].lower()}_g{gm['exposure']:04d}" if not dup
                     else f"{p['detector'].lower()}_v{gm['visit_id'][-n:]}"
                          f"_g{gm['exposure']:04d}")
    # never two exposures with one name (their products would overwrite
    # each other): number any that still collide
    seen = {}
    for p in out:
        k = p["name"]
        seen[k] = seen.get(k, 0) + 1
        if seen[k] > 1:
            p["name"] = f"{k}_{seen[k]}"
    return out


def tag(g, p=None):
    """Output name of a grism exposure (prefer the plan entry's name)."""
    if p is not None and "name" in p:
        return p["name"]
    return f"{g['detector'].lower()}_g{g['exposure']:04d}"


def groups_of(ps):
    seen = {}
    for p in ps:
        seen.setdefault(p["group"], []).append(p)
    return seen


def borrow_catalog(g, outdir):
    """For a group without direct images of its own roll: resample the
    donor group's direct exposures onto this group's frame (its first grism
    exposure's WCS), and map the donor's catalog (same IDs and photometry)
    and segmentation map into it. Source images are then in this roll's
    orientation, as the forward model needs. Returns (catalog, segm, the
    group's reference image)."""
    from astropy.table import Table
    from scipy.ndimage import map_coordinates

    from romangrism import frames as fr
    gname, dname = g["name"], g["donor"]
    cp = os.path.join(outdir, f"catalog_{dname}.fits")
    sp = os.path.join(outdir, f"segm_{dname}.fits")
    if not (os.path.exists(cp) and os.path.exists(sp)):
        print(f"{gname}: no direct images of its own; donor group {dname} "
              f"has no catalog yet - skipping")
        return None, None, None
    print(f"{gname}: no direct images of its own roll; borrowing the direct "
          f"images and catalog of {dname} (covers "
          f"{100 * g.get('donor_overlap', 0):.0f}% of the detector), "
          f"resampled onto {os.path.basename(g['ref_meta']['path'])}'s frame")
    fr.build_direct(g, outdir)
    ref = fr.load_direct(outdir, gname, g["ref_filter"])
    dref = fr.load_direct(outdir, dname, g["ref_filter"])
    shape = ref.data.shape
    # segmentation: nearest donor pixel of every pixel of this frame
    mx, my = fr.pixel_map(dref.wcs, ref.wcs, shape)
    dseg = fits.getdata(sp).astype(np.int32)
    seg = map_coordinates(dseg, [np.round(my), np.round(mx)], order=0,
                          mode="constant", cval=0).astype(np.int32)
    seg[~np.isfinite(ref.data)] = 0
    cat = Table.read(cp)
    x0d, y0d = np.asarray(cat["x"], float), np.asarray(cat["y"], float)
    x, y = fr.map_positions(x0d, y0d, dref.wcs, ref.wcs)
    cat["x"], cat["y"] = x, y
    # orientation: map a unit step along each source's major axis
    if "theta" in cat.colnames:
        th = np.radians(np.asarray(cat["theta"], float))
        xa, ya = fr.map_positions(x0d + np.cos(th), y0d + np.sin(th),
                                  dref.wcs, ref.wcs)
        cat["theta"] = np.degrees(np.arctan2(ya - y, xa - x))
    # bounding boxes of the mapped segments (sources off this frame get an
    # empty box at their position and no model)
    from scipy.ndimage import find_objects
    sl = find_objects(seg)
    ids = np.asarray(cat["id"], int)
    for c in ("bbox_xmin", "bbox_xmax", "bbox_ymin", "bbox_ymax"):
        cat[c] = np.zeros(len(cat), int)
    for i, lab in enumerate(ids):
        s_ = sl[lab - 1] if 0 < lab <= len(sl) else None
        if s_ is None:
            xi = int(np.clip(round(x[i]), 0, shape[1] - 1))
            yi = int(np.clip(round(y[i]), 0, shape[0] - 1))
            cat["bbox_xmin"][i] = cat["bbox_xmax"][i] = xi
            cat["bbox_ymin"][i] = cat["bbox_ymax"][i] = yi
        else:
            cat["bbox_ymin"][i], cat["bbox_ymax"][i] = s_[0].start, \
                s_[0].stop - 1
            cat["bbox_xmin"][i], cat["bbox_xmax"][i] = s_[1].start, \
                s_[1].stop - 1
    # orientation of the borrowed images relative to this frame
    dang = (float(ref.roll) - float(dref.roll) + 180.0) % 360.0 - 180.0
    for k in list(cat.meta):
        if k in ("GROUP", "REFIMG"):
            del cat.meta[k]
    cat.meta["DONOR"] = dname
    cat.meta["DROLL"] = round(dang, 3)
    ny, nx = shape
    on = (x > -0.5) & (x < nx - 0.5) & (y > -0.5) & (y < ny - 0.5)
    print(f"  {len(cat)} {dname} sources, {int(on.sum())} on this frame; "
          f"images rotated by {dang:+.2f} deg")
    return cat, seg, ref


# detection thresholds (units of each detection image's own noise map).
# The combined image's noise map is closer to its real noise than a single
# band's (the smoothed S/N scatters by 0.65 against 0.47 for F106), so the
# same purity needs a higher number: on the test data 3.5 on the combined
# image gives 11 detections on the negated image, against 7 for F106 alone
# at 2.5, and 6581 sources against 4385.
NSIGMA_REF = 2.5
NSIGMA_MULTI = 3.5


def write_detection_image(outdir, gname, img, rms, bands, ref):
    """The combined detection image (f_nu, Jy per pixel) and its noise,
    detection_<group>.fits, with the reference frame's pixel grid."""
    hdr = fits.Header()
    hdr["GROUP"] = gname
    hdr["BANDS"] = (",".join(bands), "bands in the detection image")
    hdr["BUNIT"] = "Jy"
    hdr["COMMENT"] = ("noise-weighted sum of the background-subtracted "
                      "bands, weights c_b/rms_b^2 (issue #16)")
    fits.HDUList([fits.PrimaryHDU(img, header=hdr),
                  fits.ImageHDU(rms, name="RMS")]).writeto(
        os.path.join(outdir, f"detection_{gname}.fits"), overwrite=True)


def run_detect(args):
    """Per group: coadd every direct filter on the reference frame, detect
    on a noise-weighted combination of all filters (--detect-bands ref:
    the reference filter alone), photometry in every filter with the same
    segmentation (stamps and morphology from the reference filter); then
    map the catalog into every grism exposure's pixel frame."""
    from romangrism import detect as det
    from romangrism import forward as fw
    from romangrism import frames as fr
    os.makedirs(args.outdir, exist_ok=True)
    groups = list(groups_of(plan(args.datadir, args.ref)).items())
    pad = fr.parse_pad(getattr(args, "pad", "none"))
    all_groups = (fr.make_groups(args.datadir, args.ref, direct_only=True)
                  if pad else [])
    extra = (fr.make_groups(args.context, args.ref, direct_only=True)
             if pad and getattr(args, "context", None) else [])
    for gname, ps in Progress("detect", len(groups)).iter(groups):
        g = ps[0]["groupobj"]
        t0 = time.time()
        if g["ref_filter"] is None:
            say(f"detect: {gname}: no direct images in this group, and no "
                f"other group's direct images cover it - cannot build a "
                f"source catalog; skipping {len(ps)} grism exposure(s)")
            continue
        if g.get("donor"):
            cat, segm_data, ref = borrow_catalog(g, args.outdir)
            if cat is None:
                continue
        else:
            print(f"{gname}: reference frame "
                  f"{os.path.basename(g['ref_meta']['path'])}; detection "
                  f"filter {g['ref_filter']}; filters {sorted(g['direct'])}")
            ctx = (fr.context_metas(g, all_groups, extra) if pad else {})
            fr.build_direct(g, args.outdir, pad=pad, context=ctx)
            ref = fr.load_direct(args.outdir, gname, g["ref_filter"])
            imgs = {el: (ref if el == g["ref_filter"] else
                         fr.load_direct(args.outdir, gname, el))
                    for el in sorted(g["direct"])}
            jy = fw.band_conversions({el: g["direct"][el][0]["path"]
                                      for el in imgs})
            det_bands = ([g["ref_filter"]] if args.detect_bands == "ref"
                         else [el for el in imgs if el in jy])
            if len(det_bands) > 1:
                # all filters, noise-weighted (issue #16)
                segm, dimg, drms, conv, per = det.detect_multi(
                    {el: imgs[el] for el in det_bands}, jy,
                    nsigma=(args.nsigma if args.nsigma is not None
                            else NSIGMA_MULTI), npixels=args.npixels,
                    contrast=args.deblend_contrast)
                sub, rms = per[g["ref_filter"]] if g["ref_filter"] in per \
                    else (None, None)
                if sub is None:
                    bkg, rms = det.background(
                        ref, mask=segm.make_source_mask(size=11))
                    sub = np.nan_to_num(ref.data - bkg)
                write_detection_image(args.outdir, gname, dimg, drms,
                                      det_bands, ref)
            else:
                det_bands = [g["ref_filter"]]
                segm, sub, rms, conv = det.detect(
                    ref, nsigma=(args.nsigma if args.nsigma is not None
                                 else NSIGMA_REF), npixels=args.npixels,
                    contrast=args.deblend_contrast)
            mask = segm.make_source_mask(size=11)
            others = {}
            for el in sorted(g["direct"]):
                if el == g["ref_filter"]:
                    continue
                img = imgs[el]
                bkg, orms = det.background(img, mask=mask)
                others[el] = (img, np.nan_to_num(img.data - bkg), orms)
            cat = det.catalog(ref, segm, sub, rms, conv, others=others)
            # issue #15: where each source's position is covered - by the
            # group's own imaging (science target) or only by context
            # imaging in the padding (modelled as a contaminant only)
            own, ctxm, (px0, py0, _) = fr.load_coverage(
                args.outdir, gname, g["ref_filter"])
            cat["coverage"] = fr.coverage_label(own, ctxm, cat["x"],
                                                cat["y"])
            cat.meta["PADX0"], cat.meta["PADY0"] = px0, py0
            nctx_src = int((cat["coverage"] == "context").sum())
            if nctx_src:
                say(f"detect: {gname}: {nctx_src} source(s) in the "
                    "padding (context imaging only), modelled as "
                    "contaminants")
            cat.meta["DETBANDS"] = ",".join(det_bands)
            cat.meta["DBCONTR"] = args.deblend_contrast
            print(f"{gname}: detection image from {', '.join(det_bands)}: "
                  f"{len(cat)} sources")
            segm_data = segm.data
        # spurious detections: chains along straight streaks in the direct
        # image and faint detections in saturated stars' halos
        if "artefact" not in cat.colnames:
            from romangrism import artefacts as af_
            from romangrism import trace as tr_
            fl, notes = af_.flag_catalog(cat, tr_.point_like(cat),
                                         g["ref_filter"])
            cat["artefact"] = fl
            for nt in notes:
                print(f"detect: {gname}: {nt}")
            if (fl != "").any():
                say(f"detect: {gname}: {int((fl == 'streak').sum())} "
                    "source(s) on direct-image streaks and "
                    f"{int((fl == 'halo').sum())} in saturated-star halos "
                    "flagged as spurious")
        cat.meta["GROUP"] = gname
        cat.meta["REFBAND"] = g["ref_filter"]
        cat.meta["REFIMG"] = os.path.basename(g["ref_meta"]["path"])
        cat.meta["BANDS"] = ",".join(sorted(g["direct"]))
        cat.meta["CALVER"] = CALIB_VERSION
        cat.write(os.path.join(args.outdir, f"catalog_{gname}.fits"),
                  overwrite=True)
        hdr = fits.Header()
        hdr["GROUP"] = gname
        hdr["REFIMG"] = cat.meta["REFIMG"]
        if g.get("donor"):
            hdr["DONOR"] = g["donor"]
        fits.writeto(os.path.join(args.outdir, f"segm_{gname}.fits"),
                     np.asarray(segm_data, np.int32), hdr, overwrite=True)
        say(f"detect: {gname}: {len(cat)} sources"
            + (f" (catalog borrowed from {g['donor']})" if g.get("donor")
               else "") + f", {len(ps)} grism exposure(s) "
            f"({time.time() - t0:.0f}s)")
        # per grism exposure: positions in its own pixel frame
        import asdf
        for p in ps:
            name = tag(p["grism"], p)
            with asdf.open(p["grism"]["path"], lazy_load=True) as af:
                gw = af.tree["roman"]["meta"]["wcs"]
                xg, yg = fr.map_positions(cat["x"], cat["y"], ref.wcs, gw)
                dx, dy, dev = fr.offset_summary(ref.wcs, gw)
            t = cat.copy(copy_data=True)
            t.rename_column("x", "x_ref")
            t.rename_column("y", "y_ref")
            t.add_column(xg, name="x", index=1)
            t.add_column(yg, name="y", index=2)
            t.meta["GRISM"] = os.path.basename(p["grism"]["path"])
            t.meta["GDX"] = (round(-dx, 3))
            t.meta["GDY"] = (round(-dy, 3))
            t.write(os.path.join(args.outdir, f"sources_{name}.fits"),
                    overwrite=True)
            inside = ((xg > -0.5) & (xg < 4087.5) & (yg > -0.5)
                      & (yg < 4087.5))
            print(f"  {name}: catalog mapped to grism frame (median offset "
                  f"{-dx:+.2f}, {-dy:+.2f} px); {inside.sum()} of {len(t)} "
                  f"sources inside the grism detector")


# products each per-exposure step needs from the earlier steps
NEEDS = {
    "trace": ["sources_{n}.fits"],
    "calibrate": ["sources_{n}.fits", "trace_{n}.json"],
    "model": ["sources_{n}.fits", "trace_{n}.json", "calib_{n}.json"],
    "features": ["sources_{n}.fits", "trace_{n}.json", "calib_{n}.json",
                 "zeroth_{n}.json", "fmodel_{n}.fits"],
    "extract": ["sources_{n}.fits", "trace_{n}.json", "calib_{n}.json",
                "zeroth_{n}.json", "fmodel_{n}.fits"],
}
MADE_BY = {"sources": "detect", "trace": "trace", "calib": "calibrate",
           "zeroth": "model", "fmodel": "model"}


def each_exposure(args, step):
    """Yield (plan entry, name) for every grism exposure, skipping those
    whose inputs from earlier steps are missing, and continuing past an
    exposure that fails (the caller runs its work inside `with guard`).
    A summary of skipped and failed exposures is printed at the end, and
    the step exits with status 1 if any."""
    import traceback
    from contextlib import contextmanager
    skipped, failed = [], []

    @contextmanager
    def guard(name):
        try:
            yield
        except KeyboardInterrupt:
            raise
        except Exception as e:                       # noqa: BLE001
            tb = traceback.format_exc().strip().splitlines()
            print(f"{name}: FAILED in {step}: {type(e).__name__}: {e}")
            print("    " + "\n    ".join(tb[-6:]))
            failed.append((name, f"{type(e).__name__}: {e}"))

    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"], p)
        miss = [f.format(n=name) for f in NEEDS.get(step, [])
                if not os.path.exists(os.path.join(args.outdir,
                                                   f.format(n=name)))]
        if miss:
            by = sorted({MADE_BY[m.split("_")[0]] for m in miss})
            print(f"{name}: skipped - missing {', '.join(miss)} "
                  f"(from {', '.join(by)}; rerun that step and check its "
                  f"output for this exposure)")
            skipped.append(name)
            continue
        yield p, name, guard
    if skipped or failed:
        print(f"\n{step}: {len(skipped)} exposure(s) skipped, "
              f"{len(failed)} failed")
        for n, e in failed:
            print(f"  FAILED {n}: {e}")
        if skipped:
            print("  skipped (missing inputs): " + ", ".join(skipped))
        each_exposure.status = 1


def each_exposure_guard(name, step):
    """Report a failure of one exposure outside each_exposure's loop."""
    import traceback
    from contextlib import contextmanager

    @contextmanager
    def g():
        try:
            yield
        except Exception as e:                       # noqa: BLE001
            tb = traceback.format_exc().strip().splitlines()
            print(f"{name}: FAILED in {step}: {type(e).__name__}: {e}")
            print("    " + "\n    ".join(tb[-6:]))
            each_exposure.status = 1
    return g()


def add_official_geometry(p, name, outdir):
    """Evaluate the official in-flight optical model for every source of the
    exposure (issue #14): focal-plane positions from RA/Dec and the
    pointing, and per-source trace/wavelength coefficients, stored in
    sources_<grism>.fits. Without the model package the pipeline keeps the
    legacy empirical map, with a warning."""
    from astropy.table import Table

    from romangrism import optmodel
    from romangrism.refdata import GRISM_EDGES_NM
    path = os.path.join(outdir, f"sources_{name}.fits")
    if not optmodel.available():
        print(f"  WARNING: {name}: the official grism optical model is not "
              f"installed ({optmodel.INSTALL}); using the legacy "
              "wavelength map, which is off by up to ~150 A")
        return False
    t = Table.read(path)
    lam_blue = 10.0 * GRISM_EDGES_NM[p["detector"]][0]
    err = optmodel.add_geometry(t, p["grism"]["path"], p["detector"],
                                lam_blue)
    t.write(path, overwrite=True)
    print(f"  {name}: official optical model {optmodel.CONFIG} evaluated "
          f"for {len(t)} sources (polynomial error < {err:.2f} A)")
    return True


# --------------------------------------------- per-exposure work, parallel
def _w_trace(p, name, outdir, prior=None, prior_from=None):
    from romangrism import trace as tr
    add_official_geometry(p, name, outdir)
    res = tr.fit_from_files(p, os.path.join(outdir, f"sources_{name}.fits"),
                            outdir=outdir, name=name, prior=prior,
                            prior_from=prior_from)
    with open(os.path.join(outdir, f"trace_{name}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"{name}: trace model written"
          + (" (median model of other exposures)" if prior else ""))
    return res


def _w_calibrate(p, name, outdir):
    from romangrism import calibrate as cal
    r = cal.run(p, name, outdir=outdir)
    zs = r["zero_point_scans"]
    print(f"{name}: {r['n_stars']} stars; "
          + "; ".join(f"{k}: {v['best_rows']:+.1f} rows" if "best_rows" in v
                      else f"{k}: {v['best_A']:.0f} A"
                      for k, v in zs.items())
          + f"; throughput ratio "
          f"{r['median_throughput_ratio_1p2_1p8um']:.3f}")
    for n_ in r.get("notes", []):
        print(f"  note: {n_}")


def _w_model(p, name, outdir, refit_zeroth=False, psf="auto"):
    from romangrism import forward as fw
    from romangrism import trace as tr
    zfile = os.path.join(outdir, f"zeroth_{name}.json")
    if refit_zeroth or not os.path.exists(zfile):
        print(f"{name}: first pass (first order only)")
        fm, data, bkg, resid, mask, refine = fw.run(
            p, name, outdir=outdir, use_zeroth=False, psf=psf)
        z, ztab = tr.fit_zeroth_order(resid, fm.t,
                                      fm.counts.sum(1) * fm.scale)
        z["calib_version"] = CALIB_VERSION
        with open(zfile, "w") as fh:
            json.dump(z, fh, indent=1)
        ztab.write(os.path.join(outdir, f"zeroth_{name}.fits"),
                   overwrite=True)
        print(f"  zeroth order: n={z['n']} frac={z['frac']:.4f} "
              f"dx0={z['dx']['coef'][0]:.1f} dy0={z['dy']['coef'][0]:.1f}"
              f" (rms {z['dx']['rms']:.2f}, {z['dy']['rms']:.2f} px)")
    print(f"{name}: full model")
    fw.run(p, name, outdir=outdir, use_zeroth=True, psf=psf)


def _w_extract(p, name, outdir, bkg="model"):
    from romangrism import extract as ex
    t0 = time.time()
    fm, out, idx = ex.run(p, name, outdir=outdir, bkg_mode=bkg)
    ok = np.isfinite(out["COUNTS"]).sum(1) > 100
    print(f"{name}: extracted {ok.sum()} / {len(idx)} sources "
          f"({time.time() - t0:.0f}s)")


def _w_features(p, name, outdir):
    from romangrism import features as ft
    t0 = time.time()
    print(f"{name}: zeroth orders and V patterns")
    ft.fit_exposure(p, name, outdir)
    print(f"{name}: features done ({time.time() - t0:.0f}s)")


_WORKERS = {"trace": _w_trace, "calibrate": _w_calibrate,
            "model": _w_model, "features": _w_features,
            "extract": _w_extract}


def _run_job(step, p, name, kw):
    """One exposure in a worker process: its output is captured and
    returned, so that the logs of parallel exposures do not interleave."""
    import contextlib
    import io
    import traceback
    import warnings
    buf = io.StringIO()
    ok, res, err = True, None, ""
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                res = _WORKERS[step](p, name, **kw)
            except Exception as e:                      # noqa: BLE001
                ok = False
                tb = traceback.format_exc().strip().splitlines()
                err = f"{type(e).__name__}: {e}"
                print(f"{name}: FAILED in {step}: {err}")
                print("    " + "\n    ".join(tb[-6:]))
    return name, ok, buf.getvalue(), res, err


# memory one worker needs at its peak [GB] (measured: model 2.9 GB)
STEP_GB = {"trace": 1.0, "calibrate": 1.5, "model": 3.2, "features": 3.5,
           "extract": 3.2}


def _mem_gb():
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                / 1e9)
    except (ValueError, OSError, AttributeError):
        return None


def n_jobs(args, n, step=None):
    """Worker processes for n exposures: --jobs, else half the CPUs (at
    most 8) and no more than 60 % of the memory allows; never more than
    n."""
    j = getattr(args, "jobs", None)
    if not j or j < 1:
        j = max(1, min(8, (os.cpu_count() or 2) // 2))
        mem = _mem_gb()
        if mem and step in STEP_GB:
            j = max(1, min(j, int(0.6 * mem / STEP_GB[step])))
    return max(1, min(j, n))


def for_each_exposure(args, step, items=None, **kw):
    """Run one step's work on every grism exposure, in parallel processes
    (--jobs). Exposures whose inputs from earlier steps are missing are
    skipped; a failure in one exposure does not stop the others. Prints a
    summary and sets exit status 1 if anything was skipped or failed.
    Returns {name: (plan entry, result)} for the exposures that worked."""
    skipped, failed, done = [], [], {}
    if items is None:
        items = []
        for p in plan(args.datadir, args.ref):
            name = tag(p["grism"], p)
            miss = [f.format(n=name) for f in NEEDS.get(step, [])
                    if not os.path.exists(os.path.join(args.outdir,
                                                       f.format(n=name)))]
            if miss:
                by = sorted({MADE_BY[m.split("_")[0]] for m in miss})
                print(f"{name}: skipped - missing {', '.join(miss)} "
                      f"(from {', '.join(by)}; rerun that step and check "
                      f"its output for this exposure)")
                skipped.append(name)
                continue
            items.append((p, name, {}))
    if not items:
        if skipped:
            say(f"{step}: all {len(skipped)} exposure(s) skipped: their "
                "inputs from an earlier step are missing (see the log for "
                "which files and steps)")
            each_exposure.status = 1
        else:
            say(f"{step}: no grism exposures found")
        return done
    kw = dict(outdir=args.outdir, **kw)
    jobs = n_jobs(args, len(items), step)
    pend = {name: p for p, name, _ in items}
    t0 = time.time()
    say(f"{step}: {len(items)} exposure(s) on {jobs} process"
        f"{'es' if jobs > 1 else ''}")
    bar = Progress(step, len(items))

    def collect(name, ok, log, res, err):
        sys.stdout.write(log)
        sys.stdout.flush()
        if ok:
            done[name] = (pend[name], res)
        else:
            failed.append((name, err))
        bar.update()

    if jobs == 1:
        for p, name, extra in items:
            collect(*_run_job(step, p, name, {**kw, **extra}))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        # one numerical thread per worker (the workers are the parallelism)
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ.setdefault(v, "1")
        with ProcessPoolExecutor(max_workers=jobs,
                                 mp_context=mp.get_context("spawn")) as ex:
            futs = [ex.submit(_run_job, step, p, name, {**kw, **extra})
                    for p, name, extra in items]
            for f in as_completed(futs):
                try:
                    collect(*f.result())
                except Exception as e:                  # noqa: BLE001
                    failed.append(("?", f"worker died: {e}"))
    bar.close()
    say(f"{step}: {len(done)} of {len(items) + len(skipped)} exposure(s) "
        f"done in {time.time() - t0:.0f}s")
    if skipped or failed:
        say(f"{step}: {len(skipped)} exposure(s) skipped, {len(failed)} "
            "failed")
        for n, e in failed:
            say(f"  FAILED {n}: {e}")
        if skipped:
            say("  skipped (missing inputs from an earlier step): "
                + ", ".join(skipped))
        each_exposure.status = 1
    return done


def run_trace(args):
    from romangrism import trace as tr
    os.makedirs(args.outdir, exist_ok=True)
    done = for_each_exposure(args, "trace")
    good, poor = {}, []
    for name, (p, res) in done.items():
        if res["n_used"] >= tr.MIN_GEO:
            good.setdefault(p["detector"], []).append((name, res))
        else:
            poor.append((p, name))
    # exposures that failed outright get the retry too
    names = set(done)
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"], p)
        if name not in names and os.path.exists(os.path.join(
                args.outdir, f"sources_{name}.fits")):
            poor.append((p, name))
    # too few stars: the trace geometry depends on the position on the
    # detector, not on the pointing or roll, so use the median model of the
    # detector's well-measured exposures
    retry = []
    for p, name in poor:
        g = good.get(p["detector"], [])
        if not g:
            say(f"trace: {name}: too few stars for the trace geometry and "
                f"no other {p['detector']} exposure with enough; its trace "
                "model is unreliable")
            each_exposure.status = 1
            continue
        src = f"{len(g)} {p['detector']} exposure(s)"
        say(f"trace: {name}: too few stars; using the median trace model "
            f"of {src}")
        retry.append((p, name, dict(prior=tr.median_models(
            [r for _, r in g]), prior_from=src)))
    if retry:
        for_each_exposure(args, "trace", items=retry)


def run_calibrate(args):
    for_each_exposure(args, "calibrate")


def run_model(args):
    for_each_exposure(args, "model", refit_zeroth=args.refit_zeroth,
                      psf=args.psf)


def run_features(args):
    """Fit the zeroth orders (and the V patterns of very bright stars) with
    empirical models; mask what the fits leave behind. Writes
    mask_<grism>.fits, which extract and lines apply."""
    for_each_exposure(args, "features")


def run_extract(args):
    """Extract every source. With --bkg median (the default, issue #20) the
    forward-model spectra (spec1d_<name>.fits: continuum and lines) are
    extracted too, since the trace check, the GUI's continuum and the
    photo-z comparison use them; the line search uses the median-filtered
    ones (spec1d_<name>_mf.fits). Each exposure's rectified 2D spectra
    (spec2d_<name>[_mf].fits) are then stacked per group
    (spec2d_<group>[_mf].fits), in the same modes; different roll angles
    are not stacked in 2D. The per-exposure 2D files are deleted unless
    --keep-2d-exposures."""
    from romangrism import extract as ex
    modes = ["model", "median"] if args.bkg == "median" else [args.bkg]
    for b in modes:
        for_each_exposure(args, "extract", bkg=b)
    for gname, ps in groups_of(plan(args.datadir, args.ref)).items():
        names = [tag(p["grism"], p) for p in ps]
        for b in modes:
            t0 = time.time()
            path = ex.stack_2d(names, gname, args.outdir, bkg_mode=b,
                               keep=args.keep_2d_exposures)
            say(f"{gname}: 2D stack of {len(names)} exposure(s) -> "
                f"{os.path.basename(path)} ({time.time() - t0:.0f}s)")


def run_lines(args):
    """Line candidates per exposure, confirmed across the exposures of each
    group (common catalog IDs). Writes line_candidates_<group>.fits/.csv
    (and line_candidates.fits/.csv when there is a single group)."""
    from romangrism import lines as L
    from romangrism.extract import SUFFIX
    sfx = SUFFIX[args.bkg]
    groups = groups_of(plan(args.datadir, args.ref))
    bar = Progress("lines", sum(len(ps) for ps in groups.values()))
    stacked = args.line_search == "stack"
    for gname, ps in groups.items():
        ps = [p for p in ps if os.path.exists(os.path.join(
            args.outdir, f"spec1d_{tag(p['grism'], p)}{sfx}.fits"))]
        if not ps:
            continue
        forced = None
        if stacked:
            stack = L.search_stack(args.outdir,
                                   [tag(p["grism"], p) for p in ps], sfx)
            forced = {sid: [c["wave"] for c in cs]
                      for sid, cs in stack.items()}
            print(f"{gname}: {sum(map(len, stack.values()))} S/N>5 "
                  f"candidates in the stack of {len(ps)} exposure(s)")
        found, names = [], []
        for p in bar.iter(ps, close=False):
            name = tag(p["grism"], p)
            res, A, t = L.search_exposure(p, name, outdir=args.outdir,
                                          suffix=sfx, forced=forced)
            found.append((res, A, t))
            names.append(name)
            own = [r for r in res if not r.get("forced")]
            print(f"{name}: {len(own)} S/N>5 candidates, "
                  f"{sum(L.passes(r) for r in own)} pass all tests")
            L.candidates_table(own, A, name).write(os.path.join(
                args.outdir, f"candidates_{name}{sfx}.fits"), overwrite=True)
        C = (L.confirm_stack(stack, found, names) if stacked
             else L.confirm_multi(found, names))
        Rj = L.rejected_table([([r for r in res if not r.get("forced")],
                                A, t) for res, A, t in found], names, C)
        Rj.meta["GROUP"] = gname
        Rj.write(os.path.join(args.outdir, f"rejected_{gname}{sfx}.fits"),
                 overwrite=True)
        nfrag = len(set(int(r.get("fragment_of", 0)) and int(A["ID"][r["k"]])
                        for res, A, _ in found for r in res) - {0})
        C.meta["GROUP"] = gname
        C.meta["NEXP"] = len(found)
        C.meta["NOTE"] = ("passes all tests (S/N>5 after empirical noise "
                          "scaling, not broad, clean sideband, local "
                          "structure<1.5, centred on the source's trace, "
                          "<30% masked, not a fragment) in >=2 exposures "
                          "within 25 A" if len(found) > 1 else
                          "single exposure: S/N>=7 and all tests; "
                          "NOT confirmed")
        if stacked:
            C.meta["NOTE"] = ("S/N>5 in the stack of the group's exposures, "
                              "spectrum tests passed there, other tests in "
                              ">= half of the exposures, consistent flux "
                              "across exposures (lines.confirm_stack)")
        C.meta["LINESRCH"] = args.line_search
        C.meta["CALVER"] = CALIB_VERSION
        C.meta["BKGMODE"] = args.bkg
        outs = [f"line_candidates_{gname}{sfx}"]
        if len(groups) == 1:
            outs.append(f"line_candidates{sfx}")
        for o in outs:
            C.write(os.path.join(args.outdir, o + ".fits"), overwrite=True)
            C.write(os.path.join(args.outdir, o + ".csv"), overwrite=True)
        gal = C[~C["is_star"]] if len(C) else C
        bar.close()
        say(f"lines: {gname} ({len(found)} exposure(s)): "
            f"{len(gal)} lines in "
            f"{len(set(gal['id'])) if len(gal) else 0} galaxies, "
            f"{sum(1 for v in set(gal['pair_id']) if v) if len(gal) else 0}"
            f" with a line pair; {len(C) - len(gal)} in stars; "
            f"{len(Rj)} source(s) with only rejected candidates "
            f"({nfrag} fragment(s) of larger objects)")


SIZE_CLASSES = (("compact", 0.0, 1.31), ("small", 1.31, 2.0),
                ("medium", 2.0, 3.0), ("extended", 3.0, 1e9))


def run_limits(args):
    """Line-flux sensitivity per group: per-source limits, noise
    calibration and injection-recovery completeness."""
    from astropy.table import Table
    from romangrism import lines as L
    from romangrism import linelimits as LL
    from romangrism import trace as tr
    from romangrism.extract import SUFFIX
    from romangrism.util import load_json, nan_ok
    sfx = SUFFIX[args.bkg]
    groups = groups_of(plan(args.datadir, args.ref))
    # three stages per group: limits, noise calibration, completeness
    bar = Progress("limits", 3 * len(groups))
    for gname, ps in groups.items():
        t0 = time.time()
        names = [tag(p["grism"], p) for p in ps]
        have = [os.path.exists(os.path.join(args.outdir,
                                            f"spec1d_{n}{sfx}.fits"))
                for n in names]
        names = [n for n, h in zip(names, have) if h]
        if not names:
            say(f"limits: {gname}: no spectra (run extract first)")
            bar.update(3)
            continue
        specs = [Table(fits.getdata(os.path.join(args.outdir,
                                                 f"spec1d_{n}{sfx}.fits")))
                 for n in names]
        t = Table.read(os.path.join(args.outdir, f"sources_{names[0]}.fits"))
        cals = [load_json(os.path.join(args.outdir, f"calib_{n}.json"))
                for n in names]
        lam = (max(c["adopted"]["lam_blue_edge_A"] for c in cals),
               min(c["adopted"]["lam_red_edge_predicted_A"] for c in cals))
        star = tr.point_like(t)
        id2k = [{int(v): k for k, v in enumerate(A["ID"])} for A in specs]
        nexp = len(specs)
        grid = LL.WAVE_GRID
        rows_all, recs = [], []
        for i in range(len(t)):
            sid = int(t["id"][i])
            rows = [(e, m[sid]) for e, m in enumerate(id2k) if sid in m]
            if not rows:
                continue
            sg = L.source_sigma_rows(t, i)
            sf = LL.source_limits(specs, rows, sg, grid)
            full = np.full((nexp, len(grid)), np.nan)
            for j, (e, _) in enumerate(rows):
                full[e] = sf[j]
            with nan_ok():       # wavelengths an exposure does not cover
                # catalog depth: a line must pass in 2 exposures (S/N >= 5
                # each), so the 2nd most sensitive exposure covering the
                # wavelength sets it; one exposure: S/N >= 7 there
                srt = np.sort(full, axis=0)          # NaN (no coverage) last
                if nexp >= 2:
                    worst = srt[1] if len(srt) > 1 else srt[0] * np.nan
                else:
                    worst = srt[0] * 7.0 / 5.0
                comb = 1 / np.sqrt(np.nansum(1 / full ** 2, 0))
                comb[~np.isfinite(full).any(0)] = np.nan
            size = next(n for n, lo, hi in SIZE_CLASSES if lo <= sg < hi)
            recs.append(dict(id=sid, sigma_rows=sg, size_class=size,
                             is_star=bool(star[i]), n_exp=len(rows),
                             sig1_F=full, lim5_catalog=5 * worst,
                             lim5_combined=5 * comb))
            if len(rows) >= min(2, nexp) and not star[i]:
                rows_all.append((sid, rows, sg))
        T = Table(rows=[{k: v for k, v in r.items()} for r in recs])
        T.meta["GROUP"] = gname
        T.meta["BKGMODE"] = args.bkg
        T.meta["WAVEGRID"] = ",".join(f"{g:.0f}" for g in grid)
        T.meta["NOTE"] = ("sig1_F: 1-sigma line flux [erg/s/cm2] per "
                          "exposure on WAVEGRID for a line with the source's "
                          "width; lim5_catalog = 5 x the 2nd most sensitive "
                          "exposure covering each wavelength (the catalog "
                          "needs S/N>=5 in 2 exposures; 7 x sigma with one "
                          "exposure); lim5_combined = "
                          "5-sigma of the combined spectrum")
        # noise calibration of the matched-filter S/N
        Cpath = os.path.join(args.outdir, f"line_candidates_{gname}{sfx}.fits")
        excl = {}
        if os.path.exists(Cpath):
            for r in Table.read(Cpath):
                excl.setdefault(int(r["id"]), []).append(float(r["wave"]))
        bar.update()
        width, med, v = LL.snr_noise_width(specs, t, rows_all, lam,
                                           exclude=excl)
        T.meta["SNRWIDTH"] = round(width, 4)
        # exposure times: header (actual and pipeline-effective) and the
        # noise-equivalent time implied by the measured S/N width
        import asdf
        used = [p for p in ps if tag(p["grism"], p) in names]
        t_act, t_hdr = [], []
        for j, p in enumerate(used):
            with asdf.open(p["grism"]["path"], lazy_load=True) as af:
                ex = af.tree["roman"]["meta"]["exposure"]
                ta = float(ex["exposure_time"])
                te = float(ex.get("effective_exposure_time", ta) or ta)
                ma = str(ex.get("ma_table_name", ""))
            t_act.append(ta)
            t_hdr.append(te)
            T.meta[f"GRISM{j + 1}"] = os.path.basename(p["grism"]["path"])
            T.meta[f"TEXP{j + 1}"] = round(ta, 3)
            T.meta[f"TEFF{j + 1}"] = round(te, 3)
            T.meta[f"MATAB{j + 1}"] = ma
        T.meta["TEXPTOT"] = round(sum(t_act), 3)
        T.meta["TEFFTOT"] = round(sum(t_hdr), 3)
        T.meta["TNOISEEQ"] = round(sum(t_hdr) / width ** 2, 2)
        T.meta["SNRMED"] = round(med, 4)
        T.meta["TAIL5"] = float(np.mean(np.abs(v) > 5))
        hy, hx = np.histogram(np.clip(v, -9.99, 9.99),
                              bins=np.arange(-10, 10.01, 0.25), density=True)
        T.meta["HISTY"] = ",".join(f"{y:.3e}" for y in hy)
        T.write(os.path.join(args.outdir, f"line_limits_{gname}{sfx}.fits"),
                overwrite=True)
        # measured fluxes of the confirmed lines (same matched filter)
        if os.path.exists(Cpath):
            C = Table.read(Cpath)
            sg_of = {r["id"]: r["sigma_rows"] for r in recs}
            rows_of = {int(t["id"][i]): [(e, m[int(t["id"][i])]) for e, m in
                                         enumerate(id2k) if int(t["id"][i])
                                         in m] for i in range(len(t))}
            fx = [LL.measure_line(specs, rows_of[int(r["id"])],
                                  sg_of[int(r["id"])], float(r["wave"]))
                  for r in C]
            F = Table()
            for c in ("id", "wave", "snr_line", "snr_min", "is_star",
                      "pair_id"):
                if c in C.colnames:
                    F[c] = C[c]
            F["flux"] = [f[0] for f in fx]
            F["flux_err"] = [f[1] for f in fx]
            F["snr_combined"] = [f[0] / f[1] if f[1] > 0 else np.nan
                                 for f in fx]
            F["flux_exp"] = [",".join(f"{v:.3e}" for v in f[2]) for f in fx]
            F.meta["NOTE"] = ("line flux [erg/s/cm2] from the matched filter "
                              "(Gaussian of the source's width) on the "
                              "continuum-subtracted spectrum, inverse-"
                              "variance mean of the exposures")
            for ext in ("fits", "csv"):
                F.write(os.path.join(args.outdir,
                                     f"line_fluxes_{gname}{sfx}.{ext}"),
                        overwrite=True)
        # completeness from injected lines (needs >= 2 exposures for the
        # catalog's confirmation criterion; otherwise single exposure)
        rng = np.random.default_rng(5)
        cand = rows_all if nexp >= 2 else [
            (r["id"], [(0, id2k[0][r["id"]])], r["sigma_rows"])
            for r in recs if not r["is_star"]]
        cand = [cand[i] for i in rng.permutation(len(cand))[:1200]]
        fl = np.geomspace(3e-17, 3e-15, 21)
        bar.update()
        R = LL.inject_recover(specs, cand, lam, fl, n_per=2,
                              nsig=5.0 if nexp >= 2 else 7.0)
        size_of = {r["id"]: r["size_class"] for r in recs}
        sz = np.array([size_of[s] for s in R["sid"]])
        out = Table()
        out["flux"] = fl
        out["complete_all"] = R["rec"].mean(1)
        for n, _, _ in SIZE_CLASSES:
            m = sz == n
            out[f"complete_{n}"] = (R["rec"][:, m].mean(1) if m.any()
                                    else np.nan)
        x = fl[:, None] / R["pred"][None, :]
        bins = np.array([2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50, 100])
        rec_x = [R["rec"][(x >= a) & (x < b)].mean() if ((x >= a) & (x < b)
                                                         ).any() else np.nan
                 for a, b in zip(bins[:-1], bins[1:])]
        out.meta["GROUP"] = gname
        out.meta["NTRIAL"] = int(R["rec"].shape[1])
        out.meta["NSRC"] = len(cand)
        for lev in (0.5, 0.8, 0.9):
            out.meta[f"F{int(lev * 100)}"] = LL.completeness_flux(
                fl, out["complete_all"], lev)
        out.meta["PLATEAU"] = float(out["complete_all"][-1])
        out.meta["XBINS"] = ",".join(str(b) for b in bins)
        out.meta["XREC"] = ",".join(f"{r:.4f}" for r in rec_x)
        out.write(os.path.join(args.outdir,
                               f"line_completeness_{gname}{sfx}.fits"),
                  overwrite=True)
        bar.update()
        gal = ~T["is_star"] & (T["n_exp"] >= min(2, nexp))
        j15 = int(np.argmin(np.abs(grid - 15000)))
        print(f"{gname}: grism exposure(s):")
        for j in range(len(t_act)):
            print(f"    {T.meta[f'GRISM{j + 1}']}  exposure "
                  f"{t_act[j]:.1f} s (header effective {t_hdr[j]:.1f} s, "
                  f"{T.meta[f'MATAB{j + 1}']})")
        print(f"  exposure time {len(t_act)} x {np.mean(t_act):.1f} s = "
              f"{sum(t_act):.1f} s; header effective {sum(t_hdr):.1f} s; "
              f"noise-equivalent effective {T.meta['TNOISEEQ']:.0f} s "
              f"(= effective / S/N width^2)")
        print(f"{gname}: {nexp} exposure(s); matched-filter S/N noise width "
              f"{width:.3f} (|S/N|>5 in {100 * T.meta['TAIL5']:.2f} % of "
              f"line-free elements)")
        print(f"  5-sigma line flux at 1.5 um (median galaxy): catalog "
              f"{np.nanmedian(T['lim5_catalog'][gal][:, j15]):.2e}, combined "
              f"{np.nanmedian(T['lim5_combined'][gal][:, j15]):.2e} "
              f"erg/s/cm2")
        for n, _, _ in SIZE_CLASSES:
            m = gal & (T["size_class"] == n)
            if m.any():
                print(f"    {n:9s} ({m.sum():4d}): catalog "
                      f"{np.nanmedian(T['lim5_catalog'][m][:, j15]):.2e}")
        print(f"  completeness (injected lines, {out.meta['NTRIAL']} trials): "
              f"50 % at {out.meta['F50']:.2e}, 80 % at {out.meta['F80']:.2e},"
              f" 90 % at {out.meta['F90']:.2e}; plateau "
              f"{100 * out.meta['PLATEAU']:.0f} % ({time.time() - t0:.0f}s)")
        say(f"limits: {gname} ({nexp} exposure(s)): 5σ line flux at "
            f"1.5 µm {np.nanmedian(T['lim5_catalog'][gal][:, j15]):.2e} "
            f"erg/s/cm2 (median galaxy); 50 % complete at "
            f"{out.meta['F50']:.2e} ({time.time() - t0:.0f}s)")
    bar.close()


# a line rejected in one roll only by contamination tests is rescued when
# another roll sees it at S/N >= RESCUE_SNR_OTHER, with a consistent flux,
# not contaminated there, and the stack of all exposures has
# S/N >= RESCUE_SNR_STACK; RESCUE_DW: same line [A]
RESCUE_SNR_OTHER, RESCUE_SNR_STACK, RESCUE_DW = 4.0, 7.0, 50.0


def run_combine(args):
    """Combine exposure groups (roll angles): a field catalog, the
    wavelength offsets between rolls, merged lines with cross-roll
    evidence (and lines rescued by another roll), stacked spectra."""
    import json

    from astropy.table import Table
    from romangrism import combine as cb
    from romangrism import frames as fr
    from romangrism import lines as L
    from romangrism import linelimits as LL
    from romangrism import trace as tr
    from romangrism.extract import SUFFIX
    sfx = SUFFIX[args.bkg]
    groups = groups_of(plan(args.datadir, args.ref))
    have = {}
    for g, ps in groups.items():
        catp = os.path.join(args.outdir, f"catalog_{g}.fits")
        names = [tag(p["grism"], p) for p in ps
                 if os.path.exists(os.path.join(
                     args.outdir, f"spec1d_{tag(p['grism'], p)}{sfx}.fits"))]
        if os.path.exists(catp) and names:
            have[g] = (Table.read(catp), names)
    if len(have) < 2:
        say(f"combine: {len(have)} exposure group(s) with spectra; nothing "
              "to combine (needs two or more roll angles / detectors)")
        return
    primary = args.group if args.group in have else next(iter(have))
    have = {primary: have[primary],
            **{g: v for g, v in have.items() if g != primary}}
    t0 = time.time()
    # 1. association and the field catalog
    A = cb.associate({g: c for g, (c, _) in have.items()}, primary)
    A.write(os.path.join(args.outdir, "field_assoc.fits"), overwrite=True)
    for g in have:
        if g != primary:
            n = int(np.sum(A[f"id_{g}"] >= 0))
            print(f"  {g}: {n} of {len(A)} {primary} sources matched "
                  f"(median separation "
                  f"{np.nanmedian(A[f'sep_{g}']):.3f}\")")
    srcs = {g: Table.read(os.path.join(args.outdir, f"sources_{names[0]}.fits"))
            for g, (_, names) in have.items()}
    maps = cb.field_ids(A, srcs, primary)
    ref = fr.load_direct(args.outdir, primary, tr.ref_band(srcs[primary]))
    FC = cb.field_catalog(srcs, maps, primary, ref_wcs=ref.wcs)
    FC.write(os.path.join(args.outdir, "field_catalog.fits"), overwrite=True)
    n_only = {g: int(np.sum(FC["group"] == g)) for g in have if g != primary}
    print("  field catalog: " + f"{len(FC)} sources ({len(srcs[primary])} "
          f"from {primary}; " + ", ".join(f"{n} only in {g}"
                                         for g, n in n_only.items()) + ")")
    # 2. all exposures, rows per field ID and group
    specs, rows_g, sig_g, star_g, exp_names = [], {}, {}, {}, []
    for g, (cat, names) in have.items():
        st = srcs[g]
        sig_g[g] = {maps[g][int(st["id"][i])]: L.source_sigma_rows(st, i)
                    for i in range(len(st))}
        pl = tr.point_like(st)
        star_g[g] = {maps[g][int(v)]: bool(pl[i])
                     for i, v in enumerate(st["id"])}
        R = rows_g.setdefault(g, {})
        for n in names:
            S_ = Table(fits.getdata(os.path.join(args.outdir,
                                                 f"spec1d_{n}{sfx}.fits")))
            e = len(specs)
            specs.append(S_)
            exp_names.append((g, n))
            for k, own in enumerate(np.asarray(S_["ID"], int)):
                R.setdefault(maps[g][int(own)], []).append((e, k))
    tabs = {}
    for g in have:
        lc = os.path.join(args.outdir, f"line_candidates_{g}{sfx}.fits")
        tabs[g] = Table.read(lc) if os.path.exists(lc) else None
    lines_g = {g: [(maps[g][int(r["id"])], float(r["wave"]),
                    float(r["snr_min"]), bool(r["is_star"])) for r in T]
               for g, T in tabs.items() if T is not None and len(T)}
    # 3. wavelength offsets between rolls; shift the other rolls' spectra
    off = cb.roll_offsets(specs, rows_g, lines_g, primary)
    for g, o in off.items():
        if g != primary:
            say(f"combine: {g}: wavelength offset {o['dlam']:+.1f} "
                f"± {o['err']:.1f} Å from {o['n']} line(s)"
                + ("" if o["n"] >= 3 else " (too few lines: not applied)"))
    dl = {g: o["dlam"] for g, o in off.items()}
    for e, (g, n) in enumerate(exp_names):
        if dl.get(g, 0.0):
            specs[e]["WAVE"] = specs[e]["WAVE"] + dl[g]
    with open(os.path.join(args.outdir, f"field_offsets{sfx}.json"),
              "w") as f:
        json.dump(dict(primary=primary, bkg=args.bkg, offsets=off,
                       note="lambda(primary scale) = lambda(group) + dlam"),
                  f, indent=1)

    def meas(g, sid, lam):
        rr = rows_g[g].get(sid, [])
        if not rr:
            return np.nan, np.nan
        f, fe, _ = LL.measure_line(specs, rr, sig_g[g].get(sid, 1.3), lam)
        return f, fe

    # 4. merged lines and the evidence of every roll
    rows = cb.merge_lines(tabs, maps, primary, offsets=dl)
    for r in rows:
        found = r["groups"].split(",")
        M = {g: meas(g, r["id"], r["wave"]) for g in have}
        allr = [rr for g in have for rr in rows_g[g].get(r["id"], [])]
        f, fe, _ = (LL.measure_line(specs, allr, sig_g[primary].get(
            r["id"], 1.3), r["wave"]) if allr else (np.nan, np.nan, []))
        r["flux_stack"], r["flux_err_stack"] = f, fe
        r["snr_stack"] = f / fe if fe and fe > 0 else np.nan
        r["n_exp"] = len(allr)
        fr_ = [M[g] for g in found if np.isfinite(M[g][0])]
        ref_ = ((np.mean([v[0] for v in fr_]),
                 np.sqrt(np.sum([v[1] ** 2 for v in fr_])) / len(fr_))
                if fr_ else (np.nan, np.nan))
        others = {g: M[g] for g in have if g not in found}
        st, sup, con = cb.cross_roll_status(r["n_rolls"], others, ref_)
        r.update(status=st, rescued=False, support=",".join(sup),
                 conflict=",".join(con), failed_own="",
                 flux_by_group=",".join(
                     f"{g}:{M[g][0]:.3g}+-{M[g][1]:.2g}" for g in have))
    # 5. lines that failed only contamination tests in one roll, rescued by
    #    a clean, consistent detection in another roll
    rescued = []
    cand_tab = {}
    for g, (_, names) in have.items():
        for n in names:
            cp = os.path.join(args.outdir, f"candidates_{n}{sfx}.fits")
            if os.path.exists(cp):
                C = Table.read(cp)
                C["fid"] = [maps[g][int(v)] for v in C["id"]]
                C["wave_p"] = np.asarray(C["wave"], float) + dl.get(g, 0.0)
                cand_tab[n] = C
    for g, (_, names) in have.items():
        cand = []
        for n in names:
            if n not in cand_tab:
                continue
            for c in cand_tab[n]:
                fl = [x for x in str(c["failed"]).split(",") if x]
                if c["passes"] or not fl or not set(fl) <= set(
                        L.CONTAM_TESTS):
                    continue
                cand.append((int(c["fid"]), float(c["wave_p"]),
                             float(c["snr"]), n, ",".join(fl)))
        cand.sort(key=lambda c: -c[2])
        done = []
        for sid, w, snr, n, fl in cand:
            if star_g[g].get(sid, False) or not np.isfinite(w):
                continue
            if any(sid == r["id"] and abs(w - r["wave"]) < RESCUE_DW
                   for r in rows + rescued) or any(
                       sid == d[0] and abs(w - d[1]) < RESCUE_DW
                       for d in done):
                continue
            done.append((sid, w))
            fg, eg = meas(g, sid, w)
            if not (np.isfinite(fg) and eg > 0 and fg / eg >= 5):
                continue
            # another roll must see it, consistently, and not be
            # contaminated there itself
            sup = []
            for h in have:
                if h == g:
                    continue
                fh, eh = meas(h, sid, w)
                if not (np.isfinite(fh) and eh > 0
                        and fh / eh >= RESCUE_SNR_OTHER
                        and cb.consistent(fg, eg, fh, eh)):
                    continue
                bad_h = False
                for nh in have[h][1]:
                    if nh not in cand_tab:
                        continue
                    Ch = cand_tab[nh]
                    near = Ch[(Ch["fid"] == sid)
                              & (np.abs(Ch["wave_p"] - w) < 25)]
                    bad_h |= bool(len(near) and not near["passes"].any())
                if not bad_h:
                    sup.append(h)
            if not sup:
                continue
            allr = [rr for h in have for rr in rows_g[h].get(sid, [])]
            f, fe, _ = LL.measure_line(specs, allr,
                                       sig_g[g].get(sid, 1.3), w)
            if not (fe and fe > 0 and f / fe >= RESCUE_SNR_STACK):
                continue
            rescued.append(dict(
                id=sid, wave=w, snr_min=snr, is_star=False, pair_id="",
                n_rolls=0, groups=g, in_primary=g == primary,
                ids_own="", snr_by_group=f"{g}:{snr:.1f}",
                flux_stack=f, flux_err_stack=fe,
                snr_stack=f / fe if fe and fe > 0 else np.nan,
                n_exp=len(allr), status="rescued", rescued=True,
                support=",".join(sup), conflict="", failed_own=fl,
                flux_by_group=",".join(
                    f"{h}:{meas(h, sid, w)[0]:.3g}+-{meas(h, sid, w)[1]:.2g}"
                    for h in have)))
    rows += rescued
    F = Table(rows=rows) if rows else Table()
    F.meta["PRIMARY"] = primary
    F.meta["GROUPS"] = ",".join(have)
    F.meta["BKGMODE"] = args.bkg
    F.meta["IDBASE"] = cb.FIELD_ID_BASE
    # wavelength offset of each group (also in field_offsets*.json); one
    # keyword, as group names are too long for FITS keywords
    F.meta["DLAM"] = ",".join(f"{g}:{float(o['dlam']):+.2f}"
                              for g, o in off.items())
    F.meta["NOTE"] = ("one row per line per field source (id: primary ID, "
                      "or n*IDBASE + own ID for a source seen only in the "
                      "n-th group); wavelengths on the primary roll's scale; "
                      "n_rolls = rolls where it passed every test; status: "
                      "multi-roll / confirmed (another roll sees it) / "
                      "single-roll / conflict / rescued (failed only "
                      "contamination tests in its roll, seen cleanly in "
                      "another)")
    for ext in ("fits", "csv"):
        F.write(os.path.join(args.outdir, f"field_lines{sfx}.{ext}"),
                overwrite=True)
    # 6. stacked spectra of every field source
    grid = np.arange(9900.0, 19400.0 + cb.DLAM, cb.DLAM)
    ids = np.asarray(FC["id"], int)
    SF = np.full((len(ids), len(grid)), np.nan, np.float32)
    SE = np.full_like(SF, np.nan)
    SN = np.zeros((len(ids), len(grid)), np.int16)
    nexp = np.zeros(len(ids), int)
    for i, sid in enumerate(ids):
        rr = [x for g in have for x in rows_g[g].get(int(sid), [])]
        nexp[i] = len(rr)
        if not rr:
            continue
        stk = cb.stack_spectra([(specs[e]["WAVE"][k], specs[e]["FLAM"][k],
                                 specs[e]["FLAM_ERR"][k]) for e, k in rr],
                               grid=grid)
        if stk is None:                 # no usable pixel in any exposure
            continue
        SF[i], SE[i], SN[i] = stk["flam"], stk["err"], stk["n"]
    cols = [fits.Column("ID", "K", array=ids),
            fits.Column("N_EXP", "J", array=nexp),
            fits.Column("FLAM", f"{len(grid)}E", array=SF,
                        unit="erg/s/cm2/A"),
            fits.Column("FLAM_ERR", f"{len(grid)}E", array=SE,
                        unit="erg/s/cm2/A"),
            fits.Column("N", f"{len(grid)}I", array=SN)]
    hdu = fits.BinTableHDU.from_columns(cols, name="STACK")
    hdu.header["PRIMARY"] = primary
    hdu.header["COMMENT"] = ("inverse-variance stack of every exposure of "
                             "every roll on the WAVE grid (primary roll's "
                             "wavelength scale); N = exposures per pixel")
    fits.HDUList([fits.PrimaryHDU(), hdu,
                  fits.ImageHDU(grid.astype(np.float32), name="WAVE")]
                 ).writeto(os.path.join(args.outdir,
                                        f"field_spec1d{sfx}.fits"),
                           overwrite=True)
    nl = [r for r in rows if not r["is_star"]]
    cnt = {k: sum(1 for r in nl if r["status"] == k)
           for k in ("multi-roll", "confirmed", "single-roll", "conflict",
                     "rescued")}
    say(f"combine ({', '.join(have)}; primary {primary}): "
          f"{len(nl)} non-stellar lines in {len({r['id'] for r in nl})} "
          f"sources: " + ", ".join(f"{v} {k}" for k, v in cnt.items())
          + f"; stacked spectra for {int(np.sum(nexp > 0))} sources "
          f"({time.time() - t0:.0f}s)")


def run_photoz(args):
    """EAZY photometric redshifts per group, and the comparison with the
    grism redshifts of the line galaxies."""
    from astropy.table import Table
    from romangrism import forward as fw
    from romangrism import photoz as pzm
    from romangrism import zguess as zg
    from romangrism.extract import SUFFIX
    sfx = SUFFIX[args.bkg]
    groups = list(groups_of(plan(args.datadir, args.ref)).items())
    for gname, ps in Progress("photoz", len(groups)).iter(groups):
        t0 = time.time()
        p0 = ps[0]
        catp = os.path.join(args.outdir, f"catalog_{gname}.fits")
        if not os.path.exists(catp):
            print(f"{gname}: no catalog (run detect first)")
            continue
        t = Table.read(catp)
        bands = [b for b in t.meta["BANDS"].split(",")
                 if f"apflux4_{b}" in t.colnames]
        if len(bands) < 2:
            print(f"{gname}: photo-z needs at least two filters "
                  f"({','.join(bands)} available); skipped")
            continue
        conv = fw.band_conversions({b: p0["direct"][b]["path"]
                                    for b in bands if b in p0["direct"]})
        bands = [b for b in bands if b in conv]
        work = os.path.join(args.outdir, f"eazy_{gname}")
        res, zgrid, pz = pzm.run(t, bands, t.meta["REFBAND"], conv,
                                 p0["detector"], work)
        res.meta["GROUP"] = gname
        res.meta["CALVER"] = CALIB_VERSION
        out = os.path.join(args.outdir, f"photoz_{gname}.fits")
        hl = fits.HDUList([fits.PrimaryHDU(),
                           fits.table_to_hdu(res),
                           fits.ImageHDU(zgrid.astype(np.float32),
                                         name="ZGRID"),
                           fits.ImageHDU(pz.astype(np.float32), name="PZ")])
        hl[1].name = "PHOTOZ"
        hl.writeto(out, overwrite=True)
        ok = res["nusefilt"] >= 2
        say(f"photoz: {gname}: photo-z for {ok.sum()} of {len(res)} sources "
              f"({','.join(bands)}; {time.time() - t0:.0f}s) -> {out}")
        # comparison with the grism redshifts
        lc = os.path.join(args.outdir, f"line_candidates_{gname}{sfx}.fits")
        if not os.path.exists(lc):
            continue
        C = Table.read(lc)
        if not len(C) or "is_star" not in C.colnames:
            continue                  # no lines in this group
        C = C[~C["is_star"]]
        names = [tag(p["grism"], p) for p in ps]
        specs = [Table(fits.getdata(os.path.join(args.outdir,
                                                 f"spec1d_{n}{sfx}.fits")))
                 for n in names
                 if os.path.exists(os.path.join(args.outdir,
                                                f"spec1d_{n}{sfx}.fits"))]
        st = Table.read(os.path.join(args.outdir,
                                     f"sources_{names[0]}.fits"))
        zi = zg.source_redshifts(C, specs, st)
        row = {int(v): k for k, v in enumerate(res["id"])}
        # the identification the GUI and report adopt (lines + prior +
        # photo-z): kept beside the lines-only one, which the comparison
        # plots (using the photo-z there would make it circular)
        import copy
        za = copy.deepcopy(zi)
        zg.apply_photoz(za, lambda sid: (
            (float(res["z_phot"][row[sid]]), float(res["z16"][row[sid]]),
             float(res["z84"][row[sid]]), zgrid, pz[row[sid]])
            if sid in row else None))
        rows = []
        for sid, info in sorted(zi.items()):
            k = row[sid]
            hz = [(h["name"], float(h["z"])) for h in info["hypotheses"]]
            if "+" in info["line"]:          # line pair: one solution
                hz = [(info["line"], float(info["z"]))]
            ph = pzm.p_at(zgrid, pz[k], [z for _, z in hz])
            j = int(np.argmax(ph))
            zs = float(info["z"])
            rows.append(dict(
                id=sid, z_grism=zs, line=info["line"],
                line_adopted=za[sid]["line"], z_adopted=float(za[sid]["z"]),
                method=info["method"], ambiguous=info["ambiguous"],
                n_lines=info["n_lines"], snr=info["snr_primary"],
                lam_primary=info["lam_primary"],
                z_phot=float(res["z_phot"][k]), z16=float(res["z16"][k]),
                z50=float(res["z50"][k]), z84=float(res["z84"][k]),
                dz=(float(res["z_phot"][k]) - zs) / (1 + zs),
                p_phot_grism=float(pzm.p_at(zgrid, pz[k], [zs])[0]),
                line_photoz=hz[j][0], z_photoz_line=hz[j][1],
                p_photoz_line=float(ph[j]),
                odds_current=float(ph[[n for n, _ in hz].index(
                    info["line"])] / ph[j]) if info["line"] in
                [n for n, _ in hz] and ph[j] > 0 else 1.0,
                hyps=";".join(f"{n}:{z:.4f}:{p:.3f}"
                              for (n, z), p in zip(hz, ph))))
        if not rows:
            continue
        T = Table(rows=rows)
        T.meta["GROUP"] = gname
        T.meta["NOTE"] = ("dz=(z_phot-z_grism)/(1+z_grism); p_* = photo-z "
                          "probability within +-0.05(1+z); line_photoz = "
                          "line hypothesis the photo-z favours; "
                          "odds_current = p(current line)/p(favoured)")
        for ext in ("fits", "csv"):
            T.write(os.path.join(args.outdir, f"photoz_specz_{gname}{sfx}.{ext}"),
                    overwrite=True)
        dz = np.asarray(T["dz"])
        nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
        say(f"photoz: vs grism: {len(T)} line galaxies; NMAD dz/(1+z) = "
              f"{nmad:.3f}; outliers |dz|>0.15: "
              f"{np.mean(np.abs(dz) > 0.15) * 100:.0f} %; photo-z favours "
              f"the default line ID in "
              f"{np.sum(T['line_photoz'] == T['line'])} of {len(T)}; "
              f"disfavours it (odds < 1:5) in "
              f"{np.sum(T['odds_current'] < 0.2)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["detect", "trace", "calibrate", "model",
                                    "features", "extract", "lines", "limits",
                                    "combine", "photoz"])
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2",
                    help="directory of L2 *_cal.asdf files (searched "
                         "recursively; default data/L2)")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--ref", default="F106",
                    help="reference direct-image filter for detection")
    ap.add_argument("--nsigma", type=float, default=None,
                    help="detect: threshold in units of the detection "
                         "image's noise (default 3.5 for the combined "
                         "image, 2.5 for --detect-bands ref: the same "
                         "purity, about 7-11 spurious sources per "
                         "detector)")
    ap.add_argument("--npixels", type=int, default=7)
    ap.add_argument("--deblend-contrast", type=float, default=0.005,
                    help="detect: deblending contrast (default 0.005; lower "
                         "separates more blended neighbours but splits "
                         "more extended galaxies)")
    ap.add_argument("--refit-zeroth", action="store_true",
                    help="model: refit zeroth-order offsets")
    ap.add_argument("--group", default=None,
                    help="combine: the primary exposure group (whose "
                         "catalog defines the field's source IDs); default "
                         "the first")
    ap.add_argument("-j", "--jobs", type=int, default=None,
                    help="worker processes for the per-exposure steps "
                         "(trace, calibrate, model, features, extract); "
                         "default: half "
                         "the CPUs (at most 8), limited by memory (about "
                         "3 GB per process in model/extract)")
    ap.add_argument("--psf", choices=["auto", "stpsf", "gaussian"],
                    default="auto",
                    help="model: grism PSF. 'stpsf' uses the STPSF grid "
                         "(data/psf/stpsf_grid_<detector>.npz, from "
                         "scripts/build_psf_grid.py), 'gaussian' the "
                         "earlier approximation; 'auto' (default): STPSF "
                         "when its grid is there")
    ap.add_argument("--bkg", choices=["model", "median"], default="median",
                    help="extract/lines/limits/combine/photoz: 'median' "
                         "(default) subtracts a two-pass running median "
                         "along the dispersion (emission-line-only spectra, "
                         "products with suffix _mf; extract also writes the "
                         "forward-model spectra); 'model' subtracts the "
                         "forward-model background and neighbours")
    ap.add_argument("--keep-2d-exposures", action="store_true",
                    help="extract: keep each exposure's rectified 2D "
                         "spectra (spec2d_<exposure>.fits, ~0.8 GB each) "
                         "after stacking them into spec2d_<group>.fits")
    ap.add_argument("--line-search", choices=["exposures", "stack"],
                    default="exposures",
                    help="lines: 'exposures' (default) finds lines in each "
                         "exposure and keeps those passing every test in "
                         ">= 2 of them; 'stack' finds them in the stacked "
                         "spectra of each detector and roll angle, then "
                         "checks them in every exposure "
                         "(lines.confirm_stack)")
    ap.add_argument("--median-params",
                    choices=["default", "plain", "classic"],
                    default="default",
                    help="running median: 'default' (issue #20 parameters: "
                         "+-40 rows, pass-1 hole +-12, pass-2 mask: per-"
                         "pixel S/N smoothed by 1 px > 2, filled with a "
                         "+-100-row median; taken of the data minus the "
                         "forward model, which is added back), 'plain' (the "
                         "same parameters on the data itself) or 'classic' "
                         "(issue #9: 71 px, 10 px hole, S/N > 3, on the "
                         "data); for comparisons, in a separate output "
                         "directory")
    ap.add_argument("--pad", default="auto",
                    help="detect (issue #15): pad the reference frame so "
                         "that sources off the detector whose spectra or "
                         "zeroth orders land on it are catalogued (as "
                         "contaminants) wherever direct imaging covers "
                         "them: 'auto' (default; up to 1444 px above, 479 "
                         "below, 45 left and 138 right of the detector, "
                         "trimmed to the imaging there is), 'none', or "
                         "'T,B,L,R' pixels (append '!' to keep the full "
                         "pad even where nothing covers it)")
    ap.add_argument("--context", default=None,
                    help="detect: folder of further direct exposures "
                         "(e.g. neighbouring detectors or pointings) used "
                         "only to fill the padding and any gaps of the "
                         "group's own imaging; direct exposures of other "
                         "detectors at the same roll in --input are used "
                         "the same way")
    ap.add_argument("--detect-bands", choices=["all", "ref"], default="all",
                    help="detect: on a noise-weighted combination of all "
                         "direct-image filters (default), or on the "
                         "reference filter alone (--ref)")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print every message and warning; by default each "
                         "stage shows a progress bar and summary lines, and "
                         "the details go to <outdir>/logs/<step>.log")
    args = ap.parse_args()
    if args.median_params != "default":
        os.environ["ROMANGRISM_MEDIAN"] = args.median_params  # read by workers
    global VERBOSE, _TERM
    VERBOSE = args.verbose
    _TERM = sys.stdout
    step = {"detect": run_detect, "trace": run_trace,
            "calibrate": run_calibrate, "model": run_model,
            "features": run_features,
            "extract": run_extract, "lines": run_lines,
            "limits": run_limits, "combine": run_combine,
            "photoz": run_photoz}[args.step]
    if VERBOSE:
        step(args)
    else:
        import warnings
        logdir = os.path.join(args.outdir, "logs")
        os.makedirs(logdir, exist_ok=True)
        mf_step = args.step in ("extract", "lines", "limits", "combine",
                                "photoz") and args.bkg == "median"
        logpath = os.path.join(logdir, f"{args.step}"
                               f"{'_mf' if mf_step else ''}.log")
        out0, err0 = sys.stdout, sys.stderr
        t0 = time.time()
        with open(logpath, "w", buffering=1) as log:
            log.write(f"# grism_extract.py {' '.join(sys.argv[1:])}  "
                      f"({time.strftime('%Y-%m-%d %H:%M:%S')})\n")
            sys.stdout = sys.stderr = log
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("default")
                    step(args)
            except BaseException:
                import traceback
                traceback.print_exc()
                sys.stdout, sys.stderr = out0, err0
                print(f"\n{args.step} stopped with an error (details in "
                      f"{logpath}):", file=err0)
                raise
            finally:
                sys.stdout, sys.stderr = out0, err0
        print(f"{args.step}: finished in {_hms(time.time() - t0)} · details "
              f"in {logpath}")
    if getattr(each_exposure, "status", 0):
        sys.exit(1)


if __name__ == "__main__":
    main()
