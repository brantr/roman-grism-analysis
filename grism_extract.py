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
    extract - contamination-subtracted optimal 1D spectra of all sources
              (spec1d_<name>.fits).
    lines   - emission-line candidates, confirmed across exposures
              (line_candidates.fits / .csv).

Example:
    python grism_extract.py detect -i data/L2 -o outputs
    python grism_extract.py trace  -i data/L2 -o outputs
    python grism_extract.py calibrate -i data/L2 -o outputs
    python grism_extract.py model -i data/L2 -o outputs
    python grism_extract.py extract -i data/L2 -o outputs
    python grism_extract.py lines -i data/L2 -o outputs
"""
import argparse
import json
import os
import time

import numpy as np
from astropy.io import fits

from romangrism import CALIB_VERSION
from romangrism import io as rio


def plan(datadir, ref_filter="F106"):
    """For each grism exposure, pick the best-matched direct exposure in
    every filter (smallest WCS offset)."""
    metas = rio.find_cal_files(datadir)
    out = []
    for s in rio.pair_exposures(metas):
        for g in s["grism"]:
            direct = {}
            for el, lst in s["direct"].items():
                d, dx, dy = rio.match_direct(g, lst)
                direct[el] = dict(path=d["path"], exposure=d["exposure"],
                                  dx=dx, dy=dy)
            out.append(dict(grism=g, direct=direct, ref=ref_filter,
                            roll=s["roll"], detector=s["detector"]))
    return out


def tag(g):
    return f"{g['detector'].lower()}_g{g['exposure']:04d}"


def run_detect(args):
    from romangrism import detect as det
    os.makedirs(args.outdir, exist_ok=True)
    for p in plan(args.datadir, args.ref):
        g = p["grism"]
        name = tag(g)
        t0 = time.time()
        ref = rio.load(p["direct"][p["ref"]]["path"])
        segm, sub, rms, conv = det.detect(ref, nsigma=args.nsigma,
                                          npixels=args.npixels)
        others = {}
        for el, d in p["direct"].items():
            if el == p["ref"]:
                continue
            img = rio.load(d["path"])
            bkg, orms = det.background(img, mask=segm.make_source_mask(
                size=11))
            others[el] = (img, np.nan_to_num(img.data - bkg), orms)
        t = det.catalog(ref, segm, sub, rms, conv, others=others)
        t.meta["GRISM"] = os.path.basename(g["path"])
        t.meta["REFIMG"] = os.path.basename(ref.path)
        t.meta["CALVER"] = CALIB_VERSION
        for el, d in p["direct"].items():
            t.meta[f"IMG_{el}"] = os.path.basename(d["path"])
            t.meta[f"DX_{el}"] = round(d["dx"], 3)
            t.meta[f"DY_{el}"] = round(d["dy"], 3)
        t.write(os.path.join(args.outdir, f"sources_{name}.fits"),
                overwrite=True)
        hdr = fits.Header()
        hdr["REFIMG"] = os.path.basename(ref.path)
        fits.writeto(os.path.join(args.outdir, f"segm_{name}.fits"),
                     segm.data.astype(np.int32), hdr, overwrite=True)
        print(f"{name}: {len(t)} sources from {os.path.basename(ref.path)} "
              f"({time.time() - t0:.0f}s)")


def run_trace(args):
    from romangrism import trace as tr
    os.makedirs(args.outdir, exist_ok=True)
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"])
        res = tr.fit_from_files(p, os.path.join(args.outdir,
                                                f"sources_{name}.fits"),
                                outdir=args.outdir, name=name)
        with open(os.path.join(args.outdir, f"trace_{name}.json"),
                  "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"{name}: trace model written")


def run_calibrate(args):
    from romangrism import calibrate as cal
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"])
        r = cal.run(p, name, outdir=args.outdir)
        zs = r["zero_point_scans"]
        print(f"{name}: {r['n_stars']} stars; "
              + "; ".join(f"{k}: {v['best_A']:.0f} A" for k, v in zs.items())
              + f"; throughput ratio {r['median_throughput_ratio_1p2_1p8um']:.3f}")


def run_model(args):
    from romangrism import forward as fw
    from romangrism import trace as tr
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"])
        zfile = os.path.join(args.outdir, f"zeroth_{name}.json")
        if args.refit_zeroth or not os.path.exists(zfile):
            print(f"{name}: first pass (first order only)")
            fm, data, bkg, resid, mask, refine = fw.run(
                p, name, outdir=args.outdir, use_zeroth=False)
            z, ztab = tr.fit_zeroth_order(resid, fm.t,
                                          fm.counts.sum(1) * fm.scale)
            z["calib_version"] = CALIB_VERSION
            with open(zfile, "w") as fh:
                json.dump(z, fh, indent=1)
            ztab.write(os.path.join(args.outdir, f"zeroth_{name}.fits"),
                       overwrite=True)
            print(f"  zeroth order: n={z['n']} frac={z['frac']:.4f} "
                  f"dx0={z['dx']['coef'][0]:.1f} dy0={z['dy']['coef'][0]:.1f}"
                  f" (rms {z['dx']['rms']:.2f}, {z['dy']['rms']:.2f} px)")
        print(f"{name}: full model")
        fw.run(p, name, outdir=args.outdir, use_zeroth=True)


def run_extract(args):
    from romangrism import extract as ex
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"])
        t0 = time.time()
        fm, out, idx = ex.run(p, name, outdir=args.outdir)
        ok = np.isfinite(out["COUNTS"]).sum(1) > 100
        print(f"{name}: extracted {ok.sum()} / {len(idx)} sources "
              f"({time.time() - t0:.0f}s)")


def run_lines(args):
    from romangrism import lines as L
    ps = plan(args.datadir, args.ref)
    found = []
    for p in ps:
        name = tag(p["grism"])
        res, A, t = L.search_exposure(p, name, outdir=args.outdir)
        print(f"{name}: {len(res)} S/N>5 candidates, "
              f"{sum(L.passes(r) for r in res)} pass all tests")
        found.append((res, A, t))
    if len(found) < 2:
        print("need two exposures to confirm candidates")
        return
    C = L.confirm(*found[0], found[1][0], found[1][1])
    C.meta["NOTE"] = ("S/N>5 in both exposures, |dwave|<25A, not broad, "
                      "sideband S/N<3 and ratio<0.3, local structure<1.5")
    C.meta["CALVER"] = CALIB_VERSION
    C.write(os.path.join(args.outdir, "line_candidates.fits"),
            overwrite=True)
    C.write(os.path.join(args.outdir, "line_candidates.csv"),
            overwrite=True)
    gal = C[~C["is_star"]] if len(C) else C
    print(f"confirmed: {len(C)} lines; non-stellar {len(gal)} lines in "
          f"{len(set(gal['id_a'])) if len(gal) else 0} sources; "
          f"{sum(1 for v in set(gal['pair_id']) if v) if len(gal) else 0}"
          f" with a line-pair identification")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("step", choices=["detect", "trace", "calibrate", "model",
                                    "extract", "lines"])
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2",
                    help="directory of L2 *_cal.asdf files (searched "
                         "recursively; default data/L2)")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--ref", default="F106",
                    help="reference direct-image filter for detection")
    ap.add_argument("--nsigma", type=float, default=2.5)
    ap.add_argument("--npixels", type=int, default=7)
    ap.add_argument("--refit-zeroth", action="store_true",
                    help="model: refit zeroth-order offsets")
    args = ap.parse_args()
    {"detect": run_detect, "trace": run_trace,
     "calibrate": run_calibrate, "model": run_model,
     "extract": run_extract, "lines": run_lines}[args.step](args)


if __name__ == "__main__":
    main()
