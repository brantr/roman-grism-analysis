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
    photoz  - photometric redshifts of every source from the direct-image
              photometry with EAZY (needs only `detect`); if `lines` has
              been run, compares them with the grism line redshifts
              (photoz_<group>.fits, photoz_specz_<group>.fits/.csv).

Example:
    python grism_extract.py detect -i data/L2 -o outputs
    python grism_extract.py trace  -i data/L2 -o outputs
    python grism_extract.py calibrate -i data/L2 -o outputs
    python grism_extract.py model -i data/L2 -o outputs
    python grism_extract.py extract -i data/L2 -o outputs
    python grism_extract.py lines -i data/L2 -o outputs
    python grism_extract.py photoz -i data/L2 -o outputs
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
    # unique short names (add the visit if exposure numbers repeat)
    keys = [(p["detector"], p["grism"]["exposure"]) for p in out]
    for p in out:
        gm = p["grism"]
        dup = keys.count((p["detector"], gm["exposure"])) > 1
        p["name"] = (f"{p['detector'].lower()}_g{gm['exposure']:04d}" if not dup
                     else f"{p['detector'].lower()}_v{gm['visit_id'][-9:]}"
                          f"_g{gm['exposure']:04d}")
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


def run_detect(args):
    """Per group: coadd every direct filter on the reference frame, detect
    on the reference filter, forced photometry in all others; then map the
    catalog into every grism exposure's pixel frame."""
    from romangrism import detect as det
    from romangrism import frames as fr
    os.makedirs(args.outdir, exist_ok=True)
    for gname, ps in groups_of(plan(args.datadir, args.ref)).items():
        g = ps[0]["groupobj"]
        t0 = time.time()
        if g["ref_filter"] is None:
            print(f"{gname}: no direct images in this group - cannot build a "
                  f"source catalog; skipping {len(ps)} grism exposure(s)")
            continue
        print(f"{gname}: reference frame {os.path.basename(g['ref_meta']['path'])}"
              f"; detection filter {g['ref_filter']}; filters "
              f"{sorted(g['direct'])}")
        fr.build_direct(g, args.outdir)
        ref = fr.load_direct(args.outdir, gname, g["ref_filter"])
        segm, sub, rms, conv = det.detect(ref, nsigma=args.nsigma,
                                          npixels=args.npixels)
        mask = segm.make_source_mask(size=11)
        others = {}
        for el in sorted(g["direct"]):
            if el == g["ref_filter"]:
                continue
            img = fr.load_direct(args.outdir, gname, el)
            bkg, orms = det.background(img, mask=mask)
            others[el] = (img, np.nan_to_num(img.data - bkg), orms)
        cat = det.catalog(ref, segm, sub, rms, conv, others=others)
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
        fits.writeto(os.path.join(args.outdir, f"segm_{gname}.fits"),
                     segm.data.astype(np.int32), hdr, overwrite=True)
        print(f"{gname}: {len(cat)} sources ({time.time() - t0:.0f}s)")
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


def run_trace(args):
    from romangrism import trace as tr
    os.makedirs(args.outdir, exist_ok=True)
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"], p)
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
        name = tag(p["grism"], p)
        r = cal.run(p, name, outdir=args.outdir)
        zs = r["zero_point_scans"]
        print(f"{name}: {r['n_stars']} stars; "
              + "; ".join(f"{k}: {v['best_A']:.0f} A" for k, v in zs.items())
              + f"; throughput ratio {r['median_throughput_ratio_1p2_1p8um']:.3f}")


def run_model(args):
    from romangrism import forward as fw
    from romangrism import trace as tr
    for p in plan(args.datadir, args.ref):
        name = tag(p["grism"], p)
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
        name = tag(p["grism"], p)
        t0 = time.time()
        fm, out, idx = ex.run(p, name, outdir=args.outdir)
        ok = np.isfinite(out["COUNTS"]).sum(1) > 100
        print(f"{name}: extracted {ok.sum()} / {len(idx)} sources "
              f"({time.time() - t0:.0f}s)")


def run_lines(args):
    """Line candidates per exposure, confirmed across the exposures of each
    group (common catalog IDs). Writes line_candidates_<group>.fits/.csv
    (and line_candidates.fits/.csv when there is a single group)."""
    from romangrism import lines as L
    groups = groups_of(plan(args.datadir, args.ref))
    for gname, ps in groups.items():
        found, names = [], []
        for p in ps:
            name = tag(p["grism"], p)
            if not os.path.exists(os.path.join(args.outdir,
                                               f"spec1d_{name}.fits")):
                continue
            res, A, t = L.search_exposure(p, name, outdir=args.outdir)
            print(f"{name}: {len(res)} S/N>5 candidates, "
                  f"{sum(L.passes(r) for r in res)} pass all tests")
            found.append((res, A, t))
            names.append(name)
        if not found:
            continue
        C = L.confirm_multi(found, names)
        C.meta["GROUP"] = gname
        C.meta["NEXP"] = len(found)
        C.meta["NOTE"] = ("passes all tests (S/N>5, not broad, clean "
                          "sideband, local structure<1.5) in >=2 exposures "
                          "within 25 A" if len(found) > 1 else
                          "single exposure: S/N>=7 and all tests; "
                          "NOT confirmed")
        C.meta["CALVER"] = CALIB_VERSION
        outs = [f"line_candidates_{gname}"]
        if len(groups) == 1:
            outs.append("line_candidates")
        for o in outs:
            C.write(os.path.join(args.outdir, o + ".fits"), overwrite=True)
            C.write(os.path.join(args.outdir, o + ".csv"), overwrite=True)
        gal = C[~C["is_star"]] if len(C) else C
        print(f"{gname} ({len(found)} exposure(s)): {len(C)} lines; "
              f"non-stellar {len(gal)} lines in "
              f"{len(set(gal['id'])) if len(gal) else 0} sources; "
              f"{sum(1 for v in set(gal['pair_id']) if v) if len(gal) else 0}"
              f" with a line-pair identification")


def run_photoz(args):
    """EAZY photometric redshifts per group, and the comparison with the
    grism redshifts of the line galaxies."""
    from astropy.table import Table
    from romangrism import forward as fw
    from romangrism import photoz as pzm
    from romangrism import zguess as zg
    groups = groups_of(plan(args.datadir, args.ref))
    for gname, ps in groups.items():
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
        print(f"{gname}: photo-z for {ok.sum()} of {len(res)} sources "
              f"({','.join(bands)}; {time.time() - t0:.0f}s) -> {out}")
        # comparison with the grism redshifts
        lc = os.path.join(args.outdir, f"line_candidates_{gname}.fits")
        if not os.path.exists(lc):
            continue
        C = Table.read(lc)
        C = C[~C["is_star"]]
        names = [tag(p["grism"], p) for p in ps]
        specs = [Table(fits.getdata(os.path.join(args.outdir,
                                                 f"spec1d_{n}.fits")))
                 for n in names
                 if os.path.exists(os.path.join(args.outdir,
                                                f"spec1d_{n}.fits"))]
        st = Table.read(os.path.join(args.outdir,
                                     f"sources_{names[0]}.fits"))
        zi = zg.source_redshifts(C, specs, st)
        row = {int(v): k for k, v in enumerate(res["id"])}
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
            T.write(os.path.join(args.outdir, f"photoz_specz_{gname}.{ext}"),
                    overwrite=True)
        dz = np.asarray(T["dz"])
        nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
        print(f"  vs grism: {len(T)} line galaxies; NMAD dz/(1+z) = "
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
                                    "extract", "lines", "photoz"])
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
     "extract": run_extract, "lines": run_lines,
     "photoz": run_photoz}[args.step](args)


if __name__ == "__main__":
    main()
