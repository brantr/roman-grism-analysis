#!/usr/bin/env python
"""Inject artificial emission lines into real grism exposures, to measure
what the line search does to lines that are known to be real.

    python scripts/inject_lines.py -i data/L2 -o outputs --out data/L2_inj \\
        --n 400

Writes, under --out:
  copies of the group's grism exposures with the lines added, and symbolic
  links to everything else (direct images), so the pipeline runs on
  --out exactly as on -i;
  truth_lines.fits  the injected lines (source ID, wavelength, flux).

Each line is given its source's own morphology: the source's segment of the
reference-band coadd, normalised to the line's count rate and placed at the
line's position on the trace of every exposure (each exposure's own trace
and calibration), as in scripts/simulate_roll.py. The same lines go into
every exposure of the group. Noise is not added: the real data already
have it (the line's own photon noise is small at these fluxes).

Then rerun the steps that read the grism data, on a copy of the products:

    cp -r outputs outputs_inj
    for s in model features extract lines; do
        python grism_extract.py $s -i data/L2_inj -o outputs_inj; done
    python scripts/inject_lines.py --score -i data/L2_inj -o outputs_inj

--score compares truth_lines.fits with what `lines` found: recovery
against flux and the expected S/N, and which tests rejected the lines
that were found but not confirmed.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def inverse_rprime(lam, lam_blue):
    from romangrism import sensitivity as sv
    rp = np.linspace(0, 1000, 20001)
    lp = sv.lambda_of_rprime(rp, lam_blue)
    return np.interp(lam, lp, rp, left=np.nan, right=np.nan)


def inject(a):
    import asdf
    from astropy.table import Table
    from scipy.ndimage import shift as ndshift

    import grism_extract as ge
    from romangrism import extract as ex
    from romangrism import forward as fw
    from romangrism import sensitivity as sv
    from romangrism import trace as tr

    groups = ge.groups_of(ge.plan(a.datadir))
    gname = a.group or next(iter(groups))
    ps = groups[gname]
    os.makedirs(a.out, exist_ok=True)
    cat = Table.read(os.path.join(a.outdir, f"catalog_{gname}.fits"))
    names = [ge.tag(p["grism"], p) for p in ps]
    ts = [Table.read(os.path.join(a.outdir, f"sources_{n}.fits"))
          for n in names]
    # galaxies fully on every exposure's detector
    ok = ~tr.point_like(ts[0])
    ids = set(int(v) for v in np.asarray(ts[0]["id"])[ok])
    for t in ts:
        good = np.asarray(t["frac_on_detector"], float) > 0.95
        ids &= set(int(v) for v in np.asarray(t["id"])[good])
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(sorted(ids), size=min(a.n, len(ids)), replace=False)
    lo, hi = np.log10(a.flux_min), np.log10(a.flux_max)
    lines = [dict(id=int(s), wave=float(rng.uniform(a.wave_min, a.wave_max)),
                  flux=float(10 ** rng.uniform(lo, hi))) for s in pick]
    truth = []
    for p, name, t in zip(ps, names, ts):
        print(f"{name}: injecting {len(lines)} lines")
        fm, g, _, cal = ex.load_model(p, name, a.outdir)
        ref_sub, segm = fm.ref_sub, fm.segm
        k_of = {int(v): k for k, v in enumerate(t["id"])}
        img = np.zeros(g.data.shape, np.float64)
        ny, nx = img.shape
        for L in lines:
            k = k_of.get(L["id"])
            if k is None:
                continue
            rp = float(fm.geo.rp_of_lam(k, L["wave"]))
            if not np.isfinite(rp):
                continue
            xs, ys = float(t["x"][k]), float(t["y"][k])
            row = ys + fm.lo[k] + rp
            xc = xs + float(fm.geo.xoff(k, rp)) + fm.xshift[k]
            # counts per unit line flux: the instrument response (the
            # forward model's throughput ratio scales its photometry-based
            # spectra only)
            Rr = float(np.interp(rp, fm.rp, fm.R[k])) / (
                fm.ratio if fm.geo.official else 1.0)
            dl = abs(float(fm.geo.disp(k, rp)))
            counts = L["flux"] * Rr / dl
            xr, yr = float(t["x_ref"][k]), float(t["y_ref"][k])
            h = 15
            iy, ix = int(round(yr)), int(round(xr))
            y0, y1 = max(iy - h, 0), min(iy + h + 1, segm.shape[0])
            x0, x1 = max(ix - h, 0), min(ix + h + 1, segm.shape[1])
            st = np.where(segm[y0:y1, x0:x1] == L["id"],
                          np.clip(ref_sub[y0:y1, x0:x1], 0, None), 0.0)
            if st.sum() <= 0:
                continue
            st = ndshift(st / st.sum() * counts,
                         (row - round(row), xc - round(xc)), order=1)
            oy = int(round(row)) - (iy - y0)
            ox = int(round(xc)) - (ix - x0)
            a0, b0 = max(oy, 0), max(ox, 0)
            a1, b1 = min(oy + st.shape[0], ny), min(ox + st.shape[1], nx)
            if a1 <= a0 or b1 <= b0:
                continue
            img[a0:a1, b0:b1] += st[a0 - oy:a1 - oy, b0 - ox:b1 - ox]
            truth.append(dict(id=L["id"], exposure=name, wave=L["wave"],
                              flux=L["flux"], x=xc, y=row, counts=counts))
        src = p["grism"]["path"]
        dst = os.path.join(a.out, os.path.basename(src))
        with asdf.open(src, lazy_load=False, memmap=False) as af:
            r = af.tree["roman"]
            dt = np.asarray(r["data"]).dtype
            r["data"] = (np.asarray(r["data"], np.float64) + img).astype(dt)
            if "filename" in r["meta"]:
                r["meta"]["filename"] = os.path.basename(dst)
            af.write_to(dst + ".tmp")
        os.replace(dst + ".tmp", dst)
    done = {os.path.basename(p["grism"]["path"]) for p in ps}
    for f in glob.glob(os.path.join(a.datadir, "**", "*.asdf"),
                       recursive=True):
        b = os.path.basename(f)
        lk = os.path.join(a.out, b)
        if b not in done and not os.path.exists(lk):
            os.symlink(os.path.abspath(f), lk)
    Table(rows=truth).write(os.path.join(a.out, "truth_lines.fits"),
                            overwrite=True)
    print(f"{len(truth)} line images written; truth in "
          f"{os.path.join(a.out, 'truth_lines.fits')}")


def score(a):
    import collections

    from astropy.table import Table

    import grism_extract as ge
    T = Table.read(os.path.join(a.datadir, "truth_lines.fits"))
    groups = ge.groups_of(ge.plan(a.datadir))
    gname = a.group or next(iter(groups))
    names = [ge.tag(p["grism"], p) for p in groups[gname]]
    from romangrism.extract import SUFFIX
    sfx = SUFFIX[a.bkg]
    C = Table.read(os.path.join(a.outdir,
                                f"line_candidates_{gname}{sfx}.fits"))
    K = {n: Table.read(os.path.join(a.outdir, f"candidates_{n}{sfx}.fits"))
         for n in names}
    lim = Table.read(os.path.join(a.outdir,
                                  f"line_limits_{gname}{sfx}.fits"))
    fpath = os.path.join(a.outdir, f"line_fluxes_{gname}{sfx}.fits")
    FL = Table.read(fpath) if os.path.exists(fpath) else None
    grid = np.array([float(v) for v in lim.meta["WAVEGRID"].split(",")])
    lim_of = {int(r["id"]): r for r in lim}
    first = T[T["exposure"] == names[0]]
    rows = []
    for r in first:
        sid, w, f = int(r["id"]), float(r["wave"]), float(r["flux"])
        tol = 40.0
        mc = ((C["id"] == sid) & (np.abs(C["wave"] - w) < tol)) if len(
            C) else np.zeros(0, bool)
        conf = bool(np.any(mc))
        wmeas = (float(np.asarray(C["wave"])[mc][np.argmin(np.abs(
            np.asarray(C["wave"])[mc] - w))]) if conf else np.nan)
        # a line at the injected detector position, given to another
        # source: listing this one as an alternative (ambiguous), or not
        other = ""
        if not conf and len(C):
            at = C[(np.abs(C["xdet_first"] - r["x"]) < 4)
                   & (np.abs(C["ydet_first"] - r["y"]) < 6)]
            if len(at):
                alts = set()
                if "alt_sources" in at.colnames:
                    for v in at["alt_sources"]:
                        alts |= {int(x) for x in str(v).split(",")
                                 if x.strip().isdigit()}
                other = "alternative" if sid in alts else "wrong source"
        fails, snrs = set(), []
        for n in names:
            k = K[n]
            m = (k["id"] == sid) & (np.abs(k["wave"] - w) < tol)
            if m.any():
                j = np.argmax(k["snr"][m])
                snrs.append(float(k["snr"][m][j]))
                fails |= set(x for x in str(k["failed"][m][j]).split(",")
                             if x and x != "--")
            else:
                fails.add("not found")
        lr = lim_of.get(sid)
        exp_snr = np.nan
        if lr is not None:
            s1 = np.asarray(lr["sig1_F"], float)
            sig = np.nanmax(np.array([np.interp(w, grid, s) for s in s1]))
            exp_snr = f / sig if np.isfinite(sig) and sig > 0 else np.nan
        fmeas = np.nan
        if conf and FL is not None and len(FL):
            m = (FL["id"] == sid) & (np.abs(FL["wave"] - w) < tol)
            if m.any():
                fmeas = float(FL["flux"][m][0])
        rows.append(dict(id=sid, wave=w, flux=f, exp_snr=exp_snr,
                         wave_meas=wmeas,
                         flux_meas=fmeas,
                         snr_found=min(snrs) if len(snrs) == len(names)
                         else np.nan, confirmed=conf, given_to=other,
                         failed=",".join(sorted(fails)) if not conf else ""))
    R = Table(rows=rows)
    R.meta["BKGMODE"] = a.bkg
    R.write(os.path.join(a.outdir, f"injection_score{sfx}.fits"),
            overwrite=True)
    # confirmed lines that are not injected ones: real lines of the field
    # plus false detections (compare with the run without injections)
    inj = {(int(r["id"]), round(float(r["wave"]))) for r in first}
    other = [r for r in C if not any(
        int(r["id"]) == i and abs(float(r["wave"]) - w) < 40
        for i, w in inj)]
    print(f"confirmed lines that were not injected: {len(other)}")
    if a.baseline:
        B = Table.read(os.path.join(a.baseline,
                                    f"line_candidates_{gname}{sfx}.fits"))
        print(f"  (the same mode without injections: {len(B)})")
    fr = R["flux_meas"] / R["flux"]
    ok = np.isfinite(fr)
    if ok.any():
        print(f"flux kept (measured / injected, confirmed lines): median "
              f"{np.median(fr[ok]):.3f}, 16-84 % "
              f"{np.percentile(fr[ok], 16):.3f}-"
              f"{np.percentile(fr[ok], 84):.3f}")
        for lo_, hi_ in ((0, 10), (10, 25), (25, 1e9)):
            m = ok & (R["exp_snr"] >= lo_) & (R["exp_snr"] < hi_)
            if m.any():
                print(f"  expected S/N {lo_:.0f}-{hi_:.0f}: median "
                      f"{np.median(fr[m]):.3f} ({m.sum()})")
    print(f"{len(R)} injected lines, {int(R['confirmed'].sum())} confirmed "
          f"on their source; {int((R['given_to'] == 'alternative').sum())} "
          "given to an overlapping trace with this source as the "
          f"alternative; {int((R['given_to'] == 'wrong source').sum())} "
          "given to another source")
    dw = np.asarray(R["wave_meas"], float) - np.asarray(R["wave"], float)
    ok = np.isfinite(dw)
    if ok.any():
        print(f"recovered - injected wavelength (confirmed lines): median "
              f"{np.median(dw[ok]):+.1f} A, robust scatter "
              f"{1.4826 * np.median(np.abs(dw[ok] - np.median(dw[ok]))):.1f}"
              f" A ({ok.sum()} lines)")
    bins = [0, 5, 7, 10, 15, 25, 1e9]
    print("expected S/N (worst exposure)   n   confirmed")
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        m = (R["exp_snr"] >= lo_) & (R["exp_snr"] < hi_)
        if m.sum():
            print(f"  {lo_:4.0f}-{hi_:<6.0f}  {m.sum():5d}  "
                  f"{100 * R['confirmed'][m].mean():5.0f} %")
    big = R[(R["exp_snr"] >= 7) & ~R["confirmed"]]
    c = collections.Counter(x for f in big["failed"] for x in f.split(",")
                            if x)
    c1 = collections.Counter(f for f in big["failed"] if "," not in f)
    print(f"missed with expected S/N >= 7: {len(big)}; tests failed "
          f"(any): {dict(c.most_common())}")
    print(f"  failing only one test: {dict(c1.most_common())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--out", default="data/L2_inj")
    ap.add_argument("--group", default=None)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--flux-min", type=float, default=1.5e-16)
    ap.add_argument("--flux-max", type=float, default=2e-15)
    ap.add_argument("--wave-min", type=float, default=10800.0)
    ap.add_argument("--wave-max", type=float, default=18800.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--bkg", choices=["model", "median"], default="median",
                    help="--score: which products to score (median "
                         "filter, the default, or forward model)")
    ap.add_argument("--baseline", default=None,
                    help="--score: output directory of the same run "
                         "without injected lines, for the false-detection "
                         "comparison")
    ap.add_argument("--score", action="store_true",
                    help="score a finished run (-i the injected data, "
                         "-o its products)")
    a = ap.parse_args()
    score(a) if a.score else inject(a)


if __name__ == "__main__":
    main()
