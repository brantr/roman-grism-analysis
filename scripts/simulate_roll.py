#!/usr/bin/env python
"""Simulate a second roll angle from an existing one, to test multi-roll
processing when only one roll has been observed.

    python scripts/simulate_roll.py -i data/L2 -o outputs --dtheta 30 \\
        --out data/L2_sim

Writes, under --out:
  roll2/    rotated copies of every direct-image exposure and a simulated
            grism exposure for each original one, as L2 *_cal.asdf files;
  combined/ symbolic links to the original and the new files: run the
            pipeline with -i <out>/combined to process both rolls;
  truth_lines.fits  the emission lines injected into the new grism data.

How the new roll is made
  Direct images: the detector is rotated by --dtheta about its centre. Each
  new pixel p maps to an old pixel A(p) (a rotation); the new image is the
  old one interpolated at A(p), and the new WCS is A followed by the old
  WCS, so the sky is unchanged and the WCS is exactly consistent with the
  data. roll_ref is increased by --dtheta, which puts the files in a new
  exposure group.

  Grism exposures: the new roll's direct images are run through `detect`
  (in a scratch directory) to get its own catalog, coadd and stamps. Every
  source is then dispersed with the forward model of `romangrism.forward`
  using the trace, calibration and zeroth-order solutions measured on the
  original roll (they are properties of the detector), plus:
    - the original exposure's fitted background (detector-fixed);
    - Gaussian noise drawn from the original error array (detector-fixed),
      with the original DQ (bad pixels);
    - emission lines: every line in the original roll's line_fluxes table,
      at its measured wavelength and flux, with the source's own morphology
      (its F106 stamp) as the monochromatic image.
  The noise is a single draw; source Poisson noise is approximated by the
  original error array.
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
CX = CY = 2043.5


def rotation_model(dtheta):
    from astropy.modeling.models import Rotation2D, Shift
    return ((Shift(-CX) & Shift(-CY)) | Rotation2D(dtheta)
            | (Shift(CX) & Shift(CY)))


def rotated_coords(shape, dtheta):
    """Old-detector coordinates (x, y) of every new pixel."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    th = np.deg2rad(dtheta)
    dx, dy = xx - CX, yy - CY
    xo = CX + dx * np.cos(th) - dy * np.sin(th)
    yo = CY + dx * np.sin(th) + dy * np.cos(th)
    return xo, yo


def new_wcs(old, dtheta):
    import gwcs
    A = rotation_model(dtheta)
    fwd = A | old.forward_transform
    w = gwcs.WCS(forward_transform=fwd, input_frame=old.input_frame,
                 output_frame=old.output_frame)
    w.bounding_box = ((-0.5, 4087.5), (-0.5, 4087.5))
    return w


def rotate_pointing(m, old_wcs, dtheta):
    """Rotate the exposure's pointing (WFI_CEN boresight, V1 and their
    position angles) by dtheta about the sky position of the detector
    centre, so that the official optical model, which places sources from
    their sky positions and the pointing (issue #14), sees the same rigid
    rotation as the rotated detector. (Checked on WFI01: the model's source
    positions then differ from the new WCS by the same few to ~75 px as on
    the original exposure; the opposite sign gives thousands.)"""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    pt = m["pointing"]
    ra_c, dec_c = old_wcs(CX, CY)
    c = SkyCoord(ra_c, dec_c, unit="deg")
    for ra_k, dec_k, pa_k in (("target_ra", "target_dec", "pa_aperture"),
                              ("ra_v1", "dec_v1", "pa_v3")):
        if ra_k not in pt or pt[ra_k] is None:
            continue
        b = SkyCoord(float(pt[ra_k]), float(pt[dec_k]), unit="deg")
        nb = c.directional_offset_by(c.position_angle(b) + dtheta * u.deg,
                                     c.separation(b))
        pt[ra_k], pt[dec_k] = float(nb.ra.deg), float(nb.dec.deg)
        if pt.get(pa_k) is not None:
            pt[pa_k] = (float(pt[pa_k]) + dtheta) % 360.0


def write_rotated(src, dst, dtheta, exposure, resample=True,
                  data=None, keep_detector_arrays=False):
    """Copy an L2 file with the detector rotated by dtheta. resample=True
    rotates the image (direct images); for grism exposures the data is
    replaced by `data` and err/dq are kept (detector-fixed)."""
    import asdf
    from roman_datamodels.dqflags import pixel as DQ
    from scipy.ndimage import map_coordinates
    with asdf.open(src, lazy_load=False, memmap=False) as af:
        tree = af.tree
        r = tree["roman"]
        m = r["meta"]
        if resample:
            xo, yo = rotated_coords(np.shape(r["data"]), dtheta)
            inside = (xo >= 0) & (xo <= 4087) & (yo >= 0) & (yo <= 4087)
            for key in ("data", "err"):
                dt = np.asarray(r[key]).dtype      # schema fixes the dtype
                a = np.asarray(r[key], np.float32)
                b = map_coordinates(np.nan_to_num(a), [yo, xo], order=1,
                                    mode="constant", cval=0.0)
                r[key] = np.where(inside, b, 0.0).astype(dt)
            dq = np.asarray(r["dq"], np.uint32)
            dqn = map_coordinates(dq.astype(np.float64), [yo, xo], order=0,
                                  mode="constant", cval=0).astype(np.uint32)
            r["dq"] = np.where(inside, dqn, np.uint32(DQ.DO_NOT_USE)
                               ).astype(np.uint32)
        else:
            r["data"] = np.asarray(data).astype(np.asarray(r["data"]).dtype)
        rotate_pointing(m, m["wcs"], dtheta)
        m["wcs"] = new_wcs(m["wcs"], dtheta)
        m["wcsinfo"]["roll_ref"] = float(m["wcsinfo"]["roll_ref"]) + dtheta
        m["observation"]["exposure"] = int(exposure)
        if "filename" in m:
            m["filename"] = os.path.basename(dst)
        af.write_to(dst)


def inverse_rprime(lam, lam_blue):
    from romangrism import sensitivity as sv
    rp = np.linspace(0, 1000, 20001)
    lp = sv.lambda_of_rprime(rp, lam_blue)
    return np.interp(lam, lp, rp, left=np.nan, right=np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("-o", "--outdir", default="outputs",
                    help="pipeline products of the original roll")
    ap.add_argument("--out", default="data/L2_sim")
    ap.add_argument("--dtheta", type=float, default=30.0,
                    help="roll offset of the new roll [deg]")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    from astropy.coordinates import SkyCoord
    from astropy.io import fits
    from astropy.table import Table
    import astropy.units as u

    import grism_extract as ge
    from romangrism import forward as fw
    from romangrism import io as rio
    from romangrism import optmodel
    from romangrism import sensitivity as sv
    from romangrism.util import load_json

    roll2 = os.path.join(a.out, "roll2")
    comb = os.path.join(a.out, "combined")
    scratch = os.path.join(a.out, "_scratch")
    for d in (roll2, comb, scratch):
        os.makedirs(d, exist_ok=True)
    ps = ge.plan(a.datadir)
    group1 = ps[0]["group"]
    # ---- 1. rotated direct images (+ grism placeholders with the new WCS)
    all_direct = [m for m in rio.find_cal_files(a.datadir)
                  if m["element"] != "GRISM"]
    directs = sorted({m["path"] for m in all_direct})
    new_paths = []
    for src in directs:
        meta = rio.read_meta(src)
        exp = meta["exposure"] + 10
        base = os.path.basename(src).replace(
            f"_{meta['exposure']:04d}_", f"_{exp:04d}_")
        dst = os.path.join(roll2, base)
        if not os.path.exists(dst):
            print("rotating", os.path.basename(src), "->", base)
            write_rotated(src, dst, a.dtheta, exp, resample=True)
        new_paths.append(dst)
    grisms = []
    for p in ps:
        src = p["grism"]["path"]
        exp = p["grism"]["exposure"] + 10
        base = os.path.basename(src).replace(
            f"_{p['grism']['exposure']:04d}_", f"_{exp:04d}_")
        dst = os.path.join(roll2, base)
        g0 = rio.load(src)
        if not os.path.exists(dst):
            write_rotated(src, dst, a.dtheta, exp, resample=False,
                          data=np.zeros_like(g0.data))
        grisms.append((p, dst))
        new_paths.append(dst)
    # ---- 2. catalog of the new roll (detect in a scratch directory)
    tmp_in = os.path.join(scratch, "in")
    os.makedirs(tmp_in, exist_ok=True)
    for f in new_paths:
        lk = os.path.join(tmp_in, os.path.basename(f))
        if not os.path.exists(lk):
            os.symlink(os.path.abspath(f), lk)
    tmp_out = os.path.join(scratch, "out")
    subprocess.run([sys.executable, "grism_extract.py", "detect", "-i",
                    tmp_in, "-o", tmp_out], check=True)
    ps2 = ge.plan(tmp_in)
    # ---- 3. the lines to inject: original line fluxes, matched on the sky
    lf = Table.read(os.path.join(a.outdir, f"line_fluxes_{group1}.fits"))
    lf = lf[~np.asarray(lf["is_star"]) & np.isfinite(lf["flux"])]
    t1 = Table.read(os.path.join(a.outdir, f"catalog_{group1}.fits"))
    rng = np.random.default_rng(a.seed)
    truth = []
    for p2, (p1, dst) in zip(ps2, grisms):
        name1 = ge.tag(p1["grism"], p1)
        name2 = ge.tag(p2["grism"], p2)
        print(f"simulating {name2} (from {name1})")
        t = Table.read(os.path.join(tmp_out, f"sources_{name2}.fits"))
        ref, ref_sub, segm = fw.load_reference(tmp_out, t)
        models = load_json(os.path.join(a.outdir, f"trace_{name1}.json"))[
            "models"]
        cal = load_json(os.path.join(a.outdir, f"calib_{name1}.json"))
        zeroth = load_json(os.path.join(a.outdir, f"zeroth_{name1}.json"))
        lam_blue = cal["adopted"]["lam_blue_edge_A"]
        jy = fw.band_conversions({b: d["path"] for b, d in
                                  p2["direct"].items()})
        thr = sv.Throughputs(p2["detector"])
        from romangrism.geometry import Geometry, corrections
        s1 = Table.read(os.path.join(a.outdir, f"sources_{name1}.fits"))
        if "om_lam" in s1.colnames and optmodel.available():
            # the official geometry of the new roll, from its own pointing
            # (rotated in its metadata, see rotate_pointing)
            optmodel.add_geometry(t, p2["grism"]["path"], p2["detector"],
                                  float(s1.meta["OMLBLUE"]))
        geo = Geometry(t, models=models, lam_blue_A=lam_blue,
                       corr=corrections(a.outdir, name1))
        fm = fw.ForwardModel(t, segm, ref_sub, models, jy, lam_blue, thr,
                             ratio=float(cal["adopted"].get(
                                 "throughput_ratio", 0.95)),
                             zeroth=zeroth, geo=geo)
        fm.build()
        img = fm.image.astype(np.float64)
        # emission lines
        c1 = SkyCoord(t1["ra"] * u.deg, t1["dec"] * u.deg)
        c2 = SkyCoord(t["ra"] * u.deg, t["dec"] * u.deg)
        i1 = {int(v): k for k, v in enumerate(t1["id"])}
        idx, sep, _ = c1.match_to_catalog_sky(c2)
        nl = 0
        for r in lf:
            k1 = i1[int(r["id"])]
            if sep[k1].arcsec > 0.25:
                continue
            k2 = int(idx[k1])
            lam = float(r["wave"])
            rp = float(fm.geo.rp_of_lam(k2, lam))
            if not np.isfinite(rp):
                continue
            xs, ys = float(t["x"][k2]), float(t["y"][k2])
            row = ys + fm.lo[k2] + rp
            xc = xs + float(fm.geo.xoff(k2, rp))
            # count rate: f_lambda = counts_per_row / R(row) and the line
            # spreads F over rows of width dl, so total = F * R / dl (R
            # without the forward model's photometry scale)
            Rr = float(np.interp(rp, fm.rp, fm.R[k2])) / (
                fm.ratio if fm.geo.official else 1.0)
            dl = abs(float(fm.geo.disp(k2, rp)))
            counts = float(r["flux"]) * Rr / dl
            # monochromatic image = the source's own (segment) stamp
            sid2 = int(t["id"][k2])
            xr, yr = float(t["x_ref"][k2]), float(t["y_ref"][k2])
            h = 12
            iy, ix = int(round(yr)), int(round(xr))
            ys0, ys1 = max(iy - h, 0), min(iy + h + 1, 4088)
            xs0, xs1 = max(ix - h, 0), min(ix + h + 1, 4088)
            st = np.where(segm[ys0:ys1, xs0:xs1] == sid2,
                          np.clip(ref_sub[ys0:ys1, xs0:xs1], 0, None), 0.0)
            if st.sum() <= 0:
                continue
            st = st / st.sum() * counts
            # place the stamp so the source centre lands on (xc, row):
            # integer offset plus a bilinear sub-pixel shift
            from scipy.ndimage import shift as ndshift
            st = ndshift(st, (row - round(row), xc - round(xc)), order=1)
            y0 = int(round(row)) - (iy - ys0)
            x0 = int(round(xc)) - (ix - xs0)
            yy0, xx0 = max(y0, 0), max(x0, 0)
            yy1 = min(y0 + st.shape[0], 4088)
            xx1 = min(x0 + st.shape[1], 4088)
            if yy1 <= yy0 or xx1 <= xx0:
                continue
            img[yy0:yy1, xx0:xx1] += st[yy0 - y0:yy1 - y0, xx0 - x0:xx1 - x0]
            truth.append(dict(id1=int(r["id"]), id2=sid2, exposure=name2,
                              wave=lam, flux=float(r["flux"]),
                              x=xc, row=row, counts=counts))
            nl += 1
        g1 = rio.load(p1["grism"]["path"])
        bkg = fits.getdata(os.path.join(a.outdir, f"fmodel_{name1}.fits"),
                           "BACKGROUND")
        err = np.where(np.isfinite(g1.err) & (g1.err > 0), g1.err, 0.0)
        data = img + bkg + rng.normal(size=img.shape) * err
        data = np.where(g1.bad, g1.data, data).astype(np.float32)
        # write the simulated data into the new grism file
        import asdf
        with asdf.open(dst, lazy_load=False, memmap=False) as af:
            dt = np.asarray(af.tree["roman"]["data"]).dtype
            af.tree["roman"]["data"] = data.astype(dt)
            tmp = dst + ".tmp"
            af.write_to(tmp)
        os.replace(tmp, dst)
        print(f"  {nl} emission lines injected")
    Table(rows=truth).write(os.path.join(a.out, "truth_lines.fits"),
                            overwrite=True)
    # ---- 4. combined input directory
    for f in glob.glob(os.path.join(a.datadir, "**", "*_cal.asdf"),
                       recursive=True) + new_paths:
        lk = os.path.join(comb, os.path.basename(f))
        if not os.path.exists(lk):
            os.symlink(os.path.abspath(f), lk)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"done: run the pipeline with -i {comb}")


if __name__ == "__main__":
    main()
