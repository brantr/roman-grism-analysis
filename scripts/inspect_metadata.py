#!/usr/bin/env python
"""Summarise metadata for Roman WFI L2 grism and direct-image ASDF files.

Usage:
    python scripts/inspect_metadata.py -i data/L2 [--csv outputs/metadata_summary.csv]

For every *_cal.asdf file under the given directory this reports the
detector, optical element, exposure timing, pointing / roll angle, WCS
reference point, calibration steps applied, and image statistics. It then
groups exposures by roll angle and measures the pixel offset of each direct
image relative to each grism exposure by mapping the detector centre through
the WCS (direct pixel -> sky -> grism pixel).
"""
import argparse
import glob
import os
import warnings

import asdf
import numpy as np

warnings.filterwarnings("ignore")

CAL_STEPS = ("flat_field", "photom", "flux", "tweakreg", "skymatch",
             "outlier_detection")


def summarise(path):
    with asdf.open(path, lazy_load=True) as af:
        r = af.tree["roman"]
        m = r["meta"]
        ex, pt, wi = m["exposure"], m["pointing"], m["wcsinfo"]
        row = {
            "file": os.path.basename(path),
            "detector": m["instrument"]["detector"],
            "element": m["instrument"]["optical_element"],
            "exp_type": ex["type"],
            "visit_id": m["observation"]["visit_id"],
            "exposure": m["observation"]["exposure"],
            "start_time": ex["start_time"].isot,
            "exptime_s": float(ex["exposure_time"]),
            "ma_table": ex["ma_table_name"],
            "nresultants": int(ex["nresultants"]),
            "pa_aperture": float(pt["pa_aperture"]),
            "pa_v3": float(pt["pa_v3"]),
            "roll_ref": float(wi["roll_ref"]),
            "ra_ref": float(wi["ra_ref"]),
            "dec_ref": float(wi["dec_ref"]),
            "dither": m["visit"]["dither"].get("primary_name", ""),
            "subpix": m["visit"]["dither"].get("subpixel_name", ""),
            "shape": tuple(r["data"].shape),
            "units": "DN/s (assumed; no unit tag in meta)",
        }
        for s in CAL_STEPS:
            row["step_" + s] = m["cal_step"].get(s, "?")
        st = m.get("statistics", {})
        row["image_median"] = float(st.get("image_median", np.nan))
        row["image_rms"] = float(st.get("image_rms", np.nan))
        row["good_pix_frac"] = float(st.get("good_pixel_fraction", np.nan))
        wcs = m["wcs"]
        ny, nx = r["data"].shape
        cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
        ra_c, dec_c = wcs(cx, cy)
        row["ra_center"], row["dec_center"] = float(ra_c), float(dec_c)
        # pixel scale and sky direction of +x and +y
        ra_x, dec_x = wcs(cx + 100, cy)
        ra_y, dec_y = wcs(cx, cy + 100)
        cosd = np.cos(np.radians(dec_c))
        dx = np.array([(ra_x - ra_c) * cosd, dec_x - dec_c]) * 3600 / 100
        dy = np.array([(ra_y - ra_c) * cosd, dec_y - dec_c]) * 3600 / 100
        row["pixscale_arcsec"] = float(np.hypot(*dx))
        # position angle (E of N) of the detector +x and +y axes
        row["pa_xaxis"] = float(np.degrees(np.arctan2(dx[0], dx[1])) % 360)
        row["pa_yaxis"] = float(np.degrees(np.arctan2(dy[0], dy[1])) % 360)
        row["_wcs"] = wcs
        row["_center"] = (cx, cy)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2",
                    help="directory of L2 *_cal.asdf files (searched "
                         "recursively; default data/L2)")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.datadir, "**", "*_cal.asdf"),
                   recursive=True))
    rows = [summarise(f) for f in files]

    cols = ["file", "detector", "element", "exposure", "start_time",
            "exptime_s", "ma_table", "pa_aperture", "roll_ref", "pa_xaxis",
            "pa_yaxis", "pixscale_arcsec", "ra_center", "dec_center",
            "image_median", "image_rms", "good_pix_frac"]
    print("\n=== Per-file summary ===")
    for r in rows:
        print("\n" + r["file"])
        for c in cols[1:]:
            v = r[c]
            print(f"  {c:16s} {v:.6f}" if isinstance(v, float)
                  else f"  {c:16s} {v}")
        print("  cal steps       ",
              ", ".join(f"{s}={r['step_' + s]}" for s in CAL_STEPS))
        print(f"  visit {r['visit_id']}  dither {r['dither']}/{r['subpix']}"
              f"  shape {r['shape']}")

    # group by roll angle (rounded to 0.1 deg)
    print("\n=== Orientation groups (roll_ref rounded to 0.1 deg) ===")
    groups = {}
    for r in rows:
        groups.setdefault(round(r["roll_ref"], 1), []).append(r)
    for k, g in sorted(groups.items()):
        print(f"  roll {k:7.1f}: " + ", ".join(
            f"{x['element']}#{x['exposure']}" for x in g))

    # pixel offsets of each direct image relative to each grism exposure
    grisms = [r for r in rows if r["element"].upper().startswith("GRISM")]
    directs = [r for r in rows if r not in grisms]
    print("\n=== Direct-image centre mapped into each grism frame ===")
    print("  (dx, dy) = grism pixel of the direct image's centre minus "
          "grism centre")
    for gr in grisms:
        gw = gr["_wcs"]
        gcx, gcy = gr["_center"]
        print(f"\n  grism exposure {gr['exposure']} ({gr['file']})")
        for d in directs:
            ra, dec = d["_wcs"](*d["_center"])
            x, y = gw.invert(ra, dec)
            print(f"    {d['element']:6s} #{d['exposure']:<3d} "
                  f"dx={x - gcx:9.2f}  dy={y - gcy:9.2f} pix")
        for g2 in grisms:
            if g2 is gr:
                continue
            ra, dec = g2["_wcs"](*g2["_center"])
            x, y = gw.invert(ra, dec)
            print(f"    GRISM  #{g2['exposure']:<3d} "
                  f"dx={x - gcx:9.2f}  dy={y - gcy:9.2f} pix")

    if args.csv:
        import csv
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        keys = [k for k in rows[0] if not k.startswith("_")]
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in keys})
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
