#!/usr/bin/env python
"""Photometric (EAZY, direct images) vs grism (emission-line) redshifts.

    python scripts/plot_photoz_specz.py -o outputs [--group G] [--out file.png]

Needs `grism_extract.py photoz` (after `lines`). Three panels:
  1. z_phot (posterior peak, 16-84 % bar) vs z_grism, coloured by the line
     identification; open symbols = identification flagged ambiguous.
  2. Calibration of p(z): fraction of grism redshifts inside the central
     X % interval of the photo-z p(z), vs X (a perfect p(z) lies on the
     diagonal).
  3. p(z) of the ambiguous single-line sources with each line hypothesis
     marked: how far the photometry goes towards choosing between them.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-i", "--input", dest="datadir", default=None,
                    help="(unused; accepted for symmetry with the pipeline)")
    ap.add_argument("--group", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=110)
    ap.add_argument("--bkg", choices=["auto", "model", "median"],
                    default="auto",
                    help="median-filter (_mf) or forward-model products; "
                         "'auto' (default): median-filter ones when they "
                         "exist")
    a = ap.parse_args()
    from romangrism import reportfigs as rf
    if a.group is None:
        a.group = rf.find_group(a.outdir, "photoz_specz_")
        if a.group is None:
            sys.exit("no photoz_specz_*.fits; run grism_extract.py photoz")
    sfx = rf.suffix_for(a.outdir, a.group, "photoz_specz_", a.bkg)
    fig = rf.photoz_specz_figure(a.outdir, a.group, suffix=sfx)
    out = a.out or os.path.join(a.outdir, f"photoz_specz_{a.group}{sfx}.png")
    fig.savefig(out, dpi=a.dpi)
    print("wrote", out)


if __name__ == "__main__":
    main()
