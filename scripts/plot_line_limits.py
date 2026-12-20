#!/usr/bin/env python
"""Emission-line flux sensitivity of the grism data (after
`grism_extract.py limits`).

    python scripts/plot_line_limits.py -o outputs [--group G] [--out f.png]

Four panels:
  1. 5-sigma line-flux limit of the confirmed catalog (S/N >= 5 in each
     exposure) vs wavelength, median and 16-84 % range for each source-size
     class, with the measured fluxes of the confirmed lines and the Roman
     HLSS reference depth (1e-16 erg/s/cm2 at 6.5 sigma) for scale;
  2. completeness of injected lines vs line flux, by size class;
  3. completeness vs the line's predicted S/N in the worse exposure;
  4. noise calibration: the matched-filter S/N of line-free spectrum
     elements against a unit Gaussian.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("--group", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--format", default="png,pdf",
                    help="comma-separated output formats (default png,pdf)")
    ap.add_argument("--bkg", choices=["auto", "model", "median"],
                    default="auto",
                    help="median-filter (_mf) or forward-model products; "
                         "'auto' (default): median-filter ones when they "
                         "exist")
    a = ap.parse_args()
    from romangrism import reportfigs as rf
    if a.group is None:
        a.group = rf.find_group(a.outdir, "line_limits_")
        if a.group is None:
            sys.exit("no line_limits_*.fits; run grism_extract.py limits")
    sfx = rf.suffix_for(a.outdir, a.group, "line_limits_", a.bkg)
    fig, info = rf.line_limits_figure(a.outdir, a.group, suffix=sfx)
    stem = a.out or os.path.join(a.outdir, f"line_limits_{a.group}{sfx}.png")
    if stem.endswith((".png", ".pdf")):
        fmts = [stem[-3:]] if a.out else [f.strip() for f in
                                          a.format.split(",")]
        stem = stem[:-4]
    else:
        fmts = [f.strip() for f in a.format.split(",")]
    for f in fmts:
        fig.savefig(f"{stem}.{f}", dpi=a.dpi)
        print("wrote", f"{stem}.{f}")
    if info:
        print(f"  grism: {info['files']}")
        print(f"  {info['times']}")


if __name__ == "__main__":
    main()
