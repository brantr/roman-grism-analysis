#!/usr/bin/env python
"""Rest-frame plots of the strongest emission-line sources.

    python scripts/plot_line_candidates.py -i data/L2 -o outputs [-n 12]

Uses the line-based redshifts (romangrism.zguess); single-line sources are
shown under the default (prior-weighted) identification and labelled
AMBIGUOUS. Writes <outdir>/line_candidates_rest.png.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import grism_gui as gg
    from romangrism import plotting as pl
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2",
                    help="directory of L2 *_cal.asdf files (searched "
                         "recursively; default data/L2)")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-n", type=int, default=12)
    ap.add_argument("--smooth", type=int, default=1)
    a = ap.parse_args()
    S = gg.Session(a.datadir, a.outdir)
    A0, A1 = S.spec[0], S.spec[1]
    items = sorted(S.zinfo.items(), key=lambda kv: (
        "+" not in kv[1]["line"], -kv[1]["snr_primary"]))[:a.n]
    fig, axs = plt.subplots(len(items), 1, figsize=(11, 2.3 * len(items)))
    for ax, (ida, zi) in zip(np.atleast_1d(axs), items):
        k0, k1 = zi["k7"], zi["k8"]
        specs = [dict(wave=A0["WAVE"][k0], flam=A0["FLAM"][k0],
                      err=A0["FLAM_ERR"][k0], model=A0["FLAM_MODEL"][k0],
                      label=S.names[0], color="k")]
        if k1 is not None:
            specs.append(dict(wave=A1["WAVE"][k1], flam=A1["FLAM"][k1],
                              err=None, label=S.names[1], color="royalblue"))
        v = S.verdicts.get(ida)
        z = float(v["z_visual"]) if v else zi["z"]
        lab = (v["line_id"] if v else zi["line"]) + (
            "" if v else ("  AMBIGUOUS" if zi["ambiguous"] else ""))
        pl.plot_spectrum(ax, specs, z, title=f"id {ida} ({A0['X'][k0]:.0f},"
                         f"{A0['Y'][k0]:.0f})", line_label=lab,
                         smooth=a.smooth)
    np.atleast_1d(axs)[0].legend(fontsize=6, loc="upper right")
    plt.tight_layout()
    out = os.path.join(a.outdir, "line_candidates_rest.png")
    plt.savefig(out, dpi=70)
    print("wrote", out)


if __name__ == "__main__":
    main()
