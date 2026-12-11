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
    ap.add_argument("--group", default=None)
    a = ap.parse_args()
    S = gg.Session(a.datadir, a.outdir, group=a.group)
    items = sorted(S.zinfo.items(), key=lambda kv: (
        "+" not in kv[1]["line"], -kv[1]["snr_primary"]))[:a.n]
    if not items:
        print("no line candidates to plot")
        return
    colors = ["k", "royalblue", "seagreen", "darkorange", "purple", "brown"]
    fig, axs = plt.subplots(len(items), 1, figsize=(11, 2.3 * len(items)))
    for ax, (sid, zi) in zip(np.atleast_1d(axs), items):
        specs = []
        for j, (e, k) in enumerate(zi["rows"]):
            A = S.spec[e]
            specs.append(dict(wave=A["WAVE"][k], flam=A["FLAM"][k],
                              err=A["FLAM_ERR"][k] if j == 0 else None,
                              model=A["FLAM_MODEL"][k] if j == 0 else None,
                              label=S.names[e], color=colors[e % 6]))
        v = S.verdicts.get(sid)
        z = float(v["z_visual"]) if v else zi["z"]
        lab = (v["line_id"] if v else zi["line"]) + (
            "" if v else ("  AMBIGUOUS" if zi["ambiguous"] else ""))
        k0 = zi["rows"][0][1]
        pl.plot_spectrum(ax, specs, z, title=f"id {sid} ({S.xr[k0]:.0f},"
                         f"{S.yr[k0]:.0f})", line_label=lab,
                         smooth=a.smooth)
    np.atleast_1d(axs)[0].legend(fontsize=6, loc="upper right")
    plt.tight_layout()
    out = os.path.join(a.outdir, f"line_candidates_rest_{S.group}.png")
    plt.savefig(out, dpi=70)
    print("wrote", out)


if __name__ == "__main__":
    main()
