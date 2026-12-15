#!/usr/bin/env python
"""Check that the spectral traces are assigned to the right sources.

    python scripts/check_traces.py -i data/L2 -o outputs

For every grism exposure (after `model`; `features` is used if it was run)
this measures, for each catalog source, the continuum signal in the grism
image along the source's predicted trace and where that signal is centred
across the dispersion (see romangrism/tracecheck.py). It prints one line
per exposure and writes

  tracecheck_<grism>.fits   per source: pred_snr, meas_snr, offset;
  tracecheck_<grism>.png    the evidence in four panels;
  tracecheck_summary.txt    the lines printed.

Reading the summary line:
  visible   sources whose continuum should be detectable in this exposure
            (predicted S/N > 10 summed over the trace) out of all sources.
            The rest have noise for a spectrum in a single exposure even
            though they are well detected in the direct image.
  found     of the visible sources that are isolated, the fraction with a
            trace measured (S/N > 5) within 2 px of the predicted column.
            Near 100 % when the assignments are right.
  offset    median and scatter of (measured - predicted) column, and how
            much the median differs between detector quadrants. A median
            beyond 1 px or a variation beyond 1.5 px means this exposure's
            trace geometry is wrong (too few geometry stars, or a catalog
            borrowed from another roll that is misaligned).
  flux      measured / predicted continuum.
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def figure(R, S, stack, path, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vis = R[R["pred_snr"] >= 10]
    iso = vis[vis["contam_ratio"] < 0.3]
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.5))
    a = ax[0, 0]
    a.loglog(np.clip(R["pred_snr"], 0.05, None),
             np.clip(R["meas_snr"], 0.05, None), ".", ms=2, color="#adb5bd",
             label="all sources")
    a.loglog(iso["pred_snr"], np.clip(iso["meas_snr"], 0.05, None), ".",
             ms=5, color="#1c7ed6", label="isolated, should be visible")
    lim = [0.05, max(float(np.nanmax(R["pred_snr"])), 100) * 2]
    a.plot(lim, lim, "k-", lw=0.6)
    a.axvline(10, color="k", ls=":", lw=0.6)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("predicted continuum S/N over the trace")
    a.set_ylabel("measured at the predicted trace")
    a.legend(fontsize=8, loc="upper left")
    a.set_title(f"{len(vis)} of {R.meta['NSRC']} sources should show a "
                "trace", fontsize=9)
    a = ax[0, 1]
    o = np.asarray(iso["offset"], float)
    a.hist(o[np.isfinite(o)], bins=np.arange(-8, 8.01, 0.5), color="#1c7ed6")
    a.axvline(0, color="k", lw=0.6)
    a.set_xlabel("measured − predicted trace column (px), isolated visible "
                 "sources")
    a.set_ylabel("sources")
    a.set_title(f"median {S['off_med']:+.2f} px, scatter {S['off_sig']:.2f}"
                f" px; found {100 * S['found']:.0f} %", fontsize=9)
    a = ax[1, 0]
    if len(iso):
        sc = a.scatter(iso["x"], iso["y"], c=np.clip(o, -3, 3), s=14,
                       cmap="coolwarm", vmin=-3, vmax=3)
        fig.colorbar(sc, ax=a, label="offset (px)")
    a.set_xlim(0, 4088)
    a.set_ylim(0, 4088)
    a.set_aspect("equal")
    a.set_xlabel("source x (grism frame)")
    a.set_ylabel("source y")
    a.set_title("offset over the detector (uniform and near zero = "
                "geometry right)", fontsize=9)
    a = ax[1, 1]
    cols = np.arange(-12, 13)
    for lab, prof, c in stack:
        if prof is not None and np.nanmax(np.abs(prof)) > 0:
            a.plot(cols, prof / np.nanmax(prof), label=lab, color=c)
    a.axvline(0, color="k", lw=0.6)
    a.set_xlabel("column − predicted trace column (px)")
    a.set_ylabel("stacked profile (normalised)")
    a.set_title("stack of all sources by predicted S/N: a peak at 0 = "
                "right sources", fontsize=9)
    a.legend(fontsize=8)
    fig.suptitle(f"{name}: {S['verdict']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def stacks(p, name, outdir, R):
    """Median cross-dispersion profiles of sources in bins of predicted
    S/N (including sources far too faint to see one by one)."""
    from astropy.io import fits

    from romangrism import features as ft
    from romangrism import io as rio
    g = rio.load(p["grism"]["path"])
    ft.apply(g, outdir, name)
    bkg = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                       "BACKGROUND")
    D = np.where(g.bad | ~np.isfinite(g.data), np.nan,
                 np.nan_to_num(g.data) - bkg)
    out, txt = [], []
    for (lo, hi), c in zip(((30, 1e9), (10, 30), (3, 10), (1, 3)),
                           ("#1c7ed6", "#2b8a3e", "#e67700", "#e03131")):
        s = R[(R["pred_snr"] >= lo) & (R["pred_snr"] < hi) & ~R["star"]]
        P = []
        for r in s[:600]:
            ix = int(round(r["x_trace"]))
            cut = D[int(r["row0"]):int(r["row1"]), ix - 12:ix + 13]
            with np.errstate(all="ignore"):
                pr = np.nanmedian(cut, 0)
                P.append(pr - np.nanmedian(pr))
        if len(P) < 5:
            out.append((f"S/N {lo:g}-{hi:g}", None, c))
            continue
        with np.errstate(all="ignore"):
            prof = np.nanmedian(np.array(P), 0)
        j = int(np.nanargmax(prof)) - 12
        lab = f"S/N {lo:g}–{hi:g}" if hi < 1e8 else f"S/N > {lo:g}"
        out.append((f"{lab} (n={len(P)})", prof, c))
        txt.append(f"{lab}: n={len(P)}, peak at {j:+d} px")
    return out, txt


def main():
    import grism_extract as ge
    from romangrism import tracecheck as tc
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--group", default=None)
    ap.add_argument("--exposure", default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    lines = []

    def say(s):
        print(s, flush=True)
        lines.append(s)
    for gname, ps in ge.groups_of(ge.plan(a.datadir)).items():
        if a.group and gname != a.group:
            continue
        for p in ps:
            name = ge.tag(p["grism"], p)
            if a.exposure and name != a.exposure:
                continue
            need = [f"fmodel_{name}.fits", f"sources_{name}.fits",
                    f"trace_{name}.json"]
            if not all(os.path.exists(os.path.join(a.outdir, f))
                       for f in need):
                say(f"{name}: skipped (run the pipeline through `model`)")
                continue
            R = tc.check_exposure(p, name, a.outdir)
            S = tc.summarise(R)
            tj = os.path.join(a.outdir, f"trace_{name}.json")
            from romangrism.util import load_json
            tm = load_json(tj)
            geo = (f"{tm.get('n_used', '?')} geometry stars, "
                   f"{tm.get('geometry_source', '?')}")
            say(f"{name} [{gname}; {geo}]: visible {S['nvis']} of "
                f"{R.meta['NSRC']} sources ({S['niso']} isolated); found "
                f"{100 * S['found']:.0f} %; offset {S['off_med']:+.2f} ± "
                f"{S['off_sig']:.2f} px, varies {S['off_grad']:.1f} px; "
                f"flux {S['ratio']:.2f}  ->  {S['verdict'].upper()}")
            if not a.no_plots:
                st, txt = stacks(p, name, a.outdir, R)
                say("    stacked galaxies: " + "; ".join(txt))
                figure(R, S, st, os.path.join(
                    a.outdir, f"tracecheck_{name}.png"), name)
    with open(os.path.join(a.outdir, "tracecheck_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"-> {os.path.join(a.outdir, 'tracecheck_summary.txt')}, "
          "tracecheck_<grism>.fits, tracecheck_<grism>.png")


if __name__ == "__main__":
    main()
