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
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

SIZE_COL = {"compact": "#1971c2", "small": "#2f9e44", "medium": "#e8590c",
            "extended": "#c2255c"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("--group", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--format", default="png,pdf",
                    help="comma-separated output formats (default png,pdf)")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.table import Table

    from romangrism import plotting as pl
    if a.group is None:
        fs = sorted(glob.glob(os.path.join(a.outdir, "line_limits_*.fits")))
        if not fs:
            sys.exit("no line_limits_*.fits; run grism_extract.py limits")
        a.group = os.path.basename(fs[0])[len("line_limits_"):-5]
    T = Table.read(os.path.join(a.outdir, f"line_limits_{a.group}.fits"))
    Cm = Table.read(os.path.join(a.outdir,
                                 f"line_completeness_{a.group}.fits"))
    fpath = os.path.join(a.outdir, f"line_fluxes_{a.group}.fits")
    F = Table.read(fpath) if os.path.exists(fpath) else None
    grid = np.array([float(v) for v in T.meta["WAVEGRID"].split(",")])
    nexp = int(np.max(T["n_exp"]))
    gal = ~np.asarray(T["is_star"]) & (np.asarray(T["n_exp"]) == nexp)
    size = np.char.strip(np.asarray(T["size_class"]).astype(str))
    pl.setup_style(10.5)
    fig, ax = plt.subplots(2, 2, figsize=(13, 10.6))
    # title: data set, grism exposures and exposure times
    ne = sum(1 for k in T.meta if k.startswith("GRISM"))
    if ne:
        texp = [float(T.meta[f"TEXP{j + 1}"]) for j in range(ne)]
        files = "   ·   ".join(T.meta[f"GRISM{j + 1}"] for j in range(ne))
        same = max(texp) - min(texp) < 0.05
        tline = (f"{ne} × {texp[0]:.1f} s = " if same and ne > 1 else
                 " + ".join(f"{v:.1f}" for v in texp) + " s = "
                 if ne > 1 else "")
        fig.text(0.5, 0.993, f"Emission-line flux sensitivity  ·  {a.group}",
                 ha="center", va="top", fontsize=13, fontweight="bold")
        fig.text(0.5, 0.966,
                 f"exposure time {tline}{float(T.meta['TEXPTOT']):.1f} s"
                 f"   ·   header effective "
                 f"{float(T.meta['TEFFTOT']):.1f} s   ·   noise-equivalent "
                 f"effective {float(T.meta['TNOISEEQ']):.0f} s  "
                 f"(effective / S/N width², width "
                 f"{float(T.meta['SNRWIDTH']):.3f})\n"
                 f"grism: {files}", ha="center", va="top", fontsize=10.5,
                 color="0.25", linespacing=1.5)

    # 1. limits vs wavelength
    x = ax[0, 0]
    for name, c in SIZE_COL.items():
        m = gal & (size == name)
        if m.sum() < 10:
            continue
        L = np.asarray(T["lim5_catalog"])[m] / 1e-17
        lo, med, hi = np.nanpercentile(L, [16, 50, 84], axis=0)
        x.fill_between(grid / 1e4, lo, hi, color=c, alpha=0.12, lw=0)
        x.plot(grid / 1e4, med, color=c, lw=2,
               label=f"{name} ({m.sum()})")
    Lc = np.asarray(T["lim5_combined"])[gal] / 1e-17
    x.plot(grid / 1e4, np.nanmedian(Lc, 0), "k--", lw=1.3,
           label="all galaxies, 5σ of the\ncombined spectrum")
    if F is not None:
        g = ~np.asarray(F["is_star"])
        x.scatter(np.asarray(F["wave"])[g] / 1e4,
                  np.asarray(F["flux"])[g] / 1e-17, s=22, c="k",
                  marker="o", zorder=5, label="confirmed lines")
    x.axhline(10.0 * 5 / 6.5, color="0.45", ls=":", lw=1.2)
    x.text(1.905, 10.0 * 5 / 6.5 * 0.9, "Roman HLSS reference depth\n"
           "(1e-16 at 6.5σ, shown at 5σ)", ha="right", va="top",
           fontsize=8, color="0.35")
    x.set_yscale("log")
    x.set_ylim(4, 300)
    x.set_xlim(grid[0] / 1e4 - 0.03, grid[-1] / 1e4 + 0.03)
    x.set_xlabel("observed wavelength [µm]")
    x.set_ylabel("5σ line flux [10⁻¹⁷ erg s⁻¹ cm⁻²]")
    x.set_title(f"Catalog depth: S/N ≥ 5 in each of {nexp} exposures",
                loc="left")
    x.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)

    # 2. completeness vs flux
    x = ax[0, 1]
    fl = np.asarray(Cm["flux"]) / 1e-17
    x.plot(fl, Cm["complete_all"], "k-", lw=2.2, label="all galaxies")
    for name, c in SIZE_COL.items():
        col = f"complete_{name}"
        if col in Cm.colnames and np.isfinite(Cm[col]).any():
            x.plot(fl, Cm[col], color=c, lw=1.4, label=name)
    for lev in (0.5, 0.9):
        f = Cm.meta.get(f"F{int(lev * 100)}")
        if f and np.isfinite(f):
            x.plot([f / 1e-17], [lev], "ko", ms=5)
            x.annotate(f"{int(lev * 100)} %: {f:.1e}", (f / 1e-17, lev),
                       xytext=(8, -12 if lev > 0.6 else 4),
                       textcoords="offset points", fontsize=8.5)
    x.set_xscale("log")
    x.set_ylim(0, 1.02)
    x.set_xlabel("injected line flux [10⁻¹⁷ erg s⁻¹ cm⁻²]")
    x.set_ylabel("fraction recovered")
    x.set_title(f"Completeness ({Cm.meta['NTRIAL']} injected lines in "
                f"{Cm.meta['NSRC']} galaxies)", loc="left")
    x.legend(fontsize=8, loc="lower right", frameon=False)
    x.grid(alpha=0.25)

    # 3. completeness vs predicted S/N
    x = ax[1, 0]
    bins = np.array([float(v) for v in Cm.meta["XBINS"].split(",")])
    rec = np.array([float(v) for v in Cm.meta["XREC"].split(",")])
    xc = np.sqrt(bins[:-1] * bins[1:])
    x.step(bins[:-1], rec, where="post", color="#1971c2", lw=2)
    x.plot(xc, rec, "o", color="#1971c2", ms=4)
    # expected for two independent exposures at S/N >= 5 with the measured
    # noise width, if both had the same depth (upper bound)
    from scipy.stats import norm
    sw = float(T.meta["SNRWIDTH"])
    xx = np.geomspace(2, 100, 200)
    x.plot(xx, norm.sf((5 - xx) / sw) ** 2 * Cm.meta["PLATEAU"], "k:",
           lw=1.2, label="2 exposures equally deep,\nS/N ≥ 5 each "
           "(× plateau)")
    x.axvline(5, color="0.6", lw=0.8)
    x.set_xscale("log")
    x.set_ylim(0, 1.02)
    x.set_xlabel("line flux / σ_F of the worse exposure (predicted S/N)")
    x.set_ylabel("fraction recovered")
    x.set_title("Recovery vs predicted significance", loc="left")
    x.legend(fontsize=8, loc="lower right", frameon=False)
    x.grid(alpha=0.25)

    # 4. noise calibration
    x = ax[1, 1]
    w = float(T.meta["SNRWIDTH"])
    tail = float(T.meta["TAIL5"])
    xs = np.linspace(-8, 8, 400)
    if "HISTY" in T.meta:
        hy = np.array([float(v) for v in T.meta["HISTY"].split(",")])
        hx = np.arange(-10, 10.01, 0.25)
        x.stairs(np.where(hy > 0, hy, 1e-9), hx, color="#1971c2", lw=1.6,
                 fill=True, alpha=0.25, label="measured")
        x.stairs(np.where(hy > 0, hy, 1e-9), hx, color="#1971c2", lw=1.4)
    x.plot(xs, norm.pdf(xs), "k-", lw=1.2, label="unit Gaussian")
    x.plot(xs, norm.pdf(xs, scale=w), color="#e8590c", lw=1.6,
           label=f"measured core width {w:.3f}")
    x.set_yscale("log")
    x.set_ylim(1e-6, 1)
    x.set_xlim(-8, 8)
    x.text(0.03, 0.95, f"|S/N| > 5 in {100 * tail:.2f} % of line-free\n"
           f"elements (Gaussian: {100 * 2 * norm.sf(5):.5f} %):\nartefacts "
           "both positive and negative,\nremoved by the cleanliness tests\n"
           "and the 2-exposure confirmation", transform=x.transAxes,
           va="top", fontsize=8.5)
    x.set_xlabel("matched-filter S/N (line-free spectrum elements)")
    x.set_ylabel("probability density")
    x.set_title("Noise calibration of the line search", loc="left")
    x.legend(fontsize=8, loc="upper right", frameon=False)
    plt.tight_layout(rect=(0, 0, 1, 0.915 if ne else 1))
    stem = a.out or os.path.join(a.outdir, f"line_limits_{a.group}.png")
    if stem.endswith((".png", ".pdf")):
        fmts = [stem[-3:]] if a.out else [f.strip() for f in
                                          a.format.split(",")]
        stem = stem[:-4]
    else:
        fmts = [f.strip() for f in a.format.split(",")]
    for f in fmts:
        plt.savefig(f"{stem}.{f}", dpi=a.dpi)
        print("wrote", f"{stem}.{f}")
    if ne:
        print(f"  grism: {files.replace('   ·   ', ', ')}")
        print(f"  exposure time {tline}{float(T.meta['TEXPTOT']):.1f} s; "
              f"header effective {float(T.meta['TEFFTOT']):.1f} s; "
              f"noise-equivalent effective {float(T.meta['TNOISEEQ']):.0f} s")


if __name__ == "__main__":
    main()
