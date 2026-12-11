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
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

COL = {"Ha": "#e8590c", "[OIII]": "#2f9e44", "[OII]": "#7048e8",
       "[SIII]9531": "#c2255c", "Lya": "#1c7ed6"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-i", "--input", dest="datadir", default=None,
                    help="(unused; accepted for symmetry with the pipeline)")
    ap.add_argument("--group", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from astropy.table import Table
    if a.group is None:
        fs = sorted(glob.glob(os.path.join(a.outdir, "photoz_specz_*.fits")))
        if not fs:
            sys.exit("no photoz_specz_*.fits; run grism_extract.py photoz")
        a.group = os.path.basename(fs[0])[len("photoz_specz_"):-5]
    T = Table.read(os.path.join(a.outdir, f"photoz_specz_{a.group}.fits"))
    with fits.open(os.path.join(a.outdir, f"photoz_{a.group}.fits")) as h:
        R = Table(h["PHOTOZ"].data)
        zg = h["ZGRID"].data.astype(float)
        P = h["PZ"].data.astype(float)
    row = {int(v): k for k, v in enumerate(R["id"])}
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.6),
                           gridspec_kw=dict(width_ratios=[1.15, 0.85, 1.3]))
    # 1. z_phot vs z_grism
    x = ax[0]
    lim = 4.0
    for r in T:
        c = COL.get(r["line"].split("+")[0], "0.4")
        clipped = r["z_grism"] > lim
        zs = min(r["z_grism"], lim - 0.06)
        x.errorbar(zs, r["z_phot"], yerr=[[max(r["z_phot"] - r["z16"], 0)],
                                          [max(r["z84"] - r["z_phot"], 0)]],
                   fmt=">" if clipped else "o", ms=6 if clipped else 5,
                   color=c, mfc="none" if r["ambiguous"] else c,
                   elinewidth=0.6, alpha=0.85)
        if clipped:
            x.annotate(f"z={r['z_grism']:.1f}", (zs, r["z_phot"]),
                       xytext=(-4, 6), textcoords="offset points",
                       ha="right", fontsize=7, color=c)
    zz = np.linspace(0, lim, 10)
    x.plot(zz, zz, "k-", lw=0.8)
    for s in (0.15,):
        x.plot(zz, zz + s * (1 + zz), "k:", lw=0.7)
        x.plot(zz, zz - s * (1 + zz), "k:", lw=0.7)
    x.set_xlim(0, lim)
    x.set_ylim(0, 6)
    x.set_xlabel("grism redshift (emission lines)")
    x.set_ylabel("photometric redshift (EAZY, 4 bands)")
    for k, c in COL.items():
        if np.any([ln.split("+")[0] == k for ln in T["line"]]):
            x.plot([], [], "o", color=c, label=k)
    x.plot([], [], "o", mfc="none", color="0.4", label="ambiguous ID")
    x.legend(fontsize=7.5, loc="upper left")
    dz = np.asarray(T["dz"])
    nmad = 1.48 * np.median(np.abs(dz - np.median(dz)))
    inside = np.mean((T["z16"] <= T["z_grism"]) & (T["z_grism"] <= T["z84"]))
    x.set_title(f"{len(T)} line galaxies · NMAD {nmad:.2f} · "
                f"{100 * inside:.0f} % within 68 % interval")
    # 2. coverage (PIT-style)
    x = ax[1]
    lev = np.linspace(0.05, 0.99, 30)
    cover = []
    for L in lev:
        n = 0
        for r in T:
            p = P[row[int(r["id"])]]
            c = np.cumsum(p * np.gradient(zg))
            c /= c[-1]
            lo = np.interp(0.5 - L / 2, c, zg)
            hi = np.interp(0.5 + L / 2, c, zg)
            n += lo <= r["z_grism"] <= hi
        cover.append(n / len(T))
    x.plot([0, 1], [0, 1], "k-", lw=0.8)
    x.plot(lev, cover, "o-", color="#1c7ed6", ms=3)
    x.set_xlabel("central p(z) interval")
    x.set_ylabel("fraction of grism z inside")
    x.set_title("Is p(z) calibrated?")
    x.set_xlim(0, 1)
    x.set_ylim(0, 1)
    # 3. p(z) for ambiguous sources
    x = ax[2]
    A = T[T["ambiguous"]]
    A = A[np.argsort(-A["snr"])][:6]
    for j, r in enumerate(A):
        p = P[row[int(r["id"])]]
        off = j * 1.0
        x.fill_between(zg, off, off + 0.85 * p / p.max(), color="0.75",
                       lw=0)
        x.plot(zg, off + 0.85 * p / p.max(), "k-", lw=0.7)
        for h in r["hyps"].split(";"):
            name, z, pp = h.split(":")
            z = float(z)
            if z < 6:
                c = COL.get(name, "0.4")
                x.plot([z, z], [off, off + 0.85], color=c,
                       lw=2.4 if name == r["line"] else 1.2)
        x.text(5.95, off + 0.45, f"ID {r['id']}", ha="right", fontsize=7.5)
    x.set_xlim(0, 6)
    x.set_yticks([])
    x.set_xlabel("redshift")
    x.set_title("Ambiguous single lines: p(z) and the line hypotheses\n"
                "(thick = current choice)", fontsize=9)
    plt.tight_layout()
    out = a.out or os.path.join(a.outdir, f"photoz_specz_{a.group}.png")
    plt.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
