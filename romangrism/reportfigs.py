"""Report figures built from pipeline products, drawn on any matplotlib
Figure (so the same code serves the command-line scripts, which save them,
and the GUI, which embeds them).

    line_limits_figure(outdir, group)   after `grism_extract.py limits`
    photoz_specz_figure(outdir, group)  after `grism_extract.py photoz`
"""
import glob
import os

import numpy as np

from . import plotting as pl

SIZE_COL = {"compact": "#1971c2", "small": "#2f9e44", "medium": "#e8590c",
            "extended": "#c2255c"}
ZCOL = {"Ha": "#e8590c", "[OIII]": "#2f9e44", "[OII]": "#7048e8",
        "[SIII]9531": "#c2255c", "Lya": "#1c7ed6"}


def find_group(outdir, prefix):
    """First group with a `<prefix><group>.fits` product, or None."""
    fs = sorted(glob.glob(os.path.join(outdir, f"{prefix}*.fits")))
    if not fs:
        return None
    g = os.path.basename(fs[0])[len(prefix):-5]
    return g[:-3] if g.endswith("_mf") else g


def suffix_for(outdir, group, prefix, bkg="auto"):
    """Product suffix: '_mf' (median filter) or '' (forward model). 'auto'
    takes '_mf' when <prefix><group>_mf.fits exists."""
    if bkg == "median":
        return "_mf"
    if bkg == "model":
        return ""
    return ("_mf" if os.path.exists(os.path.join(
        outdir, f"{prefix}{group}_mf.fits")) else "")


def compact_files(names, maxlen=150):
    """Shorten a list of L2 file names: names that differ only in their
    4-digit exposure number are written once with the numbers in braces,
    as ranges (r..._{0003-0011}_wfi01_grism_cal.asdf)."""
    import re
    groups = {}
    for n in names:
        m = re.match(r"^(.*_)(\d{4})(_.*)$", n)
        if m:
            groups.setdefault((m.group(1), m.group(3)), []).append(
                int(m.group(2)))
        else:
            groups.setdefault((n, ""), [])
    parts = []
    for (head, tail), ex in groups.items():
        if not ex:
            parts.append(head)
            continue
        ex = sorted(set(ex))
        runs, a = [], ex[0]
        for b_, c_ in zip(ex, ex[1:] + [None]):
            if c_ != b_ + 1:
                runs.append(f"{a:04d}" if a == b_ else f"{a:04d}–{b_:04d}")
                a = c_
        mid = runs[0] if len(runs) == 1 and "–" not in runs[0] else \
            "{" + ", ".join(runs) + "}"
        parts.append(f"{head}{mid}{tail}")
    out = "   ·   ".join(parts)
    if len(out) > maxlen:
        out = (f"{len(names)} files: " + parts[0] + (f"   ·   … ({len(parts) - 1} "
               "more groups)" if len(parts) > 1 else ""))
    return out


def line_limits_figure(outdir, group, fig=None, suffix=""):
    """Four-panel line-flux sensitivity figure. Returns (fig, info) where
    info has the exposure-time summary (or is empty). suffix: '_mf' for
    the median-filter products."""
    from astropy.table import Table
    from scipy.stats import norm
    T = Table.read(os.path.join(outdir, f"line_limits_{group}{suffix}.fits"))
    Cm = Table.read(os.path.join(outdir,
                                 f"line_completeness_{group}{suffix}.fits"))
    fpath = os.path.join(outdir, f"line_fluxes_{group}{suffix}.fits")
    F = Table.read(fpath) if os.path.exists(fpath) else None
    grid = np.array([float(v) for v in T.meta["WAVEGRID"].split(",")])
    nexp = int(np.max(T["n_exp"]))
    need = 2 if nexp >= 2 else 1
    gal = ~np.asarray(T["is_star"]) & (np.asarray(T["n_exp"]) >= need)
    size = np.char.strip(np.asarray(T["size_class"]).astype(str))
    pl.setup_style(10.5)
    if fig is None:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(13, 11.2))
    # a header strip, then four panels close to square (constrained layout
    # keeps them apart at any window size)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.13, 1, 1])
    hax = fig.add_subplot(gs[0, :])
    hax.axis("off")
    ax = np.array([[fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])],
                   [fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])]])
    leg = dict(frameon=True, framealpha=0.92, facecolor="white",
               edgecolor="0.8", fontsize=8)
    note = dict(boxstyle="round,pad=0.3", fc="white", ec="0.8", alpha=0.92)
    # title: data set, grism exposures and exposure times
    ne = sum(1 for k in T.meta if k.startswith("GRISM"))
    files, tline = "", ""
    hax.text(0.5, 1.0, f"Emission-line flux sensitivity  ·  {group}",
             ha="center", va="top", fontsize=13, fontweight="bold",
             transform=hax.transAxes)
    if ne:
        texp = [float(T.meta[f"TEXP{j + 1}"]) for j in range(ne)]
        names = [T.meta[f"GRISM{j + 1}"] for j in range(ne)]
        files = "   ·   ".join(names)
        same = max(texp) - min(texp) < 0.05
        tline = (f"{ne} × {texp[0]:.1f} s = " if same and ne > 1 else
                 " + ".join(f"{v:.1f}" for v in texp) + " s = "
                 if ne > 1 else "")
        hax.text(0.5, 0.55,
                 f"exposure time {tline}{float(T.meta['TEXPTOT']):.1f} s"
                 f"   ·   header effective "
                 f"{float(T.meta['TEFFTOT']):.1f} s   ·   noise-equivalent "
                 f"effective {float(T.meta['TNOISEEQ']):.0f} s  "
                 f"(effective / S/N width², width "
                 f"{float(T.meta['SNRWIDTH']):.3f})\n"
                 f"grism: {compact_files(names)}", ha="center", va="top",
                 fontsize=9.5, color="0.25", linespacing=1.5,
                 transform=hax.transAxes)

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
    # the shaded bands: what they mean, in the legend
    x.fill_between([], [], color="0.55", alpha=0.25, lw=0,
                   label="shaded: 16–84 % of each size class")
    Lc = np.asarray(T["lim5_combined"])[gal] / 1e-17
    x.plot(grid / 1e4, np.nanmedian(Lc, 0), "k--", lw=1.3,
           label="all galaxies, 5σ of the\ncombined spectrum")
    if F is not None:
        g = ~np.asarray(F["is_star"])
        fe = (np.asarray(F["flux_err"], float)[g] / 1e-17
              if "flux_err" in F.colnames else None)
        x.errorbar(np.asarray(F["wave"])[g] / 1e4,
                   np.asarray(F["flux"])[g] / 1e-17, yerr=fe, fmt="o",
                   ms=4.5, color="k", ecolor="0.25", elinewidth=1.0,
                   capsize=2, zorder=5, label="confirmed lines (±1σ)")
    x.axhline(10.0 * 5 / 6.5, color="0.45", ls=":", lw=1.2)
    x.text(0.98, 0.03, "dotted: Roman HLSS reference depth\n"
           "(1e-16 at 6.5σ, shown at 5σ)", ha="right", va="bottom",
           fontsize=7.5, color="0.35", transform=x.transAxes, bbox=note)
    x.set_yscale("log")
    ytop = 300.0
    if F is not None and len(F):
        ytop = max(ytop, 1.6 * float(np.nanmax(np.asarray(F["flux"])
                                               / 1e-17)))
    x.set_ylim(4, ytop)
    x.set_xlim(grid[0] / 1e4 - 0.03, grid[-1] / 1e4 + 0.03)
    x.set_xlabel("observed wavelength [µm]")
    x.set_ylabel("5σ line flux [10⁻¹⁷ erg s⁻¹ cm⁻²]")
    x.set_title("Catalog depth: S/N ≥ 5 in each of 2 exposures"
                + (f" (of {nexp})" if nexp > 2 else "") if need == 2 else
                "Catalog depth: S/N ≥ 7 in the exposure", loc="left",
                fontsize=10.5)
    # below the panel: the curves and points need the whole plot
    x.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
             **leg)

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
                       xytext=(-10, 10), ha="right",
                       textcoords="offset points", fontsize=8, bbox=note)
    x.set_xscale("log")
    x.set_ylim(0, 1.02)
    x.set_xlabel("injected line flux [10⁻¹⁷ erg s⁻¹ cm⁻²]")
    x.set_ylabel("fraction recovered")
    x.set_title(f"Completeness ({Cm.meta['NTRIAL']} injected lines in "
                f"{Cm.meta['NSRC']} galaxies)", loc="left", fontsize=10.5)
    x.legend(loc="lower right", **leg)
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
    sw = float(T.meta["SNRWIDTH"])
    xx = np.geomspace(2, 100, 200)
    x.plot(xx, norm.sf((5 - xx) / sw) ** 2 * Cm.meta["PLATEAU"], "k:",
           lw=1.2, label="2 exposures equally deep,\nS/N ≥ 5 each "
           "(× plateau)")
    x.axvline(5, color="0.6", lw=0.8)
    x.set_xscale("log")
    x.set_ylim(0, 1.02)
    x.set_xlabel("line flux / σ_F of the 2nd most sensitive exposure"
                 if need == 2 else "line flux / σ_F (predicted S/N)")
    x.set_ylabel("fraction recovered")
    x.set_title("Recovery vs predicted significance", loc="left",
                fontsize=10.5)
    x.legend(loc="lower right", **leg)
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
           va="top", fontsize=7.5, bbox=note)
    x.set_xlabel("matched-filter S/N (line-free spectrum elements)")
    x.set_ylabel("probability density")
    x.set_title("Noise calibration of the line search", loc="left",
                fontsize=10.5)
    x.legend(loc="upper right", **leg)
    # layout engine: the layout is redone at every draw, so the figure
    # stays tidy when it is resized (e.g. embedded in the GUI)
    fig.set_layout_engine("constrained", w_pad=0.08, h_pad=0.08)
    info = {}
    if ne:
        info = dict(files=files.replace("   ·   ", ", "),
                    times=f"exposure time {tline}"
                          f"{float(T.meta['TEXPTOT']):.1f} s; header "
                          f"effective {float(T.meta['TEFFTOT']):.1f} s; "
                          f"noise-equivalent effective "
                          f"{float(T.meta['TNOISEEQ']):.0f} s")
    return fig, info


def photoz_specz_figure(outdir, group, fig=None, suffix=""):
    """Three-panel photo-z vs grism-redshift figure. suffix: '_mf' for the
    comparison made from the median-filter line catalogue."""
    from astropy.io import fits
    from astropy.table import Table
    T = Table.read(os.path.join(outdir, f"photoz_specz_{group}{suffix}.fits"))
    with fits.open(os.path.join(outdir, f"photoz_{group}.fits")) as h:
        R = Table(h["PHOTOZ"].data)
        zg = h["ZGRID"].data.astype(float)
        P = h["PZ"].data.astype(float)
    row = {int(v): k for k, v in enumerate(R["id"])}
    pl.setup_style(9.5)
    if fig is None:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(14, 4.8))
    ax = fig.subplots(1, 3, gridspec_kw=dict(width_ratios=[1.15, 0.85, 1.3]))
    # 1. z_phot vs z_grism
    x = ax[0]
    lim = 4.0
    for r in T:
        c = ZCOL.get(r["line"].split("+")[0], "0.4")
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
    # sources where the photo-z changes the identification adopted in the
    # GUI and report: grey link from the lines-only z to the adopted z
    nch = 0
    if "line_adopted" in T.colnames:
        for r in T:
            if str(r["line_adopted"]) != str(r["line"]):
                nch += 1
                za_ = min(float(r["z_adopted"]), lim - 0.06)
                zs_ = min(r["z_grism"], lim - 0.06)
                x.plot([zs_, za_], [r["z_phot"]] * 2, color="0.55", lw=0.8,
                       zorder=1)
                x.plot([za_], [r["z_phot"]], "s", ms=4, mfc="white",
                       mec="0.4", mew=0.8, zorder=2)
                x.annotate(f"{r['id']}", (za_, r["z_phot"]), xytext=(3, -9),
                           textcoords="offset points", fontsize=6.5,
                           color="0.35")
    zz = np.linspace(0, lim, 10)
    x.plot(zz, zz, "k-", lw=0.8)
    for s in (0.15,):
        x.plot(zz, zz + s * (1 + zz), "k:", lw=0.7)
        x.plot(zz, zz - s * (1 + zz), "k:", lw=0.7)
    x.set_xlim(0, lim)
    x.set_ylim(0, 6)
    x.set_xlabel("grism redshift (line ID from the lines alone)")
    x.set_ylabel("photometric redshift (EAZY, 4 bands)")
    for k, c in ZCOL.items():
        if np.any([ln.split("+")[0] == k for ln in T["line"]]):
            x.plot([], [], "o", color=c, label=k)
    x.plot([], [], "o", mfc="none", color="0.4", label="ambiguous ID")
    if nch:
        x.plot([], [], "s-", color="0.55", mfc="white", mec="0.4", ms=4,
               lw=0.8, label=f"ID adopted with the photo-z ({nch})")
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
                c = ZCOL.get(name, "0.4")
                x.plot([z, z], [off, off + 0.85], color=c,
                       lw=2.4 if name == r["line"] else 1.2)
        x.text(5.95, off + 0.45, f"ID {r['id']}", ha="right", fontsize=7.5)
    x.set_xlim(0, 6)
    x.set_yticks([])
    x.set_xlabel("redshift")
    x.set_title("Ambiguous single lines: p(z) and the line hypotheses\n"
                "(thick = current choice)", fontsize=9)
    fig.set_layout_engine("tight")
    return fig
