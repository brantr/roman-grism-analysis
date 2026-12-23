#!/usr/bin/env python
"""Regenerate the example figures used in README.md from pipeline outputs.

    python scripts/make_readme_figures.py -i data/L2 -o outputs [-d docs/images]

Needs the full pipeline to have been run (detect ... lines). Writes small
PNGs into docs/images/ (committed to the repository); the GUI screenshot is
rendered off-screen.
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

def style(plt):
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "DejaVu Sans"]})


def binmed(a, b=8):
    """Median-bin a square image by b x b (for full-frame thumbnails)."""
    n = a.shape[0] // b * b
    a = np.nan_to_num(a[:n, :n])
    return np.median(a.reshape(n // b, b, n // b, b).transpose(0, 2, 1, 3)
                     .reshape(n // b, n // b, -1), axis=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-d", "--dest", default="docs/images")
    ap.add_argument("--source", type=int, default=None,
                    help="source ID for the extraction example")
    ap.add_argument("--page-id", type=int, default=1752,
                    help="source ID for the example report page")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.io import fits
    from astropy.table import Table

    import grism_extract as ge
    from romangrism import frames as fr
    from romangrism import io as rio
    from romangrism.util import load_json
    style(plt)
    os.makedirs(a.dest, exist_ok=True)
    ps = ge.plan(a.datadir)
    p = ps[0]
    name = ge.tag(p["grism"], p)
    group = p["group"]
    t = Table.read(os.path.join(a.outdir, f"sources_{name}.fits"))
    band = t.meta["REFBAND"]

    # 1. direct coadd vs grism exposure
    ref = fr.load_direct(a.outdir, group, band)
    g = rio.load(p["grism"]["path"])
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.1))
    d = binmed(np.arcsinh(np.clip(ref.data, -1, None) / 0.05))
    lo, hi = np.percentile(d, [30, 99.7])
    ax[0].imshow(d, origin="lower", cmap="gray_r", vmin=lo, vmax=hi,
                 extent=[0, 4088, 0, 4088])
    ax[0].set_title(f"Direct image: {band} coadd (reference frame)")
    gg = binmed(g.data - np.nanmedian(g.data))
    ax[1].imshow(gg, origin="lower", cmap="gray_r", vmin=-0.05, vmax=0.6,
                 extent=[0, 4088, 0, 4088])
    ax[1].set_title(f"Grism exposure {name} (data − median)")
    for x in ax:
        x.set_xlabel("detector x [px]")
    ax[0].set_ylabel("detector y [px]")
    plt.tight_layout()
    plt.savefig(os.path.join(a.dest, "01_direct_vs_grism.png"), dpi=80)
    plt.close(fig)

    # 2-4. diagnostics written by the pipeline
    for src, dst in ((f"trace_{name}.png", "02_trace_model.png"),
                     (f"calib_{name}.png", "03_calibration.png")):
        sp = os.path.join(a.outdir, src)
        if os.path.exists(sp):
            shutil.copy(sp, os.path.join(a.dest, dst))

    # 4. zeroth order: median image of bright sources' zeroth orders, before
    # and after the model and after features
    F = fits.open(os.path.join(a.outdir, f"fmodel_{name}.fits"))
    R = np.nan_to_num(F["RESIDUAL"].data)
    M = F["MODEL"].data
    B = F["BACKGROUND"].data
    z = load_json(os.path.join(a.outdir, f"zeroth_{name}.json"))
    tot = np.asarray(t["fm_counts_total"])
    D = np.nan_to_num(g.data) - B
    K = fits.getdata(os.path.join(a.outdir, f"mask_{name}.fits"), "FEATURE")
    hx, hy = 40, 40
    from romangrism.trace import eval_poly
    sd, sr, sf = [], [], []
    for i in np.argsort(-tot)[:60]:
        x, y = float(t["x"][i]), float(t["y"][i])
        ix = int(round(x + eval_poly(z["dx"], [x], [y])[0]))
        iy = int(round(y + eval_poly(z["dy"], [x], [y])[0]))
        if hx <= ix < 4088 - hx and hy <= iy < 4088 - hy:
            sl = np.s_[iy - hy:iy + hy + 1, ix - hx:ix + hx + 1]
            sd.append(D[sl] / tot[i])
            sr.append(R[sl] / tot[i])
            sf.append((R[sl] - K[sl]) / tot[i])
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.3))
    md = np.median(np.array(sd), axis=0)
    mr = np.median(np.array(sr), axis=0)
    mf = np.median(np.array(sf), axis=0)
    vmax = np.percentile(md, 99.9)
    for x_, m, ttl in zip(ax, (md, mr, mf), (
            "data − background", "after model (direct image)",
            "after features (fitted shape)")):
        x_.imshow(m.T, origin="lower", cmap="magma", vmin=-0.1 * vmax,
                  vmax=vmax, extent=[-hy, hy, -hx, hx])
        x_.set_title(ttl)
        x_.set_xlabel("Δ detector y [px]")
    ax[0].set_ylabel("Δ detector x [px]")
    fig.suptitle(f"Zeroth order: median of {len(sd)} bright sources at "
                 f"the fitted offset (Δx≈{z['dx']['coef'][0]:.0f}, "
                 f"Δy≈{z['dy']['coef'][0]:.0f} px); "
                 f"{100 * z['frac']:.2f} % of the 1st-order flux")
    plt.tight_layout()
    plt.savefig(os.path.join(a.dest, "04_zeroth_order.png"), dpi=80,
                bbox_inches="tight")
    plt.close(fig)

    # 5. forward model: full frame data / model / residual
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    for x_, im, ttl in zip(ax, [D, M, R], ["data − background",
                                          "forward model (1st + 0th orders)",
                                          "residual"]):
        x_.imshow(binmed(im), origin="lower", cmap="gray_r", vmin=-0.1,
                  vmax=0.5, extent=[0, 4088, 0, 4088])
        x_.set_title(ttl)
        x_.set_xlabel("detector x")
    plt.tight_layout()
    plt.savefig(os.path.join(a.dest, "05_forward_model.png"), dpi=75)
    plt.close(fig)
    # zoom
    x0, x1, y0, y1 = 1300, 2300, 300, 1800
    fig, ax = plt.subplots(1, 3, figsize=(12, 6))
    for x_, im, ttl in zip(ax, [D, M, R], ["data − background", "model",
                                          "residual"]):
        x_.imshow(im[y0:y1, x0:x1], origin="lower", cmap="gray_r",
                  vmin=-0.1, vmax=0.6, extent=[x0, x1, y0, y1])
        x_.set_title(ttl)
    plt.tight_layout()
    plt.savefig(os.path.join(a.dest, "06_forward_model_zoom.png"), dpi=70)
    plt.close(fig)

    # 7. extraction example
    from romangrism import extract as ex
    from romangrism import zguess as zg
    A = fits.getdata(os.path.join(a.outdir, f"spec1d_{name}.fits"))
    from romangrism import reportfigs as rf_
    lsfx = rf_.suffix_for(a.outdir, group, "line_candidates_")
    C = Table.read(os.path.join(a.outdir,
                                f"line_candidates_{group}{lsfx}.fits"))
    G = C[~C["is_star"]]
    sid = a.source if a.source else int(G["id"][np.argmax(
        G["snr_min"] * (G["flux_ref"] > 50))])
    k = int(np.where(A["ID"] == sid)[0][0])
    fm, gimg, bkg, cal = ex.load_model(p, name, a.outdir)
    data = np.nan_to_num(gimg.data).astype(np.float32)
    err = np.where(np.isfinite(gimg.err) & (gimg.err > 0), gimg.err, np.inf)
    bad = gimg.bad | ~np.isfinite(gimg.data)
    c = ex.cutout(fm, k, data, bkg, err, bad)
    w = A["WAVE"][k]
    row = C[C["id"] == sid][0]
    zz = float(row["z_if_Ha"])
    fig = plt.figure(figsize=(11, 6.2))
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 2.6], hspace=0.08)
    ok = np.isfinite(w)
    ext = [np.nanmin(w[ok]) / (1 + zz), np.nanmax(w[ok]) / (1 + zz),
           -c["half"], c["half"]]
    cl = np.where(c["good"], c["sci"], np.nan)
    vlo, vhi = np.nanpercentile(cl, [2, 99.7])
    for j, (arr, lab) in enumerate(((c["sci"] + c["others"],
                                     "data − bkg"),
                                    (c["others"], "contamination"),
                                    (c["sci"], "cleaned"))):
        axx = fig.add_subplot(gs[j])
        axx.imshow(np.where(c["good"], arr, np.nan)[ok].T, origin="lower",
                   aspect="auto", cmap="inferno", extent=ext,
                   vmin=vlo if j != 1 else 0, vmax=vhi)
        axx.set_xticks([])
        axx.set_ylabel(lab, rotation=0, ha="right", va="center")
        axx.set_yticks([])
    axx = fig.add_subplot(gs[3])
    axx.plot(w / (1 + zz), A["FLAM"][k] * 1e19, "k-", lw=0.7,
             label="extracted (optimal)")
    axx.plot(w / (1 + zz), A["FLAM_MODEL"][k] * 1e19, "r--", lw=0.8,
             label="photometric continuum model")
    for nme in ("Ha", "[SII]", "[OIII]", "Hb", "[OII]"):
        lr = zg.REST[nme]
        if ext[0] < lr < ext[1]:
            axx.axvline(lr, color="g", ls=":", lw=0.8)
            axx.text(lr, 0.95, nme, rotation=90, va="top", ha="right",
                     transform=axx.get_xaxis_transform(), fontsize=8,
                     color="darkgreen")
    axx.set_xlim(ext[0], ext[1])
    fl = A["FLAM"][k][ok] * 1e19
    lo_, hi_ = np.nanpercentile(fl, [0.5, 99.8])
    axx.set_ylim(lo_ - 0.2 * (hi_ - lo_), hi_ + 0.3 * (hi_ - lo_))
    axx.set_xlabel(f"rest wavelength [Å] (z = {zz:.3f} if the line is Hα)")
    axx.set_ylabel("f_λ [10⁻¹⁹ cgs]")
    axx.legend(fontsize=8)
    fig.suptitle(f"Extraction example: ID {sid} ({name})", y=0.98)
    plt.savefig(os.path.join(a.dest, "07_extraction.png"), dpi=80,
                bbox_inches="tight")
    plt.close(fig)

    # 8. rest-frame line candidates
    subprocess.run([sys.executable, "scripts/plot_line_candidates.py", "-i",
                    a.datadir, "-o", a.outdir, "-n", "4", "--dpi", "110",
                    "--out", os.path.join(a.dest, "08_line_candidates.png")],
                   check=False, capture_output=True,
                   env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))

    # 10. photo-z vs grism redshift (if `photoz` has been run)
    if os.path.exists(os.path.join(a.outdir,
                                   f"photoz_specz_{group}{lsfx}.fits")):
        subprocess.run([sys.executable, "scripts/plot_photoz_specz.py", "-o",
                        a.outdir, "--group", group, "--out",
                        os.path.join(a.dest, "10_photoz_specz.png")],
                       check=False, capture_output=True)

    # 12. one page of the line-candidate PDF report, rasterised
    tmp = os.path.join(a.outdir, "_readme_page")
    subprocess.run([sys.executable, "scripts/plot_line_candidates.py", "-i",
                    a.datadir, "-o", a.outdir, "--ids", str(a.page_id),
                    "--per-page", "1", "--landscape", "--out", tmp],
                   check=False, capture_output=True,
                   env=dict(os.environ, QT_QPA_PLATFORM="offscreen"))
    if os.path.exists(tmp + ".pdf"):
        subprocess.run(["pdftoppm", "-r", "110", "-png", "-singlefile",
                        tmp + ".pdf", os.path.join(a.dest,
                                                   "12_line_report_page")],
                       check=False, capture_output=True)
        os.remove(tmp + ".pdf")

    # 11. line-flux sensitivity (if `limits` has been run)
    if os.path.exists(os.path.join(a.outdir,
                                   f"line_limits_{group}{lsfx}.fits")):
        subprocess.run([sys.executable, "scripts/plot_line_limits.py", "-o",
                        a.outdir, "--group", group, "--out",
                        os.path.join(a.dest, "11_line_limits.png"),
                        "--dpi", "100"], check=False, capture_output=True)

    # 9. GUI screenshot (off-screen)
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    subprocess.run([sys.executable, "grism_gui.py", "-i", a.datadir, "-o",
                    a.outdir, "--start", str(sid), "--screenshot",
                    os.path.join(a.dest, "09_gui.png")], env=env,
                   check=False, capture_output=True)
    # shrink large PNGs
    try:
        from PIL import Image
        for fn in os.listdir(a.dest):
            if fn.endswith(".png"):
                im = Image.open(os.path.join(a.dest, fn))
                if im.width > 1200:
                    h = int(im.height * 1200 / im.width)
                    im = im.resize((1200, h), Image.LANCZOS)
                im = im.convert("RGB")
                if fn.startswith(("09", "12")):
                    im = im.quantize(256, method=Image.Quantize.MEDIANCUT,
                                     dither=Image.Dither.NONE)
                im.save(os.path.join(a.dest, fn))
    except ImportError:
        pass
    print("figures written to", a.dest, "(extraction example: ID", sid, ")")


if __name__ == "__main__":
    main()
