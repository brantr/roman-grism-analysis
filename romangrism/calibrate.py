"""Wavelength zero-point check and grism sensitivity calibration from stars
with multiband direct-image photometry (driver for grism_extract.py
`calibrate`)."""
import json
import os

import numpy as np
from astropy.io import fits
from astropy.table import Table

from . import CALIB_VERSION
from . import io as rio
from . import refdata
from . import sensitivity as sv
from . import trace as tr


def star_spectra(t, g, bad, models, grid, tmpl, offsets=None,
                 max_contam=2.0, min_flux=20.0, rowbin=4, half=5):
    """Template-fitted, row-binned grism spectra of unsaturated stars.

    Rows are expressed as r' = y - ys - LO(xs, ys) (offset from the local
    blue edge given by the trace model)."""
    sat = tr.saturated_any(t)
    pt = np.where((t["concentration"] > 0.84) & (t["concentration"] < 0.91)
                  & ~sat & (t["flux_F106"] > min_flux))[0]
    c = tr.isolation(t, pt)
    pt, c = pt[c < max_contam], c[c < max_contam]
    obs = np.vstack([np.asarray(t["flux_" + b])[pt] for b in sv.BANDS]).T
    err = np.vstack([np.asarray(t["fluxerr_" + b])[pt] for b in sv.BANDS]).T
    if offsets is None:
        offsets = sv.calibrate_offsets(obs, err, grid)
    best, scale, chi2, _ = sv.fit_photometry(obs, err, grid, offsets=offsets)
    stars = []
    ny = g.shape[0]
    for j, i in enumerate(pt):
        xs, ys = float(t["x"][i]), float(t["y"][i])
        pdx = float(tr.eval_poly(models["dx"], [xs], [ys])[0])
        lo = float(tr.eval_poly(models["lo"], [xs], [ys])[0])
        if ys + lo - 50 < 0 or ys + lo + 890 > ny:
            continue
        m = tr.measure_star(g, bad, xs, ys, dx_search=(pdx - 2, pdx + 2),
                            half=half, row_pad=560)
        if m is None:
            continue
        rp = m["rows"] - lo
        n = len(rp) // rowbin * rowbin
        with np.errstate(invalid="ignore"):
            f = np.nanmean(m["flux"][:n].reshape(-1, rowbin), 1)
        fe = np.sqrt(np.nansum(m["ferr"][:n].reshape(-1, rowbin) ** 2,
                               1)) / rowbin
        stars.append(dict(
            id=int(t["id"][i]), x=xs, y=ys, contam=float(c[j]),
            rprime=rp[:n].reshape(-1, rowbin).mean(1), flux=f, ferr=fe,
            wave_A=tmpl["wave_A"].astype(float),
            flam=scale[j] * tmpl["flam"][best[j]].astype(float),
            teff=float(tmpl["teff"][best[j]]),
            logg=float(tmpl["logg"][best[j]]),
            logz=float(tmpl["logz"][best[j]]),
            phot_chi2=float(chi2[j])))
    return stars, offsets


def run(p, name, outdir="outputs", length=None, make_plots=True):
    det = p["detector"]
    tres = json.load(open(os.path.join(outdir, f"trace_{name}.json")))
    models = tres["models"]
    if length is None:
        # field-centre value of the fitted trace-length model
        length = float(models["length"]["coef"][0])
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    g = rio.load(p["grism"]["path"])
    bad = g.bad | ~np.isfinite(g.data)

    thr = sv.Throughputs(det)
    tmpl = refdata.stellar_templates()
    grid = sv.synth_grid(thr, tmpl)
    stars, offsets = star_spectra(t, g.data, bad, models, grid, tmpl)

    # 1) consistency of L2 imaging conversions with official areas -> gain
    convs = {}
    for el in sv.BANDS:
        path = p["direct"][el]["path"]
        import asdf
        with asdf.open(path, lazy_load=True) as af:
            ph = af.tree["roman"]["meta"]["photometry"]
            convs[el] = float(ph["conversion_megajanskys"])
            pix_sr = float(ph["pixel_area"])
    gains = sv.implied_gain(thr, convs, pix_sr)

    # 2) zero-point scans at the official mean dispersion, by star type
    lam_blue_tab, lam_red_tab = [10.0 * v for v in
                                 refdata.GRISM_EDGES_NM[det]]
    pix, lam = sv.official_wavelength_map(lam_blue_tab)
    disp_mean = (np.interp(length, pix, lam) - lam_blue_tab) / length
    Lg = np.arange(9500.0, 10501.0, 25.0)
    groups = {"all": stars,
              "M (<3600K)": [s for s in stars if s["teff"] < 3600],
              "K/G (>=4000K)": [s for s in stars if s["teff"] >= 4000]}
    scans = {}
    for lab, sub in groups.items():
        if len(sub) < 5:
            continue
        c = sv.zero_point_scan(sub, thr, Lg, disp_mean, length=length)
        ok = Lg[(c - c.min()) < 1.0]
        scans[lab] = dict(n=len(sub), best_A=float(Lg[np.argmin(c)]),
                          lo_1sig_A=float(ok.min()), hi_1sig_A=float(ok.max()),
                          at_grid_edge=bool(np.argmin(c) in (0, len(Lg) - 1)),
                          chi2=c.tolist())

    # 3) adopted solution: blue edge from the official per-SCA edge table
    # (confirmed by the M-dwarf features), official dispersion table
    lam_red_pred = float(np.interp(length, pix, lam))
    sens = sv.sensitivity_ratio(stars, thr, lam_blue_tab)

    res = dict(
        calib_version=CALIB_VERSION, grism=os.path.basename(
            p["grism"]["path"]),
        n_stars=len(stars),
        star_teff=[s["teff"] for s in stars],
        band_offsets=dict(zip(sv.BANDS, map(float, offsets))),
        implied_gain_e_per_DN=gains,
        trace_length_px=length,
        zero_point_scans={k: {kk: vv for kk, vv in v.items() if kk != "chi2"}
                          for k, v in scans.items()},
        adopted=dict(
            lam_blue_edge_A=lam_blue_tab,
            dispersion="official field-centre table (1.08-1.09 nm/pix)",
            mean_dispersion_A_per_px=float(disp_mean),
            lam_red_edge_predicted_A=lam_red_pred,
            lam_red_edge_table_A=lam_red_tab,
            mapping="lambda(r') from integrating the official dispersion "
                    "from the blue edge; r' = y - ys - LO(xs, ys)",
            sensitivity="official Grism_1stOrder effective area x ratio "
                        "(see sensitivity_*.fits); gain 1.72 e/DN"),
        median_throughput_ratio_1p2_1p8um=float(np.nanmedian(
            sens["ratio"][(sens["wave_A"] > 12000)
                          & (sens["wave_A"] < 18000)])),
    )
    with open(os.path.join(outdir, f"calib_{name}.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    # sensitivity table: official curve, measured ratio, adopted response
    w = sens["wave_A"]
    Aoff = np.interp(w, thr.wave_A, thr.area["Grism_1stOrder"])
    resp = Aoff * w / (sv.H_CGS * sv.C_ANG) / thr.gain   # DN/s per flam/A
    cols = fits.ColDefs([
        fits.Column("WAVELENGTH", "D", unit="Angstrom", array=w),
        fits.Column("AEFF_OFFICIAL", "D", unit="cm2", array=Aoff),
        fits.Column("RATIO", "D", array=sens["ratio"]),
        fits.Column("RATIO_ERR", "D", array=sens["ratio_err"]),
        fits.Column("NSTAR", "J", array=sens["n"]),
        fits.Column("RESPONSE_OFFICIAL", "D",
                    unit="DN/s per (erg/s/cm2/A) per A", array=resp),
    ])
    hdu = fits.BinTableHDU.from_columns(cols, name="SENSITIVITY")
    hdu.header["CALVER"] = CALIB_VERSION
    hdu.header["LAMBLUE"] = (lam_blue_tab, "adopted blue edge [A]")
    hdu.header["GAIN"] = (thr.gain, "e/DN")
    hdu.writeto(os.path.join(outdir, f"sensitivity_{name}.fits"),
                overwrite=True)
    if make_plots:
        _plot(stars, scans, Lg, sens, thr, lam_blue_tab, res,
              os.path.join(outdir, f"calib_{name}.png"))
    return res


def _plot(stars, scans, Lg, sens, thr, lam_blue, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
    a = ax[0]
    for lab, s in scans.items():
        c = np.asarray(s["chi2"])
        a.plot(Lg, c - c.min(), label=f"{lab} (n={s['n']})")
    a.axvline(lam_blue, color="k", ls="--", label="official edge table")
    a.set_ylim(0, 30)
    a.set_xlabel("blue-edge wavelength [A]")
    a.set_ylabel("delta chi2 (rescaled)")
    a.legend(fontsize=8)
    a.set_title("zero point from stellar SED features")
    a = ax[1]
    for k in range(sens["per_star"].shape[0]):
        a.plot(sens["wave_A"] / 1e4, sens["per_star"][k], color="0.7",
               lw=0.5)
    a.errorbar(sens["wave_A"] / 1e4, sens["ratio"], sens["ratio_err"],
               fmt="k.-")
    a.axhline(1, color="r", lw=0.7)
    a.set_ylim(0, 2)
    a.set_xlabel("wavelength [um]")
    a.set_title("measured / official grism response")
    # one example M dwarf with the model
    a = ax[2]
    ms = sorted([s for s in stars if s["teff"] < 3600],
                key=lambda s: -np.nanmedian(s["flux"]))
    if ms:
        s = ms[0]
        lam = sv.lambda_of_rprime(s["rprime"], lam_blue)
        D = sv.dlam_drow(s["rprime"], lam_blue)
        f = np.interp(lam, s["wave_A"], s["flam"], left=0, right=0)
        A = np.interp(lam, thr.wave_A, thr.area["Grism_1stOrder"], left=0,
                      right=0)
        pred = f * A * lam / (sv.H_CGS * sv.C_ANG) * D / thr.gain
        rat = np.interp(lam, sens["wave_A"], sens["ratio"])
        a.plot(lam / 1e4, s["flux"], "k-", lw=0.8, label="grism (4-row bins)")
        a.plot(lam / 1e4, pred, "b-", label="template x official")
        a.plot(lam / 1e4, pred * rat, "r-", label="x measured ratio")
        a.set_title(f"star {s['id']}  Teff {s['teff']:.0f} K  "
                    f"logZ {s['logz']:.1f}")
        a.set_xlabel("wavelength [um]")
        a.set_ylabel("DN/s per row")
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=60)
    plt.close(fig)
