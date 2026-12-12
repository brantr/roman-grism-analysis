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
from .util import load_json, nan_ok


def star_spectra(t, g, bad, models, grid, tmpl, offsets=None,
                 max_contam=2.0, min_flux=20.0, rowbin=4, half=5,
                 bands=sv.BANDS):
    """Template-fitted, row-binned grism spectra of unsaturated stars.

    Rows are expressed as r' = y - ys - LO(xs, ys) (offset from the local
    blue edge given by the trace model)."""
    sat = tr.saturated_any(t)
    pt = np.where(tr.point_like(t, include_saturated=False)
                  & ~sat & (t["flux_" + tr.ref_band(t)] > min_flux))[0]
    c = tr.isolation(t, pt)
    pt, c = pt[c < max_contam], c[c < max_contam]
    obs = np.vstack([np.asarray(t["flux_" + b])[pt] for b in bands]).T
    err = np.vstack([np.asarray(t["fluxerr_" + b])[pt] for b in bands]).T
    ok = np.all(np.isfinite(obs) & np.isfinite(err) & (err > 0), axis=1)
    pt, c, obs, err = pt[ok], c[ok], obs[ok], err[ok]
    if offsets is None:
        rb = tr.ref_band(t)
        offsets = sv.calibrate_offsets(obs, err, grid, ref=list(bands).index(
            rb) if rb in bands else 0)
    best, scale, chi2, _ = sv.fit_photometry(obs, err, grid, offsets=offsets)
    stars = []
    ny = g.shape[0]
    for j, i in enumerate(pt):
        xs, ys = float(t["x"][i]), float(t["y"][i])
        pdx = float(tr.eval_poly(models["dx"], [xs], [ys])[0])
        lo = float(tr.eval_poly(models["lo"], [xs], [ys])[0])
        if ys + lo - 50 < 0 or ys + lo + 890 > ny:
            continue
        nx = g.shape[1]
        if not (30 < xs + pdx < nx - 30):       # trace too close to an edge
            continue
        m = tr.measure_star(g, bad, xs, ys, dx_search=(pdx - 2, pdx + 2),
                            half=half, row_pad=560)
        if m is None:
            continue
        rp = m["rows"] - lo
        n = len(rp) // rowbin * rowbin
        with nan_ok():     # bins with no good rows stay NaN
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


def scan_minimum(stars, thr, Lg, disp, length, step=4):
    """Wavelength of the zero-point scan's minimum, from a coarse scan
    (every `step`-th grid point) refined around its best point: about a
    third of the fits of the full scan (used for the jackknife, which only
    needs the minimum's position)."""
    idx = np.unique(np.r_[np.arange(0, len(Lg), step), len(Lg) - 1])
    c = np.array([sv._fit_fixed(stars, thr, Lg[i], disp, 2, 60, length)
                  for i in idx])
    i0 = int(idx[np.nanargmin(c)])
    fine = [i for i in range(max(i0 - step + 1, 0),
                             min(i0 + step, len(Lg))) if i not in idx]
    best_i, best_c = i0, float(np.nanmin(c))
    for i in fine:
        ci = sv._fit_fixed(stars, thr, Lg[i], disp, 2, 60, length)
        if ci < best_c:
            best_i, best_c = i, ci
    return float(Lg[best_i])


def run(p, name, outdir="outputs", length=None, make_plots=True):
    det = p["detector"]
    tres = load_json(os.path.join(outdir, f"trace_{name}.json"))
    models = tres["models"]
    if length is None:
        # field-centre value of the fitted trace-length model
        length = float(models["length"]["coef"][0])
    if not (np.isfinite(length) and 400 < length < 1500):
        raise ValueError(
            f"trace length {length:.1f} px is not usable: the trace step "
            f"found too few stars in this exposure "
            f"({tres.get('n_used', '?')} geometry star(s)) and had no other "
            f"exposure of the detector to borrow a model from")
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    g = rio.load(p["grism"]["path"])
    bad = g.bad | ~np.isfinite(g.data)

    thr = sv.Throughputs(det)
    tmpl = refdata.stellar_templates()
    bands = [b for b in sv.TEMPLATE_BANDS if f"flux_{b}" in t.colnames]
    notes = []
    # units: the stellar templates are fitted in DN/s. Imaging that the
    # pipeline has already flux-calibrated (MJy/sr) is converted back with
    # its conversion factor.
    import asdf
    units = {"grism": rio.data_units(p["grism"]["path"])}
    for el, d in p["direct"].items():
        units[el] = rio.data_units(d["path"])
        if units[el] == "MJy/sr" and f"flux_{el}" in t.colnames:
            with asdf.open(d["path"], lazy_load=True) as af:
                c = af.tree["roman"]["meta"]["photometry"][
                    "conversion_megajanskys"]
            if c:
                for col in (f"flux_{el}", f"fluxerr_{el}"):
                    if col in t.colnames:
                        t[col] = np.asarray(t[col], float) / float(c)
                notes.append(f"{el} imaging in MJy/sr (flux step applied): "
                             f"converted to DN/s with {float(c):.4g}")
            else:
                notes.append(f"{el} imaging in MJy/sr without a conversion "
                             "factor: its photometry cannot be compared")
    if units["grism"] != "DN/s":
        notes.append(f"grism data in {units['grism']}: the response ratio "
                     "assumes DN/s and will be off by the conversion")
    if len(bands) >= 2:
        grid = sv.synth_grid(thr, tmpl, bands)
        stars, offsets = star_spectra(t, g.data, bad, models, grid, tmpl,
                                      bands=bands)
    else:
        stars, offsets = [], np.ones(len(bands))
        notes.append(f"only {len(bands)} filter(s) usable for stellar "
                     "template fits: zero-point check and sensitivity "
                     "measurement skipped; official solution and default "
                     "throughput ratio adopted")

    # 1) consistency of L2 imaging conversions with official areas -> gain
    convs, pix_sr = {}, None
    for el, d in p["direct"].items():
        if el not in thr.area:
            continue
        with asdf.open(d["path"], lazy_load=True) as af:
            ph = af.tree["roman"]["meta"]["photometry"]
            if ph["conversion_megajanskys"] is None:
                continue
            convs[el] = float(ph["conversion_megajanskys"])
            pix_sr = float(ph["pixel_area"])
    gains = sv.implied_gain(thr, convs, pix_sr) if convs else {}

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
        if not np.isfinite(c).any():
            notes.append(f"zero-point scan ({lab}) gave no finite chi2")
            continue
        ok = Lg[(c - np.nanmin(c)) < 1.0]
        d = dict(n=len(sub), best_A=float(Lg[np.nanargmin(c)]),
                 lo_1sig_A=float(ok.min()), hi_1sig_A=float(ok.max()),
                 at_grid_edge=bool(np.nanargmin(c) in (0, len(Lg) - 1)),
                 chi2=c.tolist())
        # jackknife: robust against single bad stars (with ~10-20 stars one
        # contaminated or mis-fitted star can move the minimum)
        loo = []
        for j in range(len(sub)):
            loo.append(scan_minimum(sub[:j] + sub[j + 1:], thr, Lg,
                                    disp_mean, length))
        loo = np.array(loo)
        n = len(loo)
        d["jackknife_median_A"] = float(np.median(loo))
        d["jackknife_err_A"] = float(np.sqrt((n - 1) / n * np.sum(
            (loo - loo.mean()) ** 2)))
        d["influential_star_ids"] = [int(sub[j]["id"]) for j in range(n)
                                     if abs(loo[j] - d["best_A"]) > 100]
        d["loo_best_A"] = loo.tolist()
        scans[lab] = d
        if d["influential_star_ids"]:
            print(f"  zero-point scan '{lab}': all-star minimum "
                  f"{d['best_A']:.0f} A, but dropping star(s) "
                  f"{d['influential_star_ids']} moves it by >100 A; "
                  f"jackknife median {d['jackknife_median_A']:.0f} A")

    # 3) adopted solution: blue edge from the official per-SCA edge table
    # (confirmed by the M-dwarf features), official dispersion table
    lam_red_pred = float(np.interp(length, pix, lam))
    if len(stars) >= 3:
        sens = sv.sensitivity_ratio(stars, thr, lam_blue_tab)
    else:
        if len(bands) >= 2:
            notes.append(f"only {len(stars)} usable stars: default "
                         "throughput ratio adopted")
        wv = np.arange(9875.0, 19500.0, 250.0)
        sens = dict(wave_A=wv, ratio=np.full(len(wv), 0.95),
                    ratio_err=np.full(len(wv), np.nan),
                    n=np.zeros(len(wv), int), per_star=np.zeros((0, len(wv))))
    for n_ in notes:
        print("  NOTE:", n_)

    rmed = float(np.nanmedian(sens["ratio"][(sens["wave_A"] > 12000)
                                            & (sens["wave_A"] < 18000)]))
    # is there light where the stars' traces should be? total S/N of each
    # star's extracted trace (high S/N with a tiny ratio: units or
    # photometry; no signal: the trace positions are off)
    snr = []
    for s_ in stars:
        f_, e_ = np.asarray(s_["flux"], float), np.asarray(s_["ferr"], float)
        ok_ = np.isfinite(f_) & np.isfinite(e_) & (e_ > 0)
        if ok_.sum() > 10:
            snr.append(np.sum(f_[ok_]) / np.sqrt(np.sum(e_[ok_] ** 2)))
    star_snr = float(np.median(snr)) if snr else np.nan
    if np.isfinite(rmed) and not 0.7 < rmed < 1.3:
        if np.isfinite(star_snr) and star_snr < 10 and rmed < 0.7:
            notes.append(
                f"the stars' extracted traces have little signal (median "
                f"total S/N {star_snr:.1f}): the trace positions are "
                f"probably off (check the trace step for this exposure: "
                f"geometry source, tracestars_{name}.fits)")
        elif np.isfinite(star_snr):
            notes.append(
                f"the stars' traces are detected (median total S/N "
                f"{star_snr:.0f}) but their flux disagrees with the "
                f"prediction from their direct-image photometry: units of "
                f"the imaging or grism data, or the photometry")
        notes.append(
            f"measured/official response {rmed:.2f} is far from 1: likely "
            f"a units or gain mismatch rather than the throughput (data "
            f"units {units}; gain assumed {thr.gain:.2f} e/DN, implied by "
            f"the imaging conversions "
            + (", ".join(f"{k} {v:.2f}" for k, v in gains.items())
               if gains else "n/a")
            + "), or a wavelength solution off by many pixels")
    res = dict(
        calib_version=CALIB_VERSION, grism=os.path.basename(
            p["grism"]["path"]),
        n_stars=len(stars),
        star_teff=[s["teff"] for s in stars],
        bands_used=bands,
        notes=notes,
        band_offsets=dict(zip(bands, map(float, offsets))),
        implied_gain_e_per_DN=gains,
        trace_length_px=length,
        zero_point_scans={k: {kk: vv for kk, vv in v.items()
                              if kk not in ("chi2",)}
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
        data_units=units,
        star_trace_snr_median=star_snr,
        median_throughput_ratio_1p2_1p8um=float(np.nanmedian(
            sens["ratio"][(sens["wave_A"] > 12000)
                          & (sens["wave_A"] < 18000)])),
        sensitivity_measured=bool(len(stars) >= 3),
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
    # 0-2 normally; follow the data when the ratio is far from 1
    r_ = np.asarray(sens["ratio"], float)
    r_ = r_[np.isfinite(r_)]
    rm = float(np.median(r_)) if r_.size else 1.0
    if 0.5 < rm < 1.5 or not r_.size:
        a.set_ylim(0, 2)
    else:
        lo_, hi_ = np.percentile(r_, [5, 95])
        a.set_ylim(min(0, lo_ * 1.2), max(hi_ * 1.3, 1.1 * rm))
        a.text(0.02, 0.97, f"median ratio {rm:.3g}: far from 1 (see the "
               "notes in calib json / the Calibration tab)",
               transform=a.transAxes, va="top", fontsize=8, color="r")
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
    plt.savefig(path, dpi=110)
    plt.close(fig)
