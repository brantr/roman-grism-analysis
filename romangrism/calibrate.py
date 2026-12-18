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
                 bands=sv.BANDS, geo=None):
    """Template-fitted, row-binned grism spectra of unsaturated stars.

    Rows are expressed as r' = y - ys - LO(xs, ys) (offset from the local
    blue edge given by the trace model, or by `geo`, the official optical
    model's per-source geometry)."""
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
        if geo is not None:
            pdx, lo = float(geo.dx[i]), float(geo.lo[i])
        else:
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
            i=int(i), id=int(t["id"][i]), x=xs, y=ys, contam=float(c[j]),
            rprime=rp[:n].reshape(-1, rowbin).mean(1), flux=f, ferr=fe,
            wave_A=tmpl["wave_A"].astype(float),
            flam=scale[j] * tmpl["flam"][best[j]].astype(float),
            teff=float(tmpl["teff"][best[j]]),
            logg=float(tmpl["logg"][best[j]]),
            logz=float(tmpl["logz"][best[j]]),
            phot_chi2=float(chi2[j])))
    return stars, offsets


# ------------------------------------------- official optical model (#14)
FIT_LAM_A = (10400.0, 18800.0)   # rows used for the row-shift fit
SHIFT_GRID = np.arange(-8.0, 8.01, 0.5)
EPS_GRID = np.arange(-0.012, 0.0121, 0.003)
MAX_DY = 2.0          # rows: warn when the official map needs more
# The row shift preferred by the stars' spectral shapes is reported but not
# applied: on the WFI01 test exposures it depends on the wavelength range
# fitted (+7 rows from 1.04-1.35 um, -2 from 1.25-1.88 um), i.e. it follows
# the templates / response shape rather than the wavelength zero point,
# while galaxies with two emission lines agree with the official map to a
# few A (issue #14).
ADOPT_STAR_SHIFT = False
MAX_EPS = 0.005


def _predict(s, geo, resp, dy=0.0, eps=0.0):
    """(lambda, DN/s per row) for star s with the official geometry
    shifted by dy rows along the dispersion and its dispersion scaled by
    (1 + eps) about the blue reference."""
    i = s["i"]
    rp = s["rprime"] - dy
    lam0 = geo.lam(i, rp)
    lam = geo.lam_blue + (lam0 - geo.lam_blue) * (1.0 + eps)
    D = geo.disp(i, rp) * (1.0 + eps)
    f = np.interp(lam, s["wave_A"], s["flam"], left=0, right=0)
    return lam, f * resp(lam) * D


def shift_chi2(stars, geo, resp, dy, eps=0.0, nk=2):
    """chi2 of the stars' binned traces against their template predictions
    with a free scale per star and a smooth multiplicative k(lambda)
    (nk terms), for a row shift dy (and dispersion scale eps)."""
    from scipy.optimize import least_squares
    pre = []
    for s in stars:
        lam, pred = _predict(s, geo, resp, dy, eps)
        m = ((lam > FIT_LAM_A[0]) & (lam < FIT_LAM_A[1])
             & np.isfinite(s["flux"]) & (s["ferr"] > 0) & (pred > 0))
        x = (lam[m] - 14500.0) / 5000.0
        pre.append((pred[m], x, s["flux"][m], s["ferr"][m]))
    ns = len(stars)

    def resid(p):
        kc, sc = p[:nk], np.exp(p[nk:])
        out = []
        for (pr, x, f, e), a in zip(pre, sc):
            k = 1.0 + sum(c * x ** (j + 1) for j, c in enumerate(kc))
            out.append((f - a * pr * k) / e)
        return np.concatenate(out)
    r = least_squares(resid, np.zeros(nk + ns), loss="soft_l1", f_scale=3.0)
    return float(np.sum(r.fun ** 2)), int(len(r.fun) - nk - ns)


def shift_scan(stars, geo, resp, grid=SHIFT_GRID, eps=0.0):
    """chi2 over row shifts, rescaled to chi2/dof = 1 at the minimum, and
    the minimum refined with a parabola."""
    c = np.array([shift_chi2(stars, geo, resp, d, eps)[0] for d in grid])
    _, dof = shift_chi2(stars, geo, resp, grid[np.argmin(c)], eps)
    c = c / (c.min() / max(dof, 1))
    j = int(np.argmin(c))
    best = float(grid[j])
    if 0 < j < len(grid) - 1:
        y0, y1, y2 = c[j - 1:j + 2]
        den = y0 - 2 * y1 + y2
        if den > 0:
            best += 0.5 * (y0 - y2) / den * (grid[1] - grid[0])
    ok = grid[(c - c.min()) < 1.0]
    return dict(best_rows=best, lo_1sig_rows=float(ok.min()),
                hi_1sig_rows=float(ok.max()),
                at_grid_edge=bool(j in (0, len(grid) - 1)),
                chi2=c.tolist())


def official_calibration(stars, geo, resp, notes, verbose=True):
    """Row-shift (dy) correction of the official wavelength map from the
    stars' spectral shapes, by star type, with a jackknife; and a check of
    the dispersion scale (eps). Returns (scans, correction)."""
    groups = {"all": stars,
              "M (<3600K)": [s for s in stars if s["teff"] < 3600],
              "K/G (>=4000K)": [s for s in stars if s["teff"] >= 4000]}
    scans = {}
    coarse = np.arange(-8.0, 8.01, 1.0)
    for lab, sub in groups.items():
        if len(sub) < 5:
            continue
        d = shift_scan(sub, geo, resp)
        d["n"] = len(sub)
        loo = []
        for j in range(len(sub)):
            rest = sub[:j] + sub[j + 1:]
            c = [shift_chi2(rest, geo, resp, x)[0] for x in coarse]
            j0 = int(np.argmin(c))
            fine = np.arange(coarse[j0] - 0.75, coarse[j0] + 0.76, 0.25)
            cf = [shift_chi2(rest, geo, resp, x)[0] for x in fine]
            loo.append(float(fine[int(np.argmin(cf))]))
        loo = np.array(loo)
        n = len(loo)
        d["jackknife_median_rows"] = float(np.median(loo))
        d["jackknife_err_rows"] = float(np.sqrt((n - 1) / n * np.sum(
            (loo - loo.mean()) ** 2)))
        d["influential_star_ids"] = [int(sub[j]["id"]) for j in range(n)
                                     if abs(loo[j] - d["best_rows"]) > 2]
        scans[lab] = d
    corr = dict(dy=0.0, eps=0.0, source="none")
    a = scans.get("all")
    if a is not None:
        err = max(a["jackknife_err_rows"],
                  0.5 * (a["hi_1sig_rows"] - a["lo_1sig_rows"]))
        corr["dy_measured"] = a["best_rows"]
        corr["dy_err"] = err
        if ADOPT_STAR_SHIFT and not a["at_grid_edge"] and err < 1.5:
            corr["dy"] = a["best_rows"]
            corr["source"] = f"{a['n']} stars' spectral shapes"
        else:
            corr["source"] = ("none: the stars' spectral shapes are a "
                              "check only (see ADOPT_STAR_SHIFT)")
        # dispersion-scale check at the adopted shift (not applied)
        ce = np.array([shift_chi2(stars, geo, resp, corr["dy"], e)[0]
                       for e in EPS_GRID])
        _, dof = shift_chi2(stars, geo, resp, corr["dy"],
                            float(EPS_GRID[np.argmin(ce)]))
        ce = ce / (ce.min() / max(dof, 1))
        ok = EPS_GRID[(ce - ce.min()) < 1.0]
        corr["eps_check"] = dict(best=float(EPS_GRID[np.argmin(ce)]),
                                 lo_1sig=float(ok.min()),
                                 hi_1sig=float(ok.max()),
                                 note="dispersion scale preferred by the "
                                      "stars at the adopted shift; not "
                                      "applied")
        if abs(corr["dy"]) > MAX_DY:
            notes.append(f"the official wavelength map needs a "
                         f"{corr['dy']:+.1f}-row shift (more than "
                         f"{MAX_DY:.0f}): check the pointing / model")
    else:
        notes.append(f"only {len(stars)} usable stars: the official "
                     "wavelength map is used without a row-shift "
                     "correction")
    if verbose:
        for lab, d in scans.items():
            print(f"  official map, {lab}: row shift {d['best_rows']:+.2f} "
                  f"(1 sigma {d['lo_1sig_rows']:+.1f} .. "
                  f"{d['hi_1sig_rows']:+.1f}; jackknife "
                  f"{d['jackknife_median_rows']:+.2f} +- "
                  f"{d['jackknife_err_rows']:.2f}) from {d['n']} stars")
    return scans, corr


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
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    from .geometry import Geometry
    geo = Geometry(t, models=models, corr={"dx": tres.get(
        "optmodel", {}).get("correction", {}).get("dx", 0.0)})
    official = geo.official
    if not official and not (np.isfinite(length) and 400 < length < 1500):
        raise ValueError(
            f"trace length {length:.1f} px is not usable: the trace step "
            f"found too few stars in this exposure "
            f"({tres.get('n_used', '?')} geometry star(s)) and had no other "
            f"exposure of the detector to borrow a model from")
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
                                      bands=bands,
                                      geo=geo if official else None)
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

    lam_blue_tab, lam_red_tab = [10.0 * v for v in
                                 refdata.GRISM_EDGES_NM[det]]
    resp = sv.response_function(det, thr, official=official)
    if official:
        return _run_official(p, name, outdir, t, thr, tmpl, bands, notes,
                             offsets, gains, units, stars, geo, resp, tres,
                             lam_blue_tab, lam_red_tab, make_plots)
    # 2) zero-point scans at the official mean dispersion, by star type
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


def _run_official(p, name, outdir, t, thr, tmpl, bands, notes, offsets,
                  gains, units, stars, geo, resp, tres, lam_blue_tab,
                  lam_red_tab, make_plots):
    """calibrate with the official in-flight optical model and absolute
    flux calibration (issue #14): the stars measure only small corrections
    (row shift dy, a dispersion-scale check) and the throughput ratio to
    the in-flight sensitivity."""
    from . import optmodel
    scans, corr = official_calibration(stars, geo, resp, notes)
    if len(stars) >= 3:
        sens = sv.sensitivity_ratio(
            stars, thr, lam_blue_tab,
            predict=lambda s: _predict(s, geo, resp, corr["dy"]))
    else:
        wv = np.arange(9875.0, 19500.0, 250.0)
        sens = dict(wave_A=wv, ratio=np.full(len(wv), 1.0),
                    ratio_err=np.full(len(wv), np.nan),
                    n=np.zeros(len(wv), int), per_star=np.zeros((0, len(wv))))
    for n_ in notes:
        print("  NOTE:", n_)
    rsel = (sens["wave_A"] > 12000) & (sens["wave_A"] < 18000)
    rmed = float(np.nanmedian(sens["ratio"][rsel]))
    snr = []
    for s_ in stars:
        f_, e_ = np.asarray(s_["flux"], float), np.asarray(s_["ferr"], float)
        ok_ = np.isfinite(f_) & np.isfinite(e_) & (e_ > 0)
        if ok_.sum() > 10:
            snr.append(np.sum(f_[ok_]) / np.sqrt(np.sum(e_[ok_] ** 2)))
    star_snr = float(np.median(snr)) if snr else np.nan
    if np.isfinite(rmed) and not 0.7 < rmed < 1.3:
        notes.append(f"measured / in-flight response {rmed:.2f} is far from "
                     f"1: units of the imaging or grism data ({units}), "
                     "the photometry, or the trace positions")
    # wavelength range: model wavelengths at the median trace ends
    i_ok = np.where(geo.valid)[0]
    om = tres.get("optmodel", {})
    ec = om.get("edges_check", {})
    res = dict(
        calib_version=CALIB_VERSION, grism=os.path.basename(
            p["grism"]["path"]),
        n_stars=len(stars),
        star_teff=[s["teff"] for s in stars],
        bands_used=bands,
        notes=notes,
        band_offsets=dict(zip(bands, map(float, offsets))),
        implied_gain_e_per_DN=gains,
        trace_length_px=float(np.nanmedian(
            [geo.rp_of_lam(i, lam_red_tab) for i in i_ok[::25]])),
        zero_point_scans={k: {kk: vv for kk, vv in v.items()
                              if kk not in ("chi2",)}
                          for k, v in scans.items()},
        adopted=dict(
            lam_blue_edge_A=geo.lam_blue,
            lam_red_edge_table_A=lam_red_tab,
            lam_red_edge_measured_A=ec.get("lam_at_measured_red_edge_A"),
            # where the line search stops (kept under the legacy key): the
            # stars' measured red edge in the official map, else the table
            lam_red_edge_predicted_A=float(ec.get(
                "lam_at_measured_red_edge_A", lam_red_tab)),
            lam_blue_edge_measured_A=ec.get("lam_at_measured_blue_edge_A"),
            wavelength_model="official",
            optical_model=optmodel.version(),
            optmodel_correction=dict(dy=float(corr["dy"]), eps=0.0),
            optmodel_correction_detail=corr,
            dispersion="per source, from the official optical model",
            mean_dispersion_A_per_px=float(np.nanmedian(geo.disp_grid(
                np.array([420.0]))[i_ok])),
            mapping="per source: lambda(r') from the official optical "
                    "model (sources_*.fits om_lam), r' = y - ys - om_lo - "
                    "dy; trace centre x = xs + om_x(r') + dx",
            sensitivity=f"in-flight absolute flux calibration "
                        f"{optmodel.ABSFLUX} (pre-flight effective area, "
                        "rescaled, beyond 1003-1907 nm)",
            throughput_ratio=(rmed if len(stars) >= 3 and np.isfinite(rmed)
                              and 0.7 < rmed < 1.3 else 1.0),
            throughput_ratio_note=(
                "scale of the forward model's photometry-predicted spectra "
                "(stars, 1.2-1.8 um: measured / in-flight); the flux "
                "calibration (FLAM) uses the in-flight response alone")),
        data_units=units,
        star_trace_snr_median=star_snr,
        median_throughput_ratio_1p2_1p8um=rmed,
        sensitivity_measured=bool(len(stars) >= 3),
    )
    with open(os.path.join(outdir, f"calib_{name}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    w = sens["wave_A"]
    Aoff = np.interp(w, thr.wave_A, thr.area["Grism_1stOrder"])
    cols = fits.ColDefs([
        fits.Column("WAVELENGTH", "D", unit="Angstrom", array=w),
        fits.Column("AEFF_OFFICIAL", "D", unit="cm2", array=Aoff),
        fits.Column("RATIO", "D", array=sens["ratio"]),
        fits.Column("RATIO_ERR", "D", array=sens["ratio_err"]),
        fits.Column("NSTAR", "J", array=sens["n"]),
        fits.Column("RESPONSE_OFFICIAL", "D",
                    unit="DN/s per (erg/s/cm2/A) per A", array=resp(w)),
    ])
    hdu = fits.BinTableHDU.from_columns(cols, name="SENSITIVITY")
    hdu.header["CALVER"] = CALIB_VERSION
    hdu.header["LAMBLUE"] = (geo.lam_blue, "blue reference wavelength [A]")
    hdu.header["RESPONSE"] = ("in-flight", optmodel.ABSFLUX)
    hdu.header["OPTMODEL"] = optmodel.CONFIG
    hdu.writeto(os.path.join(outdir, f"sensitivity_{name}.fits"),
                overwrite=True)
    if make_plots:
        _plot_official(stars, scans, sens, geo, resp, corr, res,
                       os.path.join(outdir, f"calib_{name}.png"))
    return res


def _plot_official(stars, scans, sens, geo, resp, corr, res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
    a = ax[0]
    for lab, s in scans.items():
        c = np.asarray(s["chi2"])
        a.plot(SHIFT_GRID, c - c.min(), label=f"{lab} (n={s['n']})")
    a.axvline(0, color="k", ls="--", label="official model")
    a.axvline(corr["dy"], color="r", ls=":", label="adopted")
    a.set_ylim(0, 30)
    a.set_xlabel("row shift of the official wavelength map [rows]")
    a.set_ylabel("delta chi2 (rescaled)")
    a.legend(fontsize=8)
    a.set_title("wavelength zero point from stellar SED features")
    a = ax[1]
    for k in range(sens["per_star"].shape[0]):
        a.plot(sens["wave_A"] / 1e4, sens["per_star"][k], color="0.7",
               lw=0.5)
    a.errorbar(sens["wave_A"] / 1e4, sens["ratio"], sens["ratio_err"],
               fmt="k.-")
    a.axhline(1, color="r", lw=0.7)
    a.set_ylim(0, 2)
    a.set_xlabel("wavelength [um]")
    a.set_title("measured / in-flight grism response")
    a = ax[2]
    ms = sorted([s for s in stars if s["teff"] < 3600],
                key=lambda s: -np.nanmedian(s["flux"]))
    if ms:
        s = ms[0]
        lam, pred = _predict(s, geo, resp, corr["dy"])
        a.plot(lam / 1e4, s["flux"], "k-", lw=0.8, label="grism (4-row bins)")
        a.plot(lam / 1e4, pred, "b-", label="template x in-flight response")
        a.set_title(f"star {s['id']}  Teff {s['teff']:.0f} K  "
                    f"logZ {s['logz']:.1f}")
        a.set_xlabel("wavelength [um]")
        a.set_ylabel("DN/s per row")
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=110)
    plt.close(fig)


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
