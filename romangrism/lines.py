"""Emission-line candidate search on extracted 1D spectra.

Continuum: running median of the spectrum (default 41 rows, ~450 A).
Lines: Gaussian matched filter on (flux - continuum) with a width set by
the source's extent along the dispersion direction (an extended source's
line is as wide as its image along y), S/N from the per-row errors.
Candidates found in two exposures at the same wavelength are kept as
confirmed; candidates at the position of another source's zeroth order
are flagged.
"""
import numpy as np
from scipy.ndimage import median_filter

# vacuum rest wavelengths (Angstrom)
LINES = {
    "Lya": 1215.67, "[OII]": 3728.5, "Hb": 4862.7, "[OIII]4959": 4960.3,
    "[OIII]": 5008.2, "Ha": 6564.6, "[SII]": 6725.0, "[SIII]9069": 9071.1,
    "[SIII]9531": 9533.2, "HeI10830": 10833.3, "Pab": 12821.6,
}
# line pairs commonly seen together, (stronger first)
PAIRS = [("Ha", "[OIII]"), ("[OIII]", "Hb"), ("[OIII]", "[OII]"),
         ("Ha", "[SII]"), ("Ha", "Hb"), ("[SIII]9531", "Ha"),
         ("[SIII]9069", "Ha"), ("Ha", "[OII]")]


def continuum(flux, width=41):
    f = np.where(np.isfinite(flux), flux, np.nan)
    ok = np.isfinite(f)
    if ok.sum() < width:
        return np.full_like(f, np.nan)
    fi = np.interp(np.arange(len(f)), np.where(ok)[0], f[ok])
    c = median_filter(fi, size=width, mode="nearest")
    c[~ok] = np.nan
    return c


def matched_filter(flux, err, cont, sigma_rows):
    """Returns line flux estimate (sum over profile) and S/N per row."""
    r = flux - cont
    w = 1.0 / np.where(np.isfinite(err) & (err > 0), err, np.inf) ** 2
    r = np.where(np.isfinite(r), r, 0.0)
    h = int(np.ceil(3 * sigma_rows))
    x = np.arange(-h, h + 1)
    k = np.exp(-0.5 * (x / sigma_rows) ** 2)
    k /= k.sum()
    num = np.convolve(r * w, k[::-1], mode="same")
    den = np.convolve(w, (k ** 2)[::-1], mode="same")
    amp = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
    snr = np.where(den > 0, num / np.sqrt(np.maximum(den, 1e-30)), np.nan)
    return amp, snr


def find_lines(wave, flux, err, sigma_rows=1.5, nsig=5.0, edge_A=150.0,
               lam_range=(10000.0, 19300.0), min_sep_rows=6,
               side=None, side_err=None, broad_factor=4.0):
    """Line candidates. If sideband spectra are given, each candidate also
    gets the sideband S/N at its position (`side_snr`) and the ratio of
    sideband to line amplitude; `broad` marks features more significant
    with a kernel `broad_factor` x wider (not line-like)."""
    cont = continuum(flux)
    amp, snr = matched_filter(flux, err, cont, sigma_rows)
    _, snr_b = matched_filter(flux, err, cont, broad_factor * sigma_rows)
    if side is not None:
        cs = continuum(side)
        samp, ssnr = matched_filter(side, side_err, cs, sigma_rows)
    ok = (np.isfinite(snr) & np.isfinite(wave)
          & (wave > lam_range[0] + edge_A) & (wave < lam_range[1] - edge_A))
    s = np.where(ok, snr, -np.inf)
    out = []
    for j in np.argsort(-s):
        if s[j] < nsig:
            break
        if any(abs(j - o["row"]) < min_sep_rows for o in out):
            continue
        # sub-row centroid from the S/N peak
        if 0 < j < len(s) - 1 and np.isfinite(s[j - 1]) and np.isfinite(
                s[j + 1]):
            d = s[j - 1] - 2 * s[j] + s[j + 1]
            dj = 0.5 * (s[j - 1] - s[j + 1]) / d if d != 0 else 0.0
        else:
            dj = 0.0
        lam = float(np.interp(j + dj, np.arange(len(wave)), wave))
        d = dict(row=int(j), wave=lam, snr=float(s[j]), amp=float(amp[j]),
                 cont=float(cont[j]), snr_broad=float(snr_b[j]),
                 broad=bool(snr_b[j] > s[j]))
        if side is not None:
            d["side_snr"] = float(ssnr[j]) if np.isfinite(ssnr[j]) else 0.0
            d["side_ratio"] = (float(samp[j] / amp[j])
                               if np.isfinite(samp[j]) and amp[j] > 0
                               else 0.0)
        out.append(d)
    return out


def source_sigma_rows(t, i, floor=1.3):
    """Line width along the dispersion ~ the source's rms extent in y."""
    h = float(t["bbox_ymax"][i] - t["bbox_ymin"][i] + 1)
    fw = float(t["fwhm"][i]) if np.isfinite(t["fwhm"][i]) else 2.0
    return max(floor, min(0.5 * fw / 1.18, h / 4.0))


def pair_redshifts(waves, tol=0.004):
    """For a list of observed line wavelengths, all pair identifications
    from PAIRS whose wavelength ratio matches within `tol` (fractional).
    Returns list of (z, line1, line2, w1, w2, ratio_obs/ratio_rest - 1)."""
    out = []
    for a in range(len(waves)):
        for b in range(len(waves)):
            if a == b:
                continue
            for l1, l2 in PAIRS:
                r_rest = LINES[l1] / LINES[l2]
                r_obs = waves[a] / waves[b]
                d = r_obs / r_rest - 1
                if abs(d) < tol:
                    z = 0.5 * (waves[a] / LINES[l1] + waves[b] / LINES[l2]) - 1
                    out.append((z, l1, l2, waves[a], waves[b], d))
    return out


def structure_map(resid, err, bad, box=31):
    """Local robust residual scatter relative to the expected noise, from
    the forward-model residual. Values >> 1 mark unmodelled structure
    (dispersed diffraction spikes, halos, bright-source residuals)."""
    from scipy.ndimage import median_filter, uniform_filter
    z = np.where(bad | ~np.isfinite(resid) | ~np.isfinite(err) | (err <= 0),
                 0.0, resid / np.where(err > 0, err, 1.0))
    a = np.abs(z)
    # median of |z| (robust) at reduced resolution, then expand
    s = 4
    small = median_filter(a[::s, ::s], size=max(box // s, 3))
    from scipy.ndimage import zoom
    big = zoom(small, s, order=1)[:resid.shape[0], :resid.shape[1]]
    _ = uniform_filter
    return big / 0.6745          # ~1 for pure Gaussian noise


def trace_xy(t, i, models, rprime, xshift=0.0):
    """Detector (x, y) of row offset(s) r' on source i's trace."""
    from .trace import eval_poly
    xs, ys = float(t["x"][i]), float(t["y"][i])
    lo = float(eval_poly(models["lo"], [xs], [ys])[0])
    dx = float(eval_poly(models["dx"], [xs], [ys])[0])
    tl = float(eval_poly(models["tilt"], [xs], [ys])[0])
    y = ys + lo + np.asarray(rprime)
    x = xs + dx + xshift + tl * (y - ys)
    return x, y


# ---------------------------------------------------------------- driver
def search_exposure(p, name, outdir="outputs", nsig=5.0):
    """Line candidates in one exposure, with all rejection diagnostics."""
    import json
    import os

    from astropy.io import fits
    from astropy.table import Table

    from . import io as rio
    A = fits.getdata(os.path.join(outdir, f"spec1d_{name}.fits"))
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    mdl = json.load(open(os.path.join(outdir, f"trace_{name}.json")))[
        "models"]
    R = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                     "RESIDUAL")
    g = rio.load(p["grism"]["path"])
    S = structure_map(R, g.err, g.bad | ~np.isfinite(g.data))
    res = []
    for k in range(len(A)):
        sg = source_sigma_rows(t, k)
        for c in find_lines(A["WAVE"][k], A["COUNTS"][k], A["COUNTS_ERR"][k],
                            sigma_rows=sg, nsig=nsig, side=A["SIDEBAND"][k],
                            side_err=A["SIDEBAND_ERR"][k]):
            x, y = trace_xy(t, k, mdl, c["row"] - 20,
                            float(t["fm_xshift"][k]))
            xi, yi = int(round(float(x))), int(round(float(y)))
            c["struct"] = (float(S[yi, xi]) if (0 <= xi < S.shape[1]
                                                and 0 <= yi < S.shape[0])
                           else np.inf)
            c.update(k=k, contam=float(A["CONTAM"][k][c["row"]]),
                     model=float(A["MODEL"][k][c["row"]]), sig=sg,
                     xdet=float(x), ydet=float(y))
            res.append(c)
    return res, A, t


def passes(r, side_snr=3.0, side_ratio=0.3, struct=1.5):
    return ((not r["broad"]) and abs(r["side_snr"]) < side_snr
            and r["side_ratio"] < side_ratio and r["struct"] < struct)


def confirm(res_a, A_a, t_a, res_b, A_b, dwave=25.0, match_arcsec=0.15):
    """Keep candidates that pass all tests in both exposures at the same
    wavelength (sources matched by sky position)."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    ca = SkyCoord(A_a["RA"] * u.deg, A_a["DEC"] * u.deg)
    cb = SkyCoord(A_b["RA"] * u.deg, A_b["DEC"] * u.deg)
    j, sep, _ = ca.match_to_catalog_sky(cb)
    mt = {k: int(j[k]) for k in range(len(A_a))
          if sep[k].arcsec < match_arcsec}
    byk = {}
    for r in res_b:
        if passes(r):
            byk.setdefault(r["k"], []).append(r)
    rows = []
    for r in res_a:
        if not passes(r) or r["k"] not in mt:
            continue
        for r2 in byk.get(mt[r["k"]], []):
            if abs(r2["wave"] - r["wave"]) < dwave:
                k = r["k"]
                rows.append(dict(
                    id_a=int(A_a["ID"][k]), id_b=int(A_b["ID"][mt[k]]),
                    ra=float(A_a["RA"][k]), dec=float(A_a["DEC"][k]),
                    x=float(A_a["X"][k]), y=float(A_a["Y"][k]),
                    wave=0.5 * (r["wave"] + r2["wave"]),
                    dwave=r["wave"] - r2["wave"],
                    snr_a=r["snr"], snr_b=r2["snr"],
                    snr_min=min(r["snr"], r2["snr"]),
                    line_counts_a=r["amp"], line_counts_b=r2["amp"],
                    width_rows=r["sig"],
                    contam_over_model=r["contam"] / max(r["model"], 1e-6),
                    structure=max(r["struct"], r2["struct"]),
                    xdet=r["xdet"], ydet=r["ydet"],
                    concentration=float(t_a["concentration"][k]),
                    flux_F106=float(t_a["flux_F106"][k]),
                    is_star=bool((0.83 < t_a["concentration"][k] < 0.92)
                                 or t_a["nsat"][k] > 0),
                    z_if_Ha=0.5 * (r["wave"] + r2["wave"]) / LINES["Ha"] - 1,
                    z_if_OIII=0.5 * (r["wave"] + r2["wave"])
                    / LINES["[OIII]"] - 1))
    C = Table(rows=rows)
    # pair identifications within each source
    pz = {}
    if len(C):
        for ida in set(C["id_a"]):
            w = list(C["wave"][C["id_a"] == ida])
            if len(w) > 1:
                ps = pair_redshifts(w, tol=0.006)
                if ps:
                    best = min(ps, key=lambda q: abs(q[5]))
                    pz[ida] = f"{best[1]}+{best[2]} z={best[0]:.4f}"
        C["pair_id"] = [pz.get(i, "") for i in C["id_a"]]
    return C
