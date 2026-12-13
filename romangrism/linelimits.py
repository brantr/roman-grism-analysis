"""Emission-line flux sensitivity of the grism data.

The line search (`romangrism.lines`) runs a Gaussian matched filter of
width sigma_rows (set by the source's size) on the count-rate spectrum.
For a line with that profile k (normalised to sum 1) and per-row count
errors e_i, the 1-sigma error on the line's total count rate is

    sigma_C = 1 / sqrt( sum_i k_i^2 / e_i^2 )

and in flux, with the row's calibration S = FLAM_ERR / COUNTS_ERR
(erg/s/cm2/A per DN/s/row) and the dispersion dlam (A/row),

    sigma_F = sigma_C * S * dlam      [erg/s/cm2].

This is exactly the noise of the statistic the search thresholds, so
N * sigma_F is the flux at which a line reaches S/N = N on average. A
candidate is confirmed when it has S/N >= 5 (and passes the cleanliness
tests) in each of two exposures, so the catalog's 5-sigma limit is
5 * max(sigma_F,1, sigma_F,2); a search of the combined spectrum would
reach 5 / sqrt(1/sigma_F,1^2 + 1/sigma_F,2^2).

Two checks make the numbers trustworthy:
  - noise calibration: the matched-filter S/N away from lines should be
    distributed with unit width; its measured width scales the limits;
  - injection-recovery: Gaussian lines of known flux are added to the real
    spectra and the detection criteria rerun, giving the completeness
    (fraction recovered) as a function of line flux.
"""
import numpy as np

from . import lines as L
from .util import nan_ok

WAVE_GRID = np.arange(10500.0, 19001.0, 500.0)



# exposures in which the line search must find a line (lines.confirm_multi)
NEED_EXP = 2

def _kernel(sigma_rows):
    h = int(np.ceil(3 * sigma_rows))
    x = np.arange(-h, h + 1)
    k = np.exp(-0.5 * (x / sigma_rows) ** 2)
    return k / k.sum()


def sigma_line(wave, counts_err, flam_err, sigma_rows):
    """1-sigma line flux (erg/s/cm2) of a line centred on each row."""
    e = np.asarray(counts_err, float)
    w = 1.0 / np.where(np.isfinite(e) & (e > 0), e, np.inf) ** 2
    k = _kernel(sigma_rows)
    den = np.convolve(w, (k ** 2)[::-1], mode="same")
    with nan_ok():
        sig_c = 1.0 / np.sqrt(den)
        S = np.asarray(flam_err, float) / e
        dl = np.abs(np.gradient(np.asarray(wave, float)))
        out = sig_c * S * dl
    out[~np.isfinite(out) | (den <= 0)] = np.nan
    return out


def source_limits(specs, rows, sigma_rows, grid=WAVE_GRID, half_A=150.0):
    """sigma_F on a wavelength grid for each exposure of one source:
    array (n_exp, n_grid); medians over +-half_A around each grid point."""
    out = np.full((len(rows), len(grid)), np.nan)
    for j, (e, k) in enumerate(rows):
        A = specs[e]
        wv = np.asarray(A["WAVE"][k], float)
        sf = sigma_line(wv, A["COUNTS_ERR"][k], A["FLAM_ERR"][k], sigma_rows)
        for i, g in enumerate(grid):
            m = np.isfinite(wv) & (np.abs(wv - g) < half_A) & np.isfinite(sf)
            if m.sum() >= 5:
                out[j, i] = np.median(sf[m])
    return out


def measure_line(specs, rows, sigma_rows, lam):
    """Line flux at `lam` with the search's matched filter, per exposure
    and combined: (flux, flux_err, [flux per exposure]) in erg/s/cm2. The
    error includes each spectrum's empirical noise scaling."""
    fs, es = [], []
    for e, k in rows:
        A = specs[e]
        wv = np.asarray(A["WAVE"][k], float)
        good = np.isfinite(wv)
        if not good.any() or not (np.nanmin(wv) < lam < np.nanmax(wv)):
            continue
        jf = float(np.interp(lam, wv[good], np.arange(len(wv))[good]))
        j = int(round(jf))
        cont = L.continuum(A["COUNTS"][k])
        amp, snr = L.matched_filter(A["COUNTS"][k], A["COUNTS_ERR"][k],
                                    cont, sigma_rows)
        # the spectrum's empirical noise scaling (as in the line search)
        scale = L.noise_scale(snr, wv, (np.nanmin(wv), np.nanmax(wv)))
        sf = sigma_line(wv, A["COUNTS_ERR"][k], A["FLAM_ERR"][k], sigma_rows)
        lo, hi = max(j - 3, 0), min(j + 4, len(amp))
        with nan_ok():
            S = (np.asarray(A["FLAM_ERR"][k][lo:hi], float)
                 / np.asarray(A["COUNTS_ERR"][k][lo:hi], float))
            conv = float(np.nanmedian(S)) * abs(float(np.gradient(wv)[j]))
            # amplitude at the line's position (interpolated), not the
            # largest value nearby, which would bias low-S/N fluxes high
            jj = np.arange(len(amp))
            okj = np.isfinite(amp)
            a = (float(np.interp(jf, jj[okj], amp[okj]))
                 if okj.sum() > 1 and okj[max(j - 1, 0):j + 2].any()
                 else np.nan)
            sfj = float(np.nanmedian(sf[lo:hi])) * scale
        if not np.isfinite(a) or not np.isfinite(conv) or not \
                np.isfinite(sfj):
            continue
        fs.append(a * conv)
        es.append(sfj)
    if not fs:
        return np.nan, np.nan, []
    w = 1 / np.array(es) ** 2
    return float(np.sum(w * fs) / w.sum()), float(1 / np.sqrt(w.sum())), fs


def snr_noise_width(specs, t, rows_list, lam_range, exclude=None,
                    max_sources=1500, seed=1):
    """Robust width of the matched-filter S/N over line-free rows: 1 if the
    error arrays are right, > 1 if they underestimate the noise."""
    rng = np.random.default_rng(seed)
    vals = []
    idx = rng.permutation(len(rows_list))[:max_sources]
    for i in idx:
        sid, rows, sg = rows_list[i]
        for e, k in rows:
            A = specs[e]
            wv = np.asarray(A["WAVE"][k], float)
            cont = L.continuum(A["COUNTS"][k])
            _, snr = L.matched_filter(A["COUNTS"][k], A["COUNTS_ERR"][k],
                                      cont, sg)
            m = (np.isfinite(snr) & np.isfinite(wv) & (wv > lam_range[0] + 200)
                 & (wv < lam_range[1] - 200))
            if exclude is not None and sid in exclude:
                for lw in exclude[sid]:
                    m &= np.abs(wv - lw) > 150
            # one value per ~ independent element
            step = max(int(round(2.5 * sg)), 1)
            vals.append(snr[m][::step])
    v = np.concatenate(vals) if vals else np.array([0.0])
    v = v[np.isfinite(v)]
    med = np.median(v)
    width = 1.4826 * np.median(np.abs(v - med))
    return float(width), float(med), v


def inject_recover(specs, cand, lam_range, fluxes, n_per=3, seed=2,
                   nsig=5.0, dwave=25.0):
    """Completeness of the two-exposure detection for lines injected into
    the real spectra.

    cand: list of (sid, rows [(e, k), (e, k)], sigma_rows) with coverage
    in two exposures. For each source, `n_per` random wavelengths and each
    flux in `fluxes` (erg/s/cm2): a Gaussian line (width sigma_rows) is
    added to COUNTS in both exposures and `lines.find_lines` rerun with
    the sideband and contamination tests. Recovered = a candidate within
    `dwave` of the injected wavelength with S/N >= nsig, not broad, clean
    sideband and contamination tests, in both exposures. (The detector-
    position tests, structure map and shared features, cannot be applied
    to a 1D injection; they remove a further few per cent of the area.)

    With more than two exposures, recovered = found in any NEED_EXP (2) of
    the exposures covering the wavelength, as the line search requires.

    Returns dict(flux, rec[nflux, ntrial], pred_sigma[ntrial] = sigma_F
    of the NEED_EXP-th most sensitive exposure at the injected wavelength,
    wave, sid)."""
    rng = np.random.default_rng(seed)
    trials = []
    for sid, rows, sg in cand:
        for _ in range(n_per):
            trials.append((sid, rows, sg,
                           rng.uniform(lam_range[0] + 300,
                                       lam_range[1] - 300)))
    rec = np.zeros((len(fluxes), len(trials)), bool)
    pred = np.full(len(trials), np.nan)
    for it, (sid, rows, sg, lam) in enumerate(trials):
        per_exp = []
        ok = True
        for e, k in rows:
            A = specs[e]
            wv = np.asarray(A["WAVE"][k], float)
            good = np.isfinite(wv)
            if good.sum() < 2 or not (wv[good].min() < lam < wv[good].max()):
                continue              # this exposure does not cover it
            r0 = float(np.interp(lam, wv[good], np.arange(len(wv))[good]))
            sf = sigma_line(wv, A["COUNTS_ERR"][k], A["FLAM_ERR"][k], sg)
            S = np.asarray(A["FLAM_ERR"][k], float) / np.asarray(
                A["COUNTS_ERR"][k], float)
            dl = np.abs(np.gradient(wv))
            j = int(round(r0))
            conv = S[j] * dl[j]            # flux per unit line count rate
            per_exp.append((A, k, wv, r0, conv, sf[j]))
        per_exp = [p_ for p_ in per_exp if np.isfinite(p_[4])
                   and np.isfinite(p_[5])]
        # as the line search: found in 2 exposures (1 if only one covers it)
        need = min(NEED_EXP, len(per_exp))
        if not ok or need == 0 or (len(rows) >= 2 and len(per_exp) < 2):
            continue
        # most sensitive exposures first; the predicted S/N is set by the
        # need-th best of them
        per_exp.sort(key=lambda p_: p_[5])
        pred[it] = per_exp[need - 1][5]
        x = None
        for fi, F in enumerate(fluxes):
            hits = 0
            for n_done, (A, k, wv, r0, conv, _) in enumerate(per_exp):
                if hits >= need or hits + len(per_exp) - n_done < need:
                    break
                x = np.arange(len(wv))
                prof = np.exp(-0.5 * ((x - r0) / sg) ** 2)
                prof /= prof.sum()
                counts = np.asarray(A["COUNTS"][k], float) + F / conv * prof
                found = L.find_lines(
                    wv, counts, A["COUNTS_ERR"][k], sigma_rows=sg, nsig=nsig,
                    side=A["SIDEBAND"][k], side_err=A["SIDEBAND_ERR"][k],
                    contam=A["CONTAM"][k], lam_range=lam_range, edge_A=200.0)
                good = [c for c in found if abs(c["wave"] - lam) < dwave
                        and not c["broad"] and abs(c["side_snr"]) < 3.0
                        and c["side_ratio"] < 0.3
                        and c.get("contam_feature_ratio", 0.0) < 0.5]
                hits += bool(good)
            rec[fi, it] = hits >= need
    keep = np.isfinite(pred)
    return dict(flux=np.asarray(fluxes), rec=rec[:, keep], pred=pred[keep],
                wave=np.array([t_[3] for t_ in trials])[keep],
                sid=np.array([t_[0] for t_ in trials])[keep])


def completeness_flux(flux, frac, level):
    """Flux at which the completeness curve first reaches `level`."""
    f, c = np.asarray(flux), np.asarray(frac)
    above = np.where(c >= level)[0]
    if not len(above):
        return np.nan
    i = above[0]
    if i == 0:
        return float(f[0])
    # log-interpolate
    x0, x1 = np.log10(f[i - 1]), np.log10(f[i])
    return float(10 ** np.interp(level, [c[i - 1], c[i]], [x0, x1]))
