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
from .util import load_json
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
               side=None, side_err=None, broad_factor=4.0, contam=None):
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
    if contam is not None:
        # features in the subtracted contamination (edges of bright
        # neighbours' traces, zeroth orders): same filter, no noise weighting
        cc = continuum(contam)
        camp, _ = matched_filter(contam, np.ones_like(contam), cc,
                                 sigma_rows)
        # a sharp step (trace edge) shows up as a large local gradient
        cgrad = np.abs(np.gradient(np.nan_to_num(contam)))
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
        if contam is not None:
            lo_, hi_ = max(j - 4, 0), min(j + 5, len(contam))
            ca = np.nanmax(np.abs(camp[lo_:hi_])) if np.isfinite(
                camp[lo_:hi_]).any() else 0.0
            cg = np.nanmax(cgrad[lo_:hi_]) * 2 * sigma_rows
            d["contam_feature_ratio"] = (float(max(ca, cg) / amp[j])
                                         if amp[j] > 0 else np.inf)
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
def search_exposure(p, name, outdir="outputs", nsig=5.0, nsig_shared=4.0,
                    suffix=""):
    """Line candidates in one exposure, with all rejection diagnostics.
    suffix "" uses the forward-model spectra; "_mf" the median-filter ones
    (and the median-filter residual for the structure map)."""
    import os

    from astropy.io import fits
    from astropy.table import Table

    from . import io as rio
    A = fits.getdata(os.path.join(outdir, f"spec1d_{name}{suffix}.fits"))
    t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    # search only inside the adopted bandpass edges (the trace ends are
    # sharp cutoffs that imperfect models turn into line-like residuals)
    cal = load_json(os.path.join(outdir, f"calib_{name}.json"))
    lam_range = (float(cal["adopted"]["lam_blue_edge_A"]),
                 float(cal["adopted"]["lam_red_edge_predicted_A"]))
    mdl = load_json(os.path.join(outdir, f"trace_{name}.json"))[
        "models"]
    g = rio.load(p["grism"]["path"])
    if suffix == "_mf":
        R = (np.nan_to_num(g.data) - fits.getdata(os.path.join(
            outdir, f"mfcont_{name}.fits"))).astype(np.float32)
    else:
        R = fits.getdata(os.path.join(outdir, f"fmodel_{name}.fits"),
                         "RESIDUAL")
    S = structure_map(R, g.err, g.bad | ~np.isfinite(g.data))
    res = []
    for k in range(len(A)):
        sg = source_sigma_rows(t, k)
        for c in find_lines(A["WAVE"][k], A["COUNTS"][k], A["COUNTS_ERR"][k],
                            sigma_rows=sg, nsig=nsig_shared,
                            side=A["SIDEBAND"][k],
                            side_err=A["SIDEBAND_ERR"][k],
                            contam=A["CONTAM"][k], lam_range=lam_range,
                            edge_A=200.0):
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
    # candidates are found down to S/N 4 for the shared-position test only
    flag_shared(res)
    res = [r for r in res if r["snr"] >= nsig]
    return res, A, t


def passes(r, side_snr=3.0, side_ratio=0.3, struct=1.5, contam_feat=0.5):
    return not failed_tests(r, side_snr, side_ratio, struct, contam_feat)


# tests that a neighbour's light or a detector feature can fail; a line
# failing only these in one roll angle can be vindicated by another roll,
# where the dispersion direction (and so the contamination) differs
CONTAM_TESTS = ("sideband", "structure", "contam_feature", "shared")


def failed_tests(r, side_snr=3.0, side_ratio=0.3, struct=1.5,
                 contam_feat=0.5):
    """Names of the rejection tests a candidate fails ([] = passes)."""
    out = []
    if r["broad"]:
        out.append("broad")
    if not (abs(r["side_snr"]) < side_snr and r["side_ratio"] < side_ratio):
        out.append("sideband")
    if not r["struct"] < struct:
        out.append("structure")
    if not r.get("contam_feature_ratio", 0.0) < contam_feat:
        out.append("contam_feature")
    if r.get("n_shared", 0) != 0:
        out.append("shared")
    return out


def candidates_table(res, A, name):
    """Every S/N >= 5 candidate of one exposure with its test results
    (written by `lines` as candidates_<grism>.fits, read by `combine`)."""
    from astropy.table import Table
    rows = []
    for r in res:
        f = failed_tests(r)
        rows.append(dict(id=int(A["ID"][r["k"]]), wave=float(r["wave"]),
                         snr=float(r["snr"]), row=int(r["row"]),
                         xdet=float(r["xdet"]), ydet=float(r["ydet"]),
                         side_snr=float(r["side_snr"]),
                         side_ratio=float(r["side_ratio"]),
                         structure=float(r["struct"]),
                         contam_feature_ratio=float(
                             r.get("contam_feature_ratio", 0.0)),
                         n_shared=int(r.get("n_shared", 0)),
                         broad=bool(r["broad"]), passes=not f,
                         failed=",".join(f)))
    T = Table(rows=rows) if rows else Table(names=("id", "wave", "snr",
                                                   "passes", "failed"),
                                            dtype=(int, float, float, bool,
                                                   str))
    T.meta["EXPOSURE"] = name
    return T


def flag_shared(res, dx=4.0, dy=8.0, min_snr=4.0):
    """Count, for each candidate, the candidates of *other* sources at the
    same detector position (|dx| < dx, |dy| < dy). A real line belongs to
    one source; a feature fixed on the detector (dispersed diffraction
    spikes, persistence, unmodelled zeroth orders) shows up in every source
    whose trace crosses it."""
    from scipy.spatial import cKDTree
    if not res:
        return res
    xy = np.array([[r["xdet"] / dx, r["ydet"] / dy] for r in res])
    ks = np.array([r["k"] for r in res])
    ok = np.array([r["snr"] >= min_snr for r in res])
    tree = cKDTree(xy[ok])
    idx_ok = np.where(ok)[0]
    for i, r in enumerate(res):
        nb = tree.query_ball_point(xy[i], r=1.0)
        r["n_shared"] = int(sum(1 for j in nb if ks[idx_ok[j]] != ks[i]))
    return res


def confirm_multi(found, names, dwave=25.0, single_snr=7.0):
    """Cross-exposure confirmation for any number of exposures sharing one
    catalog (common IDs).

    found: list of (candidates, spec1d table, source table), one per
    exposure. A line is kept if it passes all tests in >= 2 exposures at
    the same wavelength (|dlambda| < dwave); with a single exposure, it
    must pass all tests with S/N >= single_snr and is flagged."""
    from astropy.table import Table
    N = len(found)
    need = 2 if N >= 2 else 1
    t0 = found[0][2]
    id2k = [{int(v): k for k, v in enumerate(A["ID"])} for _, A, _ in found]
    by_id = {}
    for e, (res, A, t) in enumerate(found):
        for r in res:
            if not passes(r):
                continue
            if N == 1 and r["snr"] < single_snr:
                continue
            by_id.setdefault(int(A["ID"][r["k"]]), []).append((e, r))
    from .trace import point_like
    star_mask = point_like(t0)
    rows = []
    for sid, lst in by_id.items():
        lst = sorted(lst, key=lambda er: -er[1]["snr"])
        used = set()
        for j, (e, r) in enumerate(lst):
            if j in used:
                continue
            cl = [(e, r)]
            used.add(j)
            for j2, (e2, r2) in enumerate(lst):
                if j2 in used or e2 in [c[0] for c in cl]:
                    continue
                if abs(r2["wave"] - r["wave"]) < dwave:
                    cl.append((e2, r2))
                    used.add(j2)
            if len(cl) < need:
                continue
            w = np.array([c[1]["wave"] for c in cl])
            snr = np.array([c[1]["snr"] for c in cl])
            # exposures where this wavelength is covered by the spectrum
            ncov = 0
            for e3, (_, A3, _) in enumerate(found):
                k3 = id2k[e3].get(sid)
                if k3 is None:
                    continue
                ww = A3["WAVE"][k3]
                ff = A3["COUNTS"][k3]
                j3 = np.nanargmin(np.abs(ww - w.mean())) if np.isfinite(
                    ww).any() else None
                if j3 is not None and np.isfinite(ff[j3]):
                    ncov += 1
            k = id2k[0].get(sid, None)
            src = t0 if k is not None else found[cl[0][0]][2]
            k = k if k is not None else cl[0][1]["k"]
            xr = src["x_ref"][k] if "x_ref" in src.colnames else src["x"][k]
            yr = src["y_ref"][k] if "y_ref" in src.colnames else src["y"][k]
            rb = None
            for c in src.colnames:
                if c.startswith("flux_") and c[5:] == src.meta.get("REFBAND"):
                    rb = c
            rows.append(dict(
                id=sid, ra=float(src["ra"][k]), dec=float(src["dec"][k]),
                x_ref=float(xr), y_ref=float(yr), wave=float(w.mean()),
                dwave=float(np.ptp(w)), n_exp=len(cl), n_cover=ncov,
                snr_min=float(snr.min()), snr_max=float(snr.max()),
                exposures=",".join(names[c[0]] for c in cl),
                single_exposure=bool(N == 1),
                width_rows=float(cl[0][1]["sig"]),
                contam_over_model=float(max(c[1]["contam"]
                                            / max(c[1]["model"], 1e-6)
                                            for c in cl)),
                contam_feature_ratio=float(max(c[1].get(
                    "contam_feature_ratio", 0.0) for c in cl)),
                xdet_first=float(cl[0][1]["xdet"]),
                ydet_first=float(cl[0][1]["ydet"]),
                structure=float(max(c[1]["struct"] for c in cl)),
                concentration=float(src["concentration"][k]),
                flux_ref=float(src[rb][k]) if rb else np.nan,
                is_star=bool(star_mask[k]) if src is t0 else bool(
                    point_like(src)[k]),
                z_if_Ha=float(w.mean() / LINES["Ha"] - 1),
                z_if_OIII=float(w.mean() / LINES["[OIII]"] - 1)))
    C = Table(rows=rows) if rows else Table(names=("id", "wave", "snr_min"))
    if len(C):
        pz = {}
        for sid in set(C["id"]):
            w = list(C["wave"][C["id"] == sid])
            if len(w) > 1:
                ps = pair_redshifts(w, tol=0.006)
                if ps:
                    best = min(ps, key=lambda q: abs(q[5]))
                    pz[sid] = f"{best[1]}+{best[2]} z={best[0]:.4f}"
        C["pair_id"] = [pz.get(int(i), "") for i in C["id"]]
    return C
