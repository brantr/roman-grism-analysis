"""Combining spectra and line measurements across exposures and roll
angles.

Within one exposure group (detector + roll) all exposures share a source
catalog. Across groups (different roll angles, or detectors), sources are
associated on the sky (`associate`), giving a field-level ID; their 1D
spectra are resampled onto a common wavelength grid and stacked with
inverse-variance weights (`stack_spectra`).
"""
import numpy as np

from .util import nan_ok

DLAM = 10.87          # Å; mean grism dispersion, the stack's pixel size


def common_grid(waves, dlam=DLAM):
    """Regular wavelength grid spanning all finite input wavelengths."""
    lo = min(np.nanmin(w) for w in waves if np.isfinite(w).any())
    hi = max(np.nanmax(w) for w in waves if np.isfinite(w).any())
    return np.arange(np.floor(lo / dlam) * dlam, hi + dlam, dlam)


def resample(wave, flam, err, grid):
    """Linear resampling of a spectrum and its 1-sigma errors onto `grid`.
    Error is interpolated as a standard deviation (neighbouring output
    pixels become correlated, as for any resampling). Points outside the
    input's coverage, or next to its gaps, are NaN."""
    w = np.asarray(wave, float)
    f = np.asarray(flam, float)
    e = np.asarray(err, float)
    ok = np.isfinite(w) & np.isfinite(f) & np.isfinite(e) & (e > 0)
    if ok.sum() < 2:
        nan = np.full(len(grid), np.nan)
        return nan, nan.copy()
    o = np.argsort(w[ok])
    wo, fo, eo = w[ok][o], f[ok][o], e[ok][o]
    fi = np.interp(grid, wo, fo, left=np.nan, right=np.nan)
    ei = np.interp(grid, wo, eo, left=np.nan, right=np.nan)
    # do not bridge gaps (masked rows) wider than 2.5 input pixels
    d = np.diff(wo)
    step = np.median(d) if d.size else DLAM
    j = np.clip(np.searchsorted(wo, grid), 1, len(wo) - 1)
    gap = (wo[j] - wo[j - 1]) > 2.5 * step
    fi[gap] = np.nan
    ei[gap] = np.nan
    return fi, ei


def stack_spectra(spectra, grid=None, dlam=DLAM):
    """Inverse-variance weighted mean of several spectra.

    spectra: list of (wave, flam, err) [observed Å, f_lambda, 1-sigma].
    Returns dict(wave, flam, err, n) on a common grid; n = number of input
    spectra contributing to each pixel."""
    spectra = [s for s in spectra if np.isfinite(np.asarray(s[0], float)
                                                 ).any()]
    if not spectra:
        return None
    if grid is None:
        grid = common_grid([np.asarray(s[0], float) for s in spectra], dlam)
    num = np.zeros(len(grid))
    den = np.zeros(len(grid))
    n = np.zeros(len(grid), int)
    for w, f, e in spectra:
        fi, ei = resample(w, f, e, grid)
        ok = np.isfinite(fi) & np.isfinite(ei) & (ei > 0)
        wt = np.where(ok, 1.0 / np.where(ok, ei, 1.0) ** 2, 0.0)
        num += np.where(ok, fi, 0.0) * wt
        den += wt
        n += ok
    with nan_ok():
        flam = num / den
        err = 1.0 / np.sqrt(den)
    flam[den <= 0] = np.nan
    err[den <= 0] = np.nan
    return dict(wave=grid, flam=flam, err=err, n=n)


# ---------------------------------------------------------------- fields
MATCH_ARCSEC = 0.2


def associate(cats, primary, tol=MATCH_ARCSEC):
    """Match the catalogs of several exposure groups on the sky.

    cats: dict group -> Table with id, ra, dec. Returns a Table with one
    row per source of the primary group: `id` (primary ID), and for every
    group g `id_<g>` (-1 if unmatched) and `sep_<g>` [arcsec]. Matches are
    mutual nearest neighbours within `tol`."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table
    P = cats[primary]
    cp = SkyCoord(np.asarray(P["ra"]) * u.deg, np.asarray(P["dec"]) * u.deg)
    out = Table()
    out["id"] = np.asarray(P["id"], int)
    for g, C in cats.items():
        if g == primary:
            out[f"id_{g}"] = np.asarray(P["id"], int)
            out[f"sep_{g}"] = np.zeros(len(P))
            continue
        cg = SkyCoord(np.asarray(C["ra"]) * u.deg,
                      np.asarray(C["dec"]) * u.deg)
        i, d, _ = cp.match_to_catalog_sky(cg)
        j, _, _ = cg.match_to_catalog_sky(cp)
        mutual = j[i] == np.arange(len(P))
        ok = (d.arcsec < tol) & mutual
        ids = np.where(ok, np.asarray(C["id"], int)[i], -1)
        out[f"id_{g}"] = ids
        out[f"sep_{g}"] = np.where(ok, d.arcsec, np.nan)
    out.meta["PRIMARY"] = primary
    out.meta["GROUPS"] = ",".join(cats)
    out.meta["TOLASEC"] = tol
    return out


def remap_ids(ids, mapping):
    """Group IDs -> primary IDs (-1 where the source has no primary
    counterpart). mapping: dict own_id -> primary_id."""
    return np.array([mapping.get(int(v), -1) for v in ids], int)


def merge_lines(tables, maps, primary, dwave=25.0, offsets=None):
    """Combine per-group confirmed-line tables into one list per field
    source: a line found in several groups (rolls) at the same wavelength
    (within dwave, after each group's wavelength offset) is one entry with
    n_rolls > 1.

    tables: dict group -> line table (columns id, wave, snr_min, is_star,
    pair_id, ...). maps: dict group -> {own ID: field ID} (field_ids).
    offsets: dict group -> dlam [A] added to that group's wavelengths.
    Returns a list of dict rows."""
    offsets = offsets or {}
    entries = []
    for g, C in tables.items():
        if C is None or not len(C):
            continue
        idc = "id" if "id" in C.colnames else "id_a"
        for r in C:
            pid = maps[g].get(int(r[idc]), -1)
            entries.append(dict(group=g, id=pid, id_own=int(r[idc]),
                                wave=float(r["wave"]) + offsets.get(g, 0.0),
                                snr=float(r["snr_min"]),
                                is_star=bool(r["is_star"]),
                                pair_id=str(r["pair_id"]) if "pair_id" in
                                C.colnames else ""))
    out = []
    used = np.zeros(len(entries), bool)
    for i, a in enumerate(entries):
        if used[i]:
            continue
        grp = [i]
        if a["id"] >= 0:
            for j in range(i + 1, len(entries)):
                b = entries[j]
                if (not used[j] and b["id"] == a["id"]
                        and abs(b["wave"] - a["wave"]) < dwave
                        and b["group"] not in {entries[k]["group"]
                                               for k in grp}):
                    grp.append(j)
        used[grp] = True
        es = [entries[k] for k in grp]
        best = max(es, key=lambda e_: e_["snr"])
        out.append(dict(
            id=a["id"], wave=float(np.mean([e_["wave"] for e_ in es])),
            snr_min=best["snr"], is_star=any(e_["is_star"] for e_ in es),
            pair_id=next((e_["pair_id"] for e_ in es if e_["pair_id"]), ""),
            n_rolls=len({e_["group"] for e_ in es}),
            groups=",".join(sorted({e_["group"] for e_ in es})),
            in_primary=any(e_["group"] == primary for e_ in es),
            ids_own=",".join(f"{e_['group']}:{e_['id_own']}" for e_ in es),
            snr_by_group=",".join(f"{e_['group']}:{e_['snr']:.1f}"
                                  for e_ in es)))
    return out


# ------------------------------------------------------- field catalog
FIELD_ID_BASE = 1_000_000


def field_ids(assoc, cats, primary):
    """Field-level source IDs: a source of the primary group keeps its ID;
    a source seen only in another group g (the n-th group of
    assoc.meta GROUPS) gets n * FIELD_ID_BASE + its own ID.

    Returns dict group -> {own ID: field ID}."""
    groups = str(assoc.meta["GROUPS"]).split(",")
    maps = {}
    for n, g in enumerate(groups):
        if g not in cats:
            continue
        if g == primary:
            maps[g] = {int(v): int(v) for v in cats[g]["id"]}
            continue
        m = {int(o): int(p) for o, p in zip(assoc[f"id_{g}"], assoc["id"])
             if o >= 0}
        for v in np.asarray(cats[g]["id"], int):
            if int(v) not in m:
                m[int(v)] = n * FIELD_ID_BASE + int(v)
        maps[g] = m
    return maps


def field_catalog(sources, maps, primary, ref_wcs=None):
    """Union of the groups' source tables in the primary group's column
    layout: the primary's sources, then every source seen only in another
    group (its own photometry; x_ref, y_ref mapped into the primary
    reference frame through `ref_wcs` when given). Adds `group` (where the
    row comes from) and `id_own`.

    sources: dict group -> source table (sources_<grism>.fits of one of
    its exposures)."""
    from astropy.table import Table, vstack
    P = Table(sources[primary], copy=True)
    P["group"] = primary
    P["id_own"] = np.asarray(P["id"], int)
    parts = [P]
    for g, T in sources.items():
        if g == primary:
            continue
        own = np.asarray(T["id"], int)
        fid = np.array([maps[g][int(v)] for v in own])
        sel = fid >= FIELD_ID_BASE
        if not sel.any():
            continue
        Q = Table()
        for c in P.colnames:
            if c in ("group", "id_own"):
                continue
            if c in T.colnames:
                Q[c] = np.asarray(T[c])[sel]
            else:
                d = P[c].dtype
                fill = (np.nan if d.kind == "f" else (-1 if d.kind in "iu"
                                                      else (False if d.kind == "b"
                                                            else "")))
                Q[c] = np.full(int(sel.sum()), fill, dtype=d)
        Q["id"] = fid[sel]
        if ref_wcs is not None:
            x, y = ref_wcs.invert(np.asarray(Q["ra"], float),
                                  np.asarray(Q["dec"], float),
                                  with_bounding_box=False)
            if "x_ref" in Q.colnames:
                Q["x_ref"], Q["y_ref"] = x, y
            if "x" in Q.colnames:
                Q["x"], Q["y"] = x, y      # positions in the primary frame
        Q["group"] = g
        Q["id_own"] = own[sel]
        parts.append(Q)
    F = vstack(parts, join_type="exact") if len(parts) > 1 else P
    F.meta.clear()
    F.meta.update({k: v for k, v in sources[primary].meta.items()
                   if k in ("REFBAND", "BANDS")})
    F.meta["PRIMARY"] = primary
    F.meta["IDBASE"] = FIELD_ID_BASE
    return F


# ------------------------------------------------- inter-roll wavelengths
def line_centroid(specs, rows, lam, window=80.0, min_snr=4.0):
    """Wavelength of the strongest line within +-window of lam in the
    inverse-variance stack of the given exposures (continuum removed):
    (centroid [A], peak S/N), or (nan, S/N) when nothing reaches min_snr."""
    from .lines import continuum
    sp = []
    for e, k in rows:
        A = specs[e]
        f = np.asarray(A["FLAM"][k], float)
        sp.append((A["WAVE"][k], f - continuum(f), A["FLAM_ERR"][k]))
    if not sp:
        return np.nan, np.nan
    grid = np.arange(lam - window - 6 * DLAM, lam + window + 6 * DLAM, DLAM)
    st = stack_spectra(sp, grid=grid)
    if st is None:
        return np.nan, np.nan
    f, e = st["flam"], st["err"]
    with nan_ok():
        f3 = np.convolve(np.nan_to_num(f), np.ones(3), "same")
        e3 = np.sqrt(np.convolve(np.nan_to_num(e) ** 2, np.ones(3), "same"))
        sn = np.where(np.isfinite(f) & (e > 0), f3 / e3, np.nan)
    sel = np.abs(grid - lam) <= window
    if not np.isfinite(sn[sel]).any():
        return np.nan, np.nan
    j = int(np.where(sel)[0][np.nanargmax(sn[sel])])
    if not sn[j] >= min_snr:
        return np.nan, float(sn[j])
    lo, hi = max(j - 2, 0), min(j + 3, len(grid))
    wgt = np.clip(np.nan_to_num(f[lo:hi]), 0, None)
    if wgt.sum() <= 0:
        return np.nan, float(sn[j])
    return float(np.sum(grid[lo:hi] * wgt) / wgt.sum()), float(sn[j])


def roll_offsets(specs, rows_by_group, lines_by_group, primary,
                 min_line_snr=6.0, min_n=3, clip=3.0):
    """Wavelength offset of every group relative to the primary, from lines
    seen in both: dlam[g] such that lambda(primary scale) = lambda_g +
    dlam[g]. The wavelength zero point of each roll rests on its measured
    trace edge, so rolls can disagree by a few pixels.

    rows_by_group: dict group -> {field ID: [(exposure, row), ...]}.
    lines_by_group: dict group -> list of (field ID, wavelength, S/N,
    is_star) of lines confirmed in that group. Returns dict group ->
    dict(dlam, err, n, values)."""
    out = {primary: dict(dlam=0.0, err=0.0, n=0, values=[])}
    P = rows_by_group[primary]
    for g, R in rows_by_group.items():
        if g == primary:
            continue
        vals = []
        cands = [(sid, w) for sid, w, s, st in lines_by_group.get(primary, [])
                 if s >= min_line_snr and not st]
        cands += [(sid, w) for sid, w, s, st in lines_by_group.get(g, [])
                  if s >= min_line_snr and not st]
        seen = set()
        for sid, w in cands:
            key = (sid, round(w / 50))
            if key in seen or sid not in P or sid not in R:
                continue
            seen.add(key)
            cp, sp_ = line_centroid(specs, P[sid], w)
            cg, sg_ = line_centroid(specs, R[sid], w)
            if np.isfinite(cp) and np.isfinite(cg):
                vals.append(cp - cg)
        v = np.array(vals)
        if len(v) >= min_n:
            m = np.median(v)
            for _ in range(3):
                s = 1.4826 * np.median(np.abs(v - m)) or 1.0
                keep = np.abs(v - m) < clip * max(s, DLAM / 4)
                m = float(np.median(v[keep]))
            s = float(np.std(v[keep])) if keep.sum() > 1 else DLAM
            out[g] = dict(dlam=m, err=1.2533 * s / np.sqrt(keep.sum()),
                          n=int(keep.sum()), values=[float(x) for x in v])
        else:
            out[g] = dict(dlam=0.0, err=np.nan, n=len(v),
                          values=[float(x) for x in v])
    return out


# ---------------------------------------------- cross-roll line evidence
# fractional flux uncertainty between rolls beyond the statistical errors
# (flux calibration of each roll, line shape vs the matched filter)
FLUX_SYS = 0.2


def flux_sigma(f1, e1, f2, e2, sys=FLUX_SYS):
    return float(np.sqrt(e1 ** 2 + e2 ** 2
                         + (sys * max(abs(f1), abs(f2))) ** 2))


def consistent(f1, e1, f2, e2, nsig=3.0, sys=FLUX_SYS):
    """Two flux measurements of one line agree within nsig, allowing a
    fractional systematic difference `sys` between rolls."""
    return abs(f1 - f2) < nsig * flux_sigma(f1, e1, f2, e2, sys)


def cross_roll_status(n_pass, meas, ref, min_snr=3.0, deep=5.0):
    """Classify a line by the evidence of every roll.

    n_pass: number of rolls where it passed every test. meas: dict group
    -> (flux, err) measured at the line in that roll (all its exposures);
    ref: (flux, err) in the roll(s) where it was found. Returns (status,
    supporting groups, conflicting groups):
      multi-roll   passed the tests in two or more rolls
      confirmed    another roll shows it (S/N >= 3, flux consistent
                   within 3 sigma, including a 20 % systematic)
      conflict     another roll is deep enough (expected S/N >= 5) but
                   sees significantly less flux
      single-roll  no other roll covers it, or none is deep enough."""
    fr, er = ref
    sup, con = [], []
    for g, (f, e) in meas.items():
        if not (np.isfinite(f) and np.isfinite(e) and e > 0):
            continue
        if f / e >= min_snr and consistent(f, e, fr, er):
            sup.append(g)
        elif fr / e >= deep and (fr - f) > 3 * flux_sigma(f, e, fr, er):
            con.append(g)
    if n_pass >= 2:
        st = "multi-roll"
    elif sup:
        st = "confirmed"
    elif con:
        st = "conflict"
    else:
        st = "single-roll"
    return st, sup, con
