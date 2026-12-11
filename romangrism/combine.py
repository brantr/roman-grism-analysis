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


def merge_lines(tables, assoc, primary, dwave=25.0):
    """Combine per-group confirmed-line tables into one list per primary
    source: a line found in several groups (rolls) at the same wavelength
    (within dwave) is one entry with n_rolls > 1.

    tables: dict group -> line table (columns id, wave, snr_min, is_star,
    pair_id, ...). Returns a list of dict rows."""
    maps = {g: {int(o): int(p) for o, p in zip(assoc[f"id_{g}"],
                                                assoc["id"]) if o >= 0}
            for g in tables}
    entries = []
    for g, C in tables.items():
        if C is None or not len(C):
            continue
        idc = "id" if "id" in C.colnames else "id_a"
        for r in C:
            pid = maps[g].get(int(r[idc]), -1)
            entries.append(dict(group=g, id=pid, id_own=int(r[idc]),
                                wave=float(r["wave"]),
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
