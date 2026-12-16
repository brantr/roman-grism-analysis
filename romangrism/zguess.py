"""Redshifts from emission lines, for rest-frame display and as a starting
point for the full redshift fit.

For each source with a confirmed line, the primary (strongest) line is
tested against several identifications. Each hypothesis predicts where
companion lines fall in the grism range and how strong they may be
relative to the primary; the companions are measured with the same
matched filter, and a score (-0.5 chi^2 over companion constraints) ranks
the hypotheses. Pair identifications from `lines.confirm` override the
single-line choice.
"""
import numpy as np

from . import lines as L

GRISM_A = (10000.0, 19300.0)

# Hypotheses: primary line -> list of (companion, min_ratio, max_ratio)
# with ratios relative to the primary line flux. A companion with
# min_ratio > 0 is *required* if it lands in the grism range.
HYPOTHESES = {
    "Ha": [("[SII]", 0.0, 0.7), ("Hb", 0.0, 0.5), ("[OIII]", 0.0, 3.0),
           ("[SIII]9531", 0.0, 0.6)],
    "[OIII]": [("[OIII]4959", 0.25, 0.42), ("Hb", 0.0, 1.0),
               ("Ha", 0.15, 5.0), ("[OII]", 0.0, 2.0)],
    "[OII]": [("Hb", 0.0, 1.5), ("[OIII]", 0.0, 10.0),
              ("[NeIII]", 0.0, 0.6)],
    "[SIII]9531": [("[SIII]9069", 0.2, 0.55), ("Ha", 0.3, 10.0)],
    "Lya": [],
}
REST = dict(L.LINES)
REST.update({"[OIII]4959": 4960.3, "[NeIII]": 3869.9, "[NII]": 6585.3,
             "Hg": 4341.7, "MgII": 2799.1, "CIV": 1549.1,
             "Pag": 10941.1, "Paa": 18756.1, "HeI5877": 5877.3})

# log-prior (score units) for single-line identifications, from the
# relative number counts of line emitters expected in a grism survey:
# H-alpha dominates, then [OIII], then [OII]; Lya emitters are rare. Used
# only to choose a default for display; the redshift fit replaces it.
LINE_PRIOR = {"Ha": 0.0, "[OIII]": -1.0, "[OII]": -2.0, "[SIII]9531": -2.5,
              "Lya": -4.0}

# lines drawn on rest-frame plots
DISPLAY_LINES = ["Lya", "CIV", "MgII", "[OII]", "[NeIII]", "Hg", "Hb",
                 "[OIII]4959", "[OIII]", "HeI5877", "Ha", "[NII]", "[SII]",
                 "[SIII]9069", "[SIII]9531", "HeI10830", "Pag", "Pab", "Paa"]


def combine(w1, f1, e1, w2=None, f2=None, e2=None):
    """Inverse-variance mean of two spectra on the first one's grid."""
    if w2 is None:
        return w1, f1, e1
    ok2 = np.isfinite(w2) & np.isfinite(f2) & np.isfinite(e2) & (e2 > 0)
    if ok2.sum() < 10:
        return w1, f1, e1
    f2i = np.interp(w1, w2[ok2], f2[ok2], left=np.nan, right=np.nan)
    e2i = np.interp(w1, w2[ok2], e2[ok2], left=np.nan, right=np.nan)
    v1 = np.where(np.isfinite(e1) & (e1 > 0), e1 ** 2, np.inf)
    v2 = np.where(np.isfinite(e2i) & (e2i > 0), e2i ** 2, np.inf)
    a = np.where(np.isfinite(f1), f1, 0.0)
    b = np.where(np.isfinite(f2i), f2i, 0.0)
    w = 1 / v1 + 1 / v2
    f = np.where(w > 0, (a / v1 + b / v2) / np.where(w > 0, w, 1), np.nan)
    e = np.where(w > 0, 1 / np.sqrt(np.where(w > 0, w, 1)), np.nan)
    f[~(np.isfinite(f1) | np.isfinite(f2i))] = np.nan
    return w1, f, e


def line_measure(wave, flux, err, sigma_rows):
    """Matched-filter line amplitude and error per row (same units as
    flux, integrated over the profile)."""
    cont = L.continuum(flux)
    amp, snr = L.matched_filter(flux, err, cont, sigma_rows)
    good = np.isfinite(snr) & (snr != 0)
    aerr = np.full(np.shape(amp), np.nan)
    aerr[good] = np.abs(np.asarray(amp)[good] / np.asarray(snr)[good])
    return amp, aerr, cont


def _at(wave, arr, lam, win_rows=3):
    """Value of `arr` at the row nearest `lam`, taking the max within
    +-win_rows (allows small wavelength-solution errors)."""
    ok = np.isfinite(wave)
    if not ok.any() or lam < np.nanmin(wave) or lam > np.nanmax(wave):
        return None
    j = int(np.nanargmin(np.abs(wave - lam)))
    lo, hi = max(j - win_rows, 0), min(j + win_rows + 1, len(arr))
    seg = arr[lo:hi]
    if not np.isfinite(seg).any():
        return None
    return lo + int(np.nanargmax(seg))


def score_hypotheses(wave, flux, err, lam_obs, sigma_rows, edge_A=120.0):
    """Score each identification of a line at `lam_obs`.

    Returns a list of dicts sorted best first: name, z, score, n_tested,
    notes (companion measurements)."""
    amp, aerr, cont = line_measure(wave, flux, err, sigma_rows)
    jp = _at(wave, amp, lam_obs, 2)
    if jp is None:
        return []
    a0, e0 = amp[jp], aerr[jp]
    out = []
    for name, comps in HYPOTHESES.items():
        z = lam_obs / REST[name] - 1
        if z < 0:
            continue
        chi2, ntest, notes = 0.0, 0, []
        for comp, rmin, rmax in comps:
            lam_c = REST[comp] * (1 + z)
            if not (GRISM_A[0] + edge_A < lam_c < GRISM_A[1] - edge_A):
                continue
            jc = _at(wave, amp, lam_c, 3)
            if jc is None or not np.isfinite(aerr[jc]):
                continue
            ac, ec = amp[jc], aerr[jc]
            r = ac / a0 if a0 > 0 else np.nan
            # error on the ratio
            er = abs(r) * np.sqrt((ec / max(abs(ac), 1e-30)) ** 2
                                  + (e0 / a0) ** 2) if a0 > 0 else np.inf
            er = max(er, ec / max(a0, 1e-30))
            if r < rmin:
                chi2 += ((rmin - r) / er) ** 2
            elif r > rmax:
                chi2 += ((r - rmax) / er) ** 2
            ntest += 1
            notes.append(f"{comp}:{r:.2f}+-{er:.2f}")
        if name == "Lya":
            # flux blueward of Lya should be ~0 relative to redward
            blue = np.isfinite(wave) & (wave < lam_obs - 60) & (
                wave > GRISM_A[0] + edge_A)
            red = np.isfinite(wave) & (wave > lam_obs + 60) & (
                wave < GRISM_A[1] - edge_A)
            if blue.sum() > 20 and red.sum() > 20:
                fb = np.nanmean(flux[blue])
                eb = np.sqrt(np.nansum(err[blue] ** 2)) / blue.sum()
                fr = np.nanmean(flux[red])
                # require blue flux < 20% of red continuum (if detected)
                lim = 0.2 * max(fr, 0.0)
                if fb > lim:
                    chi2 += ((fb - lim) / max(eb, 1e-30)) ** 2
                ntest += 1
                notes.append(f"blue/red cont:{fb:.2e}/{fr:.2e}")
            else:
                chi2 += 4.0          # cannot test: mild penalty
        out.append(dict(name=name, z=float(z), score=float(-0.5 * chi2),
                        prior=LINE_PRIOR.get(name, -5.0), n_tested=ntest,
                        notes="; ".join(notes)))
        out[-1]["total"] = out[-1]["score"] + out[-1]["prior"]
    # rank by data score + prior
    out.sort(key=lambda d: (-d["total"], -d["n_tested"]))
    return out


def combine_many(spectra):
    """Inverse-variance combination of several (wave, flam, err) spectra
    on the first one's wavelength grid."""
    w, f, e = spectra[0]
    for w2, f2, e2 in spectra[1:]:
        w, f, e = combine(w, f, e, w2, f2, e2)
    return w, f, e


def source_redshifts(C, specs, t0):
    """Line-based redshift per source from a confirmed-line table C.

    specs: list of spec1d tables (one per exposure, common catalog IDs);
    t0: a source table of the group (for source sizes). Returns dict
    id -> info, including `rows` = [(exposure index, row)]."""
    id2k = [{int(v): k for k, v in enumerate(A["ID"])} for A in specs]
    idcol = "id" if "id" in C.colnames else "id_a"
    t_id2k = {int(v): k for k, v in enumerate(t0["id"])}
    res = {}
    for sid in sorted(set(int(v) for v in C[idcol])):
        rows = C[C[idcol] == sid]
        ek = [(e, m[sid]) for e, m in enumerate(id2k) if sid in m]
        if not ek:
            continue
        w, f, e = combine_many([(specs[e_]["WAVE"][k], specs[e_]["FLAM"][k],
                                 specs[e_]["FLAM_ERR"][k]) for e_, k in ek])
        sg = L.source_sigma_rows(t0, t_id2k.get(sid, ek[0][1]))
        # the identifying line: the most significant one; its S/N is that
        # of the line in all exposures that confirm it (snr_line), or the
        # weakest exposure's S/N for products made before that column
        scol = "snr_line" if "snr_line" in rows.colnames else "snr_min"
        prim = rows[np.argmax(rows[scol])]
        hyps = score_hypotheses(w, f, e, float(prim["wave"]), sg)
        pair = str(rows["pair_id"][0]) if "pair_id" in rows.colnames else ""
        if "z=" in pair:
            zp = float(pair.split("z=")[1])
            best = dict(name=pair.split(" ")[0], z=zp, method="line pair")
        elif hyps:
            best = dict(name=hyps[0]["name"], z=hyps[0]["z"],
                        method="single line, companion test")
        else:
            continue
        for h in hyps:
            h["lnp_phot"] = 0.0
            h["posterior"] = h["total"]
        # margin in the same quantity as the ranking (data + prior)
        margin = (hyps[0]["total"] - max(h["total"] for h in hyps[1:])
                  if len(hyps) > 1 else np.inf)
        res[sid] = dict(z=best["z"], line=best["name"], method=best["method"],
                        lam_primary=float(prim["wave"]),
                        snr_primary=float(prim[scol]),
                        status=(str(prim["status"]) if "status" in
                                rows.colnames else ""),
                        all_conflict=bool("status" in rows.colnames and all(
                            str(v) == "conflict" for v in rows["status"])),
                        alt_sources=sorted({int(v) for a in (
                            rows["alt_sources"] if "alt_sources"
                            in rows.colnames else []) for v in
                            str(a).split(",") if v.strip().isdigit()}),
                        in_parent=int(max(rows["in_parent"])) if
                        "in_parent" in rows.colnames else 0,
                        snr_primary_min=float(prim["snr_min"]),
                        n_lines=len(rows), hypotheses=hyps, rows=ek,
                        single_exposure=bool(rows["single_exposure"][0])
                        if "single_exposure" in rows.colnames else False,
                        margin=margin,
                        ambiguous=bool("z=" not in pair and len(hyps) > 1
                                       and margin < AMBIGUOUS_MARGIN),
                        basis=_basis(best["method"], best["name"], hyps,
                                     pair, False)[0],
                        basis_detail=_basis(best["method"], best["name"],
                                            hyps, pair, False)[1])
    return res


AMBIGUOUS_MARGIN = 2.0   # ln-odds below which the best ID is "ambiguous"


def _basis(method, name, hyps, pair, with_photoz):
    """How the adopted redshift was chosen: (short, detailed) text."""
    if method == "line pair":
        return (f"line pair ({pair.strip()})",
                f"two lines at the wavelength ratio of a known pair "
                f"({pair.strip()}) fix the redshift")
    h = hyps[0] if hyps else None
    if h is None:
        return "single line", "single line"
    terms = "lines + prior" + (" + photo-z" if with_photoz else "")
    short = f"single line, best posterior ({terms})"
    rows = []
    for x in hyps:
        rows.append(f"{x['name']:>11s} z={x['z']:.4f}  posterior "
                    f"{x['posterior']:6.1f} = lnL {x['score']:6.1f} "
                    f"+ prior {x['prior']:4.1f}"
                    + (f" + photo-z {x['lnp_phot']:5.1f}" if with_photoz
                       else ""))
    detail = ("single line: each identification is scored by\n"
              "  ln L (do its companion lines appear at the expected\n"
              "  ratios?) + ln prior (how common the line is)"
              + ("\n  + ln p_phot (photo-z probability near that z,\n"
                 "    relative to the best)" if with_photoz else "")
              + "\nthe highest posterior is shown:\n" + "\n".join(rows))
    return short, detail


def apply_photoz(res, photoz_of, dz=0.05, floor=1e-4):
    """Fold photometric-redshift information into the choice between line
    identifications of single-line sources.

    For each hypothesis the photo-z probability that z lies within
    +-dz(1+z) of the hypothesis redshift is computed; relative to the best
    hypothesis, its log is added to the line evidence and prior:

        posterior = ln L(companion lines) + ln prior(line) + ln p_phot

    Hypotheses are re-ranked by this posterior, the adopted z/line follow
    the best one, and `ambiguous` is recomputed from the posterior margin.
    Line pairs are unchanged (their redshift is fixed by the pair).
    `photoz_of(sid)` returns (z_phot, z16, z84, zgrid, p) or None.
    Returns the number of sources whose identification changed."""
    from .photoz import p_at
    changed = 0
    for sid, info in res.items():
        hyps = info.get("hypotheses") or []
        info["line_lines_only"] = info["line"]
        info["z_lines_only"] = info["z"]
        if info["method"] == "line pair" or not hyps:
            continue
        pzi = photoz_of(sid)
        if pzi is None:
            continue
        ph = p_at(pzi[3], pzi[4], [h["z"] for h in hyps], dz=dz)
        top = max(ph.max(), floor)
        for h, p in zip(hyps, ph):
            h["lnp_phot"] = float(np.log(max(p, floor) / top))
            h["posterior"] = h["total"] + h["lnp_phot"]
        hyps.sort(key=lambda d: (-d["posterior"], -d["n_tested"]))
        best = hyps[0]
        if best["name"] != info["line"]:
            changed += 1
        info["z"], info["line"] = best["z"], best["name"]
        info["margin"] = (best["posterior"] - hyps[1]["posterior"]
                          if len(hyps) > 1 else np.inf)
        info["ambiguous"] = bool(len(hyps) > 1
                                 and info["margin"] < AMBIGUOUS_MARGIN)
        info["basis"], info["basis_detail"] = _basis(
            info["method"], best["name"], hyps, "", True)
    return changed


# ------------------------------------------------------------ ranking
RANK_TIERS = ("line pair", "single line, confirmed", "single line, ambiguous",
              "source ambiguous (overlapping traces)", "single exposure",
              "conflict between rolls", "rejected")


def candidate_tier(info):
    """Quality tier of a line source (0 = best): a line pair fixes the
    redshift; then a single line confirmed in >= 2 exposures with an
    unambiguous identification; then an ambiguous one; then a line on
    traces that overlap another source's (it may be that source's); then
    a line seen in a single exposure only; last, a source whose lines
    are all contradicted by another roll (`combine` status conflict: not
    seen where the other roll should have seen it)."""
    if info.get("all_conflict") or info.get("status") == "conflict":
        return 5
    if info.get("single_exposure"):
        return 4
    if info.get("alt_sources"):
        return 3
    if info.get("method") == "line pair":
        return 0
    return 2 if info.get("ambiguous") else 1


def candidate_rank(zinfo, rejected=None):
    """Rank (1 = best candidate) of every source with a confirmed line, by
    tier and then by the S/N of the identifying line; sources with only
    rejected candidates (`rejected`: id -> S/N, or id -> (number of failed
    tests, S/N)) follow, those closest to passing first. Returns
    {id: (rank, tier)}."""
    good = sorted(zinfo, key=lambda i: (candidate_tier(zinfo[i]),
                                        -float(zinfo[i].get("snr_primary",
                                                            0.0)), i))
    out = {i: (r + 1, candidate_tier(zinfo[i])) for r, i in enumerate(good)}
    def key(i):
        v = rejected[i]
        nf, snr = (v if isinstance(v, (tuple, list)) else (0, v))
        return (int(nf), -float(snr), i)
    rej = sorted((i for i in (rejected or {}) if i not in out), key=key)
    n = len(out)
    for r, i in enumerate(rej):
        out[i] = (n + r + 1, len(RANK_TIERS) - 1)
    return out
