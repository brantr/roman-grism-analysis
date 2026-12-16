# Findings log

## 2026-12-10 — Data download and metadata inspection (plan steps 1–2)

Script: `scripts/inspect_metadata.py data/L2 --csv outputs/metadata_summary.csv`

### Data in the Drive folder "L2"
- `grism/`: GRISM exposures 7 and 8 (visit 0106101001001002001), 190.2 s each, MA table SP_190_12.
- `imaging/`: F106, F146, F158 and F213, two exposures each (11 and 12).
  Exposure times are 192.9 s (IM_193_11), except F146 at 151.8 s (IM_152_9).
- Every exposure has a `_cal.asdf` file (~210 MB) and a small `_wcs.asdf` file.
- All files are from detector WFI01 (one SCA), with full 4088×4088 science arrays.
- Program 1061 (commissioning, CAR 169.3, "Mosaics and Dithers"), observed 2026-10-26/27.
- Calibration software: romancal 1.2.0, CRDS context roman_0104.pmap.

### Calibration state
- Grism: `flat_field` and `tweakreg` were SKIPPED. `photom` is COMPLETE, but the photometry conversion is `None`.
- Imaging: `flat_field` and `tweakreg` are COMPLETE.
- No unit tag in the metadata. Values are treated as DN/s.
  Median sky levels (DN/s): grism ≈ 0.72, F106 ≈ 0.22, F146 ≈ 0.77, F158 ≈ 0.24, F213 ≈ 1.10.
- Because tweakreg was skipped for the grism, its WCS is uncorrected, so the sub-pixel grism-to-direct offsets are only
  approximate. The offset should be measured from the data itself (trace fitting).

### Pointing and orientation
- **Single roll angle**: every exposure has roll_ref = 164.86° and PA_aperture = 104.79°.
  Detector +x points to PA ≈ 15.0° and +y to PA ≈ 104.7°. Pixel scale is 0.1102″.
- **Shared pointing**: mapping each detector centre through the WCS (direct pixel → sky → grism pixel) gives offsets of at most ~1 px.
  Exposures 7/8 and 11/12 differ by a sub-pixel dither (SUB2), with |Δ| ≈ 0.8 px.
  The direct images are therefore on the same grid as the grism images, to within a pixel.
- Because there is only one roll, the single-line ambiguity risk (HANDOVER risk 1) applies to all of this data.

### Grism trace, first look (grism #7 vs F106 #11)
- Dispersion runs along detector **+y or −y**. Traces are near-vertical with a small tilt.
- The full first-order trace is ≈ 850 px long, which fits 1.0–1.93 µm at ≈ 11 Å/pix.
- Cross-correlating the grism with the F106 image boxcar-smeared along y (850 px) gives the
  **trace centre ≈ (Δx, Δy) = (−17, −96) px** from the source position in the direct image.
  For example, the trace of the isolated star at (1714, 759) runs over y ≈ 250–1090 at Δx ≈ −22.
- The Δx offset changes across the field by tens of pixels (e.g. ≈ −35 px near x ≈ 2230).
  Step 4 needs a field-dependent trace model.
- Which end is blue is not yet known. The throughput edges of bright stars should settle it.
- **Zeroth order**: none detected so far. A correlation of high-pass-filtered images shows only the zero-shift peak,
  which comes from detector defects shared by both frames, and no other significant peak. This check should be repeated
  with DQ masking and around very bright stars.
- A large fan-shaped scattered-light / ghost structure covers the top of the grism frame (x ≈ 2900–3500, y > 3400).
  Mask it or model it separately.
- The brightest F106 stars are saturated and show diffraction spikes. They are poor choices for trace calibration;
  use moderately bright, isolated, unsaturated stars instead.

## 2026-12-10 — Source detection and empirical trace model (plan steps 3–4)

Commands:
```
python grism_extract.py detect -i data/L2 -o outputs   # ~40 s per grism exposure
python grism_extract.py trace  -i data/L2 -o outputs
```
Code is in `romangrism/` (`io.py`, `detect.py`, `trace.py`). Every result carries `CALIB_VERSION = "empirical-v0.1"`.

### Exposure pairing
Each grism exposure is matched to the direct exposure in every filter with the closest WCS centre:
grism 7 ↔ direct exposure 11, grism 8 ↔ direct exposure 12 (offsets ≤ 0.25 px). No resampling is needed.

### Detection (F106 reference)
- photutils: two-pass Background2D (64-px boxes, sources masked on the second pass), 2.5σ, 7 px minimum, deblending.
- 3537 sources (grism 7 pairing) and 3582 (grism 8 pairing).
- Forced photometry in F146/F158/F213 uses the same segmentation (segment and r = 2, 4 px aperture fluxes, DN/s),
  and counts saturated pixels in each band.
- Outputs: `outputs/sources_wfi01_g000N.fits` and `outputs/segm_wfi01_g000N.fits`.
- The stellar sequence is clean: concentration (r2/r4 aperture flux) ≈ 0.875. In F106−F158 vs F158−F213 the stars form a
  tight sequence separate from the galaxies. This is a high-latitude field, so only about 80 point sources have their whole
  trace on the detector.

### Trace geometry (u = (x − 2044)/2044, v = (y − 2044)/2044; source at (xs, ys) in the direct image)
Fitted per exposure with clipped polynomials. Grism 7 and grism 8 agree to within the errors.

| Quantity | Model (grism 7) | Scatter |
|---|---|---|
| trace x offset DX | −30.67 − 34.32u − 0.19v + … (quadratic) | 0.04 px |
| tilt dx/dy | −0.0060 + 0.0004v − 0.0060u | < 0.001 |
| blue edge row offset LO | −533.7 − 29.2v − 1.5u | 0.2–0.35 px |
| trace length (blue → red edge) | ≈ 836–841 px | 3 px (g8), 18 px (g7, two outliers) |

- DX runs from about +4 px at x = 0 to about −65 px at x = 4088 (dDX/dx ≈ −1.7 %), and LO changes with y
  (dLO/dy ≈ −1.4 %). So the grism frame is scaled slightly relative to the direct-image WCS in both axes (as expected,
  since tweakreg was skipped and the grism optics are anamorphic). (Corrected: an earlier version of this table had the
  u and v coefficients of LO swapped. Polynomial coefficients are stored in the order x0y0, x0y1, …, x1y0, ….)
- Both trace ends are **sharp throughput cutoffs**. The edges are measured at the strongest gradient and refined to the
  half-height crossing. The old "50 % of peak" red edge (+145) tracked the stars' falling continua, not the bandpass edge.
- Only first-order light is used. No zeroth order has been found yet.
- Star samples: about 15 bright stars for geometry (saturated direct-image stars allowed, because their dispersed traces are
  not saturated). For each star, the flux of other sources along the same columns must be < 30 % of its own.

### Wavelength solution
- **Blue end = low y.** The sign comes from the colour regression below, and is consistent between the exposures.
- **Primary solution:** the bandpass edges are placed at the nominal grism limits, 1.00 and 1.93 µm (Roman WFI reference
  information), with a linear dispersion between them:
  `λ(y) = 1.00 µm + D · (y − ys − LO(xs, ys))`, where **D = 11.18 Å/px (g7) and 11.05 Å/px (g8)**.
  Nominal is ≈ 10.8 Å/px (R = 461 λ/µm per 2 px).
  The zero-point uncertainty is set by how well the true edge wavelengths are known: a few nm, i.e. a few pixels.
- **Independent check from the filters:** for stars approximated as power laws, a per-row regression of
  ln(grism counts / F106) against the F158/F106 colour measures ln(λ/λ_F106) at each row, with no dependence on the grism
  sensitivity (F106 = 1.060 µm, F158 = 1.577 µm centres). Results:
  - It confirms the blue end is at low y.
  - Dispersion = 15.4 ± 2.6 (g7) and 7.5 ± 2.3 (g8) Å/px, mean ≈ 11 ± 2. This agrees with the edges, but the precision
    is poor: only 16 usable unsaturated stars, with a narrow range of colours.
  - Its zero point is about 0.2 µm redder than the edge solution. That is most likely a systematic from treating stellar
    SEDs as power laws (real near-IR stellar SEDs are curved), so this method is **not** used as an anchor.
- **Next improvement:** fit each star's F106/F146/F158/F213 photometry with real stellar templates (e.g. Pickles or
  PHOENIX), then fit the sensitivity curve and the wavelength zero point together against the grism traces. Later, check
  against bright emission-line galaxies and the official reference files.

### Outputs (not committed; in `outputs/`)
- `trace_wfi01_g000N.json`: model coefficients, edges, wavelength solution and colour check
- `tracestars_wfi01_g000N.fits`: per-star measurements
- `traceprofs_wfi01_g000N.npz`: stacked profiles for the wavelength sample
- `trace_wfi01_g000N.png`: diagnostic plots

(The trace step's quick edge-based wavelength estimate now uses the official per-SCA edge wavelengths;
the calibrated solution is from the `calibrate` step below.)

## 2026-12-10 — Wavelength and sensitivity calibration from multiband photometry (`calibrate` step)

Command: `python grism_extract.py calibrate -i data/L2 -o outputs` (~15 s per exposure).
Calibration version: **`empirical-v0.2`**.
Code: `romangrism/sensitivity.py`, `romangrism/calibrate.py`, `romangrism/refdata.py`.

### Reference data added (`romangrism/refdata/`, sources noted in each file)
- WFI01 effective areas (v8, 2024-03-01): F106, F146, F158, F213, grism 1st and 0th order.
  From github.com/RomanSpaceTelescope/roman-technical-information.
- Per-SCA grism edge wavelengths (coating witness) and the field-centre grism dispersion table (TVAC2), from the same repo.
- BT-Settl low-resolution dwarf models (logg 4–5.5, Teff ≤ 12000 K, −2 ≤ logZ ≤ 0), from github.com/mfouesneau/pystellibs.

### Photometric consistency
- The direct-image L2 files carry `photometry.conversion_megajanskys` (≈ 6 % uncertainty); the grism files do not.
  Combined with the official effective areas, the conversions imply a gain of **1.70–1.74 e⁻/DN in all four filters**
  (spread ~1 %). So the image calibration and the official throughputs are consistent, and gain = 1.72 is adopted.
- BT-Settl templates fit the four-band photometry of 73 unsaturated stars well. The per-band zero-point corrections from the
  stellar locus are < 1 %.
- More than half the stars are M dwarfs (Teff < 3600 K), which is typical at high latitude.
- The official curves predict a **zeroth order at only 0.4 %** of the first-order throughput, which explains why it isn't
  seen.

### Wavelength calibration
- The two official sources disagree on the grism edges by ~1 %. The SCA01 edge table gives 0.99682 / 1.92314 µm; the v8
  effective-area curve's 50 % points are 1.008 / 1.908 µm. With the measured edge separation of 836–842 px, these imply
  dispersions 1.5 % either side of the official 1.085 nm/px. **The edges alone can't fix the scale.**
- Instead, stars were fitted using only rows ≥ 60 px inside the edges. The model is template × official grism area ×
  wavelength map, with a smooth quadratic throughput correction and a free scale per star.
  - The 2D χ²(λ_edge, dispersion) surface has a long degenerate valley: the stars pin the wavelength near mid-trace but
    not the scale, and there are several local minima.
  - At fixed official dispersion, the **M dwarfs (strong broad H₂O bands) give the blue edge at 0.9975 µm (grism 7) and
    0.9900 (+0.0025/−0.0125) µm (grism 8)**, consistent with the official edge table (0.99682 µm) to ≲ 0.5 %.
  - K/G stars have no strong features, and they push the zero point to the edge of the scan (≤ 0.95 µm), because a stretch
    in wavelength trades against the sensitivity shape. **They are not used for the zero point.** The "all stars" result
    is pulled off by them.
  - With the blue edge fixed, the M dwarfs constrain the dispersion only weakly (10.4–10.8 Å/px, degenerate with the smooth
    correction).
- **Adopted mapping:** the blue edge is at the measured edge row LO(xs, ys), at λ = 0.99682 µm (edge table, confirmed by the
  M dwarfs). λ(r′) is then obtained by integrating the official dispersion table (1.08–1.09 nm/px).
  - This predicts the red edge at 1.905–1.911 µm at the measured trace length, which matches the v8 effective-area red edge
    (1.908) but not the edge table's 1.923.
  - Example fits (M dwarfs, 3000–3300 K) reproduce the water-band shape and the red cutoff well (`calib_*.png`).
- **Systematic error budget:** the zero point is good to ≈ ±40 Å (0.4 %); the dispersion to ±1.5 %. At the red end that is
  ≲ ±15 nm, i.e. Δz/(1+z) ≲ 0.8 %. To be tightened with emission-line galaxies (several lines per object) and the official
  reference files.

### Sensitivity (measured / official 1st-order response; ±5 px extraction aperture)
- Inverse-variance-weighted and clipped over 28 stars per exposure (`outputs/sensitivity_wfi01_g000N.fits`):
  - **0.95 ± 0.03 from 1.15 to 1.88 µm**, with no significant structure; both exposures agree.
  - The ratio falls to ≈ 0.8 at 1.0–1.1 µm. However, the 8 stars brightest at the blue end show a blue/mid ratio of
    0.96–0.98, so most of the apparent blue deficit comes from faint stars, where local background errors dominate.
    The blue end is therefore uncertain at the 0.8–0.97 level until the background is modelled properly (forward model).
- So for continuum work, the official grism curve × ~0.95 (with this aperture) is a good first sensitivity model. The
  absolute scale is tied to the imaging photometry through the L2 conversions.

### Outputs (not committed)
`calib_wfi01_g000N.json` (gains, offsets, zero-point scans, adopted solution), `sensitivity_wfi01_g000N.fits`,
`calib_wfi01_g000N.png`, `wavecal_chi2_scan.png` (2D χ² surfaces from the exploration).

### Next steps
1. Forward-model the full grism image: every source's trace, using the segmentation-map morphology, the trace model, the
   adopted wavelength map, and a template SED fitted to its four-band photometry. Include a proper structured background.
   This fixes the faint-source background bias and gives contamination estimates.
2. Find bright emission-line galaxies (multiple lines) to test the dispersion directly.
3. Matching and extraction (`grism_extract.py` steps that remain), then `grism_redshift.py`.

## 2026-12-10 — Forward model of the full grism image (`model` step)

Command: `python grism_extract.py model -i data/L2 -o outputs` (~30 s per exposure; the first run also fits the zeroth order).
Code: `romangrism/forward.py`, plus `trace.fit_zeroth_order`.

### What is modelled
- **Every detected source (≈ 3550 per exposure)**:
  - Its spectrum is a log-linear interpolation of f_ν between the F106, F158 and F213 band centres, in absolute units via
    the L2 conversions.
  - It is dispersed with the trace model (DX, TILT, LO) and the adopted wavelength map.
  - The response is the official grism curve × 0.95.
  - Morphology is the source's F106 segmentation stamp. Saturated stars use an empirical PSF (median of 22 bright
    unsaturated stars).
- **Wavelength-dependent PSF:** bright traces widen from σ ≈ 1.26 px at 1.05 µm to 1.45 px at 1.85 µm. The model adds a
  cross-dispersion blur σ_extra = 0.44 px · √((λ/1.06 µm)² − 1) relative to the F106 morphology.
- **Zeroth orders (detected!):** compact images at **Δx = −20.3 − 23.8u − 1.1v, Δy = −1384.0 − 17.5v − 2.1u px** from the
  source (u, v as above).
  - Fit scatter is 0.5 px in x and 0.9 px in y, from 33 stars (grism 7) and 28 stars (grism 8); the two exposures agree to
    0.4 px.
  - Flux is **0.32 % of the total first-order counts** (scatter 0.12–0.19 %); the official 0th/1st curve ratio is 0.41 %.
  - These are compact spots that can mimic emission lines in other sources' traces. Sources above the top edge
    (y up to ≈ 4088 + 1384) can put zeroth orders on the detector.
- **Background:** a column-structured model (masked median per column in 128-row blocks, smoothed 3 px in x). This
  captures the vertical streaks.
- **Bright-source refinement** (top 400 by predicted counts, plus saturated sources):
  - Gauss–Seidel least-squares amplitudes, with first and zeroth orders sharing one amplitude.
  - Cross-dispersion re-centring measured from the grism itself: typical shift 0.15 px, a few up to 3–4.5 px.
  - Median fitted amplitude 0.97–0.99 relative to the photometric prediction, i.e. the photometry predicts the grism
    fluxes well.

### How well it fits
- Blank sky: robust residual/error = **1.07**, i.e. at the noise level once streaks are removed.
- Bright traces (model > 10 DN/s): Σ|residual| / Σmodel = **0.17–0.20**. All traces (> 1 DN/s): 0.31–0.33.
  Before zeroth orders, blur and re-centring these were 0.37–0.46 and 0.44–0.51.

### Known limitations / remaining residuals
- **Dispersed diffraction spikes and halos** of the brightest stars are not modelled. They produce the fan and diamond
  patterns, notably a large one at the top centre from a very bright star at the top edge.
- **A few bright, very extended sources** (segment areas 8000–57000 px, e.g. (2643, 1907) and (412, 3215)) have a compact
  core trace in the grism that the dispersed F106 footprint doesn't reproduce. The amplitude fit is degenerate between the
  deblended pieces. These need a multi-component model (core + extended) or direct 1D profile fitting.
- Interpolated photometric SEDs miss spectral features, so emission lines and breaks remain in the residuals. That is
  intended: the next stage fits them.

### Per-source flags added to `sources_wfi01_g000N.fits`
- `fm_scale`, `fm_refined`, `fm_xshift`, `fm_counts_total`.
- `frac_on_detector` (and `flag_edge` = < 90 % of the trace on the detector): about 490 sources per exposure.
- `contam_ratio`: other sources' model flux in the source's own first-order footprint, divided by its own. Medians by
  F106 flux:

  | F106 flux (DN/s) | median contam_ratio |
  |---|---|
  | > 100 | 0.25 |
  | 20–100 | 1.0 |
  | 5–20 | 3.0 |
  | < 5 | 9 |

  So faint sources need model-based decontamination (not just masking).
- `zeroth_on_detector`.
- `outputs/unmodelled_wfi01_g000N.fits` lists positive, dispersion-aligned residual features: about 210, mostly spike
  and halo residuals plus the extended-source cores. Those touching the top or bottom edge are off-image-source
  candidates.

### Outputs (not committed)
`fmodel_wfi01_g000N.fits` (MODEL, BACKGROUND, RESIDUAL, MASK), `zeroth_wfi01_g000N.json/.fits`,
`unmodelled_wfi01_g000N.fits`, `fm_full_g0007.png`, `fm_xprofiles.png`, `zeroth_order_stack.png`.

### Next steps
1. Extraction: for each source, data − background − (model of all other sources) → 2D cutout → optimal 1D spectrum
   with the adopted wavelength solution and errors (include contamination-model uncertainty).
2. Trace-to-source association scores, using the model (each source's predicted trace vs residual line features).
3. Multi-component models for the few bright extended sources; dispersed diffraction spikes for the brightest stars.

## 2026-12-10 — Extraction and emission-line candidates (`extract`, `lines` steps)

Commands: `python grism_extract.py extract -i data/L2 -o outputs` (~35 s per exposure);
`python grism_extract.py lines -i data/L2 -o outputs` (~15 s).
Code: `romangrism/extract.py`, `romangrism/lines.py`.

### Extraction
- For each source:
  - sci = data − background − (forward model of **all other** sources, incl. zeroth orders).
  - A trace-following cutout on the original pixels (integer column windows, no resampling), half-width
    from the source size (5–25 px).
  - Optimal 1D extraction using the source's own model as the cross-dispersion profile at each row.
  - Variance = err² + (0.10 × subtracted contamination)².
- Rows are r′ = y − ys − LO(xs, ys), from −20 to 859, so all spectra share the adopted wavelength map.
- `spec1d_wfi01_g000N.fits` holds one row per source with these arrays (880 elements each):
  - `WAVE`; `COUNTS`, `COUNTS_ERR` (DN/s/row); `FLAM`, `FLAM_ERR` (erg/s/cm²/Å via the adopted response)
  - `MODEL` / `FLAM_MODEL` (forward-model prediction)
  - `CONTAM` (subtracted contamination, same weighting)
  - `COVERAGE` (fraction of the profile on good pixels)
  - `SIDEBAND`, `SIDEBAND_ERR`: the same extraction of the full residual in windows beside the trace. Source light
    can't appear there; unmodelled structure can.
- All 3537 / 3582 sources extracted.

### Validation (the two exposures are independent)
- 3010 sources matched between exposures.
- Normalised differences (g7 − g8)/σ have robust σ = **0.97–1.00** at all brightness and contamination levels (1.13 for
  the brightest clean sources); 0.4 % are beyond 5σ. So the errors, including the contamination term, are realistic.
- Integrated fluxes of bright clean sources agree to 0.6 % (scatter 4.4 %).
- Caveat: both exposures share one pointing, so a contamination-model bias would cancel in this test. An independent
  check was made: extracted / photometry-predicted flux for faint (unrefined) sources is **flat at 0.83–0.88 for
  contamination ratios 0–10**, so no contamination-dependent bias is seen. The constant 0.85 means the photometric
  prediction runs ~15 % high for faint sources (normalisation, not contamination). To be refined (fit faint-source
  amplitudes, or apply a global factor).

### Emission-line candidates
- Method:
  - Gaussian matched filter on (spectrum − running-median continuum), with the line width set by the source's
    extent along y; S/N > 5.
  - Rejected if more significant with a 4× wider kernel (broad structure).
  - Rejected if the sideband shows a feature (S/N > 3, or > 30 % of the line amplitude).
  - Rejected if the local residual-structure map (robust |residual/err| in a 31-px box) is > 1.5 — this catches the
    dispersed diffraction spikes of the bright stars.
  - Must be confirmed in both exposures within 25 Å.
- Funnel: ≈ 2400 → ≈ 310 per exposure → **124 confirmed lines; 112 in 105 non-stellar sources**, spread across the field.
  The g7 − g8 wavelength difference is 5 ± 9 Å (< 1 px).
- **Line-pair identifications** (4 sources):
  - **Hα + [OIII] at z = 1.3266** (id 1276 at (3308, 1629); both lines narrow and clean in both exposures). Its observed
    wavelength ratio matches the rest ratio to +0.09 % ± 0.04 %. That is consistent with the adopted wavelength map and
    disfavours the 1.5 %-larger dispersion implied by the edge table. One object can't separate dispersion from zero
    point, though.
  - [OIII] + Hβ at z = 1.145 and 1.753, and Hα + [SII] at z = 1.100. These are close pairs and weaker identifications.
- Most candidates are single lines (Hα / [OIII] / … ambiguity; for the redshift step).
- **Caveat:** a few candidates near the right edge at high y (x > 3700, y > 2800) show a repeating sharp-plus-broad bump
  pattern, probably unmodelled spike structure that the tests don't fully catch. Candidates need visual vetting (GUI).
- Outputs: `line_candidates.fits` / `.csv` (both exposures' IDs, RA/Dec, wavelength, S/N in each exposure,
  diagnostics, z if Hα / z if [OIII], pair ID); `line_candidates_g0007.png`.

### Next steps
1. `grism_redshift.py`: templates + lines fitted together with the four-band photometry; full P(z); combine both
   exposures; resolve single-line ambiguity using continuum, colours and the Lyman/Balmer breaks.
2. Visual-inspection GUI (PyQt + pyqtgraph) over these outputs.
3. Model refinements: faint-source amplitude normalisation; dispersed diffraction spikes; multi-component models for
   bright extended sources.

## 2026-12-10 — Inspection GUI and rest-frame plotting

- **`grism_gui.py`** (PyQt6 + pyqtgraph); usage and keys are in the README.
  - Linked views: F106 overview (click to select), F106 cutout with segmentation outline, rectified 2D spectra for both
    exposures (data − bkg / contamination model / cleaned), and the 1D spectra.
  - Redshift control: spin box, hypothesis menu, or click a feature + line key. Verdicts (good / maybe / bad + comment)
    are saved immediately to `outputs/inspection.fits/.csv` and reloaded.
  - Tested headless: navigation, shortcuts, line keys (a picked 13064 Å feature + `o` → z = 1.6085), verdict saving and
    reload. Typing in the comment box does not trigger shortcuts.
- **Convention: spectra are plotted in REST wavelength**, using the line redshift. An observed axis is shown on top in
  static plots; `r` toggles in the GUI.
- **`romangrism/zguess.py`**: line-based redshift per line source.
  - A line pair, if identified, is used. Otherwise the strongest line is tested as Hα, [OIII]5007, [OII], [SIII]9531
    and Lyα. Each hypothesis predicts companion lines with allowed flux-ratio ranges; [OIII]5007 requires
    [OIII]4959 at 0.25–0.42; Lyα requires little flux blueward.
  - A number-count prior (Hα > [OIII] > [OII] > [SIII] > Lyα) picks the default.
  - Result: 99 of 105 sources are flagged **AMBIGUOUS** (data margin < 2), as expected for single lines. In practice the
    companion test mainly rules out [OIII] and [SIII].
- **`romangrism/plotting.py`** + `scripts/plot_line_candidates.py` → `outputs/line_candidates_rest.png`.
  - In the rest frame, id 1276's [OIII] and Hα sit on their markers.
  - Several automatic "pair" IDs (e.g. 2815, 2155, 2387) clearly don't line up. Their strongest features are probably
    unmodelled structure near the right edge, so they need vetting in the GUI.

## 2026-12-11 — Incomplete filter sets, dithers and any number of exposures

### What happened before
- **Missing filters:** the code hard-coded F106 (detection) and F146/F158/F213 (star selection, colour check, template
  fits, forward-model SEDs). With F106 only, the trace step crashed (`KeyError: 'apflux4_F158'`); with F158 only,
  detection crashed (`KeyError: 'F106'`).
- **Dithers:** each grism exposure took the direct exposure with the closest WCS centre per filter, and treated
  catalog pixel positions as grism pixel positions. That works here only because the offsets are ≤ 0.25 px.
  - A real dither would shift every trace. The per-exposure trace fit would absorb a pure shift, hiding the problem.
  - Forced photometry would be wrong: the reference band's segmentation map was applied to other filters' images
    without resampling.
  - Each grism exposure got its own catalog and IDs.
  - Repeated direct exposures were not coadded.
  - The line search and the GUI assumed exactly two exposures.

### What the pipeline does now (`romangrism/frames.py`)
- **Groups:** exposures are grouped by detector and roll angle (e.g. `wfi01_pa164p9`).
- **Reference frame:** within a group, the reference-filter exposure closest to the grism exposures defines the frame.
  - Reference filter: `--ref` if available, else F106, F129, F146, F158, F087, F184, F213, F062, in that order.
- **Resampling and coadding:** every direct exposure (any filter, any dither) is resampled onto the reference frame
  through its WCS, then coadded per filter with inverse-variance weights (`direct_<group>_<filter>.fits`).
  - Resampling is bilinear with normalised weights, so bad pixels don't spread NaNs.
  - The WCS is evaluated on a coarse grid without bounding boxes and interpolated.
  - Two F106 exposures resample onto each other to 0.08 px (the WCS accuracy), and coverage loss equals the input's own
    1.1 % bad pixels.
- **One catalog per group** (`catalog_<group>.fits`, `segm_<group>.fits`): forced photometry on the coadds, so all
  grism exposures share IDs. Each `sources_<exposure>.fits` has positions mapped into that grism frame through the WCS
  (`x`, `y`) and keeps the reference-frame positions (`x_ref`, `y_ref`) for stamps.
  - Sources outside the grism footprint but inside the direct coverage are kept, so their traces are modelled as
    contaminants.
- **Forward model:** stamps come from the reference-frame coadd, shifted into each grism frame. The integer part moves
  the stamp; the fraction goes into the dispersion kernel.
- **Any filter set:**
  - Star selection uses the reference band.
  - The colour check uses the two filters inside the grism range with the longest lever arm; with fewer than two, the
    blue end is assumed (WFI01 orientation) and flagged in `trace_*.json`.
  - Template fits use any ≥ 2 of F106/F129/F146/F158/F184/F213; with fewer, the official solution and the default
    throughput ratio are adopted and noted in `calib_*.json`.
  - Forward-model SEDs interpolate whatever filters exist (one filter → flat f_ν).
  - Effective areas for all 18 detectors and all filters are packaged (`roman_effarea_v8_allSCA.npz`).
- **Any number of exposures:**
  - With ≥ 2 exposures, lines are confirmed by ID when found in ≥ 2 of them. With one exposure, candidates need
    S/N ≥ 7 and are flagged `single_exposure` (not confirmed).
  - Output is `line_candidates_<group>.fits/.csv`; with a single group `line_candidates.fits` is also written.
  - The GUI takes `--group` and shows every exposure (three 2D panels each for ≤ 2 exposures, cleaned only for more).
    Verdicts go to `inspection_<group>.fits/.csv`.
- **Output names:** exposure names gain the visit if exposure numbers repeat across visits.

### Real data rerun (two F106 exposures now coadded)
- 5218 sources (was ≈ 3550 per exposure from single exposures).
- The trace geometry and the zeroth-order solution are unchanged within their errors (DX, LO, tilt and length
  coefficients agree to ≤ 0.1 px). Throughput ratio 0.94–0.96. The catalog maps into the grism frames with
  (−0.25, −0.49) px, as expected.

### Correction: the M-dwarf zero-point check is not robust
- With the new catalog, grism 7's M-dwarf scan moved to the edge of the grid, driven by one star.
- A jackknife (now in `calib_*.json`: leave-one-out minima, jackknife error, influential star IDs) gives ±400–500 Å
  with ~11 M dwarfs per exposure. **The earlier statement that the M dwarfs confirm the edge table to ≲ 0.5 % was too
  strong.**
- The adopted wavelength solution never depended on it. It rests on:
  - the official per-SCA edge wavelengths
  - the measured trace edges (consistent between exposures to < 1 px)
  - the dispersion table
  - the Hα + [OIII] galaxy (z = 1.327; observed line ratio within 0.09 % of the rest ratio)
- Stars whose traces lie within 30 px of a detector edge are now excluded from the check.

### Line search: two new rejection tests
- The deeper catalog exposed two artefact families among the strongest candidates:
  1. **Edges of bright neighbours' traces** under a faint source (e.g. contamination ratio 775). New test:
     `contam_feature_ratio` — a feature or sharp step in the subtracted contamination at the line position larger than
     half the line is rejected.
  2. **Features fixed on the detector** (dispersed diffraction spikes etc.) crossing many sources' traces. They showed
     up as candidates in several sources at the same detector x. New test: `n_shared` — a candidate is rejected if
     another source has a candidate (S/N ≥ 4) within 4 px in x and 8 px in y on the detector. A real line belongs to
     one source.
- Real data now: **52 lines in 52 galaxies** (was 207 in 188 before these tests). The strongest are now mostly compact,
  narrow lines over flat continua in both exposures. The z = 1.327 galaxy survives with its [OIII] line (its Hα is at
  S/N ≈ 5, just below the threshold in one exposure).

### Stress tests (all run end to end: detect → trace → calibrate → model → extract → lines)

| Input | Result |
|---|---|
| Real data (2 grism, 4 filters × 2 exposures) | 5218 sources; 52 lines in 52 galaxies |
| **Large dither** (synthetic) | see below |
| **Grism + F106 only** | runs; blue end ASSUMED (flagged); template checks skipped (noted); 50 line galaxies |
| **Grism + F158 only** (no F106) | runs after making the stellar locus band-adaptive (see below); trace solution matches the full-filter run to 0.04 px (x) and 0.08 px (edge row); zeroth order to 0.1 px; 37 line galaxies |
| **Single grism exposure** | runs; lines flagged `single_exposure` (S/N ≥ 7, not confirmed); GUI shows one exposure; 34 candidate galaxies |

**Large-dither test** (synthetic): all direct images shifted by (+40, −25) px (exposure 11) and (−30, +55) px
(exposure 12), with the WCS shifted to match. That puts the two direct exposures ~107 px apart, and both ~47 px from
the grism. Compared with the real run:
- offsets recovered: (−69.8, +80.8) px between direct exposures; catalog → grism (−40.0, +25.3) px
- trace DX and LO constants: same to 0.005 px; zeroth-order offsets to 0.2 px
- source positions in the grism frame: median difference 0.10 px
- F106 and F158 photometry: agree to 0.5–0.7 %
- extracted spectra: (real − dither)/σ has robust σ = 0.09 per row; integrated grism flux ratio 0.999 (median)

**Band-adaptive stellar locus:** stars were selected with a fixed concentration window (0.84–0.91) tuned to F106.
The stellar locus is at 0.855 in F106 but 0.785 in F158 (broader PSF), so with F158 alone no stars were found and the
trace step failed. `trace.stellar_locus()` now measures the locus from the brightest unsaturated compact sources in the
detection band (peak ± max(0.025, 3 × MAD)). It is used for trace stars, calibration stars, the empirical PSF, the line
table's `is_star`, and the GUI.

**Line search edges:** two "lines" at ≈ 19050 Å were the red cutoff of the trace. Candidates are now searched only
between the adopted blue edge and the predicted red edge (`calib_*.json`), 200 Å inside each.

## Run-time warnings audit (issue #7)

The full pipeline now runs with no warnings, even with `python -W always`.
Each warning was traced to its source and checked for any effect on the
results:

- **photutils 3.x deprecations** (`npixels`, `nlevels`, `progress_bar`,
  `xcentroid`/`ycentroid`, `segment_fluxerr`). The code now uses the new
  names on photutils ≥ 3.0 and the old ones before that. The catalog is
  identical.
- **astropy `nan_treatment='interpolate'`** in the detection smoothing.
  These NaNs only occur in bad-pixel regions larger than the kernel. They
  were already set to 0 and masked from detection, so this one warning is
  silenced, with an explanation in the code.
- **numpy empty / all-NaN slices.** Found in:
  - the trace edge refinement (an edge running off the measured rows);
  - the binned stellar profiles;
  - calibration row bins;
  - column-background blocks that are fully masked;
  - the trace plot.

  In every case NaN ("no data") was the intended result and was already
  handled downstream. These calls now say so explicitly, through
  `romangrism.util.nan_ok`.
- **zguess `amp/snr`.** The division is now done only where S/N is finite
  and non-zero.
- **Unclosed JSON files and an over-long FITS card comment.** Fixed.

Products before and after the change were compared:

- The catalog, trace, zeroth-order and calibration solutions, and every
  spectrum column are bit-identical, with one exception.
- The exception is `SIDEBAND_ERR`, which had a real bug: where only one
  of the two sidebands had data, the error was divided by 2 instead of 1,
  making it √2 too small. That affected about 1 % of sideband pixels.
- The line-candidate table is identical (58 lines, 52 non-stellar
  sources).

The GUI shows one remaining DeprecationWarning, raised inside pyqtgraph
itself under numpy ≥ 2.5. It goes away with a pyqtgraph update.

## Photometric redshifts (EAZY) vs grism redshifts

`grism_extract.py photoz` runs eazy-py 0.8.7 with the eazy-photoz `sfhz`
templates (corr_sfhz_13) and the F160W/TAO magnitude prior on F158. The
filter curves are built from the official WFI01 effective areas.

**Photometry.** Bright, unsaturated stars give the corrections from the
r = 4 px aperture to the segment flux: F106 1.080, F146 1.036,
F158 1.083, F213 1.141. The plain segment fluxes therefore make F213 about
6 % too faint relative to F106. The photo-z uses aperture colours with these
per-band corrections, scaled to the F106 segment flux.

**Fitting choice.** EAZY's default non-negative fit of all 13 templates
together gives χ² ≈ 1e-28 for bright sources. Four fluxes are fitted
exactly at every z, so p(z) equals the prior. With that fit, NMAD was 0.47
and the 68 % intervals were 0.7–6. Templates are therefore fitted singly,
with one non-negative amplitude each, using eazy's template-error function,
and the likelihoods are summed over templates. Median χ² is 0.7–1.6 for
3 colours.

**Results for the 52 line galaxies:**

| measure | value |
|---|---|
| median 68 % width of p(z) | Δz ≈ 1.7 |
| NMAD of (z_phot − z_grism)/(1 + z) | 0.34 |
| outliers (\|dz\| > 0.15) | 71 % |
| grism z inside the 68 % interval | 71 % |

The coverage curve sits on or slightly above the diagonal, so the p(z) are
calibrated, if slightly conservative. The large scatter reflects four
near-infrared bands at S/N ≈ 10–25, not a bias.

**Line identifications.** The photo-z disfavours the current identification
(odds below 1:5) for 9 sources:

| ID | photo-z prefers |
|---|---|
| 952, 2610, 3918, 4419, 5158 | [SIII]9531 |
| 180, 2069 | [OII] |
| 2613, 3569 | [OIII] |

These are the first candidates to re-check in the GUI. ID 4419 ([OII],
z = 2.80, against a photo-z of 0.55–0.65) is the clearest case.

## Emission-line flux sensitivity

`grism_extract.py limits` computes the line-flux sensitivity from the
search's own matched-filter noise:
σ_F = Δλ · (FLAM_ERR/COUNTS_ERR) / √(Σ k²/e²), for a Gaussian line as
wide as the source. It then checks the result two ways.

**Noise calibration.** The S/N of line-free elements has a core width of
1.064, so the errors are about 6 % too small. The tails are heavy and
symmetric: |S/N| > 5 occurs in 0.66 % of elements, against 6×10⁻⁷ for
Gaussian noise. This sets the false-positive floor that the cleanliness
tests and the two-exposure confirmation have to remove.

**5σ limits at 1.5 µm,** in 10⁻¹⁷ erg s⁻¹ cm⁻², for S/N ≥ 5 in each of
the two 190 s exposures:

| sources | 5σ limit |
|---|---|
| compact | 13.3 |
| small | 18.7 |
| medium | 27.2 |
| extended | 47.3 |
| median galaxy | 16.3 |

The combined spectrum would reach 11.5 for the median galaxy and 9.4 for
compact ones. Relative to 1.5 µm, the limits are 1.6× higher at 1.1 µm and
1.33× higher at 1.9 µm.

**Injection–recovery.** Lines were injected into 1200 galaxies (2293
trials) and the search rerun with the catalog's criteria. The completeness
is:

| sources | 50 % | 80 % | 90 % |
|---|---|---|---|
| all galaxies | 2.44 | 5.0 | 9.4 |
| compact | 1.9 | – | 3.5 |
| extended | 8.9 | – | – |

These are in units of 10⁻¹⁶ erg s⁻¹ cm⁻²; for extended sources 90 % is
not reached. Recovery is 50 % at 6.5 × σ_F of the worse exposure, and it
levels off at 95 %; the remaining loss comes from the cleanliness tests on
contaminated positions.

**Consistency.** The 52 confirmed lines have measured fluxes of 1.3×10⁻¹⁶
to about 1.5×10⁻¹⁴ (median 2.6×10⁻¹⁶). They all lie above the
compact-source limit curve.

**Comparison with the Roman HLSS reference.** The reference survey
(Wang et al. 2022) reaches 1×10⁻¹⁶ at 6.5σ, which is 1.5×10⁻¹⁷ per σ. These
two exposures give 1.9 (compact) to 2.3 (median) ×10⁻¹⁷ per σ in the
combined spectrum.

## Identifying single lines with the photo-z (issue #11)

The GUI showed the identification with the best line score, while the
photo-z panel showed a posterior that could favour a different line, and
nothing said which one was shown. The identification of a single line now
maximises one posterior:

ln P = ln L (companion lines present or absent, −χ²/2) + ln prior (line)
+ ln p_phot

p_phot is the photo-z probability within ±0.05(1+z) of each
identification, relative to the best one, with a floor of 10⁻⁴ so that a
catastrophic photo-z cannot veto the lines outright. The "ambiguous" flag
now uses the same posterior (margin < 2), where before it used the line
score alone.

On the test data the photo-z changes 7 of 52 identifications (IDs 180, 952,
2069, 2613, 3569, 4419, 5158); 18 remain ambiguous. The line table written
by `lines` is unchanged, so it stays independent of the photometry. The GUI
and the report apply the photo-z and say so ("z shown: …").

## Median-filter background (issue #9)

`--bkg median` follows the NIRCam slitless practice (EIGER, Kashino et
al. 2023; FRESCO, Oesch et al. 2023; Matthee et al. 2024; the
`nircam_grism` code of F. Sun). It runs a median along the dispersion
(71 px, with a 10 px hole), then masks pixels with S/N > 3 and runs it again.
Roman's dispersion is lower than NIRCam's: a 71 px kernel is about
770 Å, against a line FWHM of about 2–3 px.

Comparison on the test data (2 exposures, same line tests in both modes):

| | forward model | median filter |
|---|---|---|
| sources with confirmed lines | 52 | 57 |
| lines | – | 59 |
| in common | 39 | 39 |
| only in this mode | 13 | 18 |

The common lines agree in wavelength to 0.1 Å (median). Cases worth a
look:

- **ID 1752** (model only). Its "Hα" sits where a bright neighbour's
  contamination begins. The median mode finds it in exposure 1 (S/N 16)
  but not in exposure 2. It is probably an artefact of the contamination
  edge.
- **ID 4419.** The strongest feature, at about 14 500 Å observed, is a
  compact round blob in both exposures. It looks like an unmodelled zeroth
  order of a source above the detector edge, not an emission line, and it
  is correctly not in the line list.

The median filter costs about 35 s per exposure (two passes, NaN-aware
median by sorting). The two modes fail in different places: the model fails
where the model is poor (sources outside the image, ghosts), and the
median filter where continua change quickly (trace ends, bright
neighbours' trace edges). Agreement between the two is a useful
confidence check.

## Several roll angles

The test data has a single roll (PA 164.9°), so a second roll was
simulated (`scripts/simulate_roll.py`) to exercise the multi-roll code:

1. Every L2 file is copied with the detector rotated by Δθ = 30° about its
   centre. The new WCS is a rotation composed with the original forward
   transform, so pixel → sky stays exact: the sky positions agree to
   0.000″ and the round trip is good to ≤ 0.0003 px. `roll_ref` is
   increased by Δθ and the exposure numbers by 10.
2. The roll-2 direct images are the rotated (interpolated) originals.
3. The roll-2 grism images are the forward model of the roll-2 catalog
   (with the roll-1 trace, calibration and zeroth order), plus the roll-1
   background, Gaussian noise at the error array's level and 43 injected
   emission lines (`truth_lines.fits`).

Interpolation smooths the noise of the rotated direct images, so roll 2
detects more sources (9926 against 5218). This is an artefact of the
simulation, not something to expect of real data.

Results of running the whole pipeline on both rolls (`outputs_tworoll`):

- **Trace and calibration.** Roll 2 is measured independently: 26 stars,
  trace length 840 px (roll 1: 836–842). Its response ratio is 0.88 (roll
  1: 0.94–0.96); the interpolated direct images are a likely cause.
- **Association.** 3879 of the 5218 roll-1 sources are matched in roll 2,
  with a median separation of 0.017″.
- **GUI and report.** Each source shows 4 exposures in 2 rolls, labelled
  PA 164.9° and 194.9°. The fitted dispersion directions on the sky are
  104.7° and 135.2° E of N.
- **Injected lines.** They are present in the roll-2 spectra with 95 % of
  the injected integrated flux, but no roll-2 line passes all the tests
  at the injected wavelength. There are two reasons:
  1. **Wavelength offset.** The lines come out ≈ −25 Å (about 2 px) from
     where they were injected. The roll-2 trace measurement places the
     blue end of the trace (`lo`) 3.0 px from the roll-1 trace that was
     used to render it, and the wavelength scale is tied to that edge.
  2. **Broader lines.** The rotated, interpolated direct images make
     broader monochromatic line images, so the peak S/N per exposure is
     lower (often < 5).

  So `combine` finds no line in both rolls, though the stacked spectra show
  the lines. The simulation exercises the geometry, association, stacking
  and display. It is not a fair test of line recovery.

What this suggests for real multi-roll data: the wavelength zero point of
each roll rests on its measured trace edge, and a 2–3 px error in that
edge shifts every wavelength by 20–30 Å. Lines detected in both rolls
should be used to measure, and remove, the offset between rolls before
merging (the merge tolerance is 25 Å).

### Cross-roll calibration, evidence and the field catalog

`combine` now does what the previous paragraph suggests, and more. On the
simulated two-roll data:

**Wavelength offset.** Roll 2 is offset by **+32.6 ± 1.8 Å**, from 24
lines (median mode: +32.4 ± 2.3 Å, from 18 lines). At 10.87 Å/px that is
3.0 px, exactly the difference between the trace edge measured on roll 2
(`lo` −530.9) and the roll-1 edge used to simulate it (−533.9). The offset
is now removed before lines are merged or spectra stacked, and the GUI and
the report show every roll on the primary roll's wavelength scale.

**Cross-roll evidence** (forward-model mode, 70 non-stellar lines):

| status | injected lines | other lines |
|---|---|---|
| multi-roll | 4 | 0 |
| confirmed | 38 | 1 |
| single-roll | 1 | 18 |
| conflict | 0 | 8 |
| rescued | 0 | 0 |

- **Injected lines.** 42 of the 43 lines injected into roll 2 (copies of
  roll-1 lines) are now multi-roll or confirmed; before this change, 0
  were found in both rolls. The remaining one falls where roll 2 has no
  usable spectrum.
- **Conflicts.** All 8 are roll-2 lines that roll 1 contradicts. The
  simulated roll 2 has no real lines other than the injected ones, so
  these are artefacts, and flagging them as conflict is correct.
- **Single-roll.** These lines are in sources or at wavelengths that the
  other roll does not cover.
- **Why a systematic term is needed.** Without the 20 % systematic in the
  flux comparison, 5 injected lines were called conflicts. One of them
  (ID 4064) differs by only 5 %, but was formally 16σ off at its high S/N.

**Rescues.** The forward-model run rescues none. ID 485 is a near-case:
it failed the structure test in roll 1 but passed every test in roll 2,
so roll 1 confirms it.

The median-filter run rescues 7 lines:

- 3 are injected lines that failed only the shared-position test in roll
  2 and are clean in roll 1 — the intended case.
- 4 are not injected lines. In this simulation the roll-2 continuum is
  built from roll 1's forward model, so continuum artefacts of the median
  filter can appear at the same wavelength in both rolls. Real rolls do
  not share artefacts that way, so the simulation cannot tell whether
  these 4 are real. Rescued lines should be vetted by eye.

**Field catalog.** 11 265 sources: 5218 from roll 1 and 6047 seen only in
roll 2. Roll 2's excess is mostly the over-detection caused by its
interpolated direct images. Six of these roll-2-only sources have lines.
The brightest, ID 1001251 (S/N 55), is an edge where a bright neighbour's
contamination begins.

These sources are now listed, shown and reported, but the other roll
cannot test them. They have no spectrum there, because extraction only
covers each roll's own catalog. A forced extraction of field-catalog
sources in every roll would close that gap.

## Line-source purity audit (December 2026)

Inspecting the 2D residual at every confirmed line showed that most of the
58 "confirmed" lines on the test data were not emission from their source.
The two test exposures are at the same pointing, so detector-fixed
artefacts repeat in both and pass the two-exposure confirmation. What they
were, and the test that now removes each:

| artefact | how it looked | test |
|---|---|---|
| hot pixel with a WARM-flagged cross (centre DO_NOT_USE) | a compact 8σ "line" next to a masked pixel, in both exposures | WARM etc. added to the bad-pixel mask; `masked` (profile coverage < 0.7) |
| unflagged hot pixel | a single 15–20σ pixel, neighbours at noise | `spike` |
| a neighbour's trace start | the contamination steps from 0 to a plateau within a few rows; the model's edge is off, leaving a bump at S/N 30–80 on a faint source | contamination edge in `contam_feature` |
| narrow peak on a broad feature's flank | a 'line' a few rows from a broad residual | `broad` (near broad) |
| feature on several overlapping traces | same detector position in other sources | `shared`, now kept by the one trace it is centred on |
| fragment of a large galaxy | small segment touching a big one, traces overlapping | `fragment` |
| line light beside the source's trace | own window not dominant | `off_trace` |

Spectra whose residuals scatter more than their errors have their S/N
scaled down (median scale 1.3 on the test data).

Results:

- Test data (after rerunning from `detect` with the new DQ mask):
  4816 sources (was 5218: detections on hot-pixel crosses are gone),
  **8 lines in 8 galaxies** (was 58). Each was checked in the 2D residual:
  compact, centred on its trace, unmasked.
- Simulated second roll (`data/L2_sim`, Gaussian noise, injected lines):
  9 lines, of which 7 are injected; the old tests gave 22, of which 4
  were injected. The 18 others were mostly neighbours' trace edges
  (S/N 30–80).
- The S/N shown is now `snr_line`, the identifying line's S/N over the
  confirming exposures. On the test data it agrees with the independent
  flux measurement to ~10 %. The old flux measurement took the largest
  amplitude within ±2 rows, which biased faint fluxes high; it now uses
  the amplitude at the line.

## Recovering real lines: injection test and track audit (December 2026)

The purity tests above left 8 line galaxies on the test data. To see how
many real lines they lose, `scripts/inject_lines.py` put 400 lines, with
each source's own morphology, into the real exposures at known
wavelengths and fluxes, and the pipeline was rerun from `model`.

| expected S/N (worst exposure) | n | confirmed, first purity tests | confirmed now |
|---|---|---|---|
| 5–7 | 37 | 8 % | 22 % |
| 7–10 | 48 | 31 % | 60 % |
| 10–15 | 67 | 21 % | 69 % |
| 15–25 | 71 | 30 % | 77 % |
| > 25 | 110 | 24 % | 83 % |

Another 38 lines (about 10 %) are now kept on an overlapping trace that
lists the true source in `alt_sources`. Only 2 of 400 went to a wrong
source without that note.

What was wrong:

- **`shared`** rejected most real lines. A real line lies on every trace
  that crosses it, and with ~4800 sources on one detector a pixel has
  ~0.75 other traces within ±1 px, so a real line was nearly always
  "shared". The line now goes to the trace it is centred on if that is ≥ 1
  px closer than any other. If not, the traces cannot be told apart with
  one roll: the line is kept once, flagged with the alternatives, and a
  second roll resolves it.
- **`structure`** at 1.5 rejected bright real lines. Only 1 % of injected
  lines have structure > 2, against 80 % of all candidates on the real
  data. The threshold is now 2.
- **`masked`** at 0.7 coverage was too strict once WARM pixels are masked
  (the hot-pixel crosses it was guarding against are masked now): 0.5.
- **`off_trace`** used the centroid of the light within ±2 half-widths,
  which is noisy for large galaxies. It now uses the feature's own
  position (the centroid within 3 px of its brightest column).
- **`fragment`** now keeps a line on a deblended piece when the line is
  clearly on the piece's own trace, not the parent's.
- **`broad`** needed S/N(4× kernel) > S/N; now > 1.2 × S/N.
- **`contam_feature`** was tightened from 0.5 to 0.15: 0.7 % of injected lines
  have a ratio > 0.1, while the trace-edge artefacts in the simulation
  have 0.17–0.7.
- A new test, **`elongated`**, rejects features more than 5 rows longer
  than their source is tall (1 % of injected lines). On the real data
  these have a slow rise over ~15 rows and a sharp end and lie in the top
  third of the detector, where zeroth orders of sources above the field
  (dy ≈ −1384 rows) land. They are most likely those zeroth orders.

Result on the test data: **22 lines in 20 galaxies** (was 8). On the
simulated second roll: 27 lines, 20 of them injected; of the other 7,
about half are injected lines kept on an overlapping trace.

**Track audit** (`scripts/audit_tracks.py`): of the ~170 000 track rows
in each exposure, 79 % are explained by the model of a catalog source and
13 % are under-modelled (a source whose grism flux exceeds the prediction
from its direct-image colours). 1.5 % have no catalog source: mostly
pieces of light inside another source's segment (blends whose model puts
the light elsewhere), a few undetected faint sources, and one track from a
source off the detector edge. 4.8 % are detector-column artefacts at the
detector edges. Of 378 tracks with S/N > 20, 298 are modelled and 56
under-modelled; 14 have no source, 11 of them blends.

## Zeroth orders and V patterns fitted out (December 2026)

The V-shaped features are zeroth orders of very bright stars. The lower-
left one has its bright core at (723, 181), exactly where star 4349's
zeroth order lands (its source is 1384 rows above). The upper-right one's
core is at about (3230, 3520), so its star is about 1384 rows above that,
outside the field. Both are symmetric about a column, but they are not
copies of one another. The arms are curved; their apexes are about 100
rows below the cores; the opening angle differs, about 57° from the
columns at the ends of the upper-right arms and about 62° for the
lower-left (the "47° in both" measured first came partly from the
upper-right's inner arm pairs). A single template therefore cannot be
fitted to both, and two instances are too few for an NMF of the pattern.
Each V is instead modelled by its own symmetric part (the smaller of each
pixel and its mirror image, smoothed), which removes the pattern and keeps
light on one side only, such as sources and lines.

The small zeroth orders are fitted with three NMF modes built from 50–100
moderately bright, isolated zeroth orders in each exposure. Fitted
amplitudes are 1.4–2× the forward model's prediction for bright sources:
the throughput fraction measured from star cores misses the light in the
teardrop and the knot. Seventeen zeroth orders per exposure from sources
outside the field are fitted too.

`features` (new step) writes `mask_<grism>.fits`. Per exposure: about 125
zeroth orders fitted (45 with free amplitudes, 80 at their predicted
flux), 17 out-of-field zeroth orders, 2 V patterns; 3.0 % of pixels are in
V footprints and 2.1 % are masked where the fit leaves more than the noise
(3×3 mean residual > 1σ).

Effect: on the test data 7 lines (172, 335, 861, 1719, 1895, 2783, 4250).
Injection test: 193 of 400 confirmed on their own source and 36 more
attributed to an overlapping trace with the right source as the
alternative (205 and 39 before). The difference is lines injected inside
the masked V footprints (about 30 of the 47 now "not found"; before,
19 of these were rejected by the bright-feature test).

**Mask shape (revised).** The first masks were fragmented and not
symmetric. The footprint came from a lightly smoothed map at 3σ, so the
faint outer arms broke into islands; and the masked pixels were chosen one
by one (3×3 mean > 1σ), so noise peaks and one-sided leftovers of other
sources' traces made scattered, lopsided specks. Now the footprint is built
from a map smoothed by ~4.5 px, with gaps closed, holes filled and small
islands dropped, keeping only pieces whose mirror sides agree (two
unrelated traces at mirror positions had been taken for part of the
pattern), and it is symmetric. Leftovers are judged on a 1.5 px-smoothed
residual (> 1σ of the sky noise, a > 5σ excess); in a V only leftovers
present on both sides count, and they are cleaned into smooth regions; a
zeroth order is masked whole or not at all. Masked pixels fell from 2.1 %
to 0.9 %, and the injection test improved: 220 of 400 lines confirmed on
their own source (193 with the first masks, 205 before the features step),
plus 37 on an overlapping trace with the right source as the alternative.
The test data still give the same 7 lines.

## Are traces assigned to the right sources? (December 2026)

Tested directly on the test data (`scripts/check_traces.py`), without the
forward model or the extraction: the continuum along each source's
predicted trace and its centroid across the dispersion.

- Only 589 of 4816 sources (12 %) have a predicted continuum S/N > 10
  summed over the whole trace in one exposure. The per-pixel noise is
  0.05 DN/s; the stacked trace of galaxies with F158 = 10–30 peaks at
  0.004 DN/s per pixel and that of F158 = 3–10 at 0.001. Most sources'
  2D cutouts and 1D spectra are therefore noise in a single exposure.
- Of the 225 visible sources that are isolated, 96 % have a measured
  trace S/N > 5 and 89 % also lie within 2 px of the predicted column;
  the offset is +0.2 ± 0.7 px and varies by 0.2–0.5 px over the detector;
  measured / predicted continuum is 0.93.
- Stacks of galaxies too faint to see singly (predicted S/N 1–3 and 3–10,
  600 each) peak at 0 px, while stacks at random offsets are flat: their
  traces are at the predicted place too.
- The simulated second roll with a borrowed catalog gives the same
  (offset +0.1 ± 0.7 px, 84–85 % found).
- In the track audit, 92 % of the track length in the image is matched to
  a catalog source's model.

The trace is offset across the dispersion from its source by −65 to +4 px
depending on position (`dx` in `trace_<grism>.json`), and the zeroth order
by −44 to +3 px (and −1384 rows); both are fitted per exposure from stars
and applied.

So on the test data the assignments are right. On other data the same
script shows, per exposure, whether they are; a wrong geometry (few
geometry stars, a misaligned borrowed catalog) shows as a non-zero or
position-dependent offset. Bright tracks without a source there are mostly
from sources outside the direct-image coverage ("no direct coverage" in
the track audit).

## Diffuse light from bright-star patterns (December 2026)

Source 4251 in the full data set (4257 in the test set, same position)
lies on a faint trace crossed by the lower-left V pattern's arm beyond its
fitted footprint, and by a dark wedge of background (~50 px across) at
about (1230, 650). The background model follows columns only (medians in
128-row blocks), so it cannot follow such diagonal or compact structure;
the forward model knows nothing of it. Its steps and bumps entered the
faint spectrum and the line search: the [SIII] identification there was
contradicted by the other roll (`combine` status *conflict*).

Now: (1) `features` also subtracts a diffuse-light model (masked medians
in 16 px boxes, smoothed to ~50 px); (2) the line search rejects lines
where that subtracted light changes along the trace by more than half the
line's peak (`diffuse`): 214 of 958 candidates with S/N ≥ 5 on the test
data, 2 of 400 injected lines; (3) sources whose lines the other roll
contradicts rank last among the line sources.
