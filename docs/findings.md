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
python grism_extract.py detect data/L2 -o outputs   # ~40 s per grism exposure
python grism_extract.py trace  data/L2 -o outputs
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
| blue edge row offset LO | −533.7 − 29.2u − 1.5v | 0.2–0.35 px |
| trace length (blue → red edge) | ≈ 836–841 px | 3 px (g8), 18 px (g7, two outliers) |

- DX runs from about +4 px at x = 0 to about −65 px at x = 4088. Together with the x-dependence of LO, this means the grism
  frame is rotated and scaled slightly relative to the direct-image WCS (as expected, since tweakreg was skipped and the
  grism optics are anamorphic).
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

Command: `python grism_extract.py calibrate data/L2 -o outputs` (~15 s per exposure).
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
