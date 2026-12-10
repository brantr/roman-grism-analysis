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
