# Handover: Roman grism redshift tools

This note records the project plan agreed so far, so work can continue in a new chat session.

## Starting a new session

Paste something like this into the new chat:

> Continue the Roman grism project. Clone https://github.com/brantr/roman-grism-analysis and read HANDOVER.md, then download the data from the Google Drive folder it lists and start on step 1 of the plan.

## Key locations

| Item | Location |
|---|---|
| GitHub repo | `brantr/roman-grism-analysis` (https://github.com/brantr/roman-grism-analysis) |
| Data (Google Drive folder, named "L2") | https://drive.google.com/drive/folders/1sSfilc91ETSQoactY-m1OcChG3Yq9gn_ |
| Folder ID | `1sSfilc91ETSQoactY-m1OcChG3Yq9gn_` |

### Data access notes
- The folder holds matched **Level 2 ASDF** products: Roman WFI **grism** exposures and **F106** direct images. More filters will be added over time, so check the folder again during the work.
- The previous session could not reach the files. The shell's network allowlist blocked `drive.google.com`, and the Google Drive connector could not see the folder.
- Fix applied by the org owner: Organization settings → Capabilities → Code execution → network egress, with these allowed domains:
  `drive.google.com`, `drive.usercontent.google.com`, `docs.google.com`.
- Folder sharing should be "Anyone with the link" so `gdown` works without signing in:
  `pip install gdown --break-system-packages && gdown --folder https://drive.google.com/drive/folders/1sSfilc91ETSQoactY-m1OcChG3Yq9gn_ -O data/`
- **Never commit data files to git.** Keep them in `data/`, which is listed in `.gitignore`.

## Git rules (required)
- Before committing, run `git config user.name brantr` and `git config user.email brant@ucsc.edu`.
- Never commit or co-author as Claude. Don't add `Co-Authored-By` lines or any Claude session information to commit messages.

## Goal
Combine Roman WFI slitless grism data with direct (flux) images to:
1. Work out, **from the image data alone and without an input catalog**, which grism traces belong to which sources in the direct image.
2. Extract spectra and estimate redshifts.
3. Let a person check the matches and redshifts by eye in a GUI.

Matching to the team's own photometric catalogs comes later. The user may do it themselves or ask for it.

## Decisions so far
- **Data:** real flight data, Level 2, ASDF format (read with `roman_datamodels` / `asdf`), in DN/s (rate images, not flux calibrated). The direct images are also Level 2 and are said to be "on the same grid" as the grism images. Check from the WCS and metadata whether they share a pointing or are dithered.
- **Orientations / roll angles:** work these out from the file metadata, then group exposures by orientation automatically.
- **Calibration:** a full flux calibration is not needed for redshifts from lines, because the wavelength comes from position along the trace. The breaks and Lyα science need the right continuum shape, though, so use **a sensitivity-curve shape × a fitted scale factor**, with the scale tied to broadband photometry from the direct images. With enough bright sources, the sensitivity curve itself can be fitted from the data.
- **Trace and dispersion model:** reference files probably exist, but **start empirically from bright isolated sources**:
  - trace position and tilt from bright stars
  - wavelength zero point from the sharp edges of the grism throughput, stellar features, and later bright emission-line sources
  - check against the reference files once they're available, and keep a calibration-version flag on every result
- **Science targets:**
  - Hα (z ≈ 0.5–1.9)
  - [OIII] λ5007 (z ≈ 1.0–2.9, plus Hβ and λ4959)
  - Lyα at high z (z ≈ 7.2–14.9)
  - continuum breaks: Balmer/4000 Å (z ≈ 1.5–3.8) and the Lyman break at high z
  (Grism coverage is roughly 1.0–1.93 µm.)
- **Output catalogs:** both a **FITS table** and a **CSV**. The FITS file also holds the redshift probability curves (P(z)) and the extracted spectra. The CSV holds only the scalar values: ID, RA/Dec, x/y, matched trace(s), z_best, errors, line IDs and S/N, alternative solutions, flags, scale factor, and calibration version.

## Planned code
1. **`grism_extract.py`: detection, trace modelling, matching and extraction**
   - Detect sources and build a segmentation map from the F106 image (photutils), producing our own source list.
   - Fit the empirical trace model from bright isolated sources.
   - Predict every source's trace footprint, then forward-model the whole grism image as the sum of all sources' spectra (like Grizli or pyLINEAR; check whether either already supports Roman's grism and could be reused).
   - Score each trace-to-source association, and keep every plausible match with a probability rather than forcing one.
   - Subtract each target's neighbours' contamination, then extract 2D cutouts and optimally weighted 1D spectra with a wavelength solution.
   - Flag traces from sources outside the direct image and traces running off the detector edge.
   - Work in the detector frame on the unresampled L2 images, and model the structured grism background with care.
2. **`grism_redshift.py`: redshift fitting**
   - Fit templates plus emission lines to the spectra, together with the multiband photometry from the direct images.
   - Report the full P(z), and handle the single-line ambiguity (Hα / [OIII] / Lyα) using extra lines, a drop in flux blueward of Lyα, and colours.
   - Combine several roll angles where they exist.
3. **GUI, after the scripts work.** PyQt + pyqtgraph is the leading choice; Bokeh/Panel is the alternative if remote use matters.
   - Linked views: direct image, grism image with predicted trace boxes, 2D cutout before and after contamination subtraction, and the 1D spectrum with photometry and the model.
   - Click a source to jump to its trace, and use a redshift slider with live line markers.
   - Accept/reject a source with keyboard shortcuts, and save verdicts to FITS and CSV.

## First steps for the new session
1. Download the data into `data/`, and add `.gitignore` (data/, *.asdf, outputs).
2. Inspect the metadata: detector chip(s), optical element, units, exposure time, pointing, roll angle, and WCS (gwcs). Find out whether the grism and F106 exposures share a pointing, and whether a zeroth-order image is visible in the grism data.
3. Detect sources and build a segmentation map in F106.
4. Find bright isolated traces, then fit trace offset, tilt and length as a function of detector position.
5. Commit progress regularly using the git rules above.

## Known risks
1. **Single roll angle:** a lone emission line with no continuum can belong to several sources along the dispersion direction, because a shift in source position looks the same as a shift in wavelength. Use the line's height across the trace and its shape, the candidate sources' colours, and extra roll angles wherever they exist.
2. **Wavelength zero point** without reference files: any error shifts all redshifts (Δz/(1+z) = Δλ/λ). Check against the reference files early.
3. **Contamination from sources outside the direct image** and traces cut off at the detector edge.
4. **File sizes:** full-detector L2 ASDF files are large, so keep them out of git.
