# Roman grism analysis

Tools for Roman WFI slitless grism data. The pipeline:

- finds every source in the direct images;
- works out where each source's spectrum lands on the grism detector, from
  the images alone (no input catalog);
- models and removes the overlapping spectra of neighbours;
- extracts 1D spectra, searches them for emission lines and estimates
  redshifts.

An interactive GUI lets you inspect and vet the results.

`HANDOVER.md` has the original plan. `docs/findings.md` is the detailed
log of measurements, tests and caveats.

## Quick start

```bash
pip install -r requirements.txt            # add --break-system-packages if pip asks
                                           # (includes the SSC grism optical model, see step 2)
gdown https://drive.google.com/drive/folders/1sSfilc91ETSQoactY-m1OcChG3Yq9gn_ -O data/

python grism_extract.py detect    -i data/L2 -o outputs
python grism_extract.py trace     -i data/L2 -o outputs
python grism_extract.py calibrate -i data/L2 -o outputs
python grism_extract.py model     -i data/L2 -o outputs
python grism_extract.py features  -i data/L2 -o outputs   # zeroth orders / V patterns
python grism_extract.py extract   -i data/L2 -o outputs   # median-filter (_mf) and forward-model spectra
python grism_extract.py lines     -i data/L2 -o outputs
python grism_extract.py limits    -i data/L2 -o outputs   # optional: line-flux sensitivity
python grism_extract.py combine   -i data/L2 -o outputs   # only with several roll angles
python grism_extract.py photoz    -i data/L2 -o outputs   # optional: EAZY photo-z

# optional: line search on the forward-model spectra instead (products without _mf)
python grism_extract.py lines     -i data/L2 -o outputs --bkg model

python grism_gui.py -i data/L2 -o outputs                    # inspect and vet

# reports (see "Reports" below)
python scripts/plot_line_candidates.py -i data/L2 -o outputs -n 0 --per-page 1 --landscape  # PDF, one source per page
python scripts/plot_line_limits.py -o outputs                # line-flux sensitivity figure
python scripts/plot_photoz_specz.py -o outputs               # photo-z vs grism redshift figure

# checks (after extract/lines; see "Testing the line search" and
# "Auditing the grism tracks" in section 9)
python scripts/check_traces.py -i data/L2 -o outputs         # are the traces assigned to the right sources?
python scripts/audit_tracks.py -i data/L2 -o outputs         # every bright track: its source or why none
python scripts/inject_lines.py -i data/L2 -o outputs --out data/L2_inj --n 400   # known lines (then rerun
                                                             # model..lines on a copy; see section 9)
```

`-i` is a directory of L2 `*_cal.asdf` files, searched recursively. `-o` is
where products go. Run the steps in order: each step reads the previous
step's products.

**Parallel processing.** `trace`, `calibrate`, `model`, `features` and
`extract` work on the grism exposures in parallel processes. `-j N` / `--jobs N` sets how
many; by default half the CPUs (at most 8), limited to what the memory
allows (about 3 GB per process in `model` and `extract`, 2.9 GB measured).
Each exposure's messages are printed together when it finishes.

**Terminal output.** Each stage shows a progress bar with the elapsed time
and an estimate of the time left, then a few summary lines, for example:

```
calibrate: 18 exposure(s) on 7 processes
calibrate [████████████░░░░░░░░░░░░░░░░] 8/18 · 51s · ~1m04s left
calibrate: 18 of 18 exposure(s) done in 113s
calibrate: finished in 1m54s · details in outputs/logs/calibrate.log
```

Everything else (per-exposure messages, warnings) goes to
`<outdir>/logs/<step>.log` (`<step>_mf.log` for the median-filter steps). `-v` /
`--verbose` prints it all on the terminal instead.

**When an exposure fails or lacks inputs.** These steps carry on with the
other exposures and end with a summary of what failed (with the error) or
was skipped (with the step to rerun); the command then exits with status 1.

**Exposure names.** Products are named after the detector and exposure
number, e.g. `wfi01_g0007`. When exposure numbers repeat (several visits or
passes), the name adds as many trailing digits of the visit ID as it takes
to make every name unique, e.g. `wfi01_v001001002001_g0001`.

Neither the data (`data/`) nor the products (`outputs/`) are tracked in git.

### What the input can contain

The input directory may hold any mix of grism and direct-image L2 exposures:

- any subset of filters;
- several dithers or visits;
- several detectors or roll angles.

Exposures are grouped by detector and roll angle, for example
`wfi01_pa164p9`. Roll angles within 0.5° of each other form one group, so
164.94° and 164.96° are not split by rounding. Within a group, all direct
exposures are resampled onto one reference frame and coadded per filter.
A single source catalog is built from the coadd, so source IDs are common
to every grism exposure in the group.

**Grism exposures without direct images at their roll.** Such a group
borrows the direct images and catalog of the group whose reference frame
covers its detector best (`detect` prints the coverage):

- the donor's direct exposures are resampled onto the borrowing group's own
  frame (its first grism exposure's WCS), so source images have this
  roll's orientation, as the forward model needs;
- the donor's segmentation map is resampled the same way (nearest pixel);
- the donor's catalog keeps its IDs and photometry, with positions,
  bounding boxes and orientations mapped into the new frame.

Every later step then runs as usual, and `combine` matches the sources
trivially, since they share IDs. Only the part of the detector that the
donor covers has sources. A rotation also loses the donor's corners, so
for large roll differences some of the detector has no catalog.

Each roll angle is processed as its own group by every step up to
`limits`. The `combine` step then joins them: it matches sources on the
sky, merges their lines and stacks their spectra. See
[`combine`](#9-combine--several-roll-angles).

With fewer filters the steps degrade gracefully, and the outputs say so.
For example, with only one filter there is no colour information, so the
calibration falls back to the official tables and flags the result.

`--ref` chooses the reference filter, which sets the shapes and direct-image
stamps (and is the detection filter with `--detect-bands ref`). The default
is F106, then F129, F146, F158 and so on, whichever is present first.

---

## How the pipeline works

The example images below come from the test data set: one detector (WFI01)
at one roll angle, with two grism exposures and two exposures each in F106,
F146, F158 and F213. All of them can be regenerated with
`python scripts/make_readme_figures.py -i data/L2 -o outputs`.

```mermaid
flowchart LR
  A[L2 direct images] --> D[detect]
  B[L2 grism images] --> T[trace]
  D --> T --> C[calibrate] --> M[model] --> E[extract] --> L[lines] --> G[GUI]
  D --> M
  E --> LIM[limits]
  L --> LIM
  D --> P[photoz]
  L --> P
  L --> R[line-candidate PDF]
  P -.-> R
  P -.-> G
```

`limits` and `photoz` are optional. They feed the reports and the GUI when
they have been run.

### 0. The data

![Direct F106 coadd and one grism exposure](docs/images/01_direct_vs_grism.png)

**Left panel:** the F106 direct image.

**Right panel:** the same field through the grism. Every source becomes a
vertical streak about 840 px long, because the grism disperses light along
detector *y* with blue at the bottom. Near the top right, the brightest star in the
field throws large diffraction and ghost structure. Streaks from
neighbouring sources overlap wherever sources share a detector column.

Before relying on the headers, `scripts/inspect_metadata.py` gives a quick
summary of all the exposures: filters, detector, roll, pointing offsets.

### 1. `detect` – coadds and the source catalog

(`romangrism/frames.py`, `romangrism/detect.py`)

1. **Group the exposures** by detector and roll, and pick a reference frame
   for each group.
2. **Resample every direct exposure** onto that frame through its gwcs WCS.
   The interpolation is bilinear with normalised weights, so bad pixels
   (from the DQ flags) leave holes instead of spreading.
3. **Coadd each filter** with inverse-variance weights. Output:
   `direct_<group>_<filter>.fits`.
4. **Detect sources** on a combination of all the filters (`--detect-bands
   all`, the default). Each coadd is background-subtracted, converted to Jy
   and weighted by its inverse variance, so a source bright in any filter is
   found, including red sources that are faint in F106. The image is
   smoothed, thresholded at 3.5σ (`--nsigma`) over at least 7 pixels
   (`--npixels`), and blended sources are deblended (contrast 0.005,
   `--deblend-contrast`; a lower contrast separates more neighbours but
   splits more extended galaxies). `--detect-bands ref` detects on the
   reference band alone, at 2.5σ by default. The two defaults give the same
   purity: on the test field the combined image finds 7125 sources against
   4816 for F106 alone, with about as many detections on the negated image
   (11 against 7), and 9 confirmed line galaxies against 7. The combined image and its noise map
   are saved as `detection_<group>.fits`; the catalog header records the
   bands (`DETBANDS`). Changing the detection renumbers the catalog, so
   verdicts saved in the GUI for an older catalog do not carry over.
5. **Measure** position, shape and segment photometry (DN/s) for each source
   in every available filter, with the reference band for the shapes and
   the direct-image stamps. Output: `catalog_<group>.fits` and
   `segm_<group>.fits`.
6. **Map positions into each grism exposure** through the WCS. Output:
   `sources_<grism>.fits`, which keeps both the grism-frame `x`, `y` and the
   reference-frame `x_ref`, `y_ref`.

Dithers are handled here: the WCS takes care of offsets between exposures,
and nothing downstream assumes the exposures are aligned.

#### Sources outside the detector (issue #15)

Sources just off the detector still put light on it. The first order of a
source up to about 570 rows above or 440 rows below the field lands on the
detector, and so does the zeroth order of a source up to about 1400 rows
above it (the zeroth order falls 1365-1404 rows below its source). These
offsets come from the official optical model (order 1, 0.95-1.95 µm) and
from the zeroth-order fits of `calibrate`. Uncatalogued, such sources leave
unmodelled traces and zeroth orders in the residual.

`detect` therefore pads the reference frame (`--pad auto`, the default) by
up to 1444 px above, 479 px below, 45 px left and 138 px right of the
detector, rounded up to whole 64-px background boxes. The padding is filled
from direct imaging that covers it:

- the group's own exposures, where dithers reach past the detector edge;
- **context exposures**: direct exposures of other detectors at the same
  roll in `--input`, and any exposures in a `--context` folder (for example
  a neighbouring pointing). Context exposures only fill pixels that the
  group's own exposures leave uncovered (map `NCTX` in
  `direct_<group>_<filter>.fits`; `NEXP` counts the group's own exposures).

Each pad is trimmed to the imaging there is, and a pad narrower than 32 px
is dropped. With no context imaging (as in the test field) the frame stays
the detector and every product is as before. `--pad none` turns padding
off; `--pad T,B,L,R` sets the pads in pixels, and a trailing `!` keeps them
even where nothing covers them.

The catalog column `coverage` says where each source sits: `own` (the
group's imaging; a science target) or `context` (context imaging only). A
`context` source is a **contaminant only**: it is modelled in `model` and
`features`, but not used to calibrate (`trace`, `calibrate`), not extracted
(its `spec1d` rows stay empty) and not searched for lines. `x_ref`,
`y_ref` are pixels of the padded frame; the reference detector's pixel 0
is frame pixel (`PADX0`, `PADY0`), recorded in the catalog and coadd
headers.

`features` and `lines` flag a compact residual as the zeroth order of a
source outside the field only if the place that source would be is not
covered by any direct imaging. Where it is covered, the source is in the
catalog and its zeroth order is modelled.

**Test (cropped catalog).** The test field has no imaging beyond the
detector, so the padding was tested by cropping. Copies of the direct
exposures were made with the top 1100 and bottom 400 rows flagged
`DO_NOT_USE` (`scripts/crop_direct.py`), and the uncropped exposures were
given as `--context`. The
science region is then rows 400-2988. The crop takes out of the catalog
the sources whose first orders reach rows 400-840 and 2415-2988 and whose
zeroth orders land in rows 1600-2415. Results in the science region,
against the uncropped run:

| run | sources | median \|R\|/σ, % > 5σ (all / zeroth band) | confirmed lines |
|---|---|---|---|
| full catalog (main) | 7125 | 0.695, 0.067 % / 0.695, 0.115 % | 5 |
| cropped, no padding | 4464 | 0.697, 0.164 % / 0.696, 0.129 % | 13 (3 of the 5, and 10 spurious) |
| cropped + context padding | 4458 science + 2672 context | 0.695, 0.067 % / 0.695, 0.115 % | 5 (the same 5) |
| full, forced empty pads | 7127 | 0.695, 0.067 % / 0.695, 0.115 % | 10 of 10 over the whole field |

Without padding, the uncatalogued sources' traces raise the fraction of
> 5σ residual pixels 2.4-fold (6-fold in rows 2415-2988, reached by the
top band's first orders), and the line search turns their light into 10
spurious lines while losing 2 real ones. With the context padding, 4449 of
the 4458 science sources match the
uncropped run, and their forward-model scales agree (median difference
0, 99th percentile 4.6 %). The forced-pad run checks the bookkeeping: on
a 4344 × 6072 frame, with no imaging in the pads, it finds the same 10 lines
as the unpadded run, within 0.3 Å. Its catalog differs only near the edges
(7127 against 7125 sources), where the background mesh sees empty pads
instead of the detector edge.

Positions in the padding are mapped through the reference exposure's WCS,
extrapolated (by up to ~1400 px for the zeroth-order band). The official
optical model gives their trace geometry, and it is defined over the whole
focal plane. The zeroth-order offsets are linear fits over the detector,
extrapolated there too. Imaging of a neighbouring detector would test both.

### 2. `trace` – where each spectrum falls

(`romangrism/trace.py`, `romangrism/optmodel.py`, `romangrism/geometry.py`)

**The official in-flight optical model** (issue #14) sets each source's
trace and wavelengths. The SSC grism optical model
([GDPS_optical_model](https://github.com/RomanSpaceTelescope/GDPS_optical_model)
at commit `7a5de6c`, config `roman_wfi_grism_optmodel_20261214.yaml`,
pedigree INFLIGHT) is installed with the requirements. For every source of
every exposure, `trace`:

1. places the source in the focal plane from its RA/Dec and the exposure's
   pointing (`xfpa`, `yfpa`; not from its detector pixels, since the grism
   WCS and the model disagree by up to ~25 px on where a source sits);
2. evaluates the model's first-order trace, curvature and per-detector
   distortion included, and stores it compactly in `sources_<grism>.fits`
   relative to the source's own grism-frame position: `om_lo` (row of the
   per-SCA blue-edge wavelength, 996.8 nm on WFI01), `om_lam` (wavelength
   against row, a degree-5 polynomial, within 0.1 Å of the model) and
   `om_x` (trace centre against row, quadratic). This takes about 3 s for
   5000 sources.

Every later step reads the trace position, wavelength and dispersion of
each source from these columns (`geometry.Geometry`). On WFI01 the model's
dispersion varies from 10.78 to 11.03 Å/px over the detector; the
previous map used the field-centre table everywhere and was off by +36 Å
(median; −7 to +96 Å), up to Δz ≈ 0.015 for Hα.

The stars then measure small **corrections** to the model:

- **across the dispersion**, `dx`: the median offset of the stars'
  measured trace centres from the model; +0.46 and +0.43 px on the two
  test exposures, with 0.12–0.15 px scatter between stars (the model's
  pixels are 1-based, crpix 2044.5; 1 is subtracted, and what remains is
  this offset). A warning is printed above 1 px.
- **the bandpass edges**, as a check: the model's wavelengths at the rows
  where the stars' traces rise and fall are 9993 and 19170 Å, against the
  per-SCA edge table's 9968 and 19231 Å (the previous map gave a red edge
  of 19022 Å).

Without the model package installed, `trace` prints a warning and the
pipeline keeps the previous empirical map (below), which is also how
outputs made before issue #14 are read.

The **empirical trace geometry** is still measured from the stars, as a
check on the model and for outputs without it:

1. **Choose isolated, unsaturated stars.** Stars are found from an adaptive
   stellar locus in size–magnitude space.
2. **Measure each star's 2D spectrum** in the grism image:
   - the cross-dispersion centre Δx along the trace;
   - the tilt;
   - the blue and red edges, found from the gradient of the
     throughput-limited profile.
3. **Fit low-order polynomials over the detector** with a robust fit:
   - `DX(x, y)`, the cross-dispersion offset;
   - `TILT`;
   - `LO`, the blue-edge offset from the source's *y*;
   - `length`, about 836–842 px.

   A model-guided re-measurement then rejects stars whose window was hit by
   a neighbour's trace.

![Trace model diagnostics](docs/images/02_trace_model.png)

The top row shows the fitted Δx, blue edge and length over the detector.
The residuals in the bottom-left panel are 0.04 px rms in Δx and 0.2 px in
the blue edge. The bottom-middle panel shows the stacked stellar spectra
used to find the edges.

The pipeline also fits the **zeroth order**: a faint, compact image of each
source about 1384 px below its first-order trace, carrying about 0.3 % of
the first-order flux. It is found by stacking the residuals of bright
sources. These spots are a major source of fake "emission lines" if they are
left unmodelled.

![Zeroth-order stack](docs/images/04_zeroth_order.png)

Output: `trace_<grism>.json` (empirical models; `optmodel`: the model
version, the `dx` correction, its trend over the detector and the edge
check), `tracestars_<grism>.fits` (per star, with its residual from the
model, `om_dx_resid`), the official geometry columns in
`sources_<grism>.fits`, and `zeroth_<grism>.json`.

### 3. `calibrate` – wavelength and flux scale

(`romangrism/calibrate.py`, `romangrism/sensitivity.py`)

The **wavelength solution** is the official optical model's, per source
(step 2). The stars' spectra are fitted with BT-Settl templates whose
photometry matches the direct images, and a row shift of the model's
wavelengths is scanned (`dy`, with a jackknife over stars, by star type,
and a dispersion-scale check). The result is reported but **not applied**:
on the WFI01 test exposures the stars prefer +5 to +7 rows (~60 Å), but
that depends on the wavelengths fitted (+7 rows from 1.04–1.35 µm, −2 from
1.25–1.88 µm), so it follows the templates and the response shape rather
than the zero point. Galaxies with two widely separated emission lines
agree with the official map instead (see "Validation" below), and would be
pushed apart by the stars' shift. `calibrate.ADOPT_STAR_SHIFT` turns the
correction on.

The **flux calibration** is the in-flight absolute flux calibration from
the same package (`roman_wfi_grism_absflux_20261214.asdf`, from GRW+70 5824
and checked with AGK+81 266), per detector, 1003–1907 nm; beyond that range
the pre-flight effective area is used, rescaled to match at the ends. It is
0.91–1.08 times the pre-flight curve (with a 1.72 e/DN gain). Both
extracted `FLAM` and the forward model use it as it is: no gain and no
extra throughput factor (a VHS photometry check gives 0.95 ± 0.05, issue
#14). The stars' grism counts, compared with their templates through the
in-flight response, give 0.90–0.92 (1.2–1.8 µm), and bright sources'
fitted amplitudes in the forward model 0.91–0.92; these are reported as
checks (`median_throughput_ratio_1p2_1p8um`) and not applied.

**Validation** (WFI01 test exposures):

| | official model | previous map |
|---|---|---|
| Δz between two lines of one galaxy: source 1719, [OIII] 5008 / Hα | −0.0001 | −0.0015 |
| the same, the z ≈ 2.29 [OII] / [OIII] pair (two catalog entries) | −0.0008, −0.0024 | −0.0053, −0.0069 |
| the same, source 1804, [OII] / Hβ | −0.0017 | −0.0028 |
| stars' red edge vs the table (19231 Å) | 19165–19176 Å | 19022 Å |
| forward-model residual rms (masked sky) | 0.171–0.172 | 0.174–0.175 |
| trace check: visible traces found | 87 % | 81–93 % |

The stars' preferred +6-row shift would make each two-line Δz worse (for
example −0.0032 for source 1719). Lines injected with known wavelengths (`scripts/inject_lines.py`, 400 lines) are recovered at their injected wavelengths: median −0.3 Å, robust scatter 4.8 Å over the 217 confirmed.

![Calibration diagnostics](docs/images/03_calibration.png)

**Left:** χ² of the zero point from stellar features.
**Middle:** measured/official response for each star (grey) and the median
(black).
**Right:** one M dwarf, comparing the data with the template.

Output: `calib_<grism>.json` and `sensitivity_<grism>.fits`. With fewer than
two filters, the step falls back to the official curves and records a note.

### 4. `model` – forward model of the whole grism image

(`romangrism/forward.py`)

Every source in the catalog is dispersed onto the detector:

- **The image of the source** is its reference-band cutout: the F106 coadd
  pixels inside its segment. Saturated stars use an empirical PSF instead.
- **Its spectrum** is a smooth SED interpolated through its multi-band
  photometry.
- **The dispersion** uses the measured trace and wavelength solution, with
  the grism PSF at each wavelength (below).
- **The zeroth order** is added at its fitted offset.

**Grism PSF** (issue #17; `romangrism/psfgrid.py`, `--psf`). The stamps
are images in the reference band, so they carry its PSF, while the grism
PSF grows with wavelength (STPSF on WFI01: FWHM 1.0 px at 1.0 µm, 1.65 px
at 1.9 µm; 80 % of the light within 2.1 and 3.2 px). With an STPSF grid
(`data/psf/stpsf_grid_<detector>.npz`, made once per detector by
`scripts/build_psf_grid.py`; STPSF and its ~300 MB of data files are
needed only for that), each stamp is convolved, at six basis wavelengths
(0.95–2.00 µm, 0.25 µm apart), with a kernel that turns its PSF into the
grism PSF there, and each version is dispersed over the rows of its
wavelength, interpolating linearly between basis wavelengths. The
kernels start from the reference-band PSF measured on the stars of the
stamps' own image, which is broader than STPSF's (the combined image
blurs it); starting from STPSF's own F106 PSF made the model worse. They
reproduce STPSF's grism PSF to about 1 % and do not amplify noise. The
nearest of 5 × 5 detector positions is used for each source.
`--psf auto` (default) uses the grid when it is there, `--psf gaussian`
the earlier approximation, a cross-dispersion Gaussian blur of σ₀ ≈ 0.44
px × √((λ/1.06 µm)² − 1).

On the test exposures, against the Gaussian approximation:

| | Gaussian | STPSF |
|---|---|---|
| median \|residual\| / model on bright traces, 2–10 DN/s (g0007, g0008) | 0.153, 0.143 | 0.142, 0.134 |
| the same, > 10 DN/s | 0.172, 0.165 | 0.159, 0.167 |
| r.m.s. difference from 12 stars' cross-dispersion profiles, 1.0–1.15 / 1.25–1.4 / 1.5–1.65 / 1.75–1.9 µm | 0.032 / 0.027 / 0.046 / 0.034 | 0.023 / 0.028 / 0.040 / 0.020 |
| confirmed lines (no injections) | 11 | 10 |
| injected lines confirmed (of 400) | 215 | 212 |
| `model` run time, both exposures | 1.6 min | 3.6 min |

The stars' cores at 1.5–1.65 µm are sharper than STPSF predicts (profile
peak 0.389 against 0.342), so the PSF model is better but not yet right
there.

The amplitude of each source is then refit to the grism data with a few
Gauss–Seidel passes, together with:

- a slowly varying column background;
- small cross-dispersion re-centring for each source;
- for the bright sources (the 400 brightest and every saturated one), a
  smooth correction to the shape of the model spectrum (issue #18), as in
  grizli's refine step: the spectrum is multiplied by 1 + c₁x + c₂x² +
  c₃x³, with x the wavelength scaled to ±1 over 0.98–1.93 µm, and the
  amplitude and coefficients are fitted by weighted least squares against
  the data minus the background and every other source. The order drops to
  1 for sources whose amplitude S/N is below 100, and to 0 (amplitude
  only) below 30 or when the correction would leave 0.3–3 over the
  bandpass. On the test exposures about 105 sources take order 3 and 165
  order 1. The coefficients are kept in `sources_<grism>.fits`
  (`fm_shape`, `fm_shape_order`), so extraction and the GUI rebuild the
  same model;
- for bright stars (point-like and saturated, or > 10⁴ DN/s in the grism),
  a data-driven first-order trace in place of the stamp-based one, which
  an undersampled or saturated direct image cannot get right to better
  than ~10 %: a cross-dispersion profile per detector column, the data
  (minus background and every other source) normalised row by row and
  median-smoothed over 41 rows, times a spectrum fitted row by row by
  weighted least squares, iterated three times with > 5σ outliers left
  out (Horne 1986). Stars whose traces overlap are fitted together. The
  difference from the stamp model is kept as the `STARFIX` extension of
  `fmodel_<grism>.fits`, which extraction and the GUI add back. 84 stars
  on a test exposure; the residual on pixels where the model is 1–10 DN/s
  drops from 3.9σ to 1.1σ (rms over the noise), and above 10 DN/s from
  16.6σ to 1.6σ.

Saturated sources keep their own segment as the stamp, with only each
saturated core (pixels flagged saturated or NaN in the reference image)
replaced by the empirical PSF scaled to the unsaturated ring around it, so
the halo stays in the model. Sub-pixel trace positions are placed with a
Lanczos-3 kernel rather than linear interpolation, which blurred
undersampled cores by up to 0.5 px.

  It absorbs what is left of the SED and flux-calibration shape error: on
  the ~48 bright traces per exposure (above 5 DN/s per row), the smooth part
  of the 1D residual summed across the trace drops from 5.0–5.5 % of the
  model (median; 80th percentile ~17 %) to 3.8–4.2 % (~10 %), and improves
  for 85–89 % of them. Pixel by pixel the residuals of bright traces
  change little (15–18 % of the model), since they are dominated by the
  morphology and PSF of the direct-image stamp (issue #17). The line search
  is little affected, as it removes a local continuum anyway: with the correction, 215 of 400 injected lines are confirmed (217 without) and one more real line passes its tests on a heavily contaminated trace.

![Forward model, full frame](docs/images/05_forward_model.png)

![Forward model, zoom](docs/images/06_forward_model_zoom.png)

The model removes nearly all of the overlapping continuum. What remains in
the residual is:

- emission lines, which the smooth SEDs don't contain;
- the bright star's ghosts and spikes;
- a few sources with strong colour gradients.

Output: `fmodel_<grism>.fits` (model, residual, background extensions) and
`unmodelled_<grism>.fits`, which lists compact residual features that are
*not* tied to any source's trace.

### 4b. `features` – zeroth orders and the V patterns of bright stars

Every source's zeroth order lands about 1384 rows below it. The forward
model draws it as the source's direct-image stamp, which is not its real
shape. The real zeroth order is a short low-dispersion spectrum, about 25
rows long, that rises slowly and ends sharply at the modelled position,
with a compact knot about 30 rows below it. The knot looks like an
emission line. A very bright star's zeroth order is a large pattern
symmetric about a column: a bright core, two curved arms opening away from
the source (roughly 45–60° from the columns, depending on position) with
their apex about 100 rows on the far side of the core, and a braided
pattern along the axis. The V patterns on the test data are the zeroth
orders of star 4349 (lower left) and of a star above the field (upper
right).

`features` (`romangrism/features.py`) replaces the modelled zeroth orders
with fitted ones:

- **Zeroth orders.** An empirical template with three modes, from a
  non-negative matrix factorisation of the zeroth orders of moderately
  bright (10–3000 DN/s), isolated sources, normalised by their predicted
  flux. Each source whose zeroth order is predicted above 1 DN/s gets
  either a non-negative fit of the modes (when its predicted peak S/N is
  above 5; ±1 px and ±2 rows of shift allowed), or its predicted flux times
  the mean template. Zeroth orders of sources outside the field
  (teardrop-shaped features where they can land) are fitted the same way.
- **V patterns.** At each star whose zeroth order is brighter than
  1000 DN/s, and at each V pattern from a star outside the field (where
  its arms intersect), the column of symmetry is found by mirror
  correlation (within ±12 px, searched again from the edge of that range
  while the best shift lies on it: the detected position of a pattern
  from outside the field can be further off). The model is the pattern's own symmetric part: each pixel
  and its mirror image, the smaller of the two (light on one side only,
  such as other sources, is not part of it), smoothed by a 2 px Gaussian.
  The footprint is where this, smoothed by another 4 px, exceeds 3σ, with
  gaps closed, holes filled and islands under 2000 px dropped; only pieces
  whose two mirror sides agree to within a factor of ~3 are kept (two
  unrelated traces at mirror positions are not part of the pattern), and
  the footprint is symmetric about the axis. The patterns' shapes differ
  from star to star (arm angle and curvature depend on position), so one
  template cannot be fitted to all of them; with more bright stars, an
  NMF of the patterns would be the next step.
- **Masking.** The residual / noise is smoothed by a 1.5 px Gaussian
  (noise ~0.2), and pixels above `MASK_SIGMA` = 1 (a > 5σ excess) count
  as left over. In a V pattern, only excesses present at both mirror
  positions count (the pattern is symmetric; a one-sided excess is a
  source's); they are closed, filled, cleaned of islands under 150 px,
  grown by 2 px and kept within the footprint, so the masked region is a
  few smooth, symmetric pieces. A zeroth order is masked as a whole (its
  template's support, symmetric about its column) if at least 10 of its
  pixels are left over, and not at all otherwise.

- **Diffuse light.** Last, what is left on scales of ~50 px once every
  source's trace is masked: the arms and halo of bright-star patterns
  beyond their fitted footprints, scattered light, dark wedges. The
  column background cannot follow such diagonal structure, and it put
  steps and bumps into faint spectra that cross it. The residual is
  medianed in 16×16 px boxes (trace pixels, bad and masked pixels left
  out), smoothed over 3×3 boxes and interpolated back (not inside the
  fitted V footprints, which have their own model). The line search
  rejects a line where this subtracted light changes along the trace,
  within the line's rows ±(4σ + 10), by more than half the line's peak
  (`diffuse`): its subtraction is only as good as a ~50 px smooth model.
  On the test data this rejects 214 of 958 candidates with S/N ≥ 5, and 2
  of 400 injected lines.

Output: `mask_<grism>.fits`: `MASK` (bits: 1 zeroth order fitted, 2 inside
a V pattern's footprint, 4 masked, 8 diffuse light above 0.2σ subtracted),
`FEATURE` (the fitted images minus the modelled zeroth orders, plus the
diffuse light), `DIFFUSE` (the diffuse light alone), `FITS` (one row per fitted feature), and the
zeroth-order template (`MODES`, `ZTEMPLATE`). `extract` and `lines`
subtract `FEATURE` from the data and treat bit 4 as DO_NOT_USE. The step
is optional: without the file they run as before. After `features`, rerun
`extract`, `lines` and the later steps.

### 5. `extract` – 1D spectra

(`romangrism/extract.py`)

For each source, a 2D cutout along its trace is cleaned by subtracting all
the *other* sources' models. A 1D spectrum is then extracted with optimal
(Horne-style) weights, using the source's own model profile.

The variance includes a 10 % uncertainty on the subtracted contamination,
so heavily contaminated pixels are down-weighted automatically. A **sideband** spectrum, taken from just outside the trace, is
extracted too. Lines that also appear in the sideband come from an
unmodelled neighbour, not from this source.

![Extraction example](docs/images/07_extraction.png)

**Top three panels:** data − background, the neighbours' contamination
model, and the cleaned 2D spectrum.
**Bottom:** the extracted 1D spectrum in the rest frame, with the
continuum model in red. The source shown, ID 1879, has an emission line at
1.165 µm.

Output: `spec1d_<grism>.fits`, one row per source with:

- `WAVE`, `FLAM`, `FLAM_ERR`
- `FLAM_MODEL` (the continuum model)
- `COUNTS`, `COUNTS_ERR`, `MODEL`, `CONTAM`, `COVERAGE`
- `SIDEBAND`, `SIDEBAND_ERR`

The cutouts also keep the data before any subtraction. The GUI and the
report can show it, and they mark the **extraction window**: the
cross-dispersion range holding 90 % of the source's model profile, which
carries the optimal-extraction weight. Anything else inside the window (an
interloper) affects the 1D spectrum.

**2D stack per roll angle.** Each exposure's 2D spectra are also
rectified (`spec2d_<grism>.fits`, and `_mf` in median mode), then each
group's exposures are stacked: `spec2d_<group>.fits`. Different roll angles
are never stacked in 2D (their cross-dispersion directions differ);
`combine` stacks only their 1D spectra.

- Each cutout is resampled (bilinear, good pixels only) onto a common
  grid: rows on a fixed wavelength grid (10.87 Å from 9000 Å, `LAM0` and
  `DLAM` in the header), columns at integer offsets from the trace centre,
  with each exposure's sub-pixel trace position taken out.
- It is flux calibrated per exposure (f_lambda per pixel: summed across
  the trace it is `FLAM`); the stack is the inverse-variance mean.
- One row per source: `ID`, `HALF` (columns are offsets −HALF…HALF),
  `K0` and `NROW` (its wavelengths are LAM0 + (K0 + k) × DLAM), and `SCI`,
  `ERR` and `NEXP` (exposures per pixel), each flattened from
  (NROW, 2 × HALF + 1).
- The per-exposure files (~0.9 GB each) are deleted after stacking unless
  `--keep-2d-exposures` is given.

The rectification runs in the parallel `extract` workers and adds no
noticeable time; the stack itself takes a few seconds (~0.9 GB for the
test data). Its line fluxes summed across the trace agree with the 1D
spectra, and SCI/ERR has a core width of 1.07, as in the line search's
noise calibration. The GUI's stack panels show the same stack.

#### Background modes: median filter (default) or forward model

(`romangrism/medfilt.py`; `--bkg median|model` for `extract`, `lines`,
`limits`, `combine`, `photoz`, the GUI and the reports)

The line search runs by default on spectra from which a running median
along the dispersion has been subtracted (issue #20), the method common in
JWST/NIRCam slitless surveys (EIGER, FRESCO; Kashino et al. 2023, Matthee
et al. 2024). The parameters are those proposed in issue #20:

1. **First pass.** Along the dispersion, each pixel's continuum is the
   median of the pixels within ±40 rows, skipping the rows within ±12 so an
   emission line does not subtract itself.
2. **Second pass.** The per-pixel S/N map of the first-pass residual,
   (data − continuum) / error, is smoothed with a 1 px Gaussian; pixels
   where it exceeds 2 (lines and other coherent features; smoothing lowers
   the noise of the map to about 0.28, so single noisy pixels are not
   masked) are replaced by the median of the unmasked pixels within ±100
   rows, and the ±40-row median is recomputed with no hole. This masks
   0.8 % of the pixels of a test exposure, against 1.3 % for the classic
   parameters.

By default the median is taken of the data minus the forward model and
its background, which are then added back to the continuum: the median
follows only what the model leaves, so the sharp ends of bright traces and
other features the model holds are not smeared into neighbouring rows.
`--median-params plain` takes it of the data itself.

This removes every continuum, the source's own included, so the spectra
contain emission lines only and no contamination model is needed. The
source's model profile still sets the optimal weights.

The forward model (`model`, `features`) still runs: it supplies the
extraction profiles, the zeroth-order and bright-star fits, the trace
check and the contamination flags, and `extract` also writes the
forward-model spectra (`spec1d_<grism>.fits`, continuum and lines) beside
the median-filtered ones (`spec1d_<grism>_mf.fits`). `--bkg model` runs the
line search on the forward-model spectra instead.

A ±40-row median cannot follow a sharp change in a continuum, notably at
the ends of bright traces, where it leaves line-like residuals. `extract`
therefore runs the same filter on the forward model (continua only, no
lines) and extracts what it leaves (`MFRESID`, cached image
`mfmodel_<grism>.fits`); `lines` rejects a candidate whose `MFRESID`
amplitude exceeds 0.3 of the line's (test `mf_residual`). With the
default, model-subtracted median the model is not filtered, so `MFRESID`
is zero and the test passes every line.

The filter takes about 25 s per exposure (in `plain` mode twice: data
and model) and is
cached in `mfcont_<grism>.fits` (recomputed when the parameters change).
Its products have the suffix `_mf` (`spec1d_<grism>_mf.fits`,
`line_candidates_<group>_mf.fits`, `line_limits_<group>_mf.fits`, …), so
both modes can be kept side by side. `--median-params plain` and
`--median-params classic` (the earlier parameters: ±35 px, 10 px hole,
S/N > 3 mask; issue #9), both on the data itself, are kept for
comparisons, in a separate output directory.

Against `plain`, on the test exposures with the data-driven star traces,
the model-subtracted median leaves a residual of 1.5σ instead of 4.4σ
where the continuum is above 10 DN/s (1–10 DN/s: 1.05σ against 1.22σ), and
of 400 injected lines confirms 200 instead of 190 (expected S/N 7–10 /
10–25 / > 25: 61 / 56 / 66 % against 55 / 55 / 64 %), with the same flux
kept (0.966) and 11 confirmed lines without injections against 10. These
numbers include the data-driven bright-star traces; how much of the gain
needs them has not been measured.

**Comparison** (issue #20; `scripts/inject_lines.py`, 400 lines of known
flux with their sources' own shapes injected into both exposures of the
test data; same catalogue, same tests):

| | forward model | median, classic (#9) | median, plain (#20) |
|---|---|---|---|
| injected lines confirmed on their source | 188 | 187 | 190 |
| confirmed at expected S/N 7–10 / 10–25 / > 25 | 57 / 62 / 65 % | 52 / 66 / 64 % | 56 / 65 / 65 % |
| flux kept (measured / injected, median) | 1.035 | 1.041 | 1.036 |
| 50 % completeness (`limits`, erg s⁻¹ cm⁻²) | 2.80e-16 | 2.99e-16 | 2.80e-16 |
| confirmed lines without injections | 10 | 7 | 10 |

On one test exposure, against the classic parameters, the default ones
leave less scatter on bright traces (robust scatter of the residual over
its error: 1.24 against 1.32 where the continuum is 1–10 DN/s, 4.3
against 6.2 above 10 DN/s) and fewer compact > 5σ residual blobs (1051
against 1701).

The three methods recover injected lines about equally well and keep
their flux; the default median parameters reach 6 % fainter than the
classic ones. Without the `mf_residual` test the median modes also
confirmed 2–4 "lines" at the blue ends of bright traces (stars and bright
galaxies), which the test removes. Of the ten lines confirmed without
injections, seven are found in both modes; the three found only with the
median filter are seen at the same wavelength and S/N (5–7) in the
forward-model spectra, where they fail other tests (`off_trace`, `zeroth`,
`shared`), and the forward model confirms three faint ones (S/N 5.3–6.7)
that the median filter does not. Most injected lines that are missed fail
the same tests in every mode (sources flagged as spurious, overlapping
traces, masked pixels).

### 6. `lines` – emission-line search and redshifts

(`romangrism/lines.py`, `romangrism/zguess.py`)

Each continuum-subtracted spectrum is searched for peaks. A candidate line
must pass every one of these tests:

| test | why |
|---|---|
| S/N > 5 after the empirical noise scaling (below), width consistent with the PSF (`broad`: S/N with a 4× wider kernel < 1.2 × S/N), not on the flank of a stronger broad feature | not noise, not a broad continuum bump |
| clean sideband | not a neighbour's line leaking into the aperture |
| structure map < 2 at the detector position | not on a bright-star ghost or spike |
| contamination-feature ratio < 0.15, including a neighbour's trace switching on or off within a line width + 6 rows | not a residual of a neighbour's model, in particular of its sharp trace ends |
| **not a filter artefact** (`mf_residual`, median-filter mode): what the running median leaves of the forward model near the line is < 0.3 of the line's amplitude | a ±40-row median cannot follow the sharp ends of bright traces |
| **on this source's trace** (`off_trace`): the feature's centre across the dispersion is within max(1.5 px, 0.4 × the source's half-width) of the trace, and the source's own window holds at least as much line light as either window beside it | the line belongs to this source, not to blank sky or a neighbour's trace |
| **attributable** (`shared`): where other sources' traces overlap the feature, it goes to the trace it is centred on if that trace is ≥ 1 px closer than any other; if several traces are within 1 px, every one of those sources keeps it, linked by `shared_id` with the others in `alt_sources`; `primary` marks one per group (closest trace, then highest S/N) for counting each feature once | a real line lies on every trace that crosses it; with one roll angle, traces closer than ~1 px cannot be told apart |
| **not a fragment** (`fragment`): on a source whose segment touches a brighter one with an overlapping trace, the line must be on the piece's own trace (as above) and ≥ 1 px farther from the parent's; it is then kept with `in_parent` | a piece of a large galaxy cannot claim the galaxy's lines |
| **coverage ≥ 0.5** (`masked`): at most half the source profile is masked (DQ) at the line's rows | not a "line" made at the edge of masked pixels |
| **not a spike** (`spike`): the brightest pixel is not > 5× the mean of its four neighbours (tested where it alone is > 6σ) | not an unflagged hot pixel or cosmic ray (these repeat in exposures at the same pointing) |
| **not elongated** (`elongated`): the feature is at most 5 rows longer along the dispersion than its source's segment is tall | not a trace edge |
| **not in a zeroth order** (`zeroth`): not within 45 rows below to 8 rows above the predicted zeroth-order position of a catalog source whose zeroth order is brighter than 5 DN/s, nor near a suspected zeroth order of a source outside the field | the real zeroth order is a short spectrum (slow rise, sharp end where the model puts it) with a compact knot ~30 rows below it; the model treats it as a point, and the residual knot looks like a line |
| **real source** (`artefact`): the source is not flagged as spurious in the catalog (`artefact` = streak / halo) | chains of detections along straight streaks in the direct image and faint detections in saturated stars' halos are not objects |
| **clear of bright features** (`bright_feature`): within 400 px of a very bright unexplained feature (a saturated star's pattern), the line must not lie on other sources' traces as well | the faint echoes of such a feature are picked up by every trace that crosses them |
| **not beside a hot-pixel cluster** (`masked`): fewer than 3 masked pixels within 2 px of the line's peak when one of them touches it | hot pixels' halos extend beyond the flagged pixels |
| inside the measured trace edges | not an edge-of-throughput artefact |
| seen in ≥ 2 exposures at the same wavelength | real, not a cosmic ray |

With a single exposure the last test is replaced by S/N ≥ 7, and the
candidate is flagged.

**Search on the stack of a roll (`--line-search stack`).** Instead of
requiring a line in ≥ 2 exposures, the 1D spectra of all exposures of one
detector and roll angle are stacked (inverse-variance mean on a common
wavelength grid; the contamination model as the median over exposures, so
a neighbour's feature in one or two dithers does not veto a line) and
searched once at S/N > 5. Each candidate is then measured at its
wavelength in every exposure, whatever its S/N there. It is kept if

- the spectrum tests (`broad`, `sideband` with its S/N limit scaled by
  √n for n exposures, `contam_feature`, `mf_residual`) pass on the stack;
- the shape tests pass on the stack of the exposures' residual images
  around the line: `off_trace` (centre within 0.8 × the half-width),
  `elongated` (≤ 7 rows longer than the source), `diffuse`, and `tilted`
  (the light joined to the line, smoothed and > 2.5σ, does not reach
  > 2.2 × the source's window across the dispersion along an axis tilted
  > 20° from it: a crossing trace). The stack shows a line's real offset
  from the trace and its faint wings, hence the looser limits than per
  exposure;
- the remaining tests (`zeroth`, `masked`, `spike`, ...) pass in at least
  half the exposures that cover it (`fragment` and `shared` counted only
  where the exposure sees the line at S/N ≥ 3);
- its flux is consistent between exposures (χ² p > 10⁻³, with a 5 %
  calibration allowance). If one exposure disagrees and the others agree
  and still detect the line at S/N ≥ 5, the line is kept and that exposure
  named in `outlier_exposure`; a cosmic ray or hot pixel in one exposure
  leaves no line behind and is rejected.

`snr_line` is then the stack's S/N. These limits were set on 7 exposures
of WFI01 at roll 164.9° (visit 002001 dithers 0001, 0003, 0004, 0006,
0007, 0008 and visit 001001 exposure 0001) by inspecting the stacked
images; they are not tested yet with fewer exposures.

**Empirical noise.** The matched-filter S/N of each spectrum is divided by
its own robust scatter (1.4826 × the median absolute deviation over the
searched rows) when that exceeds 1. A spectrum whose residuals
(continuum mismatch, neighbours' light, detector structure) fluctuate more
than its error array says cannot claim a high S/N from one of those
fluctuations. `snr_formal` keeps the error-array value.

**Line S/N.** `snr_line` is the S/N of the line over all the exposures
that confirm it, √Σ S/N². It is the S/N the GUI's source list and the
report show for the identifying line (for a pair, the stronger line). It
agrees with an independent flux measurement (`line_fluxes_<group>`,
`snr_combined`). `snr_min` is the weakest exposure's S/N.

**Data quality.** Pixels flagged DO_NOT_USE, DEAD, HOT, WARM, TELEGRAPH,
NON_SCIENCE, REFERENCE_PIXEL, OTHER_BAD_PIXEL, NO_GAIN_VALUE, NO_LIN_CORR,
PERSISTENCE or OUTLIER are masked everywhere: source detection, the
coadds, trace fitting, the forward model, extraction and the line search.
WARM matters: the cross of pixels around a hot pixel is flagged WARM, and
in grism data it looks like a compact emission line.

**How the tests were tuned.** `scripts/inject_lines.py` adds emission
lines, with each source's own morphology, to the real grism exposures at
known wavelengths and fluxes. The pipeline is then rerun from `model` on
the copy, and `--score` reports recovery against the expected S/N and
which tests rejected the missed lines. With 400 injected lines on the test
data, the earlier tests confirmed only 25 % of lines with expected
S/N > 25; most were rejected because the line also appeared on overlapping
traces. With the tests above, 60–85 % are confirmed on their own source
(by expected S/N 7–10 up to > 25), and another 10 % are kept on an
overlapping trace that lists the true source in `alt_sources`.

**Rejected sources.** `rejected_<group>.fits` lists every source whose
candidates all failed, with its candidate closest to passing (fewest failed
tests, then highest S/N) and the tests it failed (`fragment_of` names the
parent of a fragment). The GUI lists these after the confirmed sources,
flagged.

**Redshift hypotheses.** For every confirmed line, the pipeline scores each
possible identification: Hα, [OIII]5007, [OII], [SIII]9531 or Lyα.
Each score combines:

- a prior on how common the line is;
- whether the other lines expected at that redshift are present, or absent
  where they should be detectable;
- any line pairs found at a consistent redshift.

**Which redshift is shown.** Two lines at the wavelength ratio of a known
pair fix z. A single line is identified by the highest posterior over the
identifications:

posterior = ln L (companion lines) + ln prior (line) + ln p_phot

Here ln p_phot is the photo-z probability near that z, relative to the
best identification. It is included in the GUI and the report when
`photoz` has been run, and `--no-photoz-prior` leaves it out. The line
table itself is not changed, so it stays independent of the photometry.

The GUI's source card and the report header say how the shown z was chosen
("z shown: …"). They also note when the lines alone would prefer another
line. The card's tooltip and the hypothesis menu give every term. An
identification is flagged **ambiguous** when the runner-up is within 2 in
ln-posterior (odds better than 1:7). 

The best identification and the alternatives are written to
`line_candidates_<group>.fits` and `.csv`. Stars are kept in the table but
marked `is_star`.

![Rest-frame line candidates](docs/images/08_line_candidates.png)

The figure above is one form of the **line-candidate report**. The other
form is a multi-page PDF; both are described under
[Reports](#reports).

The test data set yields 52 non-stellar sources with confirmed lines. Most
are single lines, read by default as Hα at 0.5 < z < 1.9. With one line,
[OIII] at higher redshift is often equally plausible, and the GUI is where
that is decided.

### 7. `limits` – emission-line flux sensitivity

(`romangrism/linelimits.py`)

This step measures how faint a line the data can detect, three ways.

**Limits from the error arrays.** The line search runs a Gaussian matched
filter, as wide as the source, on each count-rate spectrum. Its noise for
a line of that profile k is σ_C = 1/√(Σ kᵢ²/eᵢ²), where eᵢ are the
per-row count-rate errors. The row calibration converts this to flux,
σ_F = σ_C × (FLAM_ERR/COUNTS_ERR) × Δλ. This is computed for every source
and wavelength, and for each exposure.

The catalog needs S/N ≥ 5 in two exposures, so its 5σ limit is 5 × σ_F of
the second most sensitive exposure covering the wavelength. (With two
exposures that is the worse one; with one exposure the catalog needs
S/N ≥ 7, so the limit is 7 × σ_F.) The 5σ limit of the combined spectrum is
also given.

**Noise calibration.** The matched-filter S/N of line-free stretches has a
core width of 1.064, so the errors are about 6 % too small. The tails are
heavy: |S/N| > 5 occurs in 0.66 % of independent elements, about 10⁴ times
more often than for Gaussian noise. Both signs occur equally, so these are
artefacts, not lines; it is what the cleanliness tests and the
two-exposure confirmation are for.

**Completeness.** 2293 Gaussian lines, as wide as their source, were added
to the real spectra of 1200 galaxies. The detection was then rerun with
the catalog's criteria. The detector-position tests (structure map and
shared features) cannot be applied to 1D injections; they remove a few per
cent more.

![Line-flux sensitivity](docs/images/11_line_limits.png)

**For the test data** (2 × 190 s), at 1.5 µm:

| sources | catalog 5σ (both exposures) | 5σ, combined spectrum | 50 % complete | 90 % complete |
|---|---|---|---|---|
| compact (2669) | 1.3 | 0.94 | 1.9 | 3.5 |
| small (961) | 1.9 | – | 2.6 | 4.7 |
| medium (672) | 2.7 | – | 4.3 | 8.8 |
| extended (584) | 4.7 | – | 8.9 | – |
| all galaxies | 1.6 | 1.15 | 2.4 | 9.4 |

All fluxes are in units of 10⁻¹⁶ erg s⁻¹ cm⁻². The limits are about 1.6×
higher at the blue end (1.05 µm) and 1.3× higher at the red end (1.9 µm),
where the throughput is lower.

**Reading the numbers:**
- **Recovery needs more than 5σ.** It reaches 50 % at about 6.5 × σ_F of
  the worse exposure (with two exposures), because a line at "5σ" fails
  the S/N ≥ 5 cut in each exposure about half the time. With more
  exposures, any two of those covering the line suffice.
- **Bright lines are not all recovered.** Recovery levels off at 95–97 %,
  because the cleanliness tests reject lines that sit on contamination or
  neighbours' features.
- **Detected lines match the predicted limits.** The confirmed lines all
  lie above the compact-source curve, and the faintest sit on it, at about
  1.3×10⁻¹⁶.
- **Comparison with the Roman HLSS reference.** The reference survey
  design reaches 1×10⁻¹⁶ at 6.5σ, which is 1.5×10⁻¹⁷ per σ. The combined
  spectrum here gives 1.9–2.3×10⁻¹⁷ per σ for compact to median galaxies.

#### Running it

```bash
python grism_extract.py limits -i data/L2 -o outputs     # about 1 minute
python scripts/plot_line_limits.py -o outputs            # outputs/line_limits_<group>.png and .pdf
```

Both print the grism exposures used and their exposure times, for
example:

```
wfi01_pa164p9: grism exposure(s):
    r0106101001001002001_0007_wfi01_grism_cal.asdf  exposure 190.2 s (header effective 190.2 s, SP_190_12)
    r0106101001001002001_0008_wfi01_grism_cal.asdf  exposure 190.2 s (header effective 190.2 s, SP_190_12)
  exposure time 2 x 190.2 s = 380.4 s; header effective 380.4 s; noise-equivalent effective 336 s (= effective / S/N width^2)
```

Three exposure times are reported:
- **Exposure time:** the sum of the headers' `exposure_time`.
- **Header effective:** the sum of the headers' `effective_exposure_time`,
  the pipeline's value for the ramp actually used. Here it equals the
  exposure time.
- **Noise-equivalent effective:** the header effective time divided by
  the square of the measured S/N noise width. It is the time a perfectly
  calibrated exposure would need to give the same line S/N, since S/N
  grows as √t. Use it when scaling these limits to other depths.

It needs `extract`, and `lines` for the noise check and the measured line
fluxes. With a single grism exposure, the completeness test uses the
single-exposure criterion (S/N ≥ 7) instead.

#### Products

**`line_limits_<group>.fits`** has one row per source:

| column | meaning |
|---|---|
| `id` | catalog ID |
| `sigma_rows` | Gaussian width (rows along the dispersion) of the line profile used for this source; it follows the source's size |
| `size_class` | `compact` (σ ≤ 1.31 rows, the PSF floor), `small` (< 2), `medium` (< 3), `extended` (≥ 3) |
| `is_star`, `n_exp` | point-like source; number of exposures covering it |
| `sig1_F` | 1σ line flux [erg s⁻¹ cm⁻²] per exposure (rows) on the wavelength grid (columns); NaN where an exposure does not cover that wavelength |
| `lim5_catalog` | 5σ limit of the confirmed catalog: 5 × σ_F of the second most sensitive exposure (7 × σ_F with one exposure) |
| `lim5_combined` | 5σ limit of the combined spectrum: 5 / √(Σ 1/σ_F²) |

The header holds:
- `WAVEGRID`: the wavelength grid in Å, 10500–19000 in 500 Å steps;
- `SNRWIDTH` and `SNRMED`: the width and median of the line-free S/N;
- `TAIL5`: the fraction of line-free elements with |S/N| > 5;
- `GRISMn`, `TEXPn`, `TEFFn`, `MATABn`: each grism exposure's file name,
  exposure time, header effective time and ramp (MA) table;
- `TEXPTOT`, `TEFFTOT`, `TNOISEEQ`: the total exposure time, total header
  effective time and noise-equivalent effective time, in seconds.

**`line_completeness_<group>.fits`** has one row per injected flux, with
the columns:
- `flux`: the injected line flux;
- `complete_all`: the fraction recovered, over all galaxies;
- `complete_compact` … `complete_extended`: the same, by size class.

The header holds:
- `F50`, `F80`, `F90`: the fluxes at 50, 80 and 90 % completeness;
- `PLATEAU`: the recovery fraction for bright lines;
- `XBINS` and `XREC`: recovery as a function of the line's predicted S/N
  in the second most sensitive exposure covering it.

**`line_fluxes_<group>.fits` / `.csv`** has one row per confirmed line:

| column | meaning |
|---|---|
| `id`, `wave` | source ID and line wavelength [Å] |
| `flux`, `flux_err` | line flux and error [erg s⁻¹ cm⁻²]: matched filter with the source's profile, inverse-variance mean of the exposures |
| `snr_combined` | `flux / flux_err` |
| `flux_exp` | flux in each exposure (comma-separated) |
| `snr_min`, `is_star`, `pair_id` | from the line catalog |

**Example: the limit for one source at one wavelength.**

```python
import numpy as np
from astropy.table import Table
T = Table.read("outputs/line_limits_wfi01_pa164p9.fits")
grid = np.array(T.meta["WAVEGRID"].split(","), float)
r = T[T["id"] == 4419][0]
print("5-sigma catalog limit at 1.4 um:",
      np.interp(14000, grid, r["lim5_catalog"]), "erg/s/cm2")
```

#### Reading the figure

The title gives the group, the exposure times (actual, header effective
and noise-equivalent effective) and the names of the grism files used.

- **Top left: the depth of the confirmed catalog against wavelength.** The
  lines are medians and the bands 16–84 % ranges, by source size. The
  dashed line is the median galaxy in the combined spectrum. Points are
  the measured fluxes of the confirmed lines; they should lie above the
  curve for their size. The dotted line marks the Roman HLSS reference
  depth.
- **Top right: completeness against injected flux,** for all galaxies and
  by size, with the 50 % and 90 % points marked.
- **Bottom left: recovery against the line's predicted S/N in the worse
  exposure.** The dotted curve is the ideal for two equally deep
  exposures with S/N ≥ 5 each. Real exposures differ in depth, and the
  cleanliness tests remove some lines, so recovery lags it.
- **Bottom right: the S/N distribution of line-free stretches** against a
  unit Gaussian. The core width shows how well the errors are calibrated;
  the wings are the artefacts the search has to reject.

#### Caveats

- **The 5σ limits are slightly optimistic.** They come from the error
  arrays, which are about 6 % too small; scale them by `SNRWIDTH`. The
  completeness measurements already include the real noise.
- **Not every test applies to injected lines.** The structure-map and
  shared-feature tests depend on detector position, so they cannot be
  applied to 1D injections. They remove a few per cent more real lines,
  mostly near bright stars.
- **Every line is assumed as wide as its source.** Lines from compact
  star-forming regions in large galaxies can be narrower, and easier to
  detect, than this.

### 8. `photoz` – photometric redshifts and the grism comparison

(`romangrism/photoz.py`)

This step fits photometric redshifts to every source with
[EAZY](https://github.com/gbrammer/eazy-py), using only the direct-image
photometry. It needs only `detect`. If `lines` has been run, it also
compares the photo-z with the grism redshift of each line galaxy.

- **Photometry.** Colours come from r = 4 px apertures, corrected to total
  for a point source in each band. The corrections (1.04–1.14) are measured
  on bright stars. The colours are scaled to the reference band's segment
  flux. The plain segment fluxes would bias the colours, because the wider
  F213 PSF puts more light outside the F106 segment.
- **Filters.** EAZY's standard filter file has no F146 or F213, so the
  curves come from the official effective areas of the detector in use.
- **Templates.** The `sfhz` set from eazy-photoz (`corr_sfhz_13`), with
  the F160W apparent-magnitude prior applied to F158. The template data are
  cloned from GitHub on first use.
- **Fit.** One template at a time, then marginalised over templates. With
  only four bands, EAZY's usual non-negative combination of all templates
  fits any photometry exactly (χ² ≈ 0) at almost every redshift, so its
  p(z) is just the prior.

The comparison table lists, for each line galaxy:

- the grism and photometric redshifts;
- the photo-z probability of each line hypothesis;
- which hypothesis the photo-z favours;
- `odds_current`: the odds of the current identification against the
  favoured one.

![Photo-z vs grism redshift](docs/images/10_photoz_specz.png)

**What it shows for the test data** (the 52 line galaxies of the run before the
December 2026 purity tests, see docs/findings.md). They are faint (median
S/N 9–28 per band). Four bands at 1–2.3 µm leave p(z) broad, with a median
68 % width of Δz ≈ 1.7. So the point estimates scatter a lot (NMAD 0.34),
but the p(z) are calibrated: the grism redshift falls inside the 68 %
interval for 71 % of the sources (middle panel).

The photo-z is most useful as a prior on the line identification
(right-hand panel). For example, ID 4419's single line is read as [OII] at
z = 2.80, but its photometry clearly prefers z ≈ 0.5, which is
[SIII]9531. In 9 of the 52 sources the photo-z disfavours the current
identification by more than 5:1. The GUI shows each source's p(z) next to
its line hypotheses.

### 9. `combine` – several roll angles

(`romangrism/combine.py`)

Observing a field at two or more roll angles disperses each source in
different directions, so a neighbour that contaminates it at one roll
usually does not at another. Every roll is a group of its own up to
`limits`; `combine` joins them:

```bash
python grism_extract.py combine -i data/L2 -o outputs [--group wfi01_pa164p9] [--bkg median]
```

1. **Field catalog.** Each roll's catalog is matched on the sky to the
   primary roll's catalog (`--group`, by default the first). Matches are
   mutual nearest neighbours within 0.2″.
   - A matched source keeps its primary-roll ID.
   - A source found only in another roll is kept too: it gets the ID
     *n* × 1 000 000 + its own ID, where *n* is that roll's position in the
     group list (`1001251` is source 1251 of the second roll). Its position
     is mapped into the primary reference frame.

   The union is `field_catalog.fits`.
2. **Wavelength offsets between rolls.** Each roll's wavelength scale rests
   on its own measured trace edge, and a 2–3 px error there shifts every
   wavelength by 20–30 Å.
   - Lines confirmed (S/N ≥ 6) in one roll are located again in the other
     roll's spectra of the same source: the centroid of the strongest
     peak within ±80 Å, on the continuum-subtracted stack of that roll's
     exposures.
   - The clipped median of the differences is that roll's offset from the
     primary. It is applied to its spectra and lines before anything else,
     here and in the GUI and the report.
   - With fewer than 3 lines no offset is applied.

   The offsets are written to `field_offsets.json` and printed.
3. **Merge lines.** Lines found in different rolls within 25 Å are one
   line. `n_rolls` counts the rolls where it passed every test.
4. **Cross-roll evidence.** Each line's flux is also measured, with the same
   matched filter, in every other roll at the same wavelength. It gets a
   `status`:

   | status | meaning |
   |---|---|
   | `multi-roll` | passed every test in two or more rolls |
   | `confirmed` | passed in one roll; another roll sees it (S/N ≥ 3) with a consistent flux |
   | `single-roll` | no other roll covers it, or none is deep enough to tell |
   | `conflict` | another roll should see it at S/N ≥ 5 but finds significantly less flux (3σ) |
   | `rescued` | see below |

   Fluxes are "consistent" within 3σ. Besides the statistical errors, σ
   includes a 20 % systematic difference between rolls (flux calibration,
   line shape).
5. **Rescue.** A candidate that failed *only* contamination-type tests
   (sideband, structure map, contamination feature, shared detector
   position) in one roll is kept, as `rescued`, if all of these hold:
   - another roll sees it at S/N ≥ 4 with a consistent flux;
   - that roll has no rejected candidate there (it is not contaminated
     there too);
   - the stack of all exposures has S/N ≥ 7.

   The dispersion direction differs between rolls, so a neighbour that
   overlaps a source in one roll rarely does in the other. `failed_own`
   lists the tests it failed, and `support` the roll(s) that vindicate it.
   Rescued lines deserve a look in the GUI.
6. **Stack.** Each source's spectra from all exposures of all rolls are
   resampled to a common grid (10.87 Å, the native dispersion) and
   averaged with inverse-variance weights. Gaps are not bridged.
   `flux_stack` and `snr_stack` are measured on this stack.

Outputs: `field_catalog.fits`, `field_assoc.fits`, `field_offsets.json`,
`field_lines.fits`/`.csv` and `field_spec1d.fits` (with `_mf` in median
mode). The `lines` step also writes `candidates_<grism>.fits`, every
S/N ≥ 5 candidate with the tests it failed, which the rescue uses.

After `combine`, the GUI and the report show every roll by default:

- the Inspector lists the merged lines, including sources seen only in
  another roll. The source card gives each line's status, and says when a
  source is not in the primary catalog;
- the 2D area shows every exposure, of every roll, that holds the source,
  and the 1D panel shows the stack of them all. Every roll's wavelengths
  are on the primary roll's scale;
- the **Rolls** tab shows each grism exposure around the source in its own
  detector frame;
- the report adds a page per source with all the 2D tracks.

`--single-roll` restricts them to the `--group` roll.

**Testing without real multi-roll data.** `scripts/simulate_roll.py`
makes a synthetic second roll from the first: it rotates every exposure's
WCS by `--dtheta` (default 30°) and simulates its grism images from the
forward model with injected lines:

```bash
python scripts/simulate_roll.py -i data/L2 -o outputs --dtheta 30 --out data/L2_sim
for s in detect trace calibrate model extract lines combine; do
  python grism_extract.py $s -i data/L2_sim/combined -o outputs_tworoll
done
python grism_gui.py -i data/L2_sim/combined -o outputs_tworoll --group wfi01_pa164p9
```

See `docs/findings.md` for what this simulation does and does not test.

**Testing the line search with known lines.** `scripts/inject_lines.py`
adds lines with each source's own morphology to a copy of the real grism
exposures and scores what the line search finds:

```bash
python scripts/inject_lines.py -i data/L2 -o outputs --out data/L2_inj --n 400
cp -r outputs outputs_inj
for s in model features extract lines limits; do
  python grism_extract.py $s -i data/L2_inj -o outputs_inj
done
python scripts/inject_lines.py --score -i data/L2_inj -o outputs_inj
```

**Checking the trace–source assignments.** `scripts/check_traces.py`
(after `model`) measures, for every catalog source in every exposure, the
continuum in the grism image along the source's predicted trace and where
it is centred across the dispersion, independently of the forward model
and the extraction (`romangrism/tracecheck.py`). One line per exposure:

```
wfi01_g0007 [wfi01_pa164p9; 14 geometry stars, this exposure]: visible 589 of 4816
  sources (225 isolated); found 89 %; offset +0.20 ± 0.73 px, varies 0.2 px; flux 0.93 -> OK
```

- *visible*: sources whose continuum should be detectable in this
  exposure (predicted S/N > 10 summed over the whole trace). On the test
  data that is 12 % of the catalog. The other 88 % are well detected in
  the direct image but have noise for a spectrum in a single exposure
  (a galaxy at the catalog's median flux has ~1/50 of the per-pixel noise
  in each trace pixel); only their emission lines can show.
- *found*: of the visible, isolated sources, the fraction with a trace
  measured within 2 px of the predicted column. *offset*: its median,
  scatter and variation between detector quadrants. *flux*: measured /
  predicted continuum.
- The verdict is not OK when fewer than 70 % are found, the median offset
  exceeds 1 px or it varies by more than 1.5 px over the detector: that
  exposure's trace geometry is wrong (too few geometry stars, or a catalog
  borrowed from another roll that is misaligned).

`tracecheck_<grism>.png` shows the evidence, including stacked profiles of
sources far too faint to see one by one: a peak at 0 px shows that even
those traces are at the right place.

With the files present, the GUI uses them:

- It opens on **lines + visible traces**: every ranked source (with an
  entry in **#**) in rank order, then the sources whose continuum should
  be detectable with all exposures combined (predicted S/N > 10), ranked
  by the trace signal measured. (`--subset lines` opens on the line list
  alone; *visible traces* lists only the latter.)
- The source list has a **trace** column: the continuum S/N measured along
  the predicted trace, all exposures combined. Below ~5 the source shows
  no trace. A `c` marks a value far above what the source can supply (a
  brighter neighbour's light on the same columns); sorting uses the
  measured value capped at twice the prediction, so such sources do not
  rise to the top.
- Each source card gives the predicted and measured values for the best
  exposure and for all exposures.

**Waiting for forward models.** The 2D panels need each exposure's forward
model, built the first time a source in that exposure is shown (about
10–20 s per exposure, so minutes with many exposures). The window now
appears first, and the status bar shows a progress bar with the exposure
being built, the time elapsed and an estimate of the time left; the same
line is printed in the terminal. The window does not respond while a
model is being built. Later sources reuse the models.

The spectra open centred on the line the source list identifies the
source by (for a rejected source, its best candidate), ±1500 Å observed,
with the stacks at the top; key `w` shows the whole range the 2D images
cover (the default for sources without a line), `c` centres on the line
again. The Photo-z vs grism tab is a fixed figure
(its toolbar only saves it); the other figure tabs zoom, but no further
than 50× in or 4× out.

**2D stacks.** The Spectra panel starts with one **stack** panel per roll
angle (button *stack*): the contamination-subtracted 2D cutouts of all the
exposures at that roll, put on the first one's wavelength grid and averaged
with inverse-variance weights, bad pixels left out. With N exposures the
noise is about √N lower, so a source too faint to show a trace in one
exposure can show one here. Rolls are stacked separately because the
source's shape across the dispersion, and its neighbours, differ between
them.

**Auditing the grism tracks.** `scripts/audit_tracks.py` finds every
bright spectral track in each grism exposure and says which source makes
it. In chunks of 40 rows, the columns where the S/N of a 3-column sum
peaks above 5 (prominence ≥ 3 and ≥ 15 % of the peak) are trace centres;
centres within 1.5 px in consecutive chunks are linked into tracks at least
120 rows long. Each trace is found on its own, so neighbouring traces are
never merged. A chunk belongs to a catalog source whose predicted trace is
within max(1.5 px, 0.35 × its half-width); where several are, to the one
that matches most of the track. Verdicts: *modelled* (the model explains
50–200 % of the light), *under-* / *over-modelled*, *spurious source*
(the matched source is a flagged artefact), *beyond trace end* (on a
source's trace column but past the end the model gives it: a bright
source's PSF wings), *bright-feature pattern* (unexplained traces
clustered near, or along the symmetry axis of, a very bright unexplained
feature), *clustered artefact*, *detector column*, or *no source* with a
reason: *off detector*, *no direct coverage*, *in a segment* (direct-image
light inside another source's segment), *undetected*, or *nothing in
direct*. It also lists compact features shaped like zeroth orders
(10–25 rows, a slow rise and a sharp end, isolated); those in the band
where zeroth orders of sources outside the field land are flagged as
suspected out-of-field zeroth orders (`zeroth_suspects_<grism>.fits`).

```bash
python scripts/audit_tracks.py -i data/L2 -o outputs   # tracks_<grism>.fits, .png
```

### 10. Inspection GUI

(`grism_gui.py`)

![The inspection GUI](docs/images/09_gui.png)

The GUI shows, for one source at a time:

- **Detector overview and the direct image** (top left), centred on the
  source and sized to its footprint. Under the direct image is a cutout in
  **every filter** plus a colour (RGB) composite. Each cutout shows the
  source's S/N, in red below 3σ (a possible drop-out). Click a cutout to
  show that band in the panel above.
- **The grism exposure in the same orientation as the direct image** (top
  centre). With **Link** on, zooming or panning the direct image, this
  panel or the rotated grism panel moves the others to the matching
  region: the same sources in the direct image, and their dispersed
  spectra in the grism image.
- **Catalog information and the redshift hypothesis**, with the photo-z
  p(z) and the line hypotheses marked on it, and Good / Maybe / Bad
  verdict buttons (top right).
- **The grism exposure**, rotated so dispersion runs left to right. It zooms
  to the selected trace, with overlapping neighbours dashed and labelled.
- **2D spectra for each exposure** (and each roll), in a scroll area.
  - Choose which panels each exposure shows: **raw** (the data before any
    subtraction, asinh stretch), **data − bkg**, **contam** (the
    neighbours' model) and **cleaned**.
  - Dashed lines mark the **extraction window**.
  - Each panel is labelled with its exposure and the **telescope position
    angle (PA)** of that observation; the tooltip adds the dispersion
    direction on the sky. These are observation angles, not the source's
    morphological PA.
- **The 1D spectra of all exposures in rest wavelength.** With more than
  one exposure, their **inverse-variance stack** is drawn bold. The **1σ
  noise** is drawn as a red spectrum. Also shown are the continuum model,
  the subtracted contamination and line markers.

Verdicts, visual redshifts and comments are saved to
`outputs/inspection_<group>.fits` and `.csv`.

Tabs along the top switch between the inspector and five other views:
- **Forward model:** a whole grism exposure as data − background, model
  and residual, side by side. The three panels zoom and pan together.
- **Rolls:** every grism exposure of every roll angle around the selected
  source, one row per roll, each in its own detector orientation. Each
  panel shows the trace, the overlapping neighbours and the zeroth order.
- **Line limits:** the line-flux sensitivity figure.
- **Calibration:** each exposure's calibration figure, with the adopted
  solution.
- **Photo-z vs grism:** the photo-z comparison figure.

![Forward-model tab](docs/images/13_gui_forward_model.png)

Details are in [GUI reference](#gui-reference) below.

---

## Reports

### Line-candidate report

`scripts/plot_line_candidates.py` puts everything about each emission-line
source on one page (or part of one), ready to print, share or go through
in a meeting. It reads the pipeline products and the GUI's saved
verdicts.

![Example report page](docs/images/12_line_report_page.png)

**One page, top to bottom:**

1. **Header**
   - The ID, the adopted redshift, and the line identification with how
     it was found (single line or line pair). It is coloured by line
     family.
   - An **AMBIGUOUS ID** badge when another identification scores almost
     as well. It also shows "single exposure" and your GUI verdict when
     those apply.
   - RA/Dec, the reference-frame position, the flux in each band, the
     detected lines (wavelength, S/N) and the photo-z with its 68 % range.
   - **z shown:** how the adopted redshift was chosen, for example "single
     line, best posterior (lines + prior + photo-z)". It also notes when
     the lines alone would prefer a different line.
2. **Direct image, every band, and colour** (left)
   - A stamp in **every filter**, titled with the source's S/N in that
     band. Below 3σ the title is red (a possible drop-out). The
     reference-band stamp shows the detection segment.
   - An RGB stamp from three bands: the reddest, a middle and the bluest
     available (here R = F213, G = F158, B = F106). The bands are
     converted to the same flux units. Each band is stretched
     logarithmically between its own black point (the mode of its pixel
     values + 1σ, with σ the rms of the pixels within 2 rms of the mode)
     and white point (10 % of the 99.9th percentile of the
     mode-subtracted image), both from the whole frame, so every stamp
     has the same stretch. (The GUI also offers Lupton's asinh stretch.)
   - All stamps cover the same area, sized to the source, with a 1″ scale
     bar.
3. **Photo-z p(z)** (left, below)
   - The EAZY p(z), with every line hypothesis marked at its redshift and
     the adopted z dashed. This shows whether the photometry supports the
     identification. It needs `grism_extract.py photoz`; otherwise a note
     says so.
4. **Extracted 2D grism spectra** (right)
   - For each exposure: the data minus background, the contamination
     model, and the cleaned spectrum (data − background −
     contamination). Optionally (`--panels`) also the data before any
     subtraction, in an asinh stretch.
   - The three panels of an exposure share one stretch, so you can see how
     much was removed. Each label gives the exposure and its telescope
     position angle (PA), colour-coded by exposure.
   - Dashed lines mark the extraction window.
   - Masked pixels and the part of the trace that falls off the detector
     are grey.
5. **1D spectra** (right, below)
   - Every exposure, the bold inverse-variance stack of all exposures, the
     1σ noise as a red spectrum, the continuum model, and the emission and
     absorption lines expected at the adopted redshift.
   - The x-axis is rest wavelength, aligned with the 2D panels above, so a
     feature can be followed from the 2D images to the 1D spectrum.
6. **Footer:** the group, page number and calibration version.

**A second page per source for many tracks.** With `--per-page 1`, when
there are more than two exposures or several roll angles, each source gets
two pages (`--tracks-page auto`, the default; `always` or `never` override
it):

- **Page 1** shows the cleaned 2D spectrum of one exposure per roll, and
  the 1D spectra of every exposure with their stack.
- **Page 2** shows **every exposure's 2D tracks**, all rolls, each labelled
  with its exposure and telescope PA. They are aligned on the rest
  wavelength, with the stacked 1D spectrum underneath.

**Which sources, and in what order.** By default it takes the strongest
sources, line pairs first, then by line S/N. `-n 0` takes all of them, and
`--ids` picks sources in a given order. Sources vetted in the GUI use your
visual redshift and line ID.

**Recipes:**

```bash
# every line source, one per landscape page -> outputs/line_candidates_<group>.pdf
python scripts/plot_line_candidates.py -i data/L2 -o outputs -n 0 --per-page 1 --landscape

# three per portrait A4 page, chosen sources
python scripts/plot_line_candidates.py -i data/L2 -o outputs --ids 4419 1879 1752 --per-page 3 --paper a4

# PNG pages for slides (one file per page, 300 dpi)
python scripts/plot_line_candidates.py -i data/L2 -o outputs -n 10 --per-page 1 --landscape --format png --dpi 300

# one tall PNG of the 12 strongest (the default)
python scripts/plot_line_candidates.py -i data/L2 -o outputs
```

**Options:**

| option | default | effect |
|---|---|---|
| `-i`, `-o` | `data/L2`, `outputs` | input and output directories, as for the pipeline |
| `-n N` | 12 | number of sources, strongest first; `0` = all |
| `--ids ID …` | – | plot these sources, in this order (instead of `-n`) |
| `--per-page N` | 0 | sources per page. `0` makes one tall figure; `N ≥ 1` makes pages |
| `--landscape` | portrait | landscape pages |
| `--paper` | `letter` | `letter` or `a4` |
| `--format` | `pdf` for pages, `png` for one figure | `pdf` gives one multi-page file; `png` gives one file per page (`…_p001.png`, …) |
| `--dpi` | 200 | resolution of PNG output (PDFs are vector) |
| `--font-size` | from the layout | base font size in pt: 11 for one per page, 9.5 for two, 8 for three or more, 10.5 for the tall figure |
| `--panels` | `all` | 2D panels per exposure: `all` (data, contam, cleaned) or a comma list of `raw`, `data`, `contam`, `cleaned` (`raw` = no subtraction, asinh stretch). Without a tracks page and with more than two exposures, `all` becomes `data,cleaned` |
| `--tracks-page` | `auto` | with `--per-page 1`: a second page with every exposure's 2D tracks (`auto`: when there are more than two exposures or several rolls) |
| `--bkg` | `auto` | median-filter (`median`, `_mf` products) or forward-model extraction; `auto`: median when its products exist |
| `--single-roll` | all rolls | only the `--group` roll, even after `combine` |
| `--no-photoz-prior` | photo-z used | choose single-line identifications without the photo-z |
| `--observed` | rest frame | observed instead of rest wavelength |
| `--smooth N` | 1 | boxcar smoothing of the 1D spectra (pixels) |
| `--no-smooth2d` | smoothed | turn off the light (σ = 0.8 px) smoothing of the 2D cutouts |
| `--group` | first group | the primary detector/roll group, whose IDs are used |
| `--out` | see below | output file or stem |

**Output names:**
- Pages: `outputs/line_candidates_<group>.pdf`, or
  `…_<group>_p001.png`, … with `--format png`.
- One tall figure: `outputs/line_candidates_rest_<group>.png`.
- `--out` overrides either name.

**Notes:**
- **Fonts.** It uses Inter if installed (https://rsms.me/inter/), then
  Helvetica, Arial and DejaVu Sans. Fonts are embedded in the PDF, which
  stays editable.
- **Speed.** The forward model is rebuilt once per exposure, about 15 s.
  After that each source takes well under a second, so all 52 sources
  took 45 s.

### Line-flux sensitivity figure

`scripts/plot_line_limits.py -o outputs` writes
`outputs/line_limits_<group>.png` and `.pdf` from the products of
`grism_extract.py limits`. The title gives the grism files and their
exposure times. `--format png` or `pdf` writes just one of them. What it shows and how to read it are under
[`limits`](#7-limits--emission-line-flux-sensitivity).

### Photo-z vs grism redshift figure

`scripts/plot_photoz_specz.py -o outputs` writes
`outputs/photoz_specz_<group>.png` from the products of
`grism_extract.py photoz`. It is described under
[`photoz`](#8-photoz--photometric-redshifts-and-the-grism-comparison).

---

## Output files

| file | step | contents |
|---|---|---|
| `direct_<group>_<filter>.fits` | detect | resampled inverse-variance coadd + weight |
| `catalog_<group>.fits`, `segm_<group>.fits` | detect | source catalog (reference frame) and segmentation map |
| `detection_<group>.fits` | detect | the image sources were detected on (all filters combined, Jy) and its noise map (`RMS`) |
| `sources_<grism>.fits` | detect | catalog mapped into one grism exposure |
| `trace_<grism>.json`, `.png` | trace | trace polynomials and diagnostics |
| `tracestars_<grism>.fits`, `traceprofs_<grism>.npz` | trace | stars used and their profiles |
| `zeroth_<grism>.json`, `.fits` | model | zeroth-order offset, flux fraction, stars used |
| `calib_<grism>.json`, `.png`, `sensitivity_<grism>.fits` | calibrate | optical-model version and corrections, the stars' row-shift check, measured / in-flight response, gain, notes |
| `fmodel_<grism>.fits` | model | model, residual, background images |
| `unmodelled_<grism>.fits` | model | residual features not on any trace |
| `spec1d_<grism>.fits` | extract | 1D spectra of every source |
| `line_candidates_<group>.fits`, `.csv` | lines | confirmed lines, identifications, redshifts |
| `line_candidates_<group>.pdf` (or `_pNNN.png`) | report | line-candidate report pages |
| `line_candidates_rest_<group>.png` | report | line-candidate report, one tall figure |
| `line_limits_<group>.png`, `.pdf` | report | line-flux sensitivity figure, titled with the grism files and exposure times |
| `mfcont_<grism>.fits`, `mfmodel_<grism>.fits` | extract | running-median continuum image; what the filter leaves of the forward model |
| `spec1d_<grism>_mf.fits`, `line_candidates_<group>_mf.fits`, `.csv` | extract/lines | median-filter spectra (with `MFRESID`) and lines (the default; without `_mf`: `--bkg model`) |
| `line_limits_<group>_mf.fits`, `line_completeness_<group>_mf.fits`, `line_fluxes_<group>_mf.fits`, `photoz_specz_<group>_mf.fits` | limits, photoz | as without `_mf`, for the median-filter lines |
| `candidates_<grism>.fits` (`_mf`) | lines | every S/N ≥ 5 candidate and the tests it failed |
| `rejected_<group>.fits` (`_mf`) | lines | sources whose candidates all failed: best candidate and why |
| `tracks_<grism>.fits`, `.png` | `scripts/audit_tracks.py` | every bright track in the grism exposure, its source, how much of it the model explains, or why no source |
| `mask_<grism>.fits` | features | fitted zeroth orders and V patterns (`FEATURE`) and the mask: bit 1 zeroth fitted, 2 V footprint, 4 masked (DO_NOT_USE downstream) |
| `tracecheck_<grism>.fits`, `.png`, `tracecheck_summary.txt` | `scripts/check_traces.py` | per source: predicted and measured continuum S/N over the trace and the trace's offset from its predicted column; per-exposure verdict |
| `zeroth_suspects_<grism>.fits` | `scripts/audit_tracks.py` | compact zeroth-order-shaped features; `out_of_field` = suspected zeroth orders of sources outside the field |
| `field_catalog.fits` | combine | every source of every roll: primary IDs, plus sources seen only in another roll |
| `field_assoc.fits` | combine | primary source ID with each roll's ID and separation |
| `field_offsets.json` (`_mf`) | combine | wavelength offset of each roll relative to the primary |
| `field_lines.fits`, `.csv` (`_mf`) | combine | lines merged across rolls: `n_rolls`, `status`, rescues, per-roll fluxes, stacked S/N and flux |
| `field_spec1d.fits` (`_mf`) | combine | inverse-variance stacked spectrum of every field source over all exposures of all rolls |
| `line_limits_<group>.fits` | limits | 1σ line flux per source, exposure and wavelength; 5σ limits; noise calibration |
| `line_completeness_<group>.fits` | limits | completeness of injected lines vs flux, by source size |
| `line_fluxes_<group>.fits`, `.csv` | limits | measured fluxes of the confirmed lines |
| `photoz_<group>.fits` | photoz | photo-z of every source (PHOTOZ table, ZGRID, PZ = p(z) per source) |
| `photoz_specz_<group>.fits`, `.csv`, `.png` | photoz | photo-z vs grism redshift and line-ID odds for the line galaxies |
| `eazy_<group>/` | photoz | EAZY inputs: photometry, filter file, translate file |
| `inspection_<group>.fits`, `.csv` | GUI | your verdicts |

Here `<group>` is detector + roll (e.g. `wfi01_pa164p9`), and `<grism>` is
detector + grism exposure (e.g. `wfi01_g0007`).

## Caveats

- **Wavelength zero point.** It is the official in-flight optical model's
  (issue #14). Stellar templates do not pin it down (their preferred shift
  depends on the wavelengths fitted); galaxies with two emission lines
  agree with the model to Δz ≈ 0.001. More two-line galaxies, a second
  roll (wavelength offsets between rolls) or a planetary nebula would
  test it further.
- **Only first and zeroth orders are modelled.** Other orders, and the
  ghosts of the brightest star, remain in the residual. The structure map
  masks them for the line search.
- **Morphology is assumed the same at all wavelengths.** The forward model
  uses the reference-band morphology for every wavelength, so sources with
  strong colour gradients leave residuals.
- **Single-line redshifts are ambiguous.** Use the GUI to decide; the
  photo-z p(z) helps.
- **Photo-z from four near-infrared bands is weak.** Without optical data,
  faint galaxies get p(z) about ±0.85 wide. The p(z) are calibrated, but a
  single photo-z value should not be used on its own.
- **Sources off the detector** are catalogued only where direct imaging
  covers them (issue #15; context exposures fill the padded frame). The
  test field has none, so its padding was tested by cropping.
- **Data coverage.** Tested on one detector and roll. Multi-roll data are
  grouped separately; combining rolls is future work.

See `docs/findings.md` for the full set of measurements and stress tests:
synthetic large dithers, missing filters and single exposures.

## Repository layout

```
grism_extract.py           pipeline command line (one sub-command per step)
grism_gui.py               inspection GUI
romangrism/                library: io, frames, detect, trace, sensitivity,
                           calibrate, forward, extract, lines, zguess,
                           linelimits, photoz, plotting, reportfigs,
                           combine (stacking, multi-roll association),
                           medfilt (median-filter background),
                           optmodel (the SSC in-flight optical model and
                           flux calibration), geometry (per-source trace
                           and wavelength map used by every step)
                           (report figures shared by the scripts and the GUI)
romangrism/refdata/        official effective areas, dispersion and edge tables,
                           BT-Settl dwarf templates
scripts/                   metadata summary, line-candidate, line-limit and
                           photo-z plots, simulate_roll (a synthetic second
                           roll for testing),
                           README figures
docs/findings.md           detailed results log
docs/images/               figures used in this README
```

---

## GUI reference

### Display

The GUI is built with PyQt6 + pyqtgraph and needs a display: run it on your
own machine, or over X forwarding or VNC. The forward model is rebuilt the
first time each exposure is used, which takes about 15 s.

**Theme.** Dark by default; `--theme light` gives a light one.

**Fonts.** It uses the first available of Inter, Helvetica Neue, Segoe UI,
Roboto, Fira Sans and DejaVu Sans. Inter is recommended:
https://rsms.me/inter/. Fonts default to 125 %. Use the **Format** menu (or
`Ctrl+=` / `Ctrl+-` / `Ctrl+0`) to make them larger, smaller or reset them.
The size is remembered between sessions.

**Layout.** Every panel can be resized by dragging the dividers:

- between the source list and the main area;
- between the top row, the grism image and the spectra;
- between the four top panels;
- between the 2D panels and the 1D spectrum;
- between individual 2D panels.

The layout and window size are remembered. **View → Reset layout**
(`Ctrl+Shift+R`) restores the defaults.

**Stretch.** Every image panel has a slim slider beside it: the detector
overview, the direct image, both grism panels and each 2D spectrum. Drag up
to brighten and boost faint features, or down to see bright structure. The
slider beside the 1D spectrum scales its vertical range. Double-click a
slider to reset it.

### Source list

The source list has these subsets:

- `lines` (sorted by line S/N)
- `unvetted lines`
- `galaxies`
- `stars`
- `all`

Columns: ID, reference-band flux, z, `z_phot`, line, S/N and verdict.
`z_phot` is the EAZY photo-z peak, shown once `photoz` has been run. Its
tooltip gives the 68 % range. It is highlighted when the photometry
disfavours the current line identification by more than 5:1.

Click a column header to sort by it, and click again to reverse.
Next/previous follow the sorted order.

The **#** column is the candidate rank (1 = best), and the list is in rank
order by default: line pairs first, then single lines confirmed in ≥ 2
exposures, ambiguous identifications, lines whose source is ambiguous
(overlapping traces; marked **?**, the card lists the other sources) and
single-exposure lines, and last the lines the other roll contradicts
(`combine` status *conflict*: the other roll was deep enough to see the
line and did not), each by the S/N of the identifying line. The **S/N** column is that line's S/N
(`snr_line`). Sources whose line candidates were all rejected follow,
flagged ✗ with the first failed test in the line column (the tooltip and
the source card give all of them), those closest to passing first. The
catalog **ID** is unchanged, so it still links every product. The report
pages follow the same order.

**View ▸ Segmentation outline** (key `O`, or the *outline* box under the
band cutouts) shows or hides the source's segmentation outline on the
direct image; **View ▸ RGB stretch** switches the colour composite between
the logarithmic stretch (default) and Lupton's asinh. Both are
remembered.

### Selecting sources

- Click in the detector overview to select the nearest source. Line
  sources are marked.
- Click in the direct image to select the nearest source there.
- Click a trace in either grism panel to select its source.

### Tabs

The tab bar under the title switches views. `Ctrl+1` … `Ctrl+8` (⌘ on a
Mac) select the tabs in order. Each report tab is built the first time it is opened.
The inspector's single-key shortcuts (verdicts, line keys, navigation)
work only on the Inspector, Images and Spectra tabs, so a key pressed on
another tab never records a verdict.

| tab | what it shows | needs |
|---|---|---|
| **Inspector** | the source-by-source view described above | the pipeline up to `lines` |
| **Images** | the inspector's detector coadd (with each grism exposure's footprint dashed) and direct image (with the band cutouts: click one, or RGB, to show it large), large, for a closer look. They are the same panels, moved into this tab while it is open: zoom, pan, stretch, band switching and clicking work as in the inspector. A bar at the top shows the source, with Prev/Next | the pipeline up to `lines` |
| **Spectra** | the inspector's Spectra panel (2D and 1D), large, in the same way | the pipeline up to `lines` |
| **Forward model** | data − background, forward model and residual of a whole grism exposure (detector orientation). See below | `model` |
| **Rolls** | every grism exposure of every roll angle around the selected source: one row per roll, each panel in its own detector frame with the telescope PA and the dispersion direction on the sky in its title. The selected trace is outlined, overlapping traces are dashed and the zeroth order is circled. Click a trace to select its source. **Lock views** zooms and pans every panel together, keeping the same scale and the same offset from the selected trace in each panel's own frame. The slider at the right stretches all panels at once, with **same levels for all** or **levels per panel**; **Rescale to view** sets the levels from the pixels in view (done automatically for each source) | `model` (and `combine` for several rolls) |
| **Line limits** | the line-flux sensitivity figure: limits vs wavelength by source size (confirmed lines with ±1σ error bars), completeness, recovery vs predicted S/N, noise calibration. The title gives the grism files (compressed: `r…_{0003–0011}_wfi01_grism_cal.asdf`) and exposure times. The figure keeps its shape and scales with the window | `limits` |
| **Calibration** | the `calibrate` figure of the chosen exposure: wavelength zero point from stellar features, measured/official response, one star's fit. A summary line gives the number of stars, band edges, dispersion, trace length, response ratio and gain | `calibrate` |
| **Photo-z vs grism** | photo-z against grism redshift, the p(z) calibration curve, and p(z) of the ambiguous single-line sources with their line hypotheses. The grism redshifts use the line identification from the lines alone (the photo-z would make the comparison circular); where the photo-z changes the identification the GUI and report adopt, a grey link joins the two redshifts. Those sources are marked `*` in the Sources list's line column, with the lines-only identification in its tooltip | `photoz` |

When a tab's products are missing, it says which step to run.

**Figure tabs** (Line limits and Photo-z vs grism) are drawn live from the
products, with matplotlib's toolbar: home, back/forward, pan, zoom to
rectangle, subplot spacing and **save** (PNG, PDF, SVG and so on). Scroll
(two fingers on a trackpad) or pinch to zoom about the cursor;
double-click to return to the full view. The
figures re-lay themselves out when the window is resized.

**Calibration tab.** Choose the exposure at the top; **Save figure…** saves
its PNG. Use the wheel to
zoom and drag to pan; double-click to fit the figure. The summary line also
gives the units of the L2 data (DN/s, or MJy/sr when the pipeline's flux
step has been applied). A response ratio outside 0.7–1.3 is shown in red:
it usually means a units or gain mismatch rather than a real throughput
difference, and the notes list what to check.

**File menu:** Save verdicts, Close window (⌘W / Ctrl+W), Quit (⌘Q /
Ctrl+Q). Closing saves the layout.

### Hiding panels and window size

Every inspector panel has a **–** button beside its title that hides it.
**View → Panels** shows or hides each one, and **Show all panels** brings
them all back; the choice is remembered. The rotated **Grism image** panel
is hidden by default, since the **Grism exposure** panel carries its
controls.

The panels shrink as far as the window does: the Source box and the rows
of controls scroll when there is not room for them, so the window fits a
laptop screen even maximized.

**Forward model tab:**
- **Choose the exposure** at the top. The model is built on first use,
  about 15 s. The header shows the residual's robust rms against the
  data's.
- **Three panels move together:** zooming or panning any of them moves
  the other two.
- **One stretch for all three.** The slider at the right sets it, from
  the data's distribution, so model and residual are directly
  comparable. Double-click the slider to reset it.
- **The selected source's trace is outlined** in all three panels, with
  its zeroth order circled. It follows the selection in the inspector.
- **Click a trace to select its source.** **Open in Inspector** (or
  `Ctrl+1`) switches to the inspector for that source.
- **Go to selected** zooms to the selected trace; **Full frame** shows the
  whole detector.

### Linked image panels

The direct image, the Grism exposure panel and the rotated Grism image
panel can move together:

- **Link** (or `Ctrl+L`, or **View → Link image panels**) switches the
  linking on and off; the choice is remembered.
- When linked, zooming or panning any of the three moves the others to the
  matching region. The mapping uses the WCS (an affine fit to the catalog
  positions) and the local trace offsets.
- **Reset view** (or `v`) re-centres the panels on the selected source.
  When unlinked, each panel returns to its own default view.

Selecting a source always re-centres all panels. The detector overview
outlines the area shown in the direct image. Zooming is limited to between
a few pixels and the whole detector.

### Grism exposure

The panel beside the direct image, in the same orientation. Choose the
exposure and what to show at its top: data − background, data, the forward
model or the residual. The selected trace is outlined, and its zeroth order
is circled when it lands on the detector. Traces that overlap it are dashed;
the "Overlapping traces" button switches them on and off. Drag to pan and
use the wheel to zoom.

The optional **Grism image** panel (View → Panels) shows the same exposure
turned so that the dispersion runs left to right, with the overlapping
traces labelled by ID.

### 1D spectrum

Line markers are coloured by family:

| colour | lines |
|---|---|
| pink | Balmer |
| green | [OIII] |
| violet | [OII], [NeIII] |
| yellow | [NII], [SII] |
| orange | [SIII] |
| rust | Paschen |
| cyan | HeI |
| blue | UV lines |

Check the contamination panels too: a "line" that sits on a compact feature
there (another source's zeroth order, say) is not real.

### Keys

| key | action |
|---|---|
| `→` / `n`, `←` / `p` | next / previous source |
| `g` / `m` / `b` | verdict good / maybe / bad (saved at once, then moves on) |
| click a feature, then `h` `o` `2` `l` `e` `s` | set z with that feature as Hα, [OIII]5007, [OII], Lyα, Hβ, [SIII]9531 |
| `r` | rest / observed wavelength |
| `1` / `3` / `5` | 1D smoothing |
| `d` | 2D smoothing |
| `Ctrl+S` | save |
| `Ctrl+=` / `Ctrl+-` / `Ctrl+0` | font size |
| `Ctrl+Shift+R` | reset layout |
| `Ctrl+1` … `Ctrl+5` | switch tab: Inspector, Forward model, Line limits, Calibration, Photo-z vs grism |
| `v` | reset the image views |
| `Ctrl+L` | link / unlink the image panels |

The redshift box and the hypothesis menu also set z. Press Enter in the
comment box to return to the plots.

### Saved verdicts

Verdicts go to `outputs/inspection_<group>.fits` and `.csv` and are reloaded
on the next start. Each row holds:

- ID, group, RA/Dec, reference-frame x/y
- number of exposures
- `z_visual` and the line ID
- verdict and comment
- time and calibration version
- the photo-z: `z_phot`, `z_phot_16`, `z_phot_84` (NaN if `photoz` has
  not been run)

### Command line

| option | meaning |
|---|---|
| `-i`, `-o` | input and output directories, as for the pipeline |
| `--group` | the primary group (roll) when there are several. After `combine`, every roll is shown with this group's source IDs |
| `--subset` | starting source list |
| `--start ID` | open at this source |
| `--theme dark\|light` | colour theme |
| `--bkg auto\|median\|model` | show the median-filter or forward-model extraction (`auto`, the default: median when its products exist) |
| `--single-roll` | show only the `--group` roll even after `combine` |
| `--no-photoz-prior` | choose single-line identifications without the photo-z |
| `--screenshot FILE` | render one view to a PNG and exit |

For a batch screenshot with no display:

```bash
QT_QPA_PLATFORM=offscreen python grism_gui.py -i data/L2 -o outputs --start 1879 --screenshot out.png
```
