# Roman grism analysis

Catalog-free matching of Roman WFI slitless grism traces to direct-image
sources, spectral extraction and redshift fitting. See `HANDOVER.md` for the
plan and `docs/findings.md` for results so far.

## Quick start
```
pip install -r requirements.txt --break-system-packages
gdown https://drive.google.com/drive/folders/1sSfilc91ETSQoactY-m1OcChG3Yq9gn_ -O data/
python scripts/inspect_metadata.py -i data/L2 --csv outputs/metadata_summary.csv
python grism_extract.py detect -i data/L2 -o outputs
python grism_extract.py trace  -i data/L2 -o outputs
python grism_extract.py calibrate -i data/L2 -o outputs
python grism_extract.py model -i data/L2 -o outputs
python grism_extract.py extract -i data/L2 -o outputs
python grism_extract.py lines -i data/L2 -o outputs
python grism_gui.py -i data/L2 -o outputs                     # visual inspection
python scripts/plot_line_candidates.py -i data/L2 -o outputs  # rest-frame plots
```
Data (`data/`) and products (`outputs/`) are not tracked in git.

The input directory may hold any mix of grism and direct-image L2 exposures:
any subset of filters, several dithers, several visits, detectors or roll
angles. Exposures are grouped by detector and roll; within a group all direct
exposures are resampled onto one reference frame and coadded per filter, one
source catalog is built, and its positions are mapped into each grism
exposure through the WCS. Steps degrade gracefully with fewer filters (see
`docs/findings.md`). `--ref` chooses the detection filter (default F106, then
F129, F146, F158, …).

## Inspection GUI (`grism_gui.py`)
PyQt6 + pyqtgraph. Needs a display (run it on your own machine, or over X
forwarding / VNC). The forward model is rebuilt on first use of each
exposure (~15 s). Dark theme by default; `--theme light` for a light one.
Uses the first available of Inter, Helvetica Neue, Segoe UI, Roboto, Fira
Sans, DejaVu Sans (Inter recommended: https://rsms.me/inter/).

- **Left:** source list. Subsets: `lines` (sorted by line S/N), `unvetted lines`,
  `galaxies`, `stars`, `all`. Click a column header to sort by it (again to
  reverse); next/previous follow the sorted order.
- **Top:** detector overview in F106 (click to select the nearest source;
  line sources are marked green); F106 cutout with the segmentation outline;
  source info (four-band DN/s, contamination ratio, lines, line redshift).
- **Middle:** for each exposure, data − background, the contamination model,
  and the cleaned 2D spectrum. These share the wavelength axis with the 1D plot.
- **Grism image:** the grism exposure itself, rotated so the dispersion runs
  horizontally (x = detector y, y = detector x). Choose the exposure and what
  to show (data − background, data, forward model, residual). Selecting a
  source recentres and zooms on its trace (outlined, with its zeroth order
  circled when it lands on the detector); traces that overlap it are drawn
  dashed with their IDs. Click a trace to select its source; click the
  direct-image cutout to select the nearest source there.
- **Bottom:** 1D spectra of both exposures in **rest wavelength** (from the line
  redshift), with the ±1σ band, the continuum model, the subtracted
  contamination, and line markers coloured by family (Balmer pink, [OIII]
  green, [OII]/[NeIII] violet, [NII]/[SII] yellow, [SIII] orange, Paschen
  rust, HeI cyan, UV lines blue).
- Verdicts are colour-coded in the table, on the overview markers and in the
  header progress bar. Check the contamination panels: a "line" that sits on
  a compact feature there (e.g. another source's zeroth order) is not real.

A slim slider beside every image panel (detector overview, direct cutout,
grism image, each 2D spectrum) sets its stretch: drag up to brighten and
boost faint features, down to see bright structure. The slider beside the 1D
spectrum scales its vertical range. Double-click a slider to reset it.

Every panel can be resized: drag the dividers between the source list and
the main area, between the top row and the spectra, between the three top
panels, between the 2D panels and the 1D spectrum, and between individual 2D
panels. The layout and window size are remembered; **View → Reset layout**
(`Ctrl+Shift+R`) restores the defaults.

Fonts default to 125 %; use the **Format** menu (or `Ctrl+=` / `Ctrl+-` /
`Ctrl+0`) to make them larger, smaller or reset them. The size is remembered
between sessions.

Keys: `→`/`n` next, `←`/`p` previous; `g`/`m`/`b` verdict good / maybe / bad
(saved at once, then moves on); click a feature in the 1D plot, then
`h` Hα, `o` [OIII]5007, `2` [OII], `l` Lyα, `e` Hβ, `s` [SIII]9531 to set z
from it; `r` rest / observed; `1`/`3`/`5` 1D smoothing; `d` 2D smoothing;
`Ctrl+S` save. The redshift box and the hypothesis menu also set z. Press
Enter in the comment box to return to the plots.
Verdicts go to `outputs/inspection_<group>.fits` and `.csv` (ID, group,
RA/Dec, reference-frame x/y, number of exposures, z_visual, line ID, verdict,
comment, time, calibration version) and are reloaded on the next start.
With several groups (detectors / roll angles), choose one with `--group`.

Batch screenshot (no display needed):
`QT_QPA_PLATFORM=offscreen python grism_gui.py -i data/L2 -o outputs --start 1276 --screenshot out.png`
