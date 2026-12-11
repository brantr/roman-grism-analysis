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

## Inspection GUI (`grism_gui.py`)
PyQt6 + pyqtgraph. Needs a display (run it on your own machine, or over X
forwarding / VNC). The forward model is rebuilt on first use of each
exposure (~15 s). Dark theme by default; `--theme light` for a light one.
Uses the first available of Inter, Helvetica Neue, Segoe UI, Roboto, Fira
Sans, DejaVu Sans (Inter recommended: https://rsms.me/inter/).

- **Left:** source list. Subsets: `lines` (sorted by line S/N), `unvetted lines`,
  `galaxies`, `stars`, `all`.
- **Top:** detector overview in F106 (click to select the nearest source;
  line sources are marked green); F106 cutout with the segmentation outline;
  source info (four-band DN/s, contamination ratio, lines, line redshift).
- **Middle:** for each exposure, data − background, the contamination model,
  and the cleaned 2D spectrum. These share the wavelength axis with the 1D plot.
- **Bottom:** 1D spectra of both exposures in **rest wavelength** (from the line
  redshift), with the ±1σ band, the continuum model, the subtracted
  contamination, and line markers coloured by family (Balmer pink, [OIII]
  green, [OII]/[NeIII] violet, [NII]/[SII] yellow, [SIII] orange, Paschen
  rust, HeI cyan, UV lines blue).
- Verdicts are colour-coded in the table, on the overview markers and in the
  header progress bar. Check the contamination panels: a "line" that sits on
  a compact feature there (e.g. another source's zeroth order) is not real.

Keys: `→`/`n` next, `←`/`p` previous; `g`/`m`/`b` verdict good / maybe / bad
(saved at once, then moves on); click a feature in the 1D plot, then
`h` Hα, `o` [OIII]5007, `2` [OII], `l` Lyα, `e` Hβ, `s` [SIII]9531 to set z
from it; `r` rest / observed; `1`/`3`/`5` 1D smoothing; `d` 2D smoothing;
`Ctrl+S` save. The redshift box and the hypothesis menu also set z. Press
Enter in the comment box to return to the plots.
Verdicts go to `outputs/inspection.fits` and `.csv` (IDs in both exposures,
RA/Dec, x/y, z_visual, line ID, verdict, comment, time, calibration version)
and are reloaded on the next start.

Batch screenshot (no display needed):
`QT_QPA_PLATFORM=offscreen python grism_gui.py -i data/L2 -o outputs --start 1276 --screenshot out.png`
