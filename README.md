# Roman grism analysis

Catalog-free matching of Roman WFI slitless grism traces to direct-image
sources, spectral extraction and redshift fitting. See `HANDOVER.md` for the
plan and `docs/findings.md` for results so far.

## Quick start
```
pip install roman_datamodels asdf gwcs photutils gdown --break-system-packages
gdown https://drive.google.com/drive/folders/1sSfilc91ETSQoactY-m1OcChG3Yq9gn_ -O data/
python scripts/inspect_metadata.py data/L2 --csv outputs/metadata_summary.csv
python grism_extract.py detect data/L2 -o outputs
python grism_extract.py trace  data/L2 -o outputs
python grism_extract.py calibrate data/L2 -o outputs
python grism_extract.py model data/L2 -o outputs
python grism_extract.py extract data/L2 -o outputs
python grism_extract.py lines data/L2 -o outputs
```
Data (`data/`) and products (`outputs/`) are not tracked in git.
