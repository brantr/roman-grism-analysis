"""Reference data shipped with the package (see refdata/ for provenance).

- Roman WFI effective areas for all 18 SCAs (v8, 2024-03-01): all filters,
  prism, grism 1st and 0th order, from
  RomanSpaceTelescope/roman-technical-information.
- Grism edge wavelengths per SCA (coating-witness based) from the same.
- Grism dispersion at field centre (TVAC2 + optical model).
- BT-Settl low-resolution dwarf-star models (via pystellibs).
"""
import os

import numpy as np

HERE = os.path.join(os.path.dirname(__file__), "refdata")

# nm, from WFI_grism_edge_wavelengths.ecsv (coating witness measurements)
GRISM_EDGES_NM = {
    "WFI01": (996.82, 1923.14), "WFI02": (996.72, 1922.92),
    "WFI03": (995.61, 1920.66), "WFI04": (995.79, 1921.02),
    "WFI05": (995.92, 1921.29), "WFI06": (994.98, 1919.35),
    "WFI07": (993.45, 1916.22), "WFI08": (994.04, 1917.43),
    "WFI09": (993.71, 1916.75), "WFI10": (996.75, 1922.98),
    "WFI11": (996.63, 1922.74), "WFI12": (995.50, 1920.43),
    "WFI13": (995.41, 1920.25), "WFI14": (995.55, 1920.52),
    "WFI15": (994.65, 1918.67), "WFI16": (992.96, 1915.22),
    "WFI17": (993.51, 1916.35), "WFI18": (993.22, 1915.75),
}


def _read_csv(path):
    with open(path) as fh:
        lines = [ln for ln in fh if not ln.startswith("#") and ln.strip()]
    names = [c.strip() for c in lines[0].split(",")]
    arr = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:]])
    return {n: arr[:, i] for i, n in enumerate(names)}


def effective_area(detector="WFI01"):
    """Effective areas in m^2 vs wavelength in microns (key 'Wave') for one
    detector (WFI01..WFI18): all imaging filters, Prism, Grism_1stOrder and
    Grism_0thOrder."""
    z = np.load(os.path.join(HERE, "roman_effarea_v8_allSCA.npz"))
    det = str(detector).upper()
    if det not in z.files:
        raise KeyError(f"no effective areas for detector {detector}")
    arr = z[det].astype(float)
    out = {"Wave": z["wave_um"].astype(float)}
    for i, c in enumerate(z["columns"]):
        out[str(c)] = arr[:, i]
    return out


def available_filters(detector="WFI01"):
    a = effective_area(detector)
    return [k for k in a if k.startswith("F")]


def grism_dispersion_center():
    """(wavelength nm, dispersion nm/pix) at field centre."""
    d = _read_csv(os.path.join(HERE, "roman_grism_dispersion_center.csv"))
    return d["g_mean_lam"], d["g_dispersion"]


def stellar_templates():
    """BT-Settl dwarfs: dict(wave_A, flam[n, nw], teff, logg, logz)."""
    z = np.load(os.path.join(HERE, "btsettl_dwarfs_0.8-2.45um.npz"))
    return {k: z[k] for k in ("wave_A", "flam", "teff", "logg", "logz")}
