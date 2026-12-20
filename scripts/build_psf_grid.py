#!/usr/bin/env python
"""Build the STPSF PSF grid the grism forward model uses (issue #17).

Run once per detector, on a machine where STPSF and its data files are
installed (pip install stpsf; the data, ~300 MB, download on first use):

    python scripts/build_psf_grid.py                    # WFI01
    python scripts/build_psf_grid.py --detectors WFI01 WFI02

Writes data/psf/stpsf_grid_<detector>.npz (~60 MB each; data/ is not in
git) holding, at a grid of detector positions:

  * grism (GRISM1) PSFs at monochromatic wavelengths 0.95-2.00 um, and
  * the broadband PSF of every WFI imaging filter (the direct-image stamps
    that the forward model disperses are images in one of these),

all oversampled by 4 and with the geometric distortion that STPSF includes
for Roman. The pipeline reads the file if it is there and otherwise keeps
its Gaussian approximation of the grism PSF.

Takes a few minutes per detector (0.07 s per monochromatic PSF on an
M-series Mac).
"""
import argparse
import datetime
import os
import sys
import time

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--detectors", nargs="+", default=["WFI01"])
    ap.add_argument("--positions", type=int, default=5,
                    help="N x N detector positions (default 5)")
    ap.add_argument("--wave-min", type=float, default=0.95)
    ap.add_argument("--wave-max", type=float, default=2.00)
    ap.add_argument("--wave-step", type=float, default=0.05)
    ap.add_argument("--oversample", type=int, default=4)
    ap.add_argument("--fov", type=int, default=41,
                    help="PSF size in detector pixels (default 41)")
    ap.add_argument("--grism", default="GRISM1")
    ap.add_argument("--out", default=os.path.join("data", "psf"))
    a = ap.parse_args()

    import stpsf
    from stpsf import roman
    os.makedirs(a.out, exist_ok=True)
    waves = np.round(np.arange(a.wave_min, a.wave_max + 1e-9,
                               a.wave_step), 4)
    edge = 4088 / (2 * a.positions)
    pos1d = np.linspace(edge, 4087 - edge, a.positions)
    positions = np.array([(x, y) for y in pos1d for x in pos1d])
    n = a.fov * a.oversample

    def calc(wfi, **kw):
        h = wfi.calc_psf(fov_pixels=a.fov, oversample=a.oversample, **kw)
        names = [x.name for x in h]
        img = np.asarray(h["OVERDIST" if "OVERDIST" in names else 1].data,
                         np.float32)
        out = np.zeros((n, n), np.float32)
        m = min(n, img.shape[0])
        out[:m, :m] = img[:m, :m]
        return out

    for det in a.detectors:
        t0 = time.time()
        wfi = roman.WFI()
        wfi.detector = det
        bands = [f for f in wfi.filter_list
                 if not (f.startswith("GRISM") or f.startswith("PRISM"))]
        print(f"{det}: {len(positions)} positions; {a.grism} at "
              f"{len(waves)} wavelengths; imaging {', '.join(bands)}",
              flush=True)
        grism = np.zeros((len(positions), len(waves), n, n), np.float32)
        imaging = np.zeros((len(positions), len(bands), n, n), np.float32)
        for i, pos in enumerate(positions):
            wfi.detector_position = (float(pos[0]), float(pos[1]))
            wfi.filter = a.grism
            for j, lam in enumerate(waves):
                grism[i, j] = calc(wfi, monochromatic=float(lam) * 1e-6)
            for j, b in enumerate(bands):
                wfi.filter = b
                imaging[i, j] = calc(wfi)
            print(f"  position {i + 1}/{len(positions)} "
                  f"({pos[0]:.0f}, {pos[1]:.0f}): {time.time() - t0:.0f} s",
                  flush=True)
        try:
            _, dver = stpsf.utils.get_stpsf_data_path(return_version=True)
        except Exception:
            dver = "unknown"
        path = os.path.join(a.out, f"stpsf_grid_{det}.npz")
        np.savez_compressed(
            path, grism=grism, imaging=imaging, positions=positions,
            waves_um=waves, bands=np.array(bands), oversample=a.oversample,
            fov=a.fov, detector=det, grism_filter=a.grism,
            stpsf_version=stpsf.__version__, data_version=str(dver),
            created=datetime.datetime.now().isoformat(timespec="seconds"))
        print(f"  wrote {path} ({os.path.getsize(path) / 1e6:.0f} MB, "
              f"{(time.time() - t0) / 60:.1f} min)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
