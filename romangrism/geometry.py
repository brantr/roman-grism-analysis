"""Per-source trace geometry and wavelength map of one grism exposure.

Every step that needs to know where a source's spectrum falls, or what
wavelength a row holds, goes through `Geometry`:

* rows are counted as r' = y_row - y - lo (offset from the row of the
  per-SCA blue-edge wavelength, as everywhere in the pipeline);
* lam(i, r') [A], disp(i, r') [A/row], rp_of_lam(i, lam);
* xoff(i, r'): trace-centre column minus the source's x;
* dx, tilt, lo: per-source arrays, the straight-line approximation of the
  trace (x = x_s + dx + tilt * (y_row - y_s)) for code that only needs
  that (curvature is < 0.1 px on WFI01).

Two backends:

* official (issue #14): the SSC in-flight optical model, evaluated per
  source by the trace step (columns om_lo, om_lam, om_x of
  sources_<grism>.fits; see optmodel.py), plus small corrections measured
  on the exposure's stars: dx (cross-dispersion, trace step), dy (rows
  along the dispersion) and eps (dispersion scale, calibrate step);
* legacy: the empirical trace polynomials (DX, TILT, LO) and one global
  wavelength map lambda(r') from the field-centre dispersion table
  (outputs made before issue #14).
"""
import os

import numpy as np

from . import refdata
from . import sensitivity as sv
from . import trace as tr
from .util import load_json

P = np.polynomial.polynomial
RP_VALID = (-55.0, 910.0)     # r' covered by the polynomial fits


class Geometry:
    def __init__(self, t, models=None, lam_blue_A=None, corr=None,
                 official=None):
        self.t = t
        self.n = len(t)
        has_om = "om_lam" in t.colnames and np.isfinite(
            np.asarray(t["om_lo"], float)).any()
        self.official = has_om if official is None else (official and has_om)
        corr = corr or {}
        self.corr = dict(dx=float(corr.get("dx", 0.0) or 0.0),
                         dy=float(corr.get("dy", 0.0) or 0.0),
                         eps=float(corr.get("eps", 0.0) or 0.0))
        self.x = np.asarray(t["x"], float)
        self.y = np.asarray(t["y"], float)
        if self.official and "OMLBLUE" in t.meta:
            # the blue reference the per-source fits were made from
            lam_blue_A = float(t.meta["OMLBLUE"])
        if lam_blue_A is None:
            lam_blue_A = float(t.meta.get("OMLBLUE", np.nan))
        self.lam_blue = float(lam_blue_A)
        if self.official:
            self.cl = np.asarray(t["om_lam"], float)
            self.cx = np.asarray(t["om_x"], float)
            lo = np.asarray(t["om_lo"], float)
            # sources the model could not place: the field median
            bad = ~np.isfinite(lo) | ~np.all(np.isfinite(self.cl), 1)
            if bad.any() and (~bad).any():
                lo = np.where(bad, np.nanmedian(lo[~bad]), lo)
                self.cl[bad] = np.nanmedian(self.cl[~bad], 0)
                self.cx[bad] = np.nanmedian(self.cx[~bad], 0)
            self.valid = ~bad
            self.lo = lo + self.corr["dy"]
        else:
            if models is None:
                raise ValueError("legacy geometry needs the trace models")
            self.models = models
            self.lo = tr.eval_poly(models["lo"], self.x, self.y)
            self._dx = tr.eval_poly(models["dx"], self.x, self.y)
            self._tilt = tr.eval_poly(models["tilt"], self.x, self.y)
            self.valid = np.ones(self.n, bool)
        self._lin = None

    # ------------------------------------------------------ wavelength
    def _lam_om(self, cl, rp):
        rp = np.asarray(rp, float)
        rc = np.clip(rp, *RP_VALID)
        u = (rc - 420.0) / 420.0
        lam = P.polyval(u, cl)
        if np.any(rc != rp):
            d = P.polyval(u, P.polyder(cl)) / 420.0
            lam = lam + (rp - rc) * d
        lb = self.lam_blue
        return lb + (lam - lb) * (1.0 + self.corr["eps"])

    def lam(self, i, rp):
        """Wavelength [A] of source i at rows r'."""
        if self.official:
            return self._lam_om(self.cl[i], rp)
        rp = np.asarray(rp, float)
        lam = sv.lambda_of_rprime(np.clip(rp, 0, None), self.lam_blue)
        return np.where(rp < 0, self.lam_blue + rp * 10.8, lam)

    def disp(self, i, rp):
        """Dispersion [A/row] of source i at rows r'."""
        if self.official:
            rp = np.clip(np.asarray(rp, float), *RP_VALID)
            u = (rp - 420.0) / 420.0
            return (P.polyval(u, P.polyder(self.cl[i])) / 420.0
                    * (1.0 + self.corr["eps"]))
        lam = self.lam(i, rp)
        return np.interp(lam / 10.0, *refdata.grism_dispersion_center()) \
            * 10.0

    def lam_grid(self, rp):
        """(n, len(rp)) wavelengths of every source on rows rp."""
        rp = np.asarray(rp, float)
        if not self.official:
            return np.broadcast_to(self.lam(0, rp), (self.n, len(rp))).copy()
        rc = np.clip(rp, *RP_VALID)
        u = (rc - 420.0) / 420.0
        lam = P.polyval(u, self.cl.T)                     # (n, m)
        ext = rc != rp
        if ext.any():
            d = P.polyval(u, P.polyder(self.cl.T)) / 420.0
            lam = lam + (rp - rc)[None, :] * d
        lb = self.lam_blue
        return lb + (lam - lb) * (1.0 + self.corr["eps"])

    def disp_grid(self, rp):
        rp = np.asarray(rp, float)
        if not self.official:
            return np.broadcast_to(self.disp(0, rp), (self.n, len(rp))).copy()
        u = (np.clip(rp, *RP_VALID) - 420.0) / 420.0
        return (P.polyval(u, P.polyder(self.cl.T)) / 420.0
                * (1.0 + self.corr["eps"]))

    def rp_of_lam(self, i, lam):
        """Rows r' of source i where the wavelength is `lam` [A]."""
        g = np.arange(RP_VALID[0] - 40, RP_VALID[1] + 40, 0.25)
        return np.interp(lam, self.lam(i, g), g, left=np.nan, right=np.nan)

    def row_of_lam(self, i, lam):
        """Detector row (grism frame) of wavelength `lam` for source i."""
        return self.y[i] + self.lo[i] + self.rp_of_lam(i, lam)

    # -------------------------------------------------------- geometry
    def xoff(self, i, rp):
        """Trace-centre column minus the source's x, at rows r'."""
        rp = np.asarray(rp, float)
        if self.official:
            u = (np.clip(rp, *RP_VALID) - 420.0) / 420.0
            return P.polyval(u, self.cx[i]) + self.corr["dx"]
        return self._dx[i] + self._tilt[i] * (rp + self.lo[i])

    def xoff_grid(self, rp):
        rp = np.asarray(rp, float)
        if not self.official:
            return self._dx[:, None] + self._tilt[:, None] * (
                rp[None, :] + self.lo[:, None])
        u = (np.clip(rp, *RP_VALID) - 420.0) / 420.0
        return P.polyval(u, self.cx.T) + self.corr["dx"]

    def x_at_row(self, i, row):
        """Trace-centre column of source i at detector row(s) `row`."""
        return self.x[i] + self.xoff(i, np.asarray(row, float)
                                     - self.y[i] - self.lo[i])

    def _linear(self):
        if self._lin is None:
            if self.official:
                r = np.array([100.0, 700.0])
                xo = self.xoff_grid(r)                    # (n, 2)
                tilt = (xo[:, 1] - xo[:, 0]) / (r[1] - r[0])
                # x offset extrapolated to the source's own row (r' = -lo)
                dx = xo[:, 0] + tilt * (-self.lo - r[0])
            else:
                dx, tilt = self._dx, self._tilt
            self._lin = (np.asarray(dx, float), np.asarray(tilt, float))
        return self._lin

    @property
    def dx(self):
        return self._linear()[0]

    @property
    def tilt(self):
        return self._linear()[1]

    def describe(self):
        if self.official:
            from . import optmodel
            v = optmodel.version()
            return (f"official in-flight optical model {v['optical_model']}"
                    f" (GDPS {v['commit']}); corrections dx "
                    f"{self.corr['dx']:+.2f} px, dy {self.corr['dy']:+.2f} "
                    f"rows, eps {self.corr['eps']:+.4f}")
        return ("legacy: empirical trace polynomials and the field-centre "
                f"dispersion table from a {self.lam_blue:.0f} A blue edge")


def corrections(outdir, name):
    """Star-measured corrections to the official model: dx from the trace
    step, dy and eps from the calibrate step (zeros where not measured)."""
    c = {}
    f = os.path.join(outdir, f"trace_{name}.json")
    if os.path.exists(f):
        c.update(load_json(f).get("optmodel", {}).get("correction", {}))
    f = os.path.join(outdir, f"calib_{name}.json")
    if os.path.exists(f):
        c.update(load_json(f).get("adopted", {}).get("optmodel_correction",
                                                     {}))
    return {k: c[k] for k in ("dx", "dy", "eps") if k in c}


def load(outdir, name, t=None):
    """Geometry of exposure `name` from its products."""
    from astropy.table import Table
    if t is None:
        t = Table.read(os.path.join(outdir, f"sources_{name}.fits"))
    tres = load_json(os.path.join(outdir, f"trace_{name}.json"))
    cf = os.path.join(outdir, f"calib_{name}.json")
    lam_blue = None
    if os.path.exists(cf):
        lam_blue = load_json(cf)["adopted"].get("lam_blue_edge_A")
    if lam_blue is None:
        lam_blue = t.meta.get("OMLBLUE")
    return Geometry(t, models=tres.get("models"), lam_blue_A=lam_blue,
                    corr=corrections(outdir, name))
