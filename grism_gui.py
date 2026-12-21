#!/usr/bin/env python
"""Visual inspection GUI for Roman grism sources and spectra.

    python grism_gui.py -i data/L2 -o outputs [--subset lines] [--start ID]
                        [--theme dark|light]

Run after the pipeline steps (detect, trace, calibrate, model, extract,
lines). Spectra are shown in REST wavelength using the current redshift
(from the line identifications; change it with the controls).

Panels
  overview   reference-filter coadd of the detector (group reference frame);
             click to select the nearest source
             (line sources marked; colour = verdict)
  direct     reference-filter cutout with the segmentation outline
  2D         for each exposure: data - background, contamination model,
             and cleaned (data - background - other sources), on the same
             rest-wavelength axis as the 1D plot
  1D         both exposures, +-1 sigma band, forward-model continuum,
             subtracted contamination, line markers coloured by family

Keys
  Right / n   next source            Left / p    previous source
  g / m / b   verdict good / maybe / bad (saved immediately)
  click 1D    choose a feature, then press a line key to set z from it:
              h = H-alpha, o = [OIII]5007, 2 = [OII], l = Ly-alpha,
              e = H-beta, s = [SIII]9531
  r           toggle rest / observed wavelength
  1 / 3 / 5   1D smoothing (boxcar rows)     d   toggle 2D display smoothing
  Ctrl+S      save verdicts (also saved on every verdict)
  Ctrl+= / Ctrl+- / Ctrl+0   font size larger / smaller / reset
              (Format menu; remembered between sessions)
Verdicts are written to <outdir>/inspection_<group>.fits and .csv.
"""
import argparse
import datetime
import os
import time
import sys

import numpy as np

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt6")
import pyqtgraph as pg                                    # noqa: E402
from PyQt6 import QtCore, QtGui, QtWidgets                # noqa: E402

KEY_LINES = {"h": "Ha", "o": "[OIII]", "2": "[OII]", "l": "Lya",
             "e": "Hb", "s": "[SIII]9531"}
FONT_STACK = ["Inter", "Helvetica Neue", "Segoe UI", "Roboto", "SF Pro Text",
              "Fira Sans", "DejaVu Sans", "Arial"]

# ---------------------------------------------------------------- themes
THEMES = {
    "dark": dict(
        bg="#14171f", panel="#1b202b", panel2="#232938", border="#2f3747",
        text="#dde3ee", muted="#8a94a8", accent="#4fb3bf", accent2="#e0af68",
        grid=(255, 255, 255, 18), zero="#3a4357",
        exp=["#eef2f8", "#5ea8ff", "#c3e88d", "#f78c6c", "#c792ea",
             "#ffcb6b"], band=(238, 242, 248, 38),
        model="#ffb86c", contam="#7d879b", pick="#ffd166",
        good="#3fb27f", maybe="#e0a43a", bad="#e05561", unvetted="#4fb3bf",
        cmap_img="inferno", cmap_2d="inferno", cmap_contam="cividis",
        cmap_raw="CET-L1", window="#7ee0e8", noise="#ff6b6b",
        stack="#ffffff", label_fill=(20, 23, 31, 200)),
    "light": dict(
        bg="#eef1f5", panel="#ffffff", panel2="#f6f8fb", border="#d5dbe5",
        text="#1d2330", muted="#5d6779", accent="#1f8a9a", accent2="#b7791f",
        grid=(0, 0, 0, 20), zero="#c4cbd6",
        exp=["#1d2330", "#2f6fdb", "#2f9e44", "#d9480f", "#7048e8",
             "#e67700"], band=(29, 35, 48, 32),
        model="#e8590c", contam="#8a94a8", pick="#d9480f",
        good="#2f9e65", maybe="#c98a1a", bad="#d13c4b", unvetted="#1f8a9a",
        cmap_img="CET-L1", cmap_2d="CET-L1", cmap_contam="CET-L12",
        cmap_raw="CET-L1", window="#0b7285", noise="#e03131",
        stack="#000000", label_fill=(255, 255, 255, 210)),
}

# line families -> colour (same in both themes; chosen to read on either)
LINE_FAMILY = {
    "Ha": "#ff5c8a", "Hb": "#ff5c8a", "Hg": "#ff5c8a",
    "[OIII]": "#3ddc84", "[OIII]4959": "#3ddc84",
    "[OII]": "#b388ff", "[NeIII]": "#b388ff",
    "[NII]": "#f4c542", "[SII]": "#f4c542",
    "[SIII]9069": "#ff9f43", "[SIII]9531": "#ff9f43",
    "Pab": "#e17055", "Pag": "#e17055", "Paa": "#e17055",
    "HeI10830": "#4dd0e1", "HeI5877": "#4dd0e1",
    "Lya": "#7aa2f7", "CIV": "#7aa2f7", "MgII": "#7aa2f7",
}
LINE_PRETTY = {"Ha": "Hα", "Hb": "Hβ", "Hg": "Hγ", "Lya": "Lyα",
               "Pab": "Paβ", "Pag": "Paγ", "Paa": "Paα",
               "[OIII]": "[OIII]5007", "[OIII]4959": "4959",
               "[SIII]9069": "[SIII]9069", "[SIII]9531": "[SIII]9531",
               "HeI10830": "HeI", "HeI5877": "HeI", "[NII]": "[NII]"}


# markers drawn without a label (they sit on top of a stronger line's label)
NO_LABEL = {"[NII]"}


def pretty(name):
    if "+" in name:
        return " + ".join(pretty(n) for n in name.split("+"))
    return LINE_PRETTY.get(name, name)


def pick_font(size=10, weight=None):
    fams = set(QtGui.QFontDatabase.families())
    fam = next((f for f in FONT_STACK if f in fams), None)
    f = QtGui.QFont(fam) if fam else QtGui.QFont()
    f.setPointSizeF(size)
    if weight is not None:
        f.setWeight(weight)
    f.setStyleHint(QtGui.QFont.StyleHint.SansSerif)
    return f


DEFAULT_FONT_SCALE = 1.25        # issue #1: larger default fonts
FONT_SCALES = (0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.3)


def stylesheet(T, family, sc=1.0):
    def z(pt):
        return f"{pt * sc:.1f}pt"
    return f"""
    * {{ font-family: "{family}"; }}
    QMainWindow, QWidget {{ background: {T['bg']}; color: {T['text']};
        font-size: {z(10)}; }}
    QFrame#card {{ background: {T['panel']}; border: 1px solid {T['border']};
        border-radius: 10px; }}
    QTabWidget::pane {{ border: none; top: -1px; }}
    QTabBar::tab {{ background: transparent; color: {T['muted']};
        padding: 6px 16px; margin-right: 4px; border: none;
        border-bottom: 2px solid transparent; font-size: {z(10)}; }}
    QTabBar::tab:selected {{ color: {T['text']};
        border-bottom: 2px solid {T['accent']}; font-weight: 600; }}
    QTabBar::tab:hover {{ color: {T['text']}; }}
    QFrame#paper {{ background: #ffffff; border: 1px solid {T['border']};
        border-radius: 8px; }}
    QLabel#title {{ font-size: {z(15)}; font-weight: 600; color: {T['text']}; }}
    QLabel#subtitle {{ color: {T['muted']}; font-size: {z(9.5)}; }}
    QLabel#panellabel {{ color: {T['muted']}; font-size: {z(8.5)}; }}
    QLabel#section {{ color: {T['muted']}; font-size: {z(8.5)};
        font-weight: 600; letter-spacing: 1px; }}
    QTableWidget {{ background: {T['panel']}; alternate-background-color:
        {T['panel2']}; gridline-color: transparent; border: none;
        selection-background-color: {T['accent']};
        selection-color: {T['bg']}; font-size: {z(9.5)}; }}
    QHeaderView::section {{ background: {T['panel2']}; color: {T['muted']};
        border: none; border-bottom: 1px solid {T['border']};
        padding: 5px 6px; font-weight: 600; font-size: {z(8.5)}; }}
    QComboBox, QLineEdit, QDoubleSpinBox {{ background: {T['panel2']};
        border: 1px solid {T['border']}; border-radius: 6px;
        padding: 4px 8px; color: {T['text']}; }}
    QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus {{
        border: 1px solid {T['accent']}; }}
    QComboBox QAbstractItemView {{ background: {T['panel']};
        selection-background-color: {T['accent']}; }}
    QPushButton {{ background: {T['panel2']}; border: 1px solid
        {T['border']}; border-radius: 7px; padding: 6px 12px;
        color: {T['text']}; font-weight: 500; }}
    QPushButton:hover {{ border-color: {T['accent']}; }}
    QPushButton:checked {{ background: {T['accent']}; color: {T['bg']};
        border-color: {T['accent']}; }}
    QPushButton#good {{ background: {T['good']}; color: white;
        border: none; font-weight: 600; }}
    QPushButton#maybe {{ background: {T['maybe']}; color: white;
        border: none; font-weight: 600; }}
    QPushButton#bad {{ background: {T['bad']}; color: white;
        border: none; font-weight: 600; }}
    QPushButton#good:hover, QPushButton#maybe:hover, QPushButton#bad:hover
        {{ border: 2px solid {T['text']}; }}
    QProgressBar {{ background: {T['panel2']}; border: none;
        border-radius: 4px; height: 8px; text-align: center;
        color: transparent; }}
    QProgressBar::chunk {{ background: {T['good']}; border-radius: 4px; }}
    QStatusBar {{ background: {T['panel']}; color: {T['muted']};
        border-top: 1px solid {T['border']}; }}
    QSplitter::handle {{ background: {T['bg']}; }}
    QSplitter::handle:hover {{ background: {T['accent']}; }}
    QSlider::groove:vertical {{ background: {T['panel2']}; width: 4px;
        border-radius: 2px; }}
    QSlider::handle:vertical {{ background: {T['accent']}; height: 12px;
        margin: 0 -5px; border-radius: 6px; }}
    QSlider::sub-page:vertical {{ background: {T['panel2']}; }}
    QSlider::add-page:vertical {{ background: {T['border']}; }}
    QScrollBar:vertical {{ background: {T['panel']}; width: 10px; }}
    QScrollBar::handle:vertical {{ background: {T['border']};
        border-radius: 5px; min-height: 30px; }}
    QScrollBar:horizontal {{ background: {T['panel']}; height: 8px; }}
    QScrollBar::handle:horizontal {{ background: {T['border']};
        border-radius: 4px; min-width: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
    QToolButton#hidebtn {{ color: {T['muted']}; border: none;
        background: transparent; font-weight: 700; padding: 0 4px; }}
    QToolButton#hidebtn:hover {{ color: {T['text']}; }}
    QToolTip {{ background: {T['panel2']}; color: {T['text']};
        border: 1px solid {T['border']}; }}
    QMenuBar {{ background: {T['bg']}; color: {T['text']}; }}
    QMenuBar::item:selected {{ background: {T['panel2']}; }}
    QMenu {{ background: {T['panel']}; color: {T['text']};
        border: 1px solid {T['border']}; }}
    QMenu::item:selected {{ background: {T['accent']}; color: {T['bg']}; }}
    """


def badge(text, color, fg="white"):
    return (f'<span style="background-color:{color}; color:{fg};">'
            f'&nbsp;{text}&nbsp;</span>')


# ------------------------------------------------------------------ data
class Session:
    """All pipeline products of one exposure group (detector + roll),
    loaded lazily. Exposures of a group share one source catalog, so a
    source has the same ID in every exposure.

    Field mode (several roll angles, after `grism_extract.py combine`): the
    exposures of every group are loaded, the primary group's catalog
    defines the source IDs, and the other groups' IDs are translated to
    them in memory through field_assoc.fits (sources without a primary
    counterpart get ID -1). bkg_mode "median" loads the median-filter
    products (suffix _mf) instead of the forward-model ones."""

    def __init__(self, datadir, outdir, group=None, photoz_prior=True,
                 bkg_mode="model", field=True):
        from astropy.io import fits
        from astropy.table import Table

        import grism_extract as ge
        from romangrism import CALIB_VERSION
        from romangrism import frames as fr
        from romangrism import trace as tr
        self.calver = CALIB_VERSION
        self.datadir, self.outdir = datadir, outdir
        allp = ge.plan(datadir)
        self.groups = list(dict.fromkeys(p["group"] for p in allp))
        if not self.groups:
            raise SystemExit("no grism exposures found in " + datadir)
        from romangrism.extract import SUFFIX
        self.bkg_mode = bkg_mode
        self.sfx = sfx = SUFFIX[bkg_mode]
        def has_spec(p):
            return os.path.exists(os.path.join(
                outdir, f"spec1d_{ge.tag(p['grism'], p)}{sfx}.fits"))
        with_spec = [g for g in self.groups
                     if any(has_spec(p) for p in allp if p["group"] == g)]
        if group is not None and group not in self.groups:
            print(f"group {group} not found; groups in {datadir}: "
                  f"{', '.join(self.groups)}")
        if group in self.groups:
            self.group = group
        else:
            # default: the field-mode primary if combine ran, else the first
            # group with spectra
            prim = None
            ap_ = os.path.join(outdir, "field_assoc.fits")
            if os.path.exists(ap_):
                prim = Table.read(ap_).meta.get("PRIMARY")
            self.group = (prim if prim in with_spec else
                          (with_spec[0] if with_spec else self.groups[0]))
        # field mode: every roll, IDs of the primary group
        apath = os.path.join(outdir, "field_assoc.fits")
        self.assoc = None
        order = [self.group]
        if field and len(self.groups) > 1 and os.path.exists(apath):
            A = Table.read(apath)
            if A.meta.get("PRIMARY") == self.group:
                self.assoc = A
                order += [g for g in str(A.meta["GROUPS"]).split(",")
                          if g != self.group and g in self.groups]
            else:
                print(f"field_assoc.fits has primary "
                      f"{A.meta.get('PRIMARY')}; showing {self.group} alone "
                      f"(rerun combine with --group {self.group})")

        have = [p for g in order for p in allp
                if p["group"] == g and has_spec(p)]
        if not [p for p in have if p["group"] == self.group]:
            lines_ = []
            for g in self.groups:
                ps = [p for p in allp if p["group"] == g]
                miss = [ge.tag(p["grism"], p) for p in ps if not has_spec(p)]
                lines_.append(f"  {g}: {len(ps) - len(miss)} of {len(ps)} "
                              f"grism exposure(s) extracted"
                              + (f"; missing spec1d_<name>{sfx}.fits for "
                                 + ", ".join(miss) if miss else ""))
            raise SystemExit(
                f"no extracted spectra ({bkg_mode}) for group {self.group} "
                f"in {outdir}.\nGroups in {datadir}:\n" + "\n".join(lines_)
                + "\nRun detect … extract for the missing exposures (check "
                "their output for errors), or choose a group with --group.")
        self.plans = have
        self.expgroup = [p["group"] for p in have]
        self.field_groups = list(dict.fromkeys(self.expgroup))
        self.names = [ge.tag(p["grism"], p) for p in self.plans]
        self.t = [Table.read(os.path.join(outdir, f"sources_{n}.fits"))
                  for n in self.names]
        self.spec = [fits.getdata(os.path.join(outdir,
                                               f"spec1d_{n}{sfx}.fits"),
                                  memmap=False) for n in self.names]
        # field catalog: the primary group's sources (rows aligned with
        # exposure 0), then sources seen only in another roll
        self.cat = self.t[0]
        fcp = os.path.join(outdir, "field_catalog.fits")
        maps = {}
        if self.assoc is not None:
            FC = Table.read(fcp) if os.path.exists(fcp) else None
            if FC is not None:
                FC.convert_bytestring_to_unicode()
            for g in self.field_groups:
                if g == self.group:
                    continue
                m = {int(o): int(p_) for o, p_ in
                     zip(self.assoc[f"id_{g}"], self.assoc["id"]) if o >= 0}
                if FC is not None:
                    sel = np.asarray(FC["group"]) == g
                    m.update({int(o): int(f_) for o, f_ in
                              zip(FC["id_own"][sel], FC["id"][sel])})
                maps[g] = m
            if FC is not None:
                extra = FC[np.asarray(FC["group"]) != self.group]
                if len(extra):
                    from astropy.table import vstack
                    keep = [c for c in self.t[0].colnames
                            if c in extra.colnames]
                    base = self.t[0][keep].copy()
                    base["group"] = self.group
                    base["id_own"] = np.asarray(base["id"])
                    self.cat = vstack([base, extra[keep + ["group",
                                                           "id_own"]]],
                                      join_type="exact")
        # wavelength offsets between rolls (combine): put every roll on the
        # primary roll's wavelength scale
        self.dlam = {}
        op = os.path.join(outdir, f"field_offsets{sfx}.json")
        if self.assoc is not None and os.path.exists(op):
            import json
            with open(op) as f:
                O = json.load(f)
            if O.get("primary") == self.group:
                self.dlam = {g: float(o["dlam"])
                             for g, o in O["offsets"].items()}
        # translate other groups' IDs to field IDs
        from romangrism.combine import remap_ids
        for e, g in enumerate(self.expgroup):
            if g == self.group:
                continue
            self.t[e]["id_own"] = self.t[e]["id"]
            self.t[e]["id"] = remap_ids(self.t[e]["id"], maps.get(g, {}))
            self.spec[e]["ID"] = remap_ids(self.spec[e]["ID"], maps.get(g, {}))
            if self.dlam.get(g):
                self.spec[e]["WAVE"] = self.spec[e]["WAVE"] + self.dlam[g]
        self.ids = np.asarray(self.cat["id"], np.int64)
        self.k_of = {int(v): k for k, v in enumerate(self.ids)}
        self.n_exp = len(self.names)
        self.refband = tr.ref_band(self.t[0])
        self.bands = tr.bands_in(self.t[0])
        self._fm = [None] * self.n_exp
        self._img = [None] * self.n_exp
        self._rows = [{int(v): k for k, v in enumerate(A["ID"])}
                      for A in self.spec]
        lc = os.path.join(outdir, f"line_candidates_{self.group}{sfx}.fits")
        if not os.path.exists(lc):
            lc = os.path.join(outdir, f"line_candidates{sfx}.fits")
        fl = os.path.join(outdir, f"field_lines{sfx}.fits")
        if self.assoc is not None and os.path.exists(fl):
            lc = fl                    # lines merged across rolls
        self.lines_file = lc
        self.lines = Table.read(lc) if os.path.exists(lc) else None
        if self.lines is not None and "id" in self.lines.colnames:
            self.lines = self.lines[np.asarray(self.lines["id"]) >= 0]
        if self.lines is not None and "id" not in self.lines.colnames \
                and "id_a" in self.lines.colnames:
            self.lines.rename_column("id_a", "id")
        self.zinfo = self._zguess()
        self.photoz = self._load_photoz()
        # issue #11: fold the photo-z into the choice between single-line
        # identifications (posterior = companion lines + prior + photo-z)
        self.photoz_prior = bool(photoz_prior and self.photoz is not None)
        if self.photoz_prior:
            from romangrism import zguess as zg_
            zg_.apply_photoz(self.zinfo, self.photoz_of)
        self.verdicts = self._load_verdicts()
        # continuum trace check (scripts/check_traces.py): per source the
        # best predicted S/N over the exposures, with what was measured
        self.tracecheck = {}
        for n_ in getattr(self, "names", []):
            tp = os.path.join(outdir, f"tracecheck_{n_}.fits")
            if not os.path.exists(tp):
                continue
            tt_ = Table.read(tp)
            tt_["offset"] = np.ma.filled(np.ma.asarray(tt_["offset"],
                                                       float), np.nan)
            for r in tt_:
                i_ = int(r["id"])
                b_ = self.tracecheck.get(i_)
                if b_ is None:
                    b_ = self.tracecheck[i_] = dict(
                        pred=-np.inf, meas=0.0, off=np.nan, exposure=n_,
                        pred2=0.0, meas_sum=0.0, n=0)
                # all exposures together: S/N adds in quadrature (the
                # measured one as sum / sqrt(n), which keeps its sign)
                b_["pred2"] += max(float(r["pred_snr"]), 0.0) ** 2
                b_["meas_sum"] += float(r["meas_snr"])
                b_["n"] += 1
                if r["pred_snr"] > b_["pred"]:
                    b_.update(pred=float(r["pred_snr"]),
                              meas=float(r["meas_snr"]),
                              off=float(r["offset"]), exposure=n_)
        for b_ in self.tracecheck.values():
            b_["pred_all"] = float(np.sqrt(b_["pred2"]))
            b_["meas_all"] = b_["meas_sum"] / np.sqrt(max(b_["n"], 1))
            # the source's own trace signal: what is measured, but not
            # more than twice what the source can supply (more than that
            # is a brighter neighbour's light on the same columns)
            b_["score"] = min(b_["meas_all"], 2.0 * b_["pred_all"])
            b_["contaminated"] = b_["meas_all"] > 3.0 * max(b_["pred_all"],
                                                            3.0)
        # spurious catalog sources (streaks, saturated-star halos)
        self.artefact = {}
        if "artefact" in self.cat.colnames:
            from romangrism import artefacts as af_
            self.artefact = {int(i): f for i, f in
                             zip(self.cat["id"],
                                 af_.read_flags(self.cat["artefact"])) if f}
        else:
            cp = os.path.join(outdir, f"catalog_{self.group}.fits")
            if os.path.exists(cp) and self.assoc is None:
                from romangrism import artefacts as af_
                from romangrism import trace as tr_
                c_ = Table.read(cp)
                fl, _ = af_.flag_catalog(c_, tr_.point_like(c_),
                                         c_.meta.get("REFBAND"))
                self.artefact = {int(i): str(f) for i, f in
                                 zip(c_["id"], fl) if f}
        # sources whose line candidates all failed (flagged, listed last)
        self.rejected = {}
        rj = os.path.join(outdir, f"rejected_{self.group}{sfx}.fits")
        if os.path.exists(rj) and self.assoc is None:
            for r in Table.read(rj):
                self.rejected[int(r["id"])] = dict(
                    wave=float(r["wave"]), snr=float(r["snr"]),
                    failed=str(r["failed"]),
                    n_failed=int(r["n_failed"]) if "n_failed" in r.colnames
                    else 0,
                    fragment_of=int(r["fragment_of"]))
        from romangrism import zguess as zg_
        self.rank = zg_.candidate_rank(
            self.zinfo, {i: (v["n_failed"], v["snr"])
                         for i, v in self.rejected.items()})
        ref = fr.load_direct(outdir, self.group, self.refband)
        self.direct = np.nan_to_num(ref.data)
        # display version (asinh stretch) of the whole coadd, computed once;
        # pixels with no coverage stay NaN (drawn transparent)
        with np.errstate(invalid="ignore"):
            self.direct_disp = np.where(
                np.isfinite(ref.data) & (ref.data != 0),
                np.arcsinh(np.clip(self.direct, -1, None) / 0.05),
                np.nan).astype(np.float32)
        self._aff = {}
        self.segm = fits.getdata(os.path.join(outdir,
                                              f"segm_{self.group}.fits"))
        t = self.cat
        self.xr = np.asarray(t["x_ref"] if "x_ref" in t.colnames else t["x"],
                             float)
        self.yr = np.asarray(t["y_ref"] if "y_ref" in t.colnames else t["y"],
                             float)

    def first_row(self, sid):
        """(exposure, row) of the first exposure holding source sid, or
        (None, None) (a source seen only in other rolls is not in
        exposure 0)."""
        for e in range(self.n_exp):
            k = self.row(e, sid)
            if k is not None:
                return e, k
        return None, None

    def origin_group(self, k):
        """The group whose catalog row k of the field catalog comes from."""
        return (str(self.cat["group"][k]) if "group" in self.cat.colnames
                else self.group)

    def exposure_pa(self, e):
        """(telescope roll_ref, sky PA of the dispersion direction) of
        exposure e, in degrees E of N. The dispersion PA is fitted from the
        catalog's (x, y) -> (RA, Dec) mapping in that exposure: the sky
        direction of increasing detector y (blue -> red along a trace)."""
        if not hasattr(self, "_pa"):
            self._pa = {}
        if e not in self._pa:
            roll = float(self.plans[e].get("roll", np.nan))
            t = self.t[e]
            x = np.asarray(t["x"], float)
            y = np.asarray(t["y"], float)
            ra = np.asarray(t["ra"], float)
            dec = np.asarray(t["dec"], float)
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(ra) & \
                np.isfinite(dec)
            d0 = np.deg2rad(np.median(dec[ok]))
            X = np.c_[x[ok], y[ok], np.ones(ok.sum())]
            ce = np.linalg.lstsq(X, (ra[ok] - np.median(ra[ok]))
                                 * np.cos(d0), rcond=None)[0]
            cn = np.linalg.lstsq(X, dec[ok] - np.median(dec[ok]),
                                 rcond=None)[0]
            pa_disp = float(np.degrees(np.arctan2(ce[1], cn[1])) % 360)
            self._pa[e] = (roll, pa_disp)
        return self._pa[e]

    def band_image(self, band):
        """Coadd of `band` in µJy per pixel (cached), or None."""
        if not hasattr(self, "_bands_ujy"):
            self._bands_ujy = {}
        if band not in self._bands_ujy:
            img = None
            try:
                from romangrism import forward as fw
                from romangrism import frames as fr
                path = self.plans[0]["direct"][band]["path"]
                conv = fw.band_conversions({band: path}).get(band)
                if conv is not None:
                    d = fr.load_direct(self.outdir, self.group, band).data
                    img = (np.asarray(d, np.float32) * conv * 1e6)
            except (KeyError, OSError, FileNotFoundError):
                img = None
            self._bands_ujy[band] = img
        return self._bands_ujy[band]

    def rgb_levels(self, band):
        """(mode, black, white) of the logarithmic colour stretch for
        `band`, from its whole coadd (cached)."""
        if not hasattr(self, "_rgb_levels"):
            self._rgb_levels = {}
        if band not in self._rgb_levels:
            from romangrism import plotting as pl_
            img = self.band_image(band)
            self._rgb_levels[band] = (pl_.log_levels(img) if img is not None
                                      else None)
        return self._rgb_levels[band]

    def row(self, e, sid):
        """Row of source `sid` in exposure e (or None)."""
        return self._rows[e].get(int(sid))

    def ref2gr(self, e):
        """Affine map reference frame -> grism frame of exposure e, fitted
        to the catalog positions (which were mapped through the WCS); a
        2x3 matrix M with (x, y) = M @ (x_ref, y_ref, 1)."""
        if e not in self._aff:
            t = self.t[e]
            xr = np.asarray(t["x_ref"] if "x_ref" in t.colnames else t["x"],
                            float)
            yr = np.asarray(t["y_ref"] if "y_ref" in t.colnames else t["y"],
                            float)
            if self.expgroup[e] != self.group:
                # another roll: its x_ref/y_ref are in its own reference
                # frame; use the primary frame positions of matched sources
                pos = {int(i): (a, b) for i, a, b in
                       zip(self.ids, self.xr, self.yr)}
                ids = np.asarray(t["id"], int)
                xr = np.array([pos.get(i, (np.nan, np.nan))[0] for i in ids])
                yr = np.array([pos.get(i, (np.nan, np.nan))[1] for i in ids])
            xg, yg = np.asarray(t["x"], float), np.asarray(t["y"], float)
            ok = np.isfinite(xr) & np.isfinite(yr) & np.isfinite(xg) \
                & np.isfinite(yg)
            X = np.c_[xr[ok], yr[ok], np.ones(ok.sum())]
            M = np.vstack([np.linalg.lstsq(X, xg[ok], rcond=None)[0],
                           np.linalg.lstsq(X, yg[ok], rcond=None)[0]])
            self._aff[e] = (M, np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2])
        return self._aff[e]

    def _load_photoz(self):
        """EAZY photo-z products of `grism_extract.py photoz`, if present:
        dict(rows={id: row}, tab, zgrid, pz)."""
        path = os.path.join(self.outdir, f"photoz_{self.group}.fits")
        if not os.path.exists(path):
            return None
        from astropy.io import fits
        from astropy.table import Table
        with fits.open(path) as h:
            tab = Table(h["PHOTOZ"].data)
            zgrid = h["ZGRID"].data.astype(float)
            pz = h["PZ"].data.astype(np.float32)
        return dict(rows={int(v): k for k, v in enumerate(tab["id"])},
                    tab=tab, zgrid=zgrid, pz=pz)

    def photoz_odds(self, sid, line, zi):
        """Photo-z odds of the identification `line` against the line
        hypothesis the photo-z favours (1 = favoured; None if unknown)."""
        pzi = self.photoz_of(sid)
        if pzi is None or not zi or not zi.get("hypotheses"):
            return None
        from romangrism.photoz import p_at
        hz = [(h["name"], h["z"]) for h in zi["hypotheses"]]
        names = [n for n, _ in hz]
        if line not in names:
            return None
        ph = p_at(pzi[3], pzi[4], [z for _, z in hz])
        return float(ph[names.index(line)] / ph.max()) if ph.max() > 0 \
            else None

    def photoz_of(self, sid):
        """(z_phot, z16, z84, zgrid, p(z)) or None."""
        P = self.photoz
        if P is None or int(sid) not in P["rows"]:
            return None
        k = P["rows"][int(sid)]
        r = P["tab"][k]
        return (float(r["z_phot"]), float(r["z16"]), float(r["z84"]),
                P["zgrid"], P["pz"][k])

    def _zguess(self):
        if self.lines is None or len(self.lines) == 0:
            return {}
        from romangrism import zguess as zg
        C = self.lines[~self.lines["is_star"]]
        return zg.source_redshifts(C, self.spec, self.cat)

    # forward model + images for 2D cutouts (built on first use)
    def model(self, e):
        if self._fm[e] is None:
            from romangrism import extract as ex
            fm, g, bkg, cal = ex.load_model(self.plans[e], self.names[e],
                                            self.outdir)
            fm.sky = np.nan_to_num(bkg)   # sky only, for the full-frame view
            if self.bkg_mode == "median":
                bkg = np.nan_to_num(ex.median_background(
                    self.plans[e], self.names[e], self.outdir, g=g,
                    verbose=False, model=fm.image + bkg))
            data = np.nan_to_num(g.data).astype(np.float32)
            err = np.where(np.isfinite(g.err) & (g.err > 0), g.err,
                           np.inf).astype(np.float32)
            bad = g.bad | ~np.isfinite(g.data)
            self._fm[e] = fm
            self._img[e] = (data, bkg, err, bad)
        return self._fm[e], self._img[e]

    def cutout(self, e, k):
        from romangrism import extract as ex
        fm, (data, bkg, err, bad) = self.model(e)
        return ex.cutout(fm, k, data, bkg, err, bad,
                         subtract_contam=self.bkg_mode != "median")

    # verdicts (one file per group)
    def _vpath(self, ext):
        return os.path.join(self.outdir, f"inspection_{self.group}.{ext}")

    def _load_verdicts(self):
        from astropy.table import Table
        out = {}
        if os.path.exists(self._vpath("fits")):
            for r in Table.read(self._vpath("fits")):
                out[int(r["id"])] = {c: r[c] for c in r.colnames}
        return out

    def save_verdicts(self):
        from astropy.table import Table
        if not self.verdicts:
            return
        rows = []
        for k in sorted(self.verdicts):
            r = dict(self.verdicts[k])
            pzi = self.photoz_of(k)
            r["z_phot"], r["z_phot_16"], r["z_phot_84"] = (
                pzi[:3] if pzi is not None else (np.nan, np.nan, np.nan))
            rows.append(r)
        T = Table(rows=rows)
        T.meta["CALVER"] = self.calver
        T.meta["GROUP"] = self.group
        T.write(self._vpath("fits"), overwrite=True)
        T.write(self._vpath("csv"), overwrite=True)


# ------------------------------------------------------------------ GUI
class ResetSlider(QtWidgets.QSlider):
    """QSlider that returns to its default value on double-click."""

    def __init__(self, orientation, default):
        super().__init__(orientation)
        self.default = default

    def mouseDoubleClickEvent(self, ev):
        self.setValue(self.default)
        ev.accept()


def card(widget_or_layout, title=None, on_hide=None):
    """Wrap a widget/layout in a rounded panel with an optional caption.
    `on_hide`: if given, a small button beside the caption hides the panel
    (View > Panels shows it again)."""
    fr = QtWidgets.QFrame()
    fr.setObjectName("card")
    fr.setMinimumSize(40, 30)
    v = QtWidgets.QVBoxLayout(fr)
    v.setContentsMargins(10, 8, 10, 10)
    v.setSpacing(6)
    if title:
        lab = QtWidgets.QLabel(title.upper())
        lab.setObjectName("section")
        lab.setMinimumWidth(10)
        if on_hide is None:
            v.addWidget(lab)
        else:
            row = QtWidgets.QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(lab, 1)
            btn = QtWidgets.QToolButton()
            btn.setText("–")
            btn.setObjectName("hidebtn")
            btn.setAutoRaise(True)
            btn.setToolTip("hide this panel (View ▸ Panels shows it again)")
            btn.clicked.connect(on_hide)
            row.addWidget(btn)
            v.addLayout(row)
    if isinstance(widget_or_layout, QtWidgets.QLayout):
        v.addLayout(widget_or_layout)
    else:
        v.addWidget(widget_or_layout)
    return fr


def hscroll(layout, height=None):
    """A row of controls that scrolls sideways when its panel is narrower
    than the controls (so the controls never set a minimum window width)."""
    inner = QtWidgets.QWidget()
    inner.setLayout(layout)
    layout.setContentsMargins(0, 0, 0, 0)
    sa = QtWidgets.QScrollArea()
    sa.setWidget(inner)
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    sa.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sa.setHorizontalScrollBarPolicy(
        QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
    sa.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                     QtWidgets.QSizePolicy.Policy.Fixed)
    sa.setFixedHeight((height or inner.sizeHint().height())
                      + sa.horizontalScrollBar().sizeHint().height() // 2 + 2)
    sa.setMinimumWidth(40)
    sa.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget "
                     "{ background: transparent; }")
    return sa


class Inspector(QtWidgets.QMainWindow):
    HELP = ("←/→ navigate · g/m/b verdict · click a feature then "
            "h/o/2/l/e/s to identify it · r rest/observed · 1/3/5 smooth · "
            "d 2D smoothing · c centre on the line · w whole spectrum · "
            "v reset image views · Ctrl+L link panels · Ctrl+S save")

    def __init__(self, S, subset=None, start=None, theme="dark"):
        super().__init__()
        from romangrism import zguess as zg
        self.zg = zg
        self.S = S
        self.T = THEMES[theme]
        self.rest = True
        self.smooth = 1
        self.smooth2d = True
        self.z = 0.0
        self.picked_obs = None
        self.line_id = ""
        self.settings = QtCore.QSettings("roman-grism-analysis",
                                         "grism_gui")
        try:
            self.fscale = float(self.settings.value("font_scale",
                                                    DEFAULT_FONT_SCALE))
        except (TypeError, ValueError):
            self.fscale = DEFAULT_FONT_SCALE
        self.show_seg = str(self.settings.value("view/segmentation",
                                                "true")) == "true"
        self.rgb_stretch = str(self.settings.value("view/rgb_stretch", "log"))
        if self.rgb_stretch not in ("log", "lupton"):
            self.rgb_stretch = "log"
        self.font = pick_font(10 * self.fscale)
        QtWidgets.QApplication.instance().setFont(self.font)
        self._styled_plots = []
        self._panel_labels = []
        self.sliders = {}
        self._level_src = {}
        self.setWindowTitle("Roman Grism Inspector")
        self._ready = False        # forward models wait for the window
        T = self.T
        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True,
                            background=T["panel"], foreground=T["muted"])
        self.setStyleSheet(stylesheet(T, self.font.family(), self.fscale))
        self._build()
        self._build_menu()
        self.resize(1680, 1040)
        self.restore_layout()
        if subset is None:
            subset = "lines + visible traces" if S.tracecheck else "lines"
        self.subset_box.blockSignals(True)
        self.subset_box.setCurrentText(subset)
        self.subset_box.blockSignals(False)
        self.set_subset(subset)
        if start is not None:
            ids = [int(S.ids[k]) for k in self.order]
            if start in ids:
                self.goto(ids.index(start))
                return
        self.goto(0)

    # ---------------------------------------------------------- styling
    def fs(self, pt):
        """Font size scaled by the current Format setting."""
        return pt * self.fscale

    def _style_plot(self, p, left=None, bottom=None, show_bottom=True,
                    register=True):
        T = self.T
        if register:
            self._styled_plots.append((p, left, bottom, show_bottom))
        tick = pick_font(self.fs(8))
        for name in ("left", "bottom", "top", "right"):
            ax = p.getAxis(name)
            ax.setPen(pg.mkPen(T["border"]))
            ax.setTextPen(pg.mkPen(T["muted"]))
            ax.setStyle(tickFont=tick, tickLength=-4)
        lab = {"color": T["muted"], "font-size": f"{self.fs(9):.1f}pt",
               "font-family": self.font.family()}
        if left:
            p.setLabel("left", left, **lab)
        if bottom:
            p.setLabel("bottom", bottom, **lab)
        if not show_bottom:
            p.hideAxis("bottom")
        p.getViewBox().setBackgroundColor(T["panel"])

    def _cmap(self, name):
        try:
            return pg.colormap.get(name)
        except Exception:
            return pg.colormap.get("viridis")

    # ---------------------------------------------------------- layout
    def _build(self):
        T = self.T
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        outer = QtWidgets.QVBoxLayout(cw)
        outer.setContentsMargins(12, 10, 12, 6)
        outer.setSpacing(8)

        # header
        hdr = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Roman Grism Inspector")
        title.setObjectName("title")
        hdr.addWidget(title)
        nroll = len(getattr(self.S, "field_groups", [self.S.group]))
        rolls = (f"{nroll} rolls (primary {self.S.group})" if nroll > 1
                 else self.S.group)
        mode = ("background: <b>median filter</b>"
                if self.S.bkg_mode == "median" else "background: forward model")
        sub = QtWidgets.QLabel(
            f"{rolls} &nbsp;·&nbsp; {' · '.join(self.S.names)} "
            f"&nbsp;·&nbsp; {mode} &nbsp;·&nbsp; calibration "
            f"{self.S.calver}")
        sub.setObjectName("subtitle")
        sub.setTextFormat(QtCore.Qt.TextFormat.RichText)
        # long with many exposures: clipped, never widening the window
        sub.setMinimumWidth(10)
        sub.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                          QtWidgets.QSizePolicy.Policy.Preferred)
        sub.setToolTip(sub.text().replace("&nbsp;", " "))
        hdr.addWidget(sub, 1)
        self.prog_lab = QtWidgets.QLabel()
        self.prog_lab.setObjectName("subtitle")
        hdr.addWidget(self.prog_lab)
        self.prog = QtWidgets.QProgressBar()
        self.prog.setFixedWidth(180)
        self.prog.setFixedHeight(8)
        hdr.addWidget(self.prog)
        outer.addLayout(hdr)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        # tabs: the inspector, then report views built on first use
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(split, "Inspector")
        self._tab_builders = {}
        # Images / Spectra: the inspector's own panels, moved into a tab of
        # their own while it is open (same functions, more room)
        self._popout_tabs = {}
        for name in ("Images", "Spectra"):
            holder = QtWidgets.QWidget()
            QtWidgets.QVBoxLayout(holder).setContentsMargins(0, 6, 0, 0)
            idx = self.tabs.addTab(holder, name)
            self._popout_tabs[idx] = (name, holder)
        self._cur_tab = 0
        self._popped = []
        for name, fn in (("Forward model", self._tab_forward_model),
                         ("Rolls", self._tab_rolls),
                         ("Line limits", self._tab_line_limits),
                         ("Calibration", self._tab_calibration),
                         ("Photo-z vs grism", self._tab_photoz)):
            holder = QtWidgets.QWidget()
            QtWidgets.QVBoxLayout(holder).setContentsMargins(0, 6, 0, 0)
            idx = self.tabs.addTab(holder, name)
            self._tab_builders[idx] = (fn, holder)
        self.tabs.currentChanged.connect(self._tab_changed)
        outer.addWidget(self.tabs, 1)

        # left: subset + table
        lw = QtWidgets.QVBoxLayout()
        self.subset_box = QtWidgets.QComboBox()
        self.subset_box.addItems(["lines + visible traces", "lines",
                                  "unvetted lines", "visible traces",
                                  "galaxies", "stars", "all"])
        self.subset_box.setToolTip(
            "lines + visible traces (default): every ranked source (an "
            "entry in #) in rank order, then the visible traces. "
            "visible traces: sources whose continuum should be detectable "
            "with all exposures combined (predicted S/N > 10 over the "
            "trace), ranked by the trace signal measured; needs "
            "scripts/check_traces.py. Most other sources are too faint to "
            "show a trace.")
        self.subset_box.currentTextChanged.connect(self.set_subset)
        lw.addWidget(self.subset_box)
        self.table = QtWidgets.QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            ["#", "ID", self.S.refband, "z", "z_phot", "line", "S/N",
             "verdict", "trace"])
        self.table.horizontalHeaderItem(8).setToolTip(
            "continuum S/N measured along the source's predicted trace, "
            "all exposures combined (scripts/check_traces.py); below ~5 "
            "the source shows no trace and only an emission line could "
            "be seen. 'c': much more than the source can supply (a "
            "neighbour's light). Sorting uses the measured value capped "
            "at twice the prediction.")
        hdr = self.table.horizontalHeaderItem(0)
        hdr.setToolTip("candidate rank (1 = best): line pairs, then single "
                       "lines confirmed in >= 2 exposures, ambiguous "
                       "identifications, lines whose source is ambiguous "
                       "(overlapping traces, marked ?), single-exposure "
                       "lines and lines the other roll contradicts "
                       "(conflict), each by "
                       "the S/N of the identifying line; sources whose line "
                       "candidates were all rejected come last (flagged)")
        self.table.horizontalHeaderItem(6).setToolTip(
            "S/N of the line that identifies the redshift, combined over "
            "the exposures that confirm it (after the empirical noise "
            "scaling); for rejected sources, the strongest candidate's S/N "
            "in one exposure")
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(
            QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(
            int(24 * self.fscale))
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.table.cellClicked.connect(lambda r, c: self.goto(r))
        # issue #4: click a column header to sort (again to reverse)
        hh = self.table.horizontalHeader()
        hh.setSectionsClickable(True)
        hh.setSortIndicatorShown(False)
        hh.sectionClicked.connect(self.sort_by_column)
        hh.setToolTip("click a column to sort; click again to reverse")
        self.sort_col, self.sort_desc = None, False
        lw.addWidget(self.table)
        left = card(lw, "Sources",
                    on_hide=lambda: self.set_panel("sources", False))
        left.setMinimumWidth(120)
        self.sources_card = left
        split.addWidget(left)

        # issue #2: every region is in a splitter, so any panel can be
        # resized; sizes are remembered between sessions
        self.vsplit = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        split.addWidget(self.vsplit)
        split.setStretchFactor(1, 1)
        self.hsplit_main = split

        # top row: overview | direct | info card
        self.top_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.vsplit.addWidget(self.top_split)

        self.ov = pg.PlotWidget()
        self.ov.setAspectLocked(True)
        self.ov.setMinimumSize(60, 60)
        self.ov.hideAxis("left")
        self.ov.hideAxis("bottom")
        self.ov.setMenuEnabled(False)
        # full resolution (downsampled for display when zoomed out), so
        # the Images tab can zoom in on it
        img = self.S.direct
        ny0, nx0 = img.shape
        self.ov_img = pg.ImageItem(np.arcsinh(np.clip(
            np.nan_to_num(img), 0, None) / 0.05).astype(np.float32),
            autoDownsample=True)
        self.ov_img.setRect(QtCore.QRectF(-0.5, -0.5, nx0, ny0))
        self.ov_img.setColorMap(self._cmap(T["cmap_img"]))
        self._ov_vals = self.ov_img.image[::4, ::4]
        self.ov.addItem(self.ov_img)
        self.ov_marks = pg.ScatterPlotItem(size=7)
        self.ov.addItem(self.ov_marks)
        self.ov_sel = pg.ScatterPlotItem(size=20, symbol="s", brush=None,
                                         pen=pg.mkPen(T["pick"], width=2.5))
        self.ov.addItem(self.ov_sel)
        self.ov.scene().sigMouseClicked.connect(self._ov_click)
        self.ov_card = card(self._with_slider(
            self.ov, "ov", self._slider_from_pct(99.8)),
            f"Detector · {self.S.refband} coadd",
            on_hide=lambda: self.set_panel("overview", False))
        self._register_levels("ov", self.ov_img, self._ov_vals, 35)
        self.top_split.addWidget(self.ov_card)

        self.ov_view = pg.PlotDataItem(pen=pg.mkPen(T["accent"], width=1.5))
        self.ov.addItem(self.ov_view)
        self._draw_footprints()

        # direct image: the whole coadd is loaded once (downsampled for
        # display when zoomed out), so panning and zooming always show
        # data; each selection sets an explicit view (no auto-range)
        self.dc = pg.PlotWidget()
        self.dc.setAspectLocked(True)
        self.dc.setMinimumSize(60, 60)
        self._style_plot(self.dc.getPlotItem())
        self.dc.setMenuEnabled(False)
        self.dc_img = pg.ImageItem(autoDownsample=True)
        self.dc_img.setColorMap(self._cmap(T["cmap_img"]))
        self.dc_img.setImage(self.S.direct_disp, autoLevels=False)
        ny, nx = self.S.direct_disp.shape
        self.dc_img.setRect(QtCore.QRectF(-0.5, -0.5, nx, ny))
        self.dc_seg = pg.ImageItem()
        self.dc.addItem(self.dc_img)
        self.dc.addItem(self.dc_seg)
        self.dc_mark = pg.ScatterPlotItem(size=9, symbol="+",
                                          pen=pg.mkPen(T["pick"], width=1.5))
        self.dc.addItem(self.dc_mark)
        self._limit_view(self.dc, nx, ny)
        self.dc.scene().sigMouseClicked.connect(self._dc_click)
        dbox = QtWidgets.QVBoxLayout()
        dbox.setSpacing(3)
        dbox.addWidget(self._with_slider(
            self.dc, "dc", self._slider_from_pct(99.8)), 1)
        strip = self._build_band_strip()
        lh = QtGui.QFontMetrics(pick_font(self.fs(8.5))).lineSpacing()
        dbox.addWidget(hscroll(strip, height=int(58 * self.fscale)
                               + 2 * lh + 10))
        self.dc_cap = card(dbox, f"Direct image · {self.S.refband}",
                           on_hide=lambda: self.set_panel("direct", False))
        self._dc_title = next((lab for lab in self.dc_cap.findChildren(
            QtWidgets.QLabel) if lab.objectName() == "section"), None)
        self._dc_band = self.S.refband
        self.top_split.addWidget(self.dc_cap)
        self._build_linked_grism()
        self.top_split.addWidget(self.gd_card)

        info = QtWidgets.QVBoxLayout()
        info.setSpacing(8)
        self.info = QtWidgets.QLabel()
        self.info.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.info.setWordWrap(True)
        self.info.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.info.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Preferred)
        info.addWidget(self.info, 1)
        # photometric-redshift p(z) (EAZY, direct images) with the line
        # hypotheses and the current z marked
        self.pzw = pg.PlotWidget()
        self.pzw.setFixedHeight(int(104 * self.fscale))
        self.pzw.setMenuEnabled(False)
        self.pzw.setMouseEnabled(x=False, y=False)
        pzp = self.pzw.getPlotItem()
        self._style_plot(pzp, left="p(z)", bottom="redshift z")
        pzp.getAxis("left").setTicks([[]])      # normalised: no values
        pzp.setXRange(0, 6, padding=0)
        self.pzw.setToolTip("photometric-redshift p(z) from the direct "
                            "images (EAZY); coloured ticks: line "
                            "hypotheses; dashed: current z")
        self.pz_curve = pg.PlotDataItem(
            pen=pg.mkPen(T["text"], width=1.2),
            fillLevel=0, brush=pg.mkBrush(QtGui.QColor(T["muted"])
                                          .lighter(100).name() + "55"))
        pzp.addItem(self.pz_curve)
        self.pz_marks = []
        self.pz_now = pg.InfiniteLine(angle=90, pen=pg.mkPen(
            T["pick"], width=1.5, style=QtCore.Qt.PenStyle.DashLine))
        pzp.addItem(self.pz_now)
        info.addWidget(self.pzw)
        self.pzw.setVisible(self.S.photoz is not None)
        zrow = QtWidgets.QHBoxLayout()
        zl = QtWidgets.QLabel("z")
        zl.setObjectName("section")
        zrow.addWidget(zl)
        self.zspin = QtWidgets.QDoubleSpinBox()
        self.zspin.setDecimals(4)
        self.zspin.setRange(0.0, 16.0)
        self.zspin.setSingleStep(0.001)
        self.zspin.setMinimumWidth(95)
        self.zspin.valueChanged.connect(self._z_changed)
        zrow.addWidget(self.zspin)
        self.hyp = QtWidgets.QComboBox()
        self.hyp.setToolTip("line identifications for the strongest line")
        self.hyp.activated.connect(self._hyp_chosen)
        zrow.addWidget(self.hyp, 1)
        self.rest_btn = QtWidgets.QPushButton("Rest frame")
        self.rest_btn.setCheckable(True)
        self.rest_btn.setChecked(True)
        self.rest_btn.toggled.connect(self._toggle_rest)
        zrow.addWidget(self.rest_btn)
        info.addLayout(zrow)
        vrow = QtWidgets.QHBoxLayout()
        for lab, v in (("✓  Good  (g)", "good"), ("?  Maybe  (m)", "maybe"),
                       ("✕  Bad  (b)", "bad")):
            btn = QtWidgets.QPushButton(lab)
            btn.setObjectName(v)
            btn.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _, v=v: self.set_verdict(v))
            vrow.addWidget(btn)
        info.addLayout(vrow)
        crow = QtWidgets.QHBoxLayout()
        self.comment = QtWidgets.QLineEdit()
        self.comment.setPlaceholderText("Comment (saved with the verdict) — "
                                        "Enter returns to the plots")
        self.comment.returnPressed.connect(lambda: self.p1_widget.setFocus())
        crow.addWidget(self.comment, 1)
        for lab, fn in (("‹ Prev", self.prev), ("Next ›", self.next)):
            btn = QtWidgets.QPushButton(lab)
            btn.clicked.connect(fn)
            crow.addWidget(btn)
        info.addLayout(crow)
        inner = QtWidgets.QWidget()
        inner.setObjectName("cardinner")
        inner.setLayout(info)
        info.setContentsMargins(0, 0, 4, 0)
        sa = QtWidgets.QScrollArea()
        sa.setWidget(inner)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        sa.setMinimumSize(60, 40)
        self.info_card = card(sa, "Source",
                              on_hide=lambda: self.set_panel("source", False))
        self.top_split.addWidget(self.info_card)
        self.top_split.setStretchFactor(3, 1)

        # spectra: 2D panels (each resizable, scrollable when there are
        # many) | 1D plot, sharing the wavelength axis
        self._build_2d_area()
        self.p1_widget = pg.PlotWidget()
        self.p1_widget.setBackground(T["panel"])
        self.p1_widget.setMinimumHeight(60)
        self.p1 = self.p1_widget.getPlotItem()
        self._style_plot(self.p1)
        self.p1.getAxis("left").setWidth(int(self.AXW * self.fscale))
        self.p1.showGrid(x=True, y=True, alpha=0.12)
        self.spec_split.addWidget(self._panel_row(
            self.p1_widget, "f\u03bb\n10\u207b\u00b9\u2079",
            key="p1", default=50))
        for lab in self.p1_widget.parentWidget().findChildren(
                QtWidgets.QLabel):
            lab.setToolTip("1D spectrum: f\u03bb in 10\u207b\u00b9\u2079 "
                           "erg s\u207b\u00b9 cm\u207b\u00b2 \u00c5\u207b\u00b9")
        self.sliders["p1"].setToolTip("vertical scale of the 1D spectrum: "
                                      "up zooms in on faint features; "
                                      "double-click resets")
        self.spec_split.setStretchFactor(0, 1)
        self.spec_split.setStretchFactor(1, 1)
        self._rebuild_2d()
        self.p1.scene().sigMouseClicked.connect(self._spec_click)
        self.p1.vb.sigRangeChanged.connect(self._place_labels)
        self.legend = None
        self._labels = []
        spec_box = QtWidgets.QVBoxLayout()
        spec_box.setSpacing(4)
        spec_box.addWidget(hscroll(self._p2d_controls))
        spec_box.addWidget(self.spec_split, 1)
        self.spec_card = card(spec_box, "Spectra",
                              on_hide=lambda: self.set_panel("spectra", False))
        self._build_grism_panel()
        self.vsplit.addWidget(self.gr_card)
        self.vsplit.addWidget(self.spec_card)
        self.vsplit.setStretchFactor(2, 1)
        self._splitters = {"main": self.hsplit_main, "vertical": self.vsplit,
                           "top": self.top_split, "spectra": self.spec_split,
                           "panels2d": self.p2d_split}
        for sp in self._splitters.values():
            sp.setChildrenCollapsible(False)
            sp.setHandleWidth(7)
        # panels that can be hidden (View > Panels, or the – on each panel)
        self._panels = {
            "sources": (self.sources_card, "Sources list"),
            "overview": (self.ov_card, "Detector coadd"),
            "direct": (self.dc_cap, "Direct image"),
            "grism_exposure": (self.gd_card, "Grism exposure"),
            "source": (self.info_card, "Source"),
            "grism_image": (self.gr_card, "Grism image (dispersion "
                                          "horizontal)"),
            "spectra": (self.spec_card, "Spectra"),
        }
        saved = self.settings.value("panels/hidden")
        # default: the rotated grism image hidden (the Grism exposure panel
        # carries its controls); shown again from View > Panels
        self._hidden = (set(str(saved).split(",")) - {""} if saved is not None
                        else {"grism_image"})
        for key in self._panels:
            self._apply_panel(key)

        self.status = QtWidgets.QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage(self.HELP)
        # progress of slow work (building forward models): text + bar at
        # the right of the status bar, shown only while busy
        self.busy_lab = QtWidgets.QLabel()
        self.busy_bar = QtWidgets.QProgressBar()
        self.busy_bar.setFixedWidth(220)
        self.busy_bar.setFixedHeight(10)
        self.busy_bar.setTextVisible(False)
        self.status.addPermanentWidget(self.busy_lab)
        self.status.addPermanentWidget(self.busy_bar)
        self.busy_lab.hide()
        self.busy_bar.hide()
        self._fm_secs = []

        sc = {"Right": self.next, "n": self.next, "Left": self.prev,
              "p": self.prev, "g": lambda: self.set_verdict("good"),
              "m": lambda: self.set_verdict("maybe"),
              "b": lambda: self.set_verdict("bad"),
              "r": lambda: self.rest_btn.toggle(),
              "1": lambda: self._set_smooth(1),
              "3": lambda: self._set_smooth(3),
              "5": lambda: self._set_smooth(5),
              "d": self._toggle_smooth2d,
              "w": lambda: self._reset_view(whole=True),
              "c": self._reset_view,
              "Ctrl+S": self.S.save_verdicts}
        for k in KEY_LINES:
            sc[k] = (lambda k=k: self._line_key(k))
        for key, fn in sc.items():
            s = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            # inspector keys act only on the inspector tab and the tabs
            # showing its panels (typing "g" elsewhere records nothing)
            s.activated.connect(lambda fn=fn: fn() if
                                self.tabs.currentIndex() in
                                (0, *self._popout_tabs) else None)
        for i in range(min(self.tabs.count(), 9)):
            s = QtGui.QShortcut(QtGui.QKeySequence(f"Ctrl+{i + 1}"), self)
            s.activated.connect(lambda i=i: self.tabs.setCurrentIndex(i))

    # ------------------------------------------------------- grism panel
    GR_TYPES = ["data − background", "data", "model", "residual"]

    def _build_grism_panel(self):
        """Issue #3: the grism exposure, rotated so that the dispersion runs
        horizontally (x axis = detector y, y axis = detector x)."""
        T = self.T
        box = QtWidgets.QVBoxLayout()
        hint = QtWidgets.QLabel("the exposure shown in the Grism exposure "
                                "panel, turned so that the dispersion runs "
                                "left to right · click a trace to select its "
                                "source · drag to pan · wheel to zoom")
        hint.setObjectName("subtitle")
        hint.setMinimumWidth(10)
        box.addWidget(hint)
        self.gr = pg.PlotWidget()
        self.gr.setBackground(T["panel"])
        self.gr.setMinimumHeight(50)
        self._style_plot(self.gr.getPlotItem(), left="detector x",
                         bottom="detector y (dispersion →)")
        self.gr.setMenuEnabled(False)
        self.gr_img = pg.ImageItem(autoDownsample=True)
        self.gr_img.setColorMap(self._cmap(T["cmap_2d"]))
        self.gr.addItem(self.gr_img)
        self._limit_view(self.gr, 4088, 4088)
        self.gr.getPlotItem().vb.sigRangeChanged.connect(
            lambda *_: self._range_moved("gr"))
        nbc = QtGui.QColor(T["contam"])
        nbc.setAlpha(150)
        self.gr_nb = pg.PlotDataItem(pen=pg.mkPen(nbc, width=1,
                                                  style=QtCore.Qt.PenStyle.
                                                  DashLine))
        self.gr.addItem(self.gr_nb)
        self.gr_sel = pg.PlotDataItem(pen=pg.mkPen(T["pick"], width=2))
        self.gr.addItem(self.gr_sel)
        self.gr_zero = pg.ScatterPlotItem(size=16, brush=None, symbol="o",
                                          pen=pg.mkPen(T["pick"], width=2))
        self.gr.addItem(self.gr_zero)
        self.gr_lab = pg.TextItem("", color=T["pick"], anchor=(0, 1))
        self.gr_lab.setFont(pick_font(self.fs(9), QtGui.QFont.Weight.Bold))
        self.gr.addItem(self.gr_lab, ignoreBounds=True)
        self.gr_nb_labels = []
        self.gr.scene().sigMouseClicked.connect(self._gr_click)
        self._gr_loaded = None
        box.addWidget(self._with_slider(self.gr, "gr",
                                        self._slider_from_pct(99.5)), 1)
        self.gr_card = card(box, "Grism image · dispersion horizontal",
                            on_hide=lambda: self.set_panel("grism_image",
                                                           False))

    def _trace_geometry(self, e):
        """Per-source trace boxes in exposure e's grism frame:
        (x centre at the source row, tilt, row start, row end, half width,
        zeroth-order x, y or NaN)."""
        fm, _ = self.S.model(e)
        t = self.S.t[e]
        xs, ys = np.asarray(t["x"], float), np.asarray(t["y"], float)
        R = np.atleast_2d(fm.R)
        good = R > 0.02 * R.max(axis=1, keepdims=True)
        anyg = good.any(1)
        r0 = np.where(anyg, fm.rp[np.argmax(good, 1)], fm.rp[0])
        r1 = np.where(anyg, fm.rp[len(fm.rp) - 1 - np.argmax(
            good[:, ::-1], 1)], fm.rp[-1])
        ystart = ys + fm.lo + fm.ofy + r0
        yend = ys + fm.lo + fm.ofy + r1
        xc = xs + fm.dx + fm.xshift + fm.ofx
        w = (np.asarray(t["bbox_xmax"]) - np.asarray(t["bbox_xmin"]) + 1)
        half = np.clip(np.ceil(0.5 * w) + 3, 5, 25)
        if fm.zeroth is not None:
            zx = xs + fm.z_dx + fm.xshift + fm.ofx
            zy = ys + fm.z_dy + fm.ofy
        else:
            zx = zy = np.full(len(t), np.nan)
        return dict(xc=xc, xs=xs, ys=ys, tilt=fm.tilt, y0=ystart, y1=yend,
                    half=half, zx=zx, zy=zy)

    def _grism_image(self, e, kind):
        fm, (data, bkg, err, bad) = self.S.model(e)
        if kind == "data":
            img = data
        elif kind == "model":
            img = fm.image
        elif kind == "residual":
            # median mode: bkg is the running-median continuum, which
            # already contains every source's continuum
            img = (data - bkg if self.S.bkg_mode == "median"
                   else data - bkg - fm.image)
        else:
            img = data - fm.sky
        return np.where(bad, np.nan, img)

    def _draw_grism(self, reload=False):
        if not hasattr(self, "k"):
            return
        T = self.T
        e = self.gr_exp.currentIndex()
        kind = self.gr_type.currentText()
        sid = int(self.S.ids[self.k])
        k = self.S.row(e, sid)
        if k is None:
            # the source is not in this exposure (another roll, or off the
            # detector): show the first exposure that holds it
            e1, k1 = self.S.first_row(sid)
            if e1 is not None:
                self.gr_exp.blockSignals(True)
                self.gr_exp.setCurrentIndex(e1)
                self.gr_exp.blockSignals(False)
                e, k = e1, k1
        if self._gr_loaded != (e, kind) or reload:
            if not self._ensure_models([e]):
                return
            img = self._grism_image(e, kind)
            ny, nx = img.shape
            # rotated view: x = detector y, y = detector x
            self.gr_img.setImage(np.nan_to_num(img.T.astype(np.float32)),
                                 autoLevels=False)
            self.gr_img.setRect(QtCore.QRectF(-0.5, -0.5, ny, nx))
            v = img[np.isfinite(img)][::97]
            self._register_levels("gr", self.gr_img, v, 1,
                                  abs_lo=0.0 if kind == "model" else None)
            self.gd_img.setImage(np.nan_to_num(img.astype(np.float32)),
                                 autoLevels=False)
            self.gd_img.setRect(QtCore.QRectF(-0.5, -0.5, nx, ny))
            self._register_levels("gd", self.gd_img, v, 1,
                                  abs_lo=0.0 if kind == "model" else None)
            self.gd_card_title(e)
            self._gr_geom = self._trace_geometry(e)
            self._gr_loaded = (e, kind)
            if self.status.currentMessage().startswith("Building"):
                self.status.showMessage(self.HELP)
        G = self._gr_geom
        for ti in self.gr_nb_labels:
            self.gr.removeItem(ti)
        self.gr_nb_labels = []
        if k is None:
            self.gr_sel.setData([], [])
            self.gr_zero.setData([], [])
            self.gd_sel.setData([], [])
            self.gd_zero.setData([], [])
            self.gd_nb.setData([], [])
            self.gr_lab.setText(f"ID {sid} not in exposure {e + 1}")
            return

        def box(i):
            y0, y1 = G["y0"][i], G["y1"][i]
            xa = G["xc"][i] + G["tilt"][i] * (y0 - G["ys"][i])
            xb = G["xc"][i] + G["tilt"][i] * (y1 - G["ys"][i])
            h = G["half"][i]
            # (u, v) = (detector y, detector x)
            return ([y0, y1, y1, y0, y0],
                    [xa - h, xb - h, xb + h, xa + h, xa - h])
        u, v = box(k)
        self.gr_sel.setData(u, v)
        self.gd_sel.setData(v, u)
        self.gr_lab.setText(f"ID {sid}")
        self.gr_lab.setPos(u[0], max(v) + 2)
        if np.isfinite(G["zx"][k]):
            self.gr_zero.setData([G["zy"][k]], [G["zx"][k]])
            self.gd_zero.setData([G["zx"][k]], [G["zy"][k]])
        else:
            self.gr_zero.setData([], [])
            self.gd_zero.setData([], [])
        # view: the selected trace with margins
        pad_u = 0.12 * (u[1] - u[0])
        cx = 0.5 * (min(v) + max(v))
        span_v = max(90.0, 6 * G["half"][k])
        self._gr_home_range = ((u[0] - pad_u, u[1] + pad_u),
                               (cx - span_v, cx + span_v))
        # neighbours: traces overlapping the view
        if self.gr_nb_btn.isChecked():
            u0, u1 = u[0] - pad_u, u[1] + pad_u
            v0, v1 = cx - span_v, cx + span_v
            # traces that overlap the selected one (its contaminants):
            # row ranges overlap and the trace boxes touch in x
            yk0, yk1 = G["y0"][k], G["y1"][k]
            ym = 0.5 * (max(yk0, 0) + min(yk1, 4087))
            xc_at = G["xc"] + G["tilt"] * (ym - G["ys"])
            xk = G["xc"][k] + G["tilt"][k] * (ym - G["ys"][k])
            near = np.where((G["y1"] > yk0) & (G["y0"] < yk1)
                            & (np.abs(xc_at - xk) < G["half"]
                               + G["half"][k] + 2))[0]
            near = near[near != k]
            # brightest first, at most 25 outlines
            flux = np.asarray(self.S.t[e]["flux_" + self.S.refband])
            near = near[np.argsort(-np.nan_to_num(flux[near]))][:25]
            uu, vv = [], []
            for i in near:
                a, b = box(i)
                uu += a + [np.nan]
                vv += b + [np.nan]
            self.gr_nb.setData(uu, vv, connect="finite")
            self.gd_nb.setData(vv, uu, connect="finite")
            ids = np.asarray(self.S.t[e]["id"])
            for i in near[:10]:
                a, b = box(i)
                ti = pg.TextItem(str(ids[i]), color=T["muted"],
                                 anchor=(0, 1))
                ti.setFont(pick_font(self.fs(7.5)))
                ti.setPos(max(a[0], u0), max(b))
                self.gr.addItem(ti, ignoreBounds=True)
                self.gr_nb_labels.append(ti)
        else:
            self.gr_nb.setData([], [])
            self.gd_nb.setData([], [])

    def _select_id(self, sid):
        """Select a source by ID (switching to 'all' if needed)."""
        k0 = self.S.row(0, sid) if sid >= 0 else None
        if k0 is None:
            self.status.showMessage(
                "That trace belongs to a source not in the primary roll's "
                "catalog" if sid < 0 else f"ID {sid} not found")
            return
        if k0 not in self.order:
            self.subset_box.setCurrentText("all")
        self.goto(self.order.index(k0))

    def _gr_click(self, ev):
        if not hasattr(self, "_gr_geom") or ev.double():
            return
        vb = self.gr.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pos = vb.mapSceneToView(ev.scenePos())
        self.select_at_grism(pos.x(), pos.y())

    def select_at_grism(self, u, v):
        """Select the source whose modelled trace covers grism-panel
        coordinates (u, v) = (detector y, detector x)."""
        G = self._gr_geom
        xc = G["xc"] + G["tilt"] * (u - G["ys"])
        inside = (u >= G["y0"]) & (u <= G["y1"]) & (np.abs(v - xc)
                                                     <= G["half"])
        if not inside.any():
            self.status.showMessage("No modelled trace at this position")
            return
        cand = np.where(inside)[0]
        e = self.gr_exp.currentIndex()
        flux = np.nan_to_num(np.asarray(self.S.t[e]["flux_"
                                                    + self.S.refband]))
        # closest trace centre; ties to the brighter source
        i = cand[np.lexsort((-flux[cand], np.abs(v - xc[cand])))[0]]
        sid = int(self.S.t[e]["id"][i])
        self.status.showMessage(f"Selected ID {sid} from its grism trace"
                                f" ({len(cand)} trace(s) at this pixel)")
        self._select_id(sid)

    def _dc_click(self, ev):
        vb = self.dc.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pos = vb.mapSceneToView(ev.scenePos())
        d = (self.S.xr - pos.x()) ** 2 + (self.S.yr - pos.y()) ** 2
        k = int(np.argmin(d))
        if d[k] > 15 ** 2:
            return
        self._select_id(int(self.S.ids[k]))



    # ------------------------------------------------------- report tabs
    def _tab_changed(self, idx):
        self._restore_popped()
        if idx in self._popout_tabs:
            self._pop_out(idx)
        self._cur_tab = idx
        b = self._tab_builders.pop(idx, None)
        if b is None:
            if (self.tabs.tabText(idx) == "Forward model"
                    and hasattr(self, "fm_view")):
                self._fm_draw()
            return
        fn, holder = b
        self.status.showMessage("Building the view…")
        QtWidgets.QApplication.processEvents()
        try:
            w = fn()
        except Exception as err:          # never break the inspector
            w = self._tab_message(f"Could not build this view:\n{err}")
        holder.layout().addWidget(w)
        self.status.showMessage(self.HELP)

    def _tab_message(self, text):
        lab = QtWidgets.QLabel(text)
        lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lab.setWordWrap(True)
        lab.setObjectName("subtitle")
        lab.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        return lab

    class _AspectBox(QtWidgets.QWidget):
        """Holds one widget at a fixed width/height ratio, centred."""

        def __init__(self, child, aspect):
            super().__init__()
            self.child, self.aspect = child, aspect
            child.setParent(self)

        def resizeEvent(self, ev):
            W, H = self.width(), self.height()
            w = min(W, int(H * self.aspect))
            h = min(H, int(w / self.aspect))
            self.child.setGeometry((W - w) // 2, (H - h) // 2, w, h)

    def _mpl_tab(self, make, caption, aspect=None, width_in=None,
                 zoomable=True):
        """A card holding a matplotlib figure (with the zoom/pan/save
        toolbar) drawn by `make(fig)` on a white page."""
        from matplotlib.backends.backend_qtagg import (FigureCanvasQTAgg,
                                                       NavigationToolbar2QT)
        from matplotlib.figure import Figure
        # the canvas sets the figure size from its pixel size, so text
        # keeps its point size at this dpi: 100 (not the screen's logical
        # dpi, 72 on macOS, which made the text tiny), times the Format font
        # scale
        dpi = 100.0 * self.fscale
        fig = Figure(figsize=(13, 9), dpi=dpi)
        make(fig)
        home = {}

        def zoom(ax, xd, yd, f):
            """Zoom axes `ax` by factor f about data point (xd, yd), in
            log space on log axes; never beyond 4x out or 50x in from the
            figure's own view (trackpad momentum otherwise ran the limits
            to 1e79)."""
            if not np.isfinite(f) or f <= 0:
                return
            f = float(np.clip(f, 0.5, 2.0))
            if ax not in home:
                home[ax] = (ax.get_xlim(), ax.get_ylim())
            for n_, (get, set_, scale, c) in enumerate((
                    (ax.get_xlim, ax.set_xlim, ax.get_xscale(), xd),
                    (ax.get_ylim, ax.set_ylim, ax.get_yscale(), yd))):
                lo, hi = get()
                h0, h1 = home[ax][n_]
                if scale != "log":
                    span, hspan = abs(hi - lo) / f, abs(h1 - h0)
                    if not (hspan / 50 <= span <= 4 * hspan) or c is None \
                            or not np.isfinite(c):
                        continue
                if scale == "log":
                    if lo <= 0 or hi <= 0 or c is None or c <= 0:
                        continue
                    lo, hi, c = np.log10(lo), np.log10(hi), np.log10(c)
                    set_(10 ** (c + (lo - c) / f), 10 ** (c + (hi - c) / f))
                else:
                    set_(c + (lo - c) / f, c + (hi - c) / f)

        class Canvas(FigureCanvasQTAgg):
            def resizeEvent(self_, ev):
                if width_in:
                    # laid out as a figure `width_in` inches wide (as in
                    # the PDF), scaled to the canvas: the dpi follows the
                    # canvas width, so text grows with the window and never
                    # crowds the layout
                    d = max(ev.size().width() / width_in, 30.0)
                    self_.figure._original_dpi = d
                    self_.figure.dpi = d * self_.device_pixel_ratio
                super().resizeEvent(ev)

            def event(self_, ev):
                # macOS trackpad pinch: zoom the panel under the fingers
                if not zoomable and ev.type() == \
                        QtCore.QEvent.Type.NativeGesture:
                    return True
                if ev.type() == QtCore.QEvent.Type.NativeGesture and \
                        ev.gestureType() == \
                        QtCore.Qt.NativeGestureType.ZoomNativeGesture:
                    pos = ev.position()
                    r = self_.device_pixel_ratio
                    xy = (pos.x() * r, (self_.height() - pos.y()) * r)
                    for ax in self_.figure.axes:
                        if ax.get_navigate() and \
                                ax.bbox.contains(*xy):
                            xd, yd = ax.transData.inverted().transform(xy)
                            zoom(ax, xd, yd, 1.0 + ev.value())
                            self_.draw_idle()
                            break
                    return True
                return super().event(ev)

        canvas = Canvas(fig)

        # two-finger scroll / wheel: zoom about the cursor; double-click:
        # back to the full view
        def on_scroll(ev):
            if ev.inaxes is None or not ev.inaxes.get_navigate():
                return
            zoom(ev.inaxes, ev.xdata, ev.ydata, 1.15 ** float(ev.step))
            canvas.draw_idle()
        if zoomable:
            canvas.mpl_connect("scroll_event", on_scroll)
        canvas.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                             QtWidgets.QSizePolicy.Policy.Expanding)
        paper = QtWidgets.QFrame()
        paper.setObjectName("paper")
        pl_ = QtWidgets.QVBoxLayout(paper)
        pl_.setContentsMargins(8, 8, 8, 8)
        # a fixed shape (aspect = width/height) keeps the panels close to
        # square however wide the window is
        pl_.addWidget(canvas if aspect is None
                      else self._AspectBox(canvas, aspect), 1)
        box = QtWidgets.QVBoxLayout()
        bar = QtWidgets.QHBoxLayout()
        tb = NavigationToolbar2QT(canvas, None)
        tb.setIconSize(QtCore.QSize(18, 18))
        if zoomable:
            canvas.mpl_connect("button_press_event",
                               lambda ev: tb.home() if ev.dblclick else None)
        else:
            # a fixed figure: the toolbar only saves it
            for a in tb.actions():
                if a.text() not in ("Save", ""):
                    a.setVisible(False)
        bar.addWidget(tb)
        bar.addStretch(1)
        cap = QtWidgets.QLabel(caption + (" · scroll or pinch to zoom, "
                                          "double-click to reset"
                                          if zoomable else ""))
        cap.setObjectName("subtitle")
        bar.addWidget(cap)
        box.addLayout(bar)
        box.addWidget(paper, 1)
        return card(box)

    def _tab_line_limits(self):
        from romangrism import reportfigs as rf
        g = self.S.group
        sfx = self.S.sfx
        if not os.path.exists(os.path.join(self.S.outdir,
                                           f"line_limits_{g}{sfx}.fits")):
            return self._tab_message(
                "No line-flux sensitivity products for this group.\n\n"
                "Run:  python grism_extract.py limits -i <input> -o "
                f"{self.S.outdir}")
        return self._mpl_tab(lambda fig: rf.line_limits_figure(
            self.S.outdir, g, fig, suffix=sfx), "from line_limits / line_completeness "
            "/ line_fluxes products · toolbar: zoom, pan, save",
            aspect=13 / 11.2, width_in=10.5)

    def _tab_photoz(self):
        from romangrism import reportfigs as rf
        g = self.S.group
        sfx = self.S.sfx
        if not os.path.exists(os.path.join(self.S.outdir,
                                           f"photoz_specz_{g}{sfx}.fits")):
            return self._tab_message(
                "No photo-z comparison for this group.\n\n"
                "Run:  python grism_extract.py photoz -i <input> -o "
                f"{self.S.outdir}   (after lines)")

        def make(fig):
            fig.set_size_inches(14, 5.2)
            rf.photoz_specz_figure(self.S.outdir, g, fig, suffix=sfx)
        return self._mpl_tab(make, "from photoz_specz / photoz products · "
                             "toolbar: save", zoomable=False)

    def _tab_calibration(self):
        """The calibration figures written by `grism_extract.py
        calibrate`, one per exposure, with the adopted solution."""
        box = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        self.cal_exp = QtWidgets.QComboBox()
        self.cal_exp.addItems([f"exposure {e + 1}  ({n})"
                               for e, n in enumerate(self.S.names)])
        top.addWidget(self.cal_exp)
        sv = QtWidgets.QPushButton("Save figure…")
        sv.setToolTip("save this exposure's calibration figure (PNG)")
        sv.clicked.connect(self._cal_save)
        top.addWidget(sv)
        self.cal_info = QtWidgets.QLabel()
        self.cal_info.setObjectName("subtitle")
        self.cal_info.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.cal_info.setWordWrap(True)
        top.addWidget(self.cal_info, 1)
        box.addLayout(top)
        self.cal_view = pg.GraphicsLayoutWidget()
        self.cal_view.setBackground("#ffffff")
        vb = self.cal_view.addViewBox(lockAspect=True, invertY=True)
        vb.setMenuEnabled(False)
        self.cal_img = pg.ImageItem()
        vb.addItem(self.cal_img)
        self._cal_vb = vb
        paper = QtWidgets.QFrame()
        paper.setObjectName("paper")
        pl_ = QtWidgets.QVBoxLayout(paper)
        pl_.setContentsMargins(6, 6, 6, 6)
        pl_.addWidget(self.cal_view)
        box.addWidget(paper, 1)
        hint = QtWidgets.QLabel("wheel to zoom · drag to pan · double-click "
                                "to fit")
        hint.setObjectName("subtitle")
        box.addWidget(hint)
        self.cal_view.scene().sigMouseClicked.connect(
            lambda ev: vb.autoRange(padding=0.01) if ev.double() else None)
        self.cal_exp.currentIndexChanged.connect(self._cal_show)
        self._cal_show(0)
        return card(box)

    def _cal_save(self):
        import shutil
        name = self.S.names[self.cal_exp.currentIndex()]
        src = os.path.join(self.S.outdir, f"calib_{name}.png")
        if not os.path.exists(src):
            self.status.showMessage(f"no calib_{name}.png to save")
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save calibration figure", os.path.join(
                os.path.expanduser("~"), f"calib_{name}.png"),
            "PNG image (*.png)")
        if dst:
            shutil.copyfile(src, dst)
            self.status.showMessage(f"saved {dst}")

    def _cal_show(self, e):
        import json
        name = self.S.names[e]
        png = os.path.join(self.S.outdir, f"calib_{name}.png")
        js = os.path.join(self.S.outdir, f"calib_{name}.json")
        if os.path.exists(png):
            img = QtGui.QImage(png).convertToFormat(
                QtGui.QImage.Format.Format_RGBA8888)
            w, h = img.width(), img.height()
            ptr = img.constBits()
            ptr.setsize(h * w * 4)
            arr = np.frombuffer(ptr, np.uint8).reshape(h, w, 4).copy()
            self.cal_img.setImage(arr, autoLevels=False, levels=(0, 255))
            self.cal_img.setRect(QtCore.QRectF(0, 0, w, h))
            self._cal_vb.autoRange(padding=0.01)
        else:
            self.cal_img.clear()
        txt = (f"no calib_{name}.png (run grism_extract.py calibrate)"
               if not os.path.exists(png) else "")
        if os.path.exists(js):
            with open(js) as fh:
                c = json.load(fh)
            ad = c.get("adopted", {})
            parts = [f"{c.get('n_stars', '?')} stars"]
            for v, lab, fmt in (
                    (ad.get("lam_blue_edge_A"), "blue edge", "{:.0f} Å"),
                    (ad.get("lam_red_edge_predicted_A"), "red edge",
                     "{:.0f} Å"),
                    (ad.get("mean_dispersion_A_per_px"), "dispersion",
                     "{:.2f} Å/px"),
                    (c.get("trace_length_px"), "trace", "{:.0f} px"),
                    (c.get("median_throughput_ratio_1p2_1p8um"),
                     "response / official", "{:.3f}"),
                    (c.get("implied_gain_e_per_DN"), "gain",
                     "{:.2f} e/DN")):
                if isinstance(v, (int, float)):
                    off = (lab == "response / official"
                           and not 0.7 < v < 1.3)
                    parts.append(
                        f"{lab} <b>{fmt.format(v)}</b>" if not off else
                        f"<span style='color:{self.T['bad']}'>{lab} <b>"
                        f"{fmt.format(v)}</b> (far from 1: see notes)"
                        "</span>")
                elif isinstance(v, dict) and v:
                    vals = [x for x in v.values()
                            if isinstance(x, (int, float))]
                    if vals:
                        parts.append(f"{lab} <b>{fmt.format(np.median(vals))}"
                                     f"</b>")
            du = c.get("data_units")
            if isinstance(du, dict):
                parts.append("units " + ", ".join(f"{k} {v}"
                                                  for k, v in du.items()))
            notes = c.get("notes")
            if notes:
                parts.append("notes: " + (notes if isinstance(notes, str)
                                          else "; ".join(map(str, notes))))
            txt = " &nbsp;·&nbsp; ".join(parts) + (
                "<br>" + txt if txt else "")
        self.cal_info.setText(txt or name)

    def _tab_forward_model(self):
        """Data − background, the forward model and the residual of a whole
        grism exposure, side by side with zoom/pan linked; the selected
        source's trace is outlined and clicking a trace selects it."""
        T = self.T
        box = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        self.fm_exp = QtWidgets.QComboBox()
        self.fm_exp.addItems([f"exposure {e + 1}  ({n})"
                              for e, n in enumerate(self.S.names)])
        top.addWidget(self.fm_exp)
        for lab, fn in (("Go to selected", lambda: self._fm_home(True)),
                        ("Full frame", lambda: self._fm_home(False)),
                        ("Open in Inspector",
                         lambda: self.tabs.setCurrentIndex(0))):
            b = QtWidgets.QPushButton(lab)
            b.clicked.connect(fn)
            top.addWidget(b)
        self.fm_info = QtWidgets.QLabel()
        self.fm_info.setObjectName("subtitle")
        top.addWidget(self.fm_info, 1)
        box.addLayout(top)
        row = QtWidgets.QHBoxLayout()
        self.fm_view = []
        for title in ("data − background", "forward model",
                      "residual (data − bkg − model)"):
            pw = pg.PlotWidget()
            pw.setBackground(T["panel"])
            self._style_plot(pw.getPlotItem(), bottom="detector x",
                             left="detector y")
            pw.setAspectLocked(True)
            pw.setMenuEnabled(False)
            pw.setTitle(title, color=T["muted"], size=f"{self.fs(10):.0f}pt")
            im = pg.ImageItem(autoDownsample=True)
            im.setColorMap(self._cmap(T["cmap_2d"]))
            pw.addItem(im)
            sel = pg.PlotDataItem(pen=pg.mkPen(T["pick"], width=2))
            pw.addItem(sel)
            zero = pg.ScatterPlotItem(size=14, brush=None, symbol="o",
                                      pen=pg.mkPen(T["pick"], width=2))
            pw.addItem(zero)
            lab = pg.TextItem("", color=T["pick"], anchor=(0, 1))
            lab.setFont(pick_font(self.fs(9), QtGui.QFont.Weight.Bold))
            pw.addItem(lab, ignoreBounds=True)
            self._limit_view(pw, 4088, 4088)
            pw.scene().sigMouseClicked.connect(
                lambda ev, pw=pw: self._fm_click(ev, pw))
            self.fm_view.append((pw, im, sel, zero, lab))
            row.addWidget(pw, 1)
        for pw, *_ in self.fm_view[1:]:
            pw.setXLink(self.fm_view[0][0])
            pw.setYLink(self.fm_view[0][0])
        row.addWidget(self._make_slider("fm", self._slider_from_pct(99.5)))
        box.addLayout(row, 1)
        hint = QtWidgets.QLabel("the three panels zoom and pan together · "
                                "same stretch in all three (slider) · click "
                                "a trace to select its source")
        hint.setObjectName("subtitle")
        box.addWidget(hint)
        self.fm_exp.currentIndexChanged.connect(
            lambda _: self._fm_draw(reload=True))
        self._fm_loaded = None
        self._fm_draw(reload=True)
        self._fm_home(True)
        return card(box)

    def _fm_draw(self, reload=False):
        e = self.fm_exp.currentIndex()
        if reload or self._fm_loaded != e:
            if not self._ensure_models([e]):
                return
            ims = [self._grism_image(e, k) for k in
                   ("data − background", "model", "residual")]
            ny, nx = ims[0].shape
            v = ims[0][np.isfinite(ims[0])][::97]
            for (pw, im, *_), a in zip(self.fm_view, ims):
                im.setImage(np.nan_to_num(a.astype(np.float32)),
                            autoLevels=False)
                im.setRect(QtCore.QRectF(-0.5, -0.5, nx, ny))
            # one stretch for all three, from the data
            self._level_src["fm"] = (None, v[np.isfinite(v)], 1, None)
            self._fm_geom = self._trace_geometry(e)
            self._fm_loaded = e
            fm, (data, bkg, err, bad) = self.S.model(e)
            r = ims[2][np.isfinite(ims[2])][::53]
            d = ims[0][np.isfinite(ims[0])][::53]
            self.fm_info.setText(
                f"{self.S.names[e]} · residual rms "
                f"{1.4826 * np.median(np.abs(r - np.median(r))):.4f} DN/s "
                f"(data {1.4826 * np.median(np.abs(d - np.median(d))):.4f})")
            self.status.showMessage(self.HELP)
        self._apply_stretch("fm")
        self._fm_mark()

    def _fm_mark(self):
        if not hasattr(self, "k") or not hasattr(self, "_fm_geom"):
            return
        e = self.fm_exp.currentIndex()
        G = self._fm_geom
        sid = int(self.S.ids[self.k])
        k = self.S.row(e, sid)
        for pw, im, sel, zero, lab in self.fm_view:
            if k is None:
                sel.setData([], [])
                zero.setData([], [])
                lab.setText("")
                continue
            y0, y1 = G["y0"][k], G["y1"][k]
            xa = G["xc"][k] + G["tilt"][k] * (y0 - G["ys"][k])
            xb = G["xc"][k] + G["tilt"][k] * (y1 - G["ys"][k])
            h = G["half"][k]
            sel.setData([xa - h, xb - h, xb + h, xa + h, xa - h],
                        [y0, y1, y1, y0, y0])
            if np.isfinite(G["zx"][k]):
                zero.setData([G["zx"][k]], [G["zy"][k]])
            else:
                zero.setData([], [])
            lab.setText(f"ID {sid}")
            lab.setPos(max(xa, xb) + h + 2, y1)

    def _fm_home(self, selected=True):
        if not hasattr(self, "fm_view"):
            return
        pw0 = self.fm_view[0][0]
        e = self.fm_exp.currentIndex()
        k = (self.S.row(e, int(self.S.ids[self.k]))
             if selected and hasattr(self, "k") else None)
        if k is None:
            pw0.setRange(xRange=(0, 4088), yRange=(0, 4088), padding=0.01)
            return
        G = self._fm_geom
        y0, y1 = G["y0"][k], G["y1"][k]
        xc = G["xc"][k] + G["tilt"][k] * (0.5 * (y0 + y1) - G["ys"][k])
        pad = 0.1 * (y1 - y0)
        pw0.setRange(xRange=(xc - 160, xc + 160),
                     yRange=(y0 - pad, y1 + pad), padding=0)

    def _fm_click(self, ev, pw):
        if ev.double() or not hasattr(self, "_fm_geom"):
            return
        vb = pw.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pos = vb.mapSceneToView(ev.scenePos())
        G = self._fm_geom
        x, y = pos.x(), pos.y()
        xc = G["xc"] + G["tilt"] * (y - G["ys"])
        inside = (y >= G["y0"]) & (y <= G["y1"]) & (np.abs(x - xc)
                                                     <= G["half"])
        if not inside.any():
            self.status.showMessage("No modelled trace at this position")
            return
        e = self.fm_exp.currentIndex()
        cand = np.where(inside)[0]
        flux = np.nan_to_num(np.asarray(self.S.t[e]["flux_"
                                                    + self.S.refband]))
        i = cand[np.lexsort((-flux[cand], np.abs(x - xc[cand])))[0]]
        sid = int(self.S.t[e]["id"][i])
        self._select_id(sid)
        self.status.showMessage(f"Selected ID {sid} · \"Open in Inspector\" "
                                f"(or Ctrl+1) to vet it")


    # ------------------------------------------------------ 2D panels
    P2D_KINDS = {3: ("data (no subtraction, asinh)", "raw"),
                 0: ("data − background", "data − bkg"),
                 1: ("contamination model", "contam"),
                 2: ("cleaned: data − bkg − contamination", "cleaned")}
    P2D_ORDER = (3, 0, 1, 2)
    P2D_MIN_H = 50        # minimum height of a 2D panel (x font scale)

    def _build_2d_area(self):
        """The 2D-spectrum area: a row of switches for which panels each
        exposure shows, then the panels themselves in a scroll area (they
        share the 1D plot's wavelength axis)."""
        self.spec_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.p2d_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.p2d_split.setChildrenCollapsible(False)
        self.p2d_scroll = QtWidgets.QScrollArea()
        self.p2d_scroll.setWidgetResizable(True)
        self.p2d_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.p2d_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.p2d_scroll.setWidget(self.p2d_split)
        self.spec_split.addWidget(self.p2d_scroll)
        self.p2d = []
        self.p2d_rows = []
        self._p2d_slider_vals = {}
        saved = str(self.settings.value("panels2d/kinds", "")).strip()
        if saved:
            kinds = [int(v) for v in saved.split(",") if v.strip().isdigit()
                     and int(v) in self.P2D_KINDS]
        else:
            kinds = [0, 1, 2] if self.S.n_exp <= 4 else [0, 2]
        self.p2d_kinds = kinds or [2]
        ctl = QtWidgets.QHBoxLayout()
        ctl.setSpacing(4)
        lab = QtWidgets.QLabel("2D panels per exposure:")
        lab.setObjectName("subtitle")
        ctl.addWidget(lab)
        self.p2d_btns = {}
        for j in self.P2D_ORDER:
            full, short = self.P2D_KINDS[j]
            b = QtWidgets.QPushButton(short)
            b.setCheckable(True)
            b.setChecked(j in self.p2d_kinds)
            b.setToolTip(full)
            b.toggled.connect(self._p2d_kinds_changed)
            self.p2d_btns[j] = b
            ctl.addWidget(b)
        self.stack_btn = QtWidgets.QPushButton("stack")
        self.stack_btn.setCheckable(True)
        self.stack_btn.setChecked(str(self.settings.value(
            "panels2d/stack", "true")).lower() == "true")
        self.stack_btn.setToolTip(
            "2D stack: the contamination-subtracted cutouts of all "
            "exposures at one roll angle, put on a common wavelength grid "
            "and averaged with inverse-variance weights (bad pixels left "
            "out). With N exposures the noise is ~sqrt(N) lower, so "
            "sources too faint to show a trace in one exposure can show "
            "one here.")
        self.stack_btn.toggled.connect(self._stack_toggled)
        ctl.addWidget(self.stack_btn)
        self.win_btn = QtWidgets.QPushButton("extraction window")
        self.win_btn.setCheckable(True)
        self.win_btn.setChecked(str(self.settings.value(
            "panels2d/window", "true")).lower() == "true")
        self.win_btn.setToolTip(
            "dashed lines: the cross-dispersion range holding 90 % of the "
            "source's model profile, which carries the optimal-extraction "
            "weight; anything else inside it (an interloper) affects the "
            "1D spectrum")
        self.win_btn.toggled.connect(self._win_toggled)
        ctl.addWidget(self.win_btn)
        ctl.addStretch(1)
        self.p2d_note = QtWidgets.QLabel()
        self.p2d_note.setObjectName("subtitle")
        ctl.addWidget(self.p2d_note)
        self._p2d_controls = ctl

    def _p2d_kinds_changed(self, *_):
        kinds = [j for j in self.P2D_ORDER if self.p2d_btns[j].isChecked()]
        if not kinds:                      # keep at least one
            self.p2d_btns[2].blockSignals(True)
            self.p2d_btns[2].setChecked(True)
            self.p2d_btns[2].blockSignals(False)
            kinds = [2]
        self.p2d_kinds = kinds
        self.settings.setValue("panels2d/kinds",
                               ",".join(str(j) for j in kinds))
        self._rebuild_2d()
        if hasattr(self, "k"):
            self._draw_2d()
            self._place_2d()

    def _stack_toggled(self, on):
        self.settings.setValue("panels2d/stack", "true" if on else "false")
        self._rebuild_2d()
        if hasattr(self, "k"):
            self._draw_2d()
            self._place_2d()

    def _roll_groups(self):
        """Exposures grouped by roll angle (within 0.5 deg):
        [(roll, [exposure indices])]."""
        out = []
        for e in range(self.S.n_exp):
            roll = self.S.exposure_pa(e)[0]
            for g_ in out:
                if np.isfinite(roll) and abs(g_[0] - roll) < 0.5:
                    g_[1].append(e)
                    break
            else:
                out.append((roll, [e]))
        return out

    def _win_toggled(self, on):
        self.settings.setValue("panels2d/window", "true" if on else "false")
        for row in self.p2d:
            for ln in row[4]:
                ln.setVisible(on and ln.property_ok)

    def _rebuild_2d(self):
        """(Re)create one 2D panel per exposure and selected kind."""
        T = self.T
        for key in list(self.sliders):
            if key.startswith("p2d_"):
                self._p2d_slider_vals[key] = self.sliders[key].value()
                self.sliders.pop(key)
                self._level_src.pop(key, None)
        for row in self.p2d_rows:
            row.setParent(None)
            row.deleteLater()
        for lab in list(self._panel_labels):
            if getattr(lab, "is_p2d", False):
                self._panel_labels.remove(lab)
        for row in getattr(self, "p2d_stack_rows", []):
            row.setParent(None)
            row.deleteLater()
        self.p2d, self.p2d_rows = [], []
        self.p2d_stack, self.p2d_stack_rows = [], []
        if self.stack_btn.isChecked() and self.S.n_exp > 1:
            for gi, (roll, exps) in enumerate(self._roll_groups()):
                if len(exps) < 2:
                    continue
                pw = pg.PlotWidget()
                pw.setBackground(T["panel"])
                pw.setMinimumHeight(int(1.6 * self.P2D_MIN_H * self.fscale))
                p = pw.getPlotItem()
                self._style_plot(p, show_bottom=False)
                p.getAxis("left").setWidth(int(self.AXW * self.fscale))
                p.getAxis("left").setStyle(showValues=False)
                p.setMouseEnabled(x=True, y=False)
                p.setMenuEnabled(False)
                im = pg.ImageItem()
                im.setColorMap(self._cmap(T["cmap_2d"]))
                p.addItem(im)
                key = f"p2d_stack_{gi}"
                row = self._panel_row(
                    pw, f"stack ×{len(exps)}\n{roll:.1f}°", key=key,
                    default=self._p2d_slider_vals.get(
                        key, self._slider_from_pct(99.7)))
                lab = row.findChild(QtWidgets.QLabel)
                if lab is not None:
                    lab.is_p2d = True
                    lab.setToolTip(
                        f"inverse-variance stack of the clean 2D cutouts of "
                        f"the {len(exps)} exposures at roll {roll:.1f}°")
                self.p2d_split.addWidget(row)
                self.p2d_stack_rows.append(row)
                self.p2d_stack.append(dict(p=p, im=im, exps=exps, key=key,
                                           lab=lab, roll=roll, ref=None))
                p.setXLink(self.p1)
        for e, name in enumerate(self.S.names):
            roll, pa_d = self.S.exposure_pa(e)
            for j in self.p2d_kinds:
                pw = pg.PlotWidget()
                pw.setBackground(T["panel"])
                pw.setMinimumHeight(int(self.P2D_MIN_H * self.fscale))
                p = pw.getPlotItem()
                self._style_plot(p, show_bottom=False)
                p.getAxis("left").setWidth(int(self.AXW * self.fscale))
                p.getAxis("left").setStyle(showValues=False)
                p.setMouseEnabled(x=True, y=False)
                p.setMenuEnabled(False)
                im = pg.ImageItem()
                im.setColorMap(self._cmap(T["cmap_contam"] if j == 1 else
                                          T["cmap_raw"] if j == 3 else
                                          T["cmap_2d"]))
                p.addItem(im)
                lines = []
                for _ in range(2):
                    ln = pg.InfiniteLine(angle=0, pen=pg.mkPen(
                        T["window"], width=1.2,
                        style=QtCore.Qt.PenStyle.DashLine))
                    ln.property_ok = False
                    ln.setVisible(False)
                    p.addItem(ln, ignoreBounds=True)
                    lines.append(ln)
                key = f"p2d_{e}_{j}"
                default = self._p2d_slider_vals.get(
                    key, self._slider_from_pct(99.5 if j == 1 else 99.7))
                row = self._panel_row(
                    pw, f"{e + 1} · {self.P2D_TAG[j]}\n{roll:.1f}°",
                    key=key, default=default)
                lab = row.findChild(QtWidgets.QLabel)
                if lab is not None:
                    lab.is_p2d = True
                    lab.setToolTip(
                        f"exposure {e + 1}: {name}\n{self.P2D_KINDS[j][0]}\n"
                        f"telescope position angle (roll_ref) {roll:.2f}°\n"
                        f"dispersion direction on the sky: PA {pa_d:.1f}° "
                        f"E of N\n(observation angles, not the source's "
                        f"morphological PA)")
                self.p2d_split.addWidget(row)
                self.p2d_rows.append(row)
                self.p2d.append((p, im, e, j, lines))
                p.setXLink(self.p1)
        n = len(self.p2d)
        ns = len(self.p2d_stack)
        self.p2d_split.setMinimumHeight(
            n * int((self.P2D_MIN_H + 4) * self.fscale)
            + ns * int((1.6 * self.P2D_MIN_H + 4) * self.fscale))
        self.p2d_split.setSizes([160] * ns + [100] * n)
        self.p2d_note.setText(
            f"{self.S.n_exp} exposure(s) × {len(self.p2d_kinds)} = {n} "
            "panels · scroll for more" if n > 6 else "")


    # ------------------------------------------------ band cutouts (#13)
    def _build_band_strip(self):
        """A row of small cutouts, one per filter plus a colour (RGB)
        composite, under the direct image: a source that drops out of a
        band shows here. Click one to show that band in the panel above."""
        from romangrism import plotting as pl_
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(3)
        self.band_thumbs = []
        bands = list(self.S.bands)
        self._rgb_bands = pl_.pick_rgb_bands(bands)
        items = bands + (["RGB"] if self._rgb_bands else [])
        for b in items:
            col = QtWidgets.QVBoxLayout()
            col.setSpacing(0)
            gw = pg.GraphicsLayoutWidget()
            gw.setBackground(self.T["panel"])
            sz = int(58 * self.fscale)
            gw.setFixedSize(sz, sz)
            vb = gw.addViewBox(lockAspect=True)
            vb.setMouseEnabled(False, False)
            vb.setMenuEnabled(False)
            im = pg.ImageItem()
            vb.addItem(im)
            lab = QtWidgets.QLabel(b)
            lab.setObjectName("panellabel")
            lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            col.addWidget(gw)
            col.addWidget(lab)
            row.addLayout(col)
            gw.setToolTip(f"{b}: click to show this band above" if b != "RGB"
                          else "colour composite (red/green/blue = "
                          + "/".join(self._rgb_bands or ()) + "): click to "
                          "show it above")
            # a press anywhere on the thumbnail switches the band (the plot
            # scene's click signal does not reach a locked view box)
            gw.mousePressEvent = (lambda ev, b=b: self._show_band(b))
            gw.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            self.band_thumbs.append((b, vb, im, lab))
        row.addStretch(1)
        self.seg_box = QtWidgets.QCheckBox("outline")
        self.seg_box.setChecked(self.show_seg)
        self.seg_box.setToolTip("Show the source's segmentation outline on "
                                "the direct image (View ▸ Segmentation "
                                "outline, key O)")
        self.seg_box.toggled.connect(self.set_show_seg)
        row.addWidget(self.seg_box, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        return row

    def _band_cut(self, b, x, y, h):
        img = self.S.band_image(b)
        if img is None:
            return None
        ny, nx = img.shape
        ix, iy = int(round(x)), int(round(y))
        y0, y1 = max(iy - h, 0), min(iy + h + 1, ny)
        x0, x1 = max(ix - h, 0), min(ix + h + 1, nx)
        return np.asarray(img[y0:y1, x0:x1], float)

    def _draw_band_strip(self):
        if not getattr(self, "band_thumbs", None):
            return
        S, k = self.S, self.k
        t = S.cat
        x, y = float(S.xr[k]), float(S.yr[k])
        (xa, xb), _ = self._dc_home()
        h = int(np.clip(0.5 * (xb - xa), 12, 60))
        for b, vb, im, lab in self.band_thumbs:
            if b == "RGB":
                ims = [S.band_image(c) for c in self._rgb_bands]
                if any(i is None for i in ims):
                    im.clear()
                    continue
                rgb = _rgb_array(ims, x, y, h, stretch=self.rgb_stretch,
                                 levels=[S.rgb_levels(c)
                                         for c in self._rgb_bands])
                im.setImage(np.transpose(rgb, (1, 0, 2)), levels=(0, 255))
            else:
                c = self._band_cut(b, x, y, h)
                if c is None or not np.isfinite(c).any():
                    im.clear()
                    lab.setText(f"{b}\nno data")
                    continue
                fin = np.isfinite(c)
                med = np.median(c[fin])
                sig = 1.4826 * np.median(np.abs(c[fin] - med)) or 1.0
                d = np.arcsinh((np.where(fin, c, med) - med) / (2 * sig))
                im.setImage(d.T, levels=(np.percentile(d, 5),
                                         max(np.percentile(d, 99.7), 1.0)))
                im.setColorMap(self._cmap(self.T["cmap_img"]))
                f, fe = float(t[f"flux_{b}"][k]), float(t[f"fluxerr_{b}"][k])
                sn = f / fe if np.isfinite(fe) and fe > 0 else np.nan
                drop = np.isfinite(sn) and sn < 3
                lab.setText(f"{b}\nS/N {sn:.0f}" if np.isfinite(sn) else b)
                lab.setStyleSheet(f"color: {self.T['bad']};" if drop else "")
                lab.setToolTip(f"{b}: {f:.2f} ± {fe:.2f} DN/s (segment)"
                               + ("  — below 3σ: drop-out candidate"
                                  if drop else ""))
            vb.autoRange(padding=0)

    def _show_rgb(self):
        """The colour composite of the RGB thumbnail's three bands, over the
        whole frame (built on first use), in the main direct-image panel.
        Its stretch is fixed (the slider does not change it): logarithmic
        between each band's black (mode + 1 sigma) and white points by
        default, or Lupton's asinh (View > RGB stretch)."""
        if not self._rgb_bands:
            return
        if getattr(self, "_rgb_full", None) is None:
            from romangrism import plotting as pl_
            self.status.showMessage("Building the colour image (first time "
                                    "only)…")
            QtWidgets.QApplication.processEvents()
            ims = [self.S.band_image(b) for b in self._rgb_bands]
            if any(im is None for im in ims):
                return
            if self.rgb_stretch == "log":
                self._rgb_full = pl_.rgb_log(
                    ims, [self.S.rgb_levels(b) for b in self._rgb_bands])
            else:
                self._rgb_full = pl_.rgb_full(ims)
            self.status.showMessage(self.HELP)
        self._dc_band = "RGB"
        self.dc_img.setImage(self._rgb_full, autoLevels=False,
                             levels=(0, 255))
        if self._dc_title is not None:
            self._dc_title.setText("DIRECT IMAGE · RGB ("
                                   + "/".join(self._rgb_bands) + ")")
        for bb, vb, im, lab in self.band_thumbs:
            f = lab.font()
            f.setBold(bb == "RGB")
            lab.setFont(f)

    def set_show_seg(self, on):
        """Show or hide the segmentation outline in the direct-image views
        (Inspector and Images tab); remembered between sessions."""
        self.show_seg = bool(on)
        self.settings.setValue("view/segmentation", "true" if on else "false")
        if not on:
            self.dc_seg.clear()
        elif hasattr(self, "k"):
            self._draw_direct()
        for w in (getattr(self, "seg_act", None),
                  getattr(self, "seg_box", None)):
            if w is not None and w.isChecked() != on:
                w.setChecked(on)
        self.status.showMessage("Segmentation outline "
                                + ("shown" if on else "hidden"))

    def set_rgb_stretch(self, key):
        """RGB composite stretch: "log" (default) or "lupton"."""
        self.rgb_stretch = key
        self.settings.setValue("view/rgb_stretch", key)
        self._rgb_full = None
        if getattr(self, "_dc_band", None) == "RGB":
            self._show_rgb()
        if hasattr(self, "k"):
            self._draw_band_strip()

    def _show_band(self, b):
        """Show filter `b` (or the RGB composite's red band) in the main
        direct-image panel."""
        if b == "RGB":
            self._show_rgb()
            return
        img = self.S.band_image(b)
        if img is None:
            return
        if not hasattr(self, "_disp_cache"):
            self._disp_cache = {self.S.refband: self.S.direct_disp}
        if b not in self._disp_cache:
            fin = np.isfinite(img) & (img != 0)
            v = img[fin][::97]
            med = np.median(v)
            sig = 1.4826 * np.median(np.abs(v - med)) or 1.0
            with np.errstate(invalid="ignore"):
                self._disp_cache[b] = np.where(
                    fin, np.arcsinh((img - med) / (2 * sig)),
                    np.nan).astype(np.float32)
        self._dc_band = b
        self.dc_img.setImage(self._disp_cache[b], autoLevels=False)
        if self._dc_title is not None:
            self._dc_title.setText(f"DIRECT IMAGE · {b}")
        x, y = float(self.S.xr[self.k]), float(self.S.yr[self.k])
        ix, iy = int(round(x)), int(round(y))
        cut = self._disp_cache[b][max(iy - 60, 0):iy + 61,
                                  max(ix - 60, 0):ix + 61]
        self._register_levels("dc", self.dc_img, cut, 8)
        for bb, vb, im, lab in self.band_thumbs:
            f = lab.font()
            f.setBold(bb == b)
            lab.setFont(f)


    # ------------------------------------------------------------- rolls
    ROLL_COLS = 6          # Rolls tab: panels per row

    def _tab_rolls(self):
        """Every grism exposure of every roll angle around the selected
        source, each in its own detector orientation (rows: rolls)."""
        T = self.T
        box = QtWidgets.QVBoxLayout()
        top = QtWidgets.QHBoxLayout()
        self.roll_kind = QtWidgets.QComboBox()
        self.roll_kind.addItems(["data − background", "model", "residual",
                                 "data"])
        top.addWidget(self.roll_kind)
        b = QtWidgets.QPushButton("Re-centre")
        b.clicked.connect(lambda: self._rolls_draw(home=True))
        top.addWidget(b)
        self.roll_lock = QtWidgets.QPushButton("Lock views")
        self.roll_lock.setCheckable(True)
        self.roll_lock.setChecked(str(self.settings.value(
            "rolls/lock", "true")).lower() == "true")
        self.roll_lock.setToolTip(
            "zoom and pan all panels together: each keeps the same scale "
            "and the same offset from the selected source's trace, in its "
            "own detector frame")
        self.roll_lock.toggled.connect(lambda on: self.settings.setValue(
            "rolls/lock", "true" if on else "false"))
        top.addWidget(self.roll_lock)
        self.roll_levels = QtWidgets.QComboBox()
        self.roll_levels.addItems(["same levels for all", "levels per panel"])
        self.roll_levels.setCurrentIndex(int(str(self.settings.value(
            "rolls/levels", "0")) == "1"))
        self.roll_levels.setToolTip(
            "the slider at the right stretches every panel at once; "
            "'same levels' gives all panels identical display levels, "
            "'per panel' scales each to its own pixels")
        self.roll_levels.currentIndexChanged.connect(lambda i: (
            self.settings.setValue("rolls/levels", str(i)),
            self._apply_stretch("rolls")))
        top.addWidget(self.roll_levels)
        b = QtWidgets.QPushButton("Rescale to view")
        b.setToolTip("set the display levels from the pixels now in view "
                     "(done automatically for each source)")
        b.clicked.connect(self._rolls_rescale)
        top.addWidget(b)
        self.roll_info = QtWidgets.QLabel()
        self.roll_info.setObjectName("subtitle")
        top.addWidget(self.roll_info, 1)
        box.addLayout(top)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(6)
        self.roll_views = []
        # each roll starts a new row; at most ROLL_COLS panels per row (a
        # roll with more exposures wraps), the grid scrolls
        ncol = min(self.ROLL_COLS, max(
            sum(1 for gg in self.S.expgroup if gg == g)
            for g in self.S.field_groups))
        row0 = 0
        det = self.S.names[0].split("_")[0] + "_" if self.S.names else ""
        for gi, g in enumerate(self.S.field_groups):
            exps = [e for e, gg in enumerate(self.S.expgroup) if gg == g]
            for j, e in enumerate(exps):
                roll, pa_d = self.S.exposure_pa(e)
                pw = pg.PlotWidget()
                pw.setBackground(T["panel"])
                pw.setMinimumSize(int(220 * self.fscale),
                                  int(240 * self.fscale))
                self._style_plot(pw.getPlotItem(), bottom="detector x",
                                 left="detector y")
                pw.setMenuEnabled(False)
                short = self.S.names[e].replace(det, "", 1)
                pw.setTitle(f"<b>{e + 1}</b> · {short}<br>PA {roll:.1f}° · "
                            f"dispersion → {pa_d:.0f}° E of N",
                            color=T["muted"], size=f"{self.fs(9):.0f}pt")
                pw.setToolTip(f"exposure {e + 1}: {self.S.names[e]}"
                              f"\nroll {g} · telescope PA {roll:.2f}° · "
                              f"dispersion direction PA {pa_d:.1f}° E of N")
                im = pg.ImageItem(autoDownsample=True)
                im.setColorMap(self._cmap(T["cmap_2d"]))
                pw.addItem(im)
                nbc = QtGui.QColor(T["contam"])
                nbc.setAlpha(150)
                nb = pg.PlotDataItem(pen=pg.mkPen(
                    nbc, width=1, style=QtCore.Qt.PenStyle.DashLine))
                pw.addItem(nb)
                sel = pg.PlotDataItem(pen=pg.mkPen(T["pick"], width=2))
                pw.addItem(sel)
                zero = pg.ScatterPlotItem(size=14, brush=None, symbol="o",
                                          pen=pg.mkPen(T["pick"], width=2))
                pw.addItem(zero)
                self._limit_view(pw, 4088, 4088)
                pw.scene().sigMouseClicked.connect(
                    lambda ev, pw=pw, e=e: self._roll_click(ev, pw, e))
                grid.addWidget(pw, row0 + j // ncol, j % ncol)
                view = dict(e=e, pw=pw, im=im, nb=nb, sel=sel, zero=zero,
                            loaded=None, anchor=None)
                pw.getPlotItem().vb.sigRangeChanged.connect(
                    lambda *_, v=view: self._roll_range_moved(v))
                self.roll_views.append(view)
            row0 += (len(exps) + ncol - 1) // ncol
        holder = QtWidgets.QWidget()
        holder.setLayout(grid)
        sa = QtWidgets.QScrollArea()
        sa.setWidget(holder)
        sa.setWidgetResizable(True)
        sa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(sa, 1)
        row.addWidget(self._make_slider("rolls", self._slider_from_pct(99.5)))
        box.addLayout(row, 1)
        hint = QtWidgets.QLabel(
            "one row per roll angle; each panel in its own detector frame "
            "(dispersion along +y) · outlined: the selected source's trace, "
            "dashed: traces overlapping it, circle: its zeroth order · click "
            "a trace to select its source · wheel/drag to zoom/pan")
        hint.setObjectName("subtitle")
        hint.setWordWrap(True)
        box.addWidget(hint)
        self.roll_kind.currentIndexChanged.connect(
            lambda _: self._rolls_draw(reload=True))
        self._roll_geom = {}
        self._roll_sync = False
        self._rolls_draw(home=True)
        return card(box)

    def _roll_range_moved(self, v):
        """Locked: move every other roll panel to the same scale and the
        same offset from its own selected trace."""
        if (self._roll_sync or not self.roll_lock.isChecked()
                or v["anchor"] is None):
            return
        (x0, x1), (y0, y1) = v["pw"].getPlotItem().vb.viewRange()
        ax, ay = v["anchor"]
        dx, dy = 0.5 * (x0 + x1) - ax, 0.5 * (y0 + y1) - ay
        hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        self._roll_sync = True
        try:
            for u in self.roll_views:
                if u is v or u["anchor"] is None:
                    continue
                bx, by = u["anchor"]
                u["pw"].setRange(xRange=(bx + dx - hx, bx + dx + hx),
                                 yRange=(by + dy - hy, by + dy + hy),
                                 padding=0)
        finally:
            self._roll_sync = False

    def _rolls_rescale(self):
        """Display levels from the pixels now in view of each panel."""
        for v in getattr(self, "roll_views", []):
            img = v.get("img")
            if img is None:
                continue
            (x0, x1), (y0, y1) = v["pw"].getPlotItem().vb.viewRange()
            ny, nx = img.shape
            xa, xb = int(np.clip(x0, 0, nx)), int(np.clip(x1 + 1, 0, nx))
            ya, yb = int(np.clip(y0, 0, ny)), int(np.clip(y1 + 1, 0, ny))
            cut = img[ya:yb, xa:xb]
            cut = cut[np.isfinite(cut)]
            v["vals"] = (cut[:: max(1, cut.size // 100000)] if cut.size > 50
                         else v["vals_all"])
        self._apply_stretch("rolls")

    def _rolls_draw(self, reload=False, home=True):
        if not hasattr(self, "roll_views") or not hasattr(self, "k"):
            return
        kind = self.roll_kind.currentText()
        sid = int(self.S.ids[self.k])
        vals = []
        nrolls = len(self.S.field_groups)
        seen = 0
        if not self._ensure_models(
                [v["e"] for v in self.roll_views
                 if v["loaded"] != kind or reload]):
            return
        for v in self.roll_views:
            e = v["e"]
            if v["loaded"] != kind or reload:
                img = self._grism_image(e, kind)
                ny, nx = img.shape
                v["im"].setImage(np.nan_to_num(img.astype(np.float32)),
                                 autoLevels=False)
                v["im"].setRect(QtCore.QRectF(-0.5, -0.5, nx, ny))
                v["loaded"] = kind
                v["img"] = img
                v["vals_all"] = v["vals"] = img[np.isfinite(img)][::131]
                self._roll_geom[e] = self._trace_geometry(e)
            vals.append(v["vals"])
            G = self._roll_geom[e]
            k = self.S.row(e, sid)
            if k is None:
                for it in ("sel", "nb"):
                    v[it].setData([], [])
                v["zero"].setData([], [])
                v["anchor"] = None
                continue
            seen += 1
            xa = G["xc"][k] + G["tilt"][k] * (G["y0"][k] - G["ys"][k])
            xb = G["xc"][k] + G["tilt"][k] * (G["y1"][k] - G["ys"][k])
            h = G["half"][k]
            v["sel"].setData([xa - h, xb - h, xb + h, xa + h, xa - h],
                             [G["y0"][k], G["y1"][k], G["y1"][k], G["y0"][k],
                              G["y0"][k]])
            if np.isfinite(G["zx"][k]):
                v["zero"].setData([G["zx"][k]], [G["zy"][k]])
            else:
                v["zero"].setData([], [])
            # overlapping neighbours (same test as the grism panel)
            xc0 = 0.5 * (xa + xb)
            over = np.where((np.abs(G["xc"] - xc0) < G["half"] + h + 2)
                            & (G["y1"] > G["y0"][k]) & (G["y0"] < G["y1"][k])
                            & (np.arange(len(G["xc"])) != k))[0][:25]
            xx, yy = [], []
            for i in over:
                a_ = G["xc"][i] + G["tilt"][i] * (G["y0"][i] - G["ys"][i])
                b_ = G["xc"][i] + G["tilt"][i] * (G["y1"][i] - G["ys"][i])
                hh = G["half"][i]
                xx += [a_ - hh, b_ - hh, b_ + hh, a_ + hh, a_ - hh, np.nan]
                yy += [G["y0"][i], G["y1"][i], G["y1"][i], G["y0"][i],
                       G["y0"][i], np.nan]
            v["nb"].setData(xx, yy, connect="finite")
            v["anchor"] = (xc0, 0.5 * (G["y0"][k] + G["y1"][k]))
            if home:
                pad = 0.08 * (G["y1"][k] - G["y0"][k])
                self._roll_sync = True
                try:
                    v["pw"].setRange(xRange=(xc0 - 90, xc0 + 90),
                                     yRange=(G["y0"][k] - pad,
                                             G["y1"][k] + pad), padding=0)
                finally:
                    self._roll_sync = False
        v_all = np.concatenate(vals) if vals else np.array([0.0, 1.0])
        self._level_src["rolls"] = (None, v_all, 1, None)
        if home:
            self._rolls_rescale()       # levels from the traces in view
        else:
            self._apply_stretch("rolls")
        self.roll_info.setText(
            f"ID {sid}: on {seen} of {len(self.roll_views)} exposure(s) in "
            f"{nrolls} roll(s)" + ("" if nrolls > 1 else
                                   " — only one roll angle in this data"))
        self.status.showMessage(self.HELP)

    def _roll_click(self, ev, pw, e):
        if ev.double() or e not in self._roll_geom:
            return
        vb = pw.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pos = vb.mapSceneToView(ev.scenePos())
        G = self._roll_geom[e]
        x, y = pos.x(), pos.y()
        xc = G["xc"] + G["tilt"] * (y - G["ys"])
        inside = (y >= G["y0"]) & (y <= G["y1"]) & (np.abs(x - xc)
                                                     <= G["half"])
        if not inside.any():
            return
        cand = np.where(inside)[0]
        i = cand[np.argmin(np.abs(x - xc[cand]))]
        self._select_id(int(self.S.t[e]["id"][i]))

    # ------------------------------------------- linked image panels
    @staticmethod
    def _limit_view(pw, nx, ny):
        """Keep a detector-image view sensible: no further out than the
        whole detector (plus a margin), no closer in than a few pixels."""
        m = 0.15 * max(nx, ny)
        vb = pw.getPlotItem().vb
        vb.disableAutoRange()
        vb.setLimits(xMin=-m, xMax=nx + m, yMin=-m, yMax=ny + m,
                     minXRange=6, minYRange=6,
                     maxXRange=nx + 2 * m, maxYRange=ny + 2 * m)

    def _build_linked_grism(self):
        """Grism exposure in the same (unrotated) orientation as the direct
        image. With "Link" on, zooming or panning the direct image, this
        panel or the rotated grism panel moves the others to the matching
        region: the same sources in the direct image, and their dispersed
        spectra in the grism image."""
        T = self.T
        box = QtWidgets.QVBoxLayout()
        box.setSpacing(4)
        # which exposure and image, and the trace outlines (they drive the
        # rotated Grism image panel too)
        ctl1 = QtWidgets.QHBoxLayout()
        self.gr_exp = QtWidgets.QComboBox()
        self.gr_exp.addItems([f"exposure {e + 1}  ({n})"
                              for e, n in enumerate(self.S.names)])
        self.gr_exp.setToolTip("grism exposure shown here and in the Grism "
                               "image panel")
        self.gr_exp.currentIndexChanged.connect(lambda _: (self._draw_grism(
            reload=True), self._range_moved("dc")))
        ctl1.addWidget(self.gr_exp)
        self.gr_type = QtWidgets.QComboBox()
        self.gr_type.addItems(self.GR_TYPES)
        self.gr_type.currentIndexChanged.connect(lambda _: self._draw_grism(
            reload=True))
        ctl1.addWidget(self.gr_type)
        ctl1.addStretch(1)
        box.addWidget(hscroll(ctl1))
        ctl = QtWidgets.QHBoxLayout()
        self.gr_nb_btn = QtWidgets.QPushButton("Overlapping traces")
        self.gr_nb_btn.setCheckable(True)
        self.gr_nb_btn.setChecked(True)
        self.gr_nb_btn.setToolTip("outline the traces that overlap the "
                                  "selected source's (dashed)")
        self.gr_nb_btn.toggled.connect(lambda _: self._draw_grism())
        ctl.addWidget(self.gr_nb_btn)
        self.link_btn = QtWidgets.QPushButton("Link")
        self.link_btn.setCheckable(True)
        self.link_btn.setChecked(str(self.settings.value(
            "link_views", "true")).lower() == "true")
        self.link_btn.setToolTip("link zoom/pan of the direct image, this "
                                 "panel and the grism panel below (Ctrl+L)")
        self.link_btn.toggled.connect(self.set_linked)
        ctl.addWidget(self.link_btn)
        rb = QtWidgets.QPushButton("Reset view")
        rb.setToolTip("re-centre the image panels on the selected source "
                      "(v)")
        rb.clicked.connect(self.reset_image_views)
        ctl.addWidget(rb)
        ctl.addStretch(1)
        box.addWidget(hscroll(ctl))
        self.gd = pg.PlotWidget()
        self.gd.setMinimumSize(60, 60)
        self._style_plot(self.gd.getPlotItem())
        self.gd.setMenuEnabled(False)
        self.gd_img = pg.ImageItem(autoDownsample=True)
        self.gd_img.setColorMap(self._cmap(T["cmap_2d"]))
        self.gd.addItem(self.gd_img)
        nbc = QtGui.QColor(T["contam"])
        nbc.setAlpha(150)
        self.gd_nb = pg.PlotDataItem(pen=pg.mkPen(
            nbc, width=1, style=QtCore.Qt.PenStyle.DashLine))
        self.gd.addItem(self.gd_nb)
        self.gd_sel = pg.PlotDataItem(pen=pg.mkPen(T["pick"], width=2))
        self.gd.addItem(self.gd_sel)
        self.gd_zero = pg.ScatterPlotItem(size=14, brush=None, symbol="o",
                                          pen=pg.mkPen(T["pick"], width=2))
        self.gd.addItem(self.gd_zero)
        self._limit_view(self.gd, 4088, 4088)
        self.gd.scene().sigMouseClicked.connect(self._gd_click)
        box.addWidget(self._with_slider(self.gd, "gd",
                                        self._slider_from_pct(99.5)), 1)
        self.gd_card = card(box, "Grism exposure",
                            on_hide=lambda: self.set_panel("grism_exposure",
                                                           False))
        self._gd_title = next((lab for lab in self.gd_card.findChildren(
            QtWidgets.QLabel) if lab.objectName() == "section"), None)
        self._syncing = False
        self.dc.getPlotItem().vb.sigRangeChanged.connect(
            lambda *_: self._range_moved("dc"))
        self.gd.getPlotItem().vb.sigRangeChanged.connect(
            lambda *_: self._range_moved("gd"))

    def gd_card_title(self, e):
        if self._gd_title is not None:
            self._gd_title.setText(
                f"Grism exposure {e + 1} · {self.gr_type.currentText()}"
                .upper())

    def set_linked(self, on):
        self.settings.setValue("link_views", "true" if on else "false")
        if self.link_btn.isChecked() != bool(on):
            self.link_btn.setChecked(bool(on))
            return
        self.status.showMessage("Image panels linked" if on else
                                "Image panels independent")
        if on and hasattr(self, "k"):
            self._range_moved("dc")

    def _offsets_near(self, xg, yg):
        """Trace offsets (x of the trace middle, y of its blue and red
        ends, relative to the source) for the source nearest (xg, yg) in
        the grism frame of the current grism exposure."""
        G = self._gr_geom
        i = int(np.nanargmin((G["xs"] - xg) ** 2 + (G["ys"] - yg) ** 2))
        ym = 0.5 * (G["y0"][i] + G["y1"][i])
        ox = G["xc"][i] - G["xs"][i] + G["tilt"][i] * (ym - G["ys"][i])
        return ox, G["y0"][i] - G["ys"][i], G["y1"][i] - G["ys"][i]

    def _direct_to_grism(self, xr, yr):
        """Direct-image view (reference frame) -> region of the grism
        frame holding the dispersed light of the sources in it."""
        e = self.gr_exp.currentIndex()
        M, _ = self.S.ref2gr(e)
        cx = np.array([xr[0], xr[1], xr[0], xr[1]])
        cy = np.array([yr[0], yr[0], yr[1], yr[1]])
        gx = M[0, 0] * cx + M[0, 1] * cy + M[0, 2]
        gy = M[1, 0] * cx + M[1, 1] * cy + M[1, 2]
        ox, oy0, oy1 = self._offsets_near(gx.mean(), gy.mean())
        return ((gx.min() + ox, gx.max() + ox),
                (gy.min() + oy0, gy.max() + oy1))

    def _grism_to_direct(self, gxr, gyr):
        """Inverse of _direct_to_grism: the sources whose traces fill a
        region of the grism frame."""
        e = self.gr_exp.currentIndex()
        _, Mi = self.S.ref2gr(e)
        G = self._gr_geom
        # first guess with the median offsets, then the local ones
        gxc, gyc = 0.5 * sum(gxr), 0.5 * sum(gyr)
        mid = np.nanmedian(0.5 * (G["y0"] + G["y1"]) - G["ys"])
        ox, oy0, oy1 = self._offsets_near(gxc, gyc - mid)
        lo, hi = gyr[0] - oy0, gyr[1] - oy1
        if hi - lo < 20:     # view shorter than a trace: its centre
            c = gyc - 0.5 * (oy0 + oy1)
            half = max(10.0, 0.5 * (gxr[1] - gxr[0]))
            lo, hi = c - half, c + half
        sx = np.array([gxr[0], gxr[1], gxr[0], gxr[1]]) - ox
        sy = np.array([lo, lo, hi, hi])
        xr = Mi[0, 0] * sx + Mi[0, 1] * sy + Mi[0, 2]
        yr = Mi[1, 0] * sx + Mi[1, 1] * sy + Mi[1, 2]
        return (xr.min(), xr.max()), (yr.min(), yr.max())

    def _range_moved(self, src):
        """A view changed: outline it on the overview and, when linked,
        move the other image panels to the matching region."""
        if self._syncing or not hasattr(self, "_gr_geom"):
            return
        self._syncing = True
        try:
            if src == "dc":
                xr, yr = self.dc.getPlotItem().vb.viewRange()
            elif src == "gd":
                gx, gy = self.gd.getPlotItem().vb.viewRange()
                xr, yr = self._grism_to_direct(gx, gy)
            else:                      # rotated: x = detector y
                gy, gx = self.gr.getPlotItem().vb.viewRange()
                xr, yr = self._grism_to_direct(gx, gy)
            if self.link_btn.isChecked():
                if src != "dc":
                    self.dc.setRange(xRange=xr, yRange=yr, padding=0)
                    xr, yr = self.dc.getPlotItem().vb.viewRange()
                gx, gy = self._direct_to_grism(xr, yr)
                if src != "gd":
                    self.gd.setRange(xRange=gx, yRange=gy, padding=0)
                if src != "gr":
                    # keep at least the trace length in view
                    self.gr.setRange(xRange=gy, yRange=gx, padding=0.02)
            xr, yr = self.dc.getPlotItem().vb.viewRange()
            self.ov_view.setData([xr[0], xr[1], xr[1], xr[0], xr[0]],
                                 [yr[0], yr[0], yr[1], yr[1], yr[0]])
        except Exception as err:          # never break navigation
            self.status.showMessage(f"view link: {err}")
        finally:
            self._syncing = False

    def reset_image_views(self):
        """Re-centre the image panels on the selected source. Linked: the
        direct image is reset and the others follow; independent: each
        panel returns to its own default view."""
        if not hasattr(self, "k") or not hasattr(self, "_gr_geom"):
            return
        xr, yr = self._dc_home()
        self._syncing = True
        try:
            self.dc.setRange(xRange=xr, yRange=yr, padding=0)
            if not self.link_btn.isChecked():
                gx, gy = self._direct_to_grism(xr, yr)
                self.gd.setRange(xRange=gx, yRange=gy, padding=0)
                hr = getattr(self, "_gr_home_range", None)
                if hr is not None:
                    self.gr.setRange(xRange=hr[0], yRange=hr[1], padding=0)
        finally:
            self._syncing = False
        self._range_moved("dc")
        if self.link_btn.isChecked():
            # the rotated panel: keep its trace-centred default framing
            hr = getattr(self, "_gr_home_range", None)
            if hr is not None:
                self._syncing = True
                try:
                    self.gr.setRange(xRange=hr[0], yRange=hr[1], padding=0)
                finally:
                    self._syncing = False

    def _gd_click(self, ev):
        if not hasattr(self, "_gr_geom") or ev.double():
            return
        vb = self.gd.plotItem.vb
        if not vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        pos = vb.mapSceneToView(ev.scenePos())
        self.select_at_grism(pos.y(), pos.x())

    # ------------------------------------------------------------ layout
    # ------------------------------------------------- stretch sliders
    # issue #5: one slim slider beside every image panel sets the stretch
    # (upper clip percentile, log-spaced 90 % .. 99.99 %); beside the 1D
    # spectrum it scales the vertical range. Double-click resets.
    @staticmethod
    def _pct_from_slider(v):
        # up = brighter display (lower clip, faint features boosted)
        return 100.0 - 10 ** np.interp(v, [0, 100], [-2.0, 1.0])

    @staticmethod
    def _slider_from_pct(hi):
        return int(round(np.interp(np.log10(100.0 - hi), [-2.0, 1.0],
                                   [0, 100])))

    def _make_slider(self, key, default):
        sl = ResetSlider(QtCore.Qt.Orientation.Vertical, default)
        sl.setRange(0, 100)
        sl.setValue(default)
        sl.setFixedWidth(int(16 * self.fscale))
        sl.setToolTip("stretch: drag up to brighten (boost faint "
                      "features), down to see bright structure; "
                      "double-click resets")
        sl.valueChanged.connect(lambda _: self._apply_stretch(key))
        self.sliders[key] = sl
        return sl

    def _with_slider(self, widget, key, default):
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(3)
        h.addWidget(widget, 1)
        h.addWidget(self._make_slider(key, default))
        return w

    def _register_levels(self, key, item, values, lo_pct, abs_lo=None):
        """Remember what an image's levels are computed from, then apply
        the slider's stretch."""
        v = np.asarray(values, float).ravel()
        v = v[np.isfinite(v)]
        if v.size > 200000:
            v = v[:: v.size // 200000 + 1]
        self._level_src[key] = (item, v, lo_pct, abs_lo)
        self._apply_stretch(key)

    def _apply_stretch(self, key):
        if key == "dc" and getattr(self, "_dc_band", None) == "RGB":
            return                         # the colour image: fixed stretch
        if key == "p1":
            self._apply_y_stretch()
            return
        src = self._level_src.get(key)
        if src is None:
            return
        item, v, lo_pct, abs_lo = src
        pct = self._pct_from_slider(self.sliders[key].value())
        if key == "rolls":
            views = [u for u in self.roll_views if u.get("vals") is not None
                     and u["vals"].size]
            if not views:
                return
            if self.roll_levels.currentIndex() == 1:     # per panel
                for u in views:
                    lo_, hi_ = np.percentile(u["vals"], [lo_pct, pct])
                    u["im"].setLevels([lo_, max(hi_, lo_ + 1e-6)])
                return
            v = np.concatenate([u["vals"] for u in views])
        if v.size == 0:
            return
        hi = np.percentile(v, pct)
        lo = abs_lo if abs_lo is not None else np.percentile(v, lo_pct)
        items = ([im for _, im, *_ in self.fm_view] if key == "fm"
                 else [v["im"] for v in self.roll_views] if key == "rolls"
                 else [item])
        for it in items:
            it.setLevels([lo, max(hi, lo + 1e-6)])

    def _apply_y_stretch(self):
        yr = getattr(self, "_yrange_base", None)
        if yr is None:
            return
        f = 10 ** np.interp(self.sliders["p1"].value(), [0, 100], [1.0, -1.0])
        lo, hi = yr
        self.p1.setYRange(lo * f, hi * f, padding=0)

    AXW = 38          # left-axis width of the spectrum panels (x scale)
    LABW = 54         # width of the label column beside them (x scale)
    P2D_TAG = {3: "raw", 0: "data", 1: "contam", 2: "clean"}

    def _panel_row(self, widget, label=None, key=None, default=50):
        """Container for a plot panel: a fixed-width label column (keeps
        all spectrum panels aligned in wavelength) and room for per-panel
        controls."""
        w = QtWidgets.QWidget()
        h = QtWidgets.QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        if label is not None:
            lab = QtWidgets.QLabel(label)
            lab.setObjectName("panellabel")
            lab.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                             | QtCore.Qt.AlignmentFlag.AlignVCenter)
            lab.setFixedWidth(int(self.LABW * self.fscale))
            self._panel_labels.append(lab)
            h.addWidget(lab)
        h.addWidget(widget, 1)
        if key is not None:
            h.addWidget(self._make_slider(key, default))
        w.layout_ = h
        return w

    def default_layout(self):
        W, H = max(self.width(), 1200), max(self.height(), 800)
        self.hsplit_main.setSizes([int(0.285 * W), int(0.715 * W)])
        self.vsplit.setSizes([int(0.25 * H), int(0.17 * H), int(0.58 * H)])
        self.top_split.setSizes([260, 300, 300,
                                 max(380, int(0.75 * W) - 860)])
        n2 = len(self.p2d)
        self.spec_split.setSizes([int(0.31 * H), int(0.22 * H)])
        self.p2d_split.setSizes([160] * len(getattr(self, "p2d_stack", []))
                                + [100] * n2)

    def restore_layout(self, geometry=True):
        st = self.settings
        geo = st.value("geometry")
        if geometry and geo is not None:
            self.restoreGeometry(geo)
        self._fit_to_screen()
        ok = True
        for name, sp in self._splitters.items():
            v = st.value(f"splitter/v3/{name}/{len(self.p2d)}")
            if v is None or not sp.restoreState(v):
                ok = False
        if not ok:
            # apply once the window has its real size
            QtCore.QTimer.singleShot(0, self.default_layout)

    def _fit_to_screen(self):
        """Keep the window inside the screen's available area (a size saved
        on a larger display, or the default, may not fit)."""
        scr = self.screen() or QtWidgets.QApplication.primaryScreen()
        if scr is None or self.isMaximized() or self.isFullScreen():
            return
        a = scr.availableGeometry()
        w, h = min(self.width(), a.width()), min(self.height(),
                                                   a.height() - 30)
        if (w, h) != (self.width(), self.height()):
            self.resize(w, h)
        g = self.frameGeometry()
        x = min(max(g.x(), a.x()), a.right() - g.width() + 1)
        y = min(max(g.y(), a.y()), a.bottom() - g.height() + 1)
        if (x, y) != (g.x(), g.y()):
            self.move(x, y)

    def save_layout(self):
        st = self.settings
        st.setValue("geometry", self.saveGeometry())
        for name, sp in self._splitters.items():
            st.setValue(f"splitter/v3/{name}/{len(self.p2d)}", sp.saveState())

    def reset_layout(self):
        for name in self._splitters:
            self.settings.remove(f"splitter/v3/{name}/{len(self.p2d)}")
        self.default_layout()
        self.status.showMessage("Layout reset")

    def closeEvent(self, ev):
        self.save_layout()
        super().closeEvent(ev)

    # ------------------------------------------------------------ menus
    def _build_menu(self):
        mb = self.menuBar()
        fm = mb.addMenu("&File")
        act = QtGui.QAction("Save verdicts", self)
        act.triggered.connect(self.S.save_verdicts)
        fm.addAction(act)
        fm.addSeparator()
        act = QtGui.QAction("Close window", self)
        # ⌘W on a Mac (Qt maps Ctrl to ⌘), Ctrl+W elsewhere
        act.setShortcuts([QtGui.QKeySequence("Ctrl+W"),
                          QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.
                                             Close)])
        act.triggered.connect(self.close)
        fm.addAction(act)
        act = QtGui.QAction("Quit", self)
        act.setShortcuts([QtGui.QKeySequence("Ctrl+Q"),
                          QtGui.QKeySequence(QtGui.QKeySequence.StandardKey.
                                             Quit)])
        act.setMenuRole(QtGui.QAction.MenuRole.QuitRole)
        act.triggered.connect(self.close)      # saves the layout first
        fm.addAction(act)
        view = mb.addMenu("&View")
        act = QtGui.QAction("Reset layout", self)
        act.setShortcut(QtGui.QKeySequence("Ctrl+Shift+R"))
        act.triggered.connect(self.reset_layout)
        view.addAction(act)
        act = QtGui.QAction("Save layout now", self)
        act.triggered.connect(self.save_layout)
        view.addAction(act)
        view.addSeparator()
        self.link_act = QtGui.QAction("Link image panels", self)
        self.link_act.setCheckable(True)
        self.link_act.setChecked(self.link_btn.isChecked())
        self.link_act.setShortcut(QtGui.QKeySequence("Ctrl+L"))
        self.link_act.toggled.connect(self.link_btn.setChecked)
        self.link_btn.toggled.connect(self.link_act.setChecked)
        view.addAction(self.link_act)
        act = QtGui.QAction("Reset image views", self)
        act.setShortcut(QtGui.QKeySequence("V"))
        act.triggered.connect(self.reset_image_views)
        view.addAction(act)
        view.addSeparator()
        self.seg_act = QtGui.QAction("Segmentation outline", self)
        self.seg_act.setCheckable(True)
        self.seg_act.setChecked(self.show_seg)
        self.seg_act.setShortcut(QtGui.QKeySequence("O"))
        self.seg_act.toggled.connect(self.set_show_seg)
        view.addAction(self.seg_act)
        sm = view.addMenu("RGB stretch")
        grp = QtGui.QActionGroup(self)
        for key, label in (("log", "Logarithmic (black = mode + 1σ, "
                                   "white = 10 % of the 99.9th percentile)"),
                           ("lupton", "Lupton asinh")):
            a = QtGui.QAction(label, self)
            a.setCheckable(True)
            a.setChecked(self.rgb_stretch == key)
            a.triggered.connect(lambda _=False, key=key:
                                self.set_rgb_stretch(key))
            grp.addAction(a)
            sm.addAction(a)
        view.addSeparator()
        pm = view.addMenu("Panels")
        self._panel_acts = {}
        for key, (_, label) in self._panels.items():
            a = QtGui.QAction(label, self)
            a.setCheckable(True)
            a.setChecked(key not in self._hidden)
            a.toggled.connect(lambda on, key=key: self.set_panel(key, on))
            pm.addAction(a)
            self._panel_acts[key] = a
        pm.addSeparator()
        a = QtGui.QAction("Show all panels", self)
        a.triggered.connect(lambda: [self.set_panel(k, True)
                                     for k in self._panels])
        pm.addAction(a)
        fmt = mb.addMenu("&Format")
        for text, keys, fn in (
                ("Larger font", ["Ctrl+=", "Ctrl++"],
                 lambda: self.step_font(+1)),
                ("Smaller font", ["Ctrl+-"], lambda: self.step_font(-1)),
                ("Reset font size", ["Ctrl+0"],
                 lambda: self.set_font_scale(DEFAULT_FONT_SCALE))):
            act = QtGui.QAction(text, self)
            act.setShortcuts([QtGui.QKeySequence(k) for k in keys])
            act.triggered.connect(fn)
            fmt.addAction(act)
        fmt.addSeparator()
        self.font_label = QtGui.QAction("", self)
        self.font_label.setEnabled(False)
        fmt.addAction(self.font_label)
        self._update_font_label()

    def _update_font_label(self):
        self.font_label.setText(f"Current size: {100 * self.fscale:.0f} %")

    def step_font(self, d):
        sc = list(FONT_SCALES)
        i = min(range(len(sc)), key=lambda j: abs(sc[j] - self.fscale))
        self.set_font_scale(sc[int(np.clip(i + d, 0, len(sc) - 1))])

    def set_font_scale(self, sc):
        """Apply a new font scale everywhere (widgets, table, plot axes and
        labels, the info card) and remember it."""
        self.fscale = float(sc)
        self.settings.setValue("font_scale", self.fscale)
        self.font = pick_font(10 * self.fscale)
        QtWidgets.QApplication.instance().setFont(self.font)
        self.setStyleSheet(stylesheet(self.T, self.font.family(),
                                      self.fscale))
        self.table.verticalHeader().setDefaultSectionSize(
            int(24 * self.fscale))
        for p, left, bottom, show_bottom in self._styled_plots:
            self._style_plot(p, left=left, bottom=bottom,
                             show_bottom=show_bottom, register=False)
        for p, *_ in self.p2d:
            p.getAxis("left").setWidth(int(self.AXW * self.fscale))
        self.p1.getAxis("left").setWidth(int(self.AXW * self.fscale))
        for lab in self._panel_labels:
            lab.setFixedWidth(int(self.LABW * self.fscale))
        for sl in self.sliders.values():
            sl.setFixedWidth(int(16 * self.fscale))
        self._update_font_label()
        self.table.resizeColumnsToContents()
        if hasattr(self, "k"):
            self._draw_info()
            self._draw_spectra()
        self.status.showMessage(f"Font size {100 * self.fscale:.0f} %")

    # ---------------------------------------------------------- subsets
    def set_subset(self, mode):
        S = self.S
        t = S.cat
        n = len(t)
        from romangrism import trace as tr
        star = tr.point_like(t)
        # confirmed line sources by candidate rank, then (flagged) the
        # sources whose candidates were all rejected
        line_k = [S.k_of[i] for i in S.rank if i in S.k_of]
        by_snr = sorted(line_k, key=lambda k: S.rank[int(S.ids[k])][0])
        if mode == "lines":
            order = by_snr
        elif mode == "unvetted lines":
            order = [k for k in by_snr if int(S.ids[k]) not in S.verdicts]
        elif mode == "lines + visible traces":
            tc = S.tracecheck
            have = set(by_snr)
            vis = sorted((S.k_of[i] for i in tc if i in S.k_of
                          and tc[i]["pred_all"] >= 10
                          and S.k_of[i] not in have),
                         key=lambda k: -tc[int(S.ids[k])]["score"])
            order = by_snr + vis
        elif mode == "visible traces":
            # sources whose continuum should show when all exposures are
            # combined, ranked by the trace signal actually measured
            # (capped at twice the prediction: see Session.tracecheck)
            tc = S.tracecheck
            order = sorted((S.k_of[i] for i in tc if i in S.k_of
                            and tc[i]["pred_all"] >= 10),
                           key=lambda k: -tc[int(S.ids[k])]["score"])
            if not tc:
                self.status.showMessage(
                    "No trace check found: run scripts/check_traces.py "
                    "-i <data> -o <outputs>")
        elif mode == "stars":
            order = list(np.where(star)[0][np.argsort(
                -np.asarray(t["flux_" + S.refband])[star])])
        elif mode == "galaxies":
            order = list(np.where(~star)[0][np.argsort(
                -np.asarray(t["flux_" + S.refband])[~star])])
        else:
            order = list(np.argsort(-np.asarray(t["flux_" + S.refband])))
        self.order = [int(k) for k in order] or list(range(n))
        self.order = self._apply_sort(self.order)
        self._fill_table()
        if hasattr(self, "cur"):
            self.goto(0)

    def _verdict_color(self, v):
        return QtGui.QColor(self.T.get(v, self.T["muted"]))

    # ------------------------------------------------------- sorting
    SORT_COLS = ("#", "ID", "flux", "z", "z_phot", "line", "S/N", "verdict",
                 "trace")

    def _sort_key(self, k, col):
        """(missing?, value) so that empty cells always sort last."""
        S = self.S
        t = S.cat
        ida = int(S.ids[k])
        zi = S.zinfo.get(ida)
        v = S.verdicts.get(ida, {})
        if col == 0:
            rk = S.rank.get(ida)
            return (0, rk[0]) if rk else (1, 0)
        col -= 1
        if col == 0:
            return (0, ida)
        if col == 1:
            f = float(t["flux_" + S.refband][k])
            return (0, f) if np.isfinite(f) else (1, 0.0)
        if col == 2:
            z = v.get("z_visual", zi["z"] if zi else None)
            return (0, float(z)) if z is not None else (1, 0.0)
        if col == 3:
            pzi = S.photoz_of(ida)
            return (0, pzi[0]) if pzi is not None else (1, 0.0)
        if col == 4:
            line = v.get("line_id", zi["line"] if zi else "")
            return (0, pretty(str(line))) if line else (1, "")
        if col == 5:
            if zi:
                return (0, zi["snr_primary"])
            rj = S.rejected.get(ida)
            return (0, rj["snr"]) if rj else (1, 0.0)
        if col == 7:
            tc = S.tracecheck.get(ida)
            return (0, tc["score"]) if tc else (1, 0.0)
        verdict = str(v.get("verdict", ""))
        rank = {"good": 0, "maybe": 1, "bad": 2}
        return (0, rank[verdict]) if verdict in rank else (1, 0)

    def _apply_sort(self, order):
        if self.sort_col is None:
            return order
        col, desc = self.sort_col, self.sort_desc
        have = [k for k in order if self._sort_key(k, col)[0] == 0]
        missing = [k for k in order if self._sort_key(k, col)[0] == 1]
        have.sort(key=lambda k: self._sort_key(k, col)[1], reverse=desc)
        return have + missing

    def sort_by_column(self, col):
        """Sort the source list by a column: ascending on the first click,
        descending on the next (and so on); the current source stays
        selected and navigation follows the new order."""
        if self.sort_col == col:
            self.sort_desc = not self.sort_desc
        else:
            self.sort_col, self.sort_desc = col, False
        cur_k = getattr(self, "k", None)
        self.order = self._apply_sort(self.order)
        self._fill_table()
        hh = self.table.horizontalHeader()
        hh.setSortIndicatorShown(True)
        hh.setSortIndicator(col, QtCore.Qt.SortOrder.DescendingOrder
                            if self.sort_desc
                            else QtCore.Qt.SortOrder.AscendingOrder)
        if cur_k is not None and cur_k in self.order:
            self.cur = self.order.index(cur_k)
            self.table.selectRow(self.cur)
            self.table.scrollToItem(self.table.item(self.cur, 0))
        name = self.table.horizontalHeaderItem(col).text()
        self.status.showMessage(f"Sorted by {name} "
                                f"({'descending' if self.sort_desc else 'ascending'})")

    def _row_items(self, r, k):
        S, T = self.S, self.T
        t = S.cat
        ida = int(S.ids[k])
        zi = S.zinfo.get(ida)
        v = S.verdicts.get(ida, {})
        z = v.get("z_visual", zi["z"] if zi else None)
        line = v.get("line_id", zi["line"] if zi else "")
        pzi = S.photoz_of(ida)
        # the photo-z changed the identification (the lines alone prefer
        # another line): marked with *, the alternative in the tooltip
        alt = (zi.get("line_lines_only") if zi and not v and
               zi.get("line_lines_only") not in (None, zi["line"]) else None)
        rk = S.rank.get(ida)
        rj = S.rejected.get(ida) if zi is None else None
        vals = [str(rk[0]) if rk else "",
                str(ida), f"{t['flux_' + S.refband][k]:.1f}",
                f"{float(z):.3f}" if z is not None else "",
                f"{pzi[0]:.2f}" if pzi is not None else "",
                (pretty(str(line)) + ("*" if alt else "")
                 + (" ?" if zi and zi.get("alt_sources") else ""))
                if line else (
                    "✗ " + _reject_label(rj) if rj else ""),
                f"{zi['snr_primary']:.0f}" if zi else (
                    f"{rj['snr']:.0f}" if rj else ""),
                str(v.get("verdict", ""))]
        odds = S.photoz_odds(ida, str(line), zi) if line else None
        for c, s in enumerate(vals):
            it = QtWidgets.QTableWidgetItem(s)
            if rj is not None and c in (0, 5, 6):
                it.setForeground(QtGui.QColor(T["muted"]))
                it.setToolTip(_reject_tip(rj))
            c -= 1                     # the columns after the rank
            if c in (-1, 1, 2, 3, 5):
                it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                    | QtCore.Qt.AlignmentFlag.AlignVCenter)
            if c == 3 and pzi is not None:
                tip = (f"photo-z {pzi[0]:.2f}, 68 % range "
                       f"{pzi[1]:.2f}–{pzi[2]:.2f}")
                if odds is not None and odds < 0.2:
                    it.setForeground(QtGui.QColor(T["accent2"]))
                    o = ("< 1:100" if odds < 0.01
                         else f"1:{1 / odds:.0f}")
                    tip += (f"\nphotometry disfavours {pretty(str(line))} "
                            f"(odds {o})")
                else:
                    it.setForeground(QtGui.QColor(T["muted"]))
                it.setToolTip(tip)
            if c == 4 and line:
                first = str(line).split("+")[0]
                it.setForeground(QtGui.QColor(LINE_FAMILY.get(first,
                                                              T["text"])))
                if alt:
                    it.setToolTip(
                        f"adopted with the photo-z; the lines alone prefer "
                        f"{pretty(str(alt))} at z = "
                        f"{zi.get('z_lines_only', float('nan')):.3f} (see the "
                        f"hypothesis menu)")
            if c == 6 and s:
                col = self._verdict_color(s)
                it.setForeground(col)
                f = it.font()
                f.setBold(True)
                it.setFont(f)
            self.table.setItem(r, c + 1, it)
        tc = S.tracecheck.get(ida)
        it = QtWidgets.QTableWidgetItem(f"{tc['meas_all']:.0f}" if tc
                                        else "")
        it.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                            | QtCore.Qt.AlignmentFlag.AlignVCenter)
        if tc and (tc["meas_all"] < 5 or tc["contaminated"]):
            it.setForeground(QtGui.QColor(T["muted"]))
        if tc and tc["contaminated"]:
            it.setText(it.text() + " c")
            it.setToolTip(f"measured {tc['meas_all']:.0f} but the source "
                          f"should give only {tc['pred_all']:.0f}: a "
                          "brighter neighbour's light lies on its trace")
        self.table.setItem(r, 8, it)

    def _fill_table(self):
        self.table.setRowCount(len(self.order))
        for r, k in enumerate(self.order):
            self._row_items(r, k)
        self.table.resizeColumnsToContents()
        self._update_marks()
        self._update_progress()

    def _draw_footprints(self):
        """Outline each grism exposure's detector on the detector overview
        (dashed; the primary roll in colour, other rolls grey): line
        sources can only come from where the grism data cover the direct
        image, and a line must pass in two exposures."""
        T = self.T
        corners = np.array([[0, 0], [4087, 0], [4087, 4087], [0, 4087],
                            [0, 0]], float)
        xs = {True: [], False: []}
        ys = {True: [], False: []}
        for e in range(self.S.n_exp):
            try:
                _, Mi = self.S.ref2gr(e)
            except Exception:                    # noqa: BLE001
                continue
            X = np.c_[corners, np.ones(len(corners))]
            xr, yr = X @ Mi[0], X @ Mi[1]
            prim = self.S.expgroup[e] == self.S.group
            xs[prim] += list(xr) + [np.nan]
            ys[prim] += list(yr) + [np.nan]
        for prim, col in ((False, T["muted"]), (True, T["accent2"])):
            if xs[prim]:
                c = QtGui.QColor(col)
                c.setAlpha(170)
                it = pg.PlotDataItem(xs[prim], ys[prim], connect="finite",
                                     pen=pg.mkPen(c, width=1, style=QtCore.Qt.
                                                  PenStyle.DashLine))
                self.ov.addItem(it)
        self.ov.setToolTip(f"{self.S.refband} coadd of the direct images; "
                           "circles: sources "
                           "with confirmed lines; dashed outlines: the grism "
                           "exposures' detectors (colour: this roll, grey: "
                           "other rolls). Lines need two exposures, so they "
                           "come from where the outlines overlap")

    def _update_marks(self):
        S, T = self.S, self.T
        xs, ys, brushes, pens = [], [], [], []
        for ida in S.zinfo:
            k = S.k_of[ida]
            xs.append(float(S.xr[k]))
            ys.append(float(S.yr[k]))
            v = S.verdicts.get(ida, {}).get("verdict")
            c = QtGui.QColor(T[v] if v else T["unvetted"])
            pens.append(pg.mkPen(c, width=1.5))
            fill = QtGui.QColor(c)
            fill.setAlpha(170 if v else 0)
            brushes.append(pg.mkBrush(fill))
        self.ov_marks.setData(xs, ys, pen=pens, brush=brushes)

    def _update_progress(self):
        S = self.S
        n = len(S.zinfo)
        done = sum(1 for i in S.zinfo if i in S.verdicts)
        self.prog.setMaximum(max(n, 1))
        self.prog.setValue(done)
        cnt = {v: sum(1 for i in S.zinfo if S.verdicts.get(i, {}).get(
            "verdict") == v) for v in ("good", "maybe", "bad")}
        T = self.T
        self.prog_lab.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.prog_lab.setText(
            f"vetted {done}/{n} &nbsp; "
            f"<span style='color:{T['good']}'>● {cnt['good']}</span> "
            f"<span style='color:{T['maybe']}'>● {cnt['maybe']}</span> "
            f"<span style='color:{T['bad']}'>● {cnt['bad']}</span> &nbsp;")

    # ------------------------------------------------------ navigation
    def goto(self, row):
        if not self.order:
            return
        row = int(np.clip(row, 0, len(self.order) - 1))
        self.cur = row
        self.k = self.order[row]
        self.table.selectRow(row)
        self.table.scrollToItem(self.table.item(row, 0))
        ida = int(self.S.ids[self.k])
        v = self.S.verdicts.get(ida)
        zi = self.S.zinfo.get(ida)
        self.hyp.blockSignals(True)
        self.hyp.clear()
        if zi:
            for h in zi["hypotheses"]:
                pz_ = (f", photo-z {h['lnp_phot']:+.1f}"
                       if self.S.photoz_prior else "")
                self.hyp.addItem(
                    f"{pretty(h['name'])}   z = {h['z']:.4f}   (posterior "
                    f"{h['posterior']:.1f} = lines {h['score']:.1f}, prior "
                    f"{h['prior']:.1f}{pz_})", (h["name"], h["z"]))
            if "+" in zi["line"]:
                self.hyp.insertItem(0, f"{pretty(zi['line'])}   z = "
                                    f"{zi['z']:.4f}   (line pair)",
                                    (zi["line"], zi["z"]))
            names = [self.hyp.itemData(i)[0] for i in range(self.hyp.count())]
            want = v["line_id"] if v else zi["line"]
            if want in names:
                self.hyp.setCurrentIndex(names.index(want))
        self.hyp.blockSignals(False)
        self.line_id = (v["line_id"] if v else (zi["line"] if zi else ""))
        z = float(v["z_visual"]) if v else (zi["z"] if zi else 0.0)
        self.comment.setText(str(v["comment"]) if v and str(v["comment"])
                             not in ("--", "None") else "")
        self.picked_obs = zi["lam_primary"] if zi else None
        self.zspin.blockSignals(True)
        self.zspin.setValue(z)
        self.zspin.blockSignals(False)
        self.z = z
        self._draw_all()

    def next(self):
        self.goto(self.cur + 1)

    def prev(self):
        self.goto(self.cur - 1)

    def _ov_click(self, ev):
        pos = self.ov.plotItem.vb.mapSceneToView(ev.scenePos())
        d = (self.S.xr - pos.x()) ** 2 + (self.S.yr - pos.y()) ** 2
        k = int(np.argmin(d))
        if k not in self.order:
            self.subset_box.setCurrentText("all")
        self.goto(self.order.index(k))

    # ---------------------------------------------------- z handling
    def _z_changed(self, z):
        self.z = float(z)
        self._draw_info()
        self._draw_spectra()

    def _hyp_chosen(self, i):
        name, z = self.hyp.itemData(i)
        self.line_id = name
        self.zspin.setValue(z)

    def _spec_click(self, ev):
        if not self.p1.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = self.p1.vb.mapSceneToView(ev.scenePos()).x()
        lam_obs = x * (1 + self.z) if self.rest else x
        self.picked_obs = float(lam_obs)
        self.status.showMessage(f"Picked {lam_obs:.0f} Å (observed) — press "
                                "h Hα · o [OIII] · 2 [OII] · l Lyα · e Hβ · "
                                "s [SIII] to identify")
        self._draw_spectra()

    def _line_key(self, key):
        if self.picked_obs is None:
            return
        name = KEY_LINES[key]
        z = self.picked_obs / self.zg.REST[name] - 1
        if z < 0:
            self.status.showMessage(f"{pretty(name)} would give z < 0")
            return
        self.line_id = name
        self.zspin.setValue(z)
        self.status.showMessage(f"{self.picked_obs:.0f} Å = {pretty(name)}  "
                                f"→  z = {z:.4f}")

    def _toggle_rest(self, on):
        self.rest = bool(on)
        self.rest_btn.setText("Rest frame" if on else "Observed")
        self._draw_spectra()
        self._reset_view()

    def _set_smooth(self, n):
        self.smooth = n
        self._draw_spectra()

    def _toggle_smooth2d(self):
        self.smooth2d = not self.smooth2d
        self._draw_2d()

    def set_verdict(self, verdict):
        k = self.k
        ida = int(self.S.ids[k])
        self.S.verdicts[ida] = dict(
            id=ida, group=self.S.group, ra=float(self.S.cat["ra"][k]),
            dec=float(self.S.cat["dec"][k]), x_ref=float(self.S.xr[k]),
            y_ref=float(self.S.yr[k]), n_exp=sum(
                self.S.row(e, ida) is not None
                for e in range(self.S.n_exp)), z_visual=float(self.z),
            line_id=str(self.line_id), verdict=verdict,
            comment=self.comment.text(),
            time=datetime.datetime.now().isoformat(timespec="seconds"),
            calib_version=self.S.calver)
        self.S.save_verdicts()
        self._row_items(self.cur, k)
        self._update_marks()
        self._update_progress()
        self.status.showMessage(f"Saved “{verdict}” for ID {ida} "
                                f"(z = {self.z:.4f}, {pretty(self.line_id)})")
        self.next()

    # --------------------------------------------------------- drawing
    def _robust_yrange(self):
        """y-range from the trace interior (avoids edge spikes)."""
        e, k = self.S.first_row(self.S.ids[self.k])
        if e is None:
            return -1, 1
        A = self.S.spec[e]
        w = A["WAVE"][k].astype(float)
        fl = A["FLAM"][k].astype(float) * 1e19
        if self.smooth > 1:
            kern = np.ones(self.smooth) / self.smooth
            fl = np.convolve(np.nan_to_num(fl), kern, "same")
        inner = np.isfinite(w) & (w > 10250) & (w < 19050)
        return _robust_range(fl[inner])

    LINE_HALF_SPAN = 1500.0     # Å (observed) either side of the line

    def _line_centre(self):
        """Observed wavelength of the line the source list identifies the
        source by (for a source whose candidates were all rejected, its
        best candidate), or None."""
        ida = int(self.S.ids[self.k])
        zi = self.S.zinfo.get(ida)
        if zi and np.isfinite(zi.get("lam_primary", np.nan)):
            return float(zi["lam_primary"])
        rj = getattr(self.S, "rejected", {}).get(ida)
        if rj and np.isfinite(rj.get("wave", np.nan)):
            return float(rj["wave"])
        return None

    def _reset_view(self, whole=False):
        """Default view of the spectra: centred on the source's identifying
        line, +-LINE_HALF_SPAN Å (observed); for a source without a line,
        or with `whole` (key w), the wavelength range the 2D images cover
        (else the whole bandpass). The stacks are scrolled into view."""
        f = 1.0 / (1 + self.z) if self.rest else 1.0
        ext = getattr(self, "_x_extent", None)
        lo, hi = ext if ext else (9950.0, 19350.0)
        lam = None if whole else self._line_centre()
        if lam is not None:
            lo, hi = lam - self.LINE_HALF_SPAN, lam + self.LINE_HALF_SPAN
            pad = 0.0
        else:
            pad = 0.01 * (hi - lo)
        self.p1.setXRange((lo - pad) * f, (hi + pad) * f, padding=0)
        if hasattr(self, "p2d_scroll"):
            self.p2d_scroll.verticalScrollBar().setValue(0)
        self._yrange_base = self._robust_yrange()
        if self._yrange_base is not None:
            self._apply_y_stretch()

    # ------------------------------------------------ hiding panels
    def set_panel(self, key, on):
        """Show or hide one of the inspector's panels (remembered)."""
        (self._hidden.discard if on else self._hidden.add)(key)
        self.settings.setValue("panels/hidden", ",".join(sorted(
            self._hidden)))
        self._apply_panel(key)
        act = getattr(self, "_panel_acts", {}).get(key)
        if act is not None and act.isChecked() != bool(on):
            act.blockSignals(True)
            act.setChecked(bool(on))
            act.blockSignals(False)

    def _apply_panel(self, key):
        w = self._panels[key][0]
        if w in [x[0] for x in self._popped]:
            return                   # shown in a tab of its own just now
        w.setVisible(key not in self._hidden)
        # a row with every panel hidden takes no room
        self.top_split.setVisible(any(
            k not in self._hidden
            for k in ("overview", "direct", "grism_exposure", "source")))

    # ------------------------------------------- Images / Spectra tabs
    POPOUT = {"Images": ("overview", "direct"), "Spectra": ("spectra",)}

    def _popout_header(self, name):
        """Source and navigation bar of the Images / Spectra tabs."""
        row = QtWidgets.QHBoxLayout()
        lab = QtWidgets.QLabel()
        lab.setObjectName("subtitle")
        lab.setTextFormat(QtCore.Qt.TextFormat.RichText)
        row.addWidget(lab, 1)
        for text, fn in (("‹ Prev", self.prev), ("Next ›", self.next)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        self._popout_labels = getattr(self, "_popout_labels", []) + [lab]
        return row

    def _update_popout_labels(self):
        if not hasattr(self, "k"):
            return
        sid = int(self.S.ids[self.k])
        zi = self.S.zinfo.get(sid)
        txt = (f"<b>ID {sid}</b> &nbsp;·&nbsp; {self.cur + 1} of "
               f"{len(self.order)} &nbsp;·&nbsp; z = {self.z:.4f}"
               + (f" &nbsp;·&nbsp; {pretty(zi['line'])}" if zi else "")
               + " &nbsp;·&nbsp; ←/→ next source, g/m/b verdict")
        for lab in getattr(self, "_popout_labels", []):
            lab.setText(txt)

    def _pop_out(self, idx):
        """Move the panels of the Images or Spectra tab into it."""
        name, holder = self._popout_tabs[idx]
        lay = holder.layout()
        if lay.count() == 0:
            lay.addLayout(self._popout_header(name))
            sp = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
            sp.setChildrenCollapsible(False)
            sp.setHandleWidth(7)
            lay.addWidget(sp, 1)
            holder._split = sp
        sp = holder._split
        states = {}
        # where each panel sits, recorded before any is moved
        for key in self.POPOUT[name]:
            w = self._panels[key][0]
            home = w.parentWidget()
            if not isinstance(home, QtWidgets.QSplitter):
                continue
            if home not in states:
                states[home] = home.saveState()
            self._popped.append((w, home, home.indexOf(w), states[home]))
        for w, *_ in self._popped:
            sp.addWidget(w)
            w.setVisible(True)
        if name == "Images" and len(self._popped) == 2:
            W = max(sp.width(), 900)
            sp.setSizes([int(0.42 * W), int(0.58 * W)])
        self._update_popout_labels()
        QtCore.QTimer.singleShot(0, self.reset_image_views)

    def _restore_popped(self):
        """Put the panels of the Images / Spectra tab back in the
        inspector, where they were."""
        if not self._popped:
            return
        for w, home, i, _ in sorted(self._popped, key=lambda x: x[2]):
            home.insertWidget(i, w)
        for home in {x[1] for x in self._popped}:
            home.restoreState(next(x[3] for x in self._popped
                                   if x[1] is home))
        keys = {id(v[0]): k for k, v in self._panels.items()}
        popped, self._popped = self._popped, []
        for w, *_ in popped:
            self._apply_panel(keys[id(w)])

    def _draw_all(self):
        self._update_popout_labels()
        self._draw_info()
        self._draw_direct()
        self._draw_band_strip()
        self._draw_2d()
        self._draw_grism()
        self._draw_spectra()
        self._reset_view()
        self.reset_image_views()
        if hasattr(self, "fm_view"):
            self._fm_mark()
        if hasattr(self, "roll_views"):
            self._rolls_draw()

    def _draw_info(self):
        S, k, T = self.S, self.k, self.T
        t = S.cat
        ida = int(S.ids[k])
        zi = S.zinfo.get(ida)
        v = S.verdicts.get(ida)

        def fx(b):
            val = t["flux_" + b][k]
            return f"{val:.2f}" if np.isfinite(val) else "–"
        mut = T["muted"]
        rows = [
            f"<span style='font-size:{self.fs(14):.1f}pt; font-weight:600'>"
            f"ID {ida}</span>"
            f" <span style='color:{mut}'>&nbsp;{self.cur + 1} / "
            f"{len(self.order)}</span>"]
        chips = []
        if zi:
            col = LINE_FAMILY.get(self.line_id.split("+")[0], T["accent"])
            chips.append(badge(f"{pretty(self.line_id)}  z = {self.z:.4f}",
                               col, "#111"))
            chips.append(badge("line pair" if zi["method"] == "line pair"
                               else "single line", T["border"], T["text"]))
            if zi["ambiguous"] and not v:
                chips.append(badge("AMBIGUOUS", T["accent2"], "#111"))
        rk = S.rank.get(ida)
        if rk:
            chips.append(badge(f"#{rk[0]}", T["border"], T["text"]))
        if zi and zi.get("alt_sources"):
            chips.append(badge("SOURCE AMBIGUOUS", T["accent2"], "#111"))
        afl = getattr(S, "artefact", {}).get(ida)
        if afl:
            chips.append(badge("SPURIOUS: " + ("STREAK" if afl == "streak"
                                               else "STAR HALO"),
                               T["bad"], "#111"))
        rj = S.rejected.get(ida) if not zi else None
        if rj:
            chips.append(badge("REJECTED: " + _reject_label(rj).upper(),
                               T["bad"], "#111"))
        if v:
            chips.append(badge(f"{v['verdict'].upper()}", T[v["verdict"]]))
        conc = float(t["concentration"][k])
        from romangrism import trace as tr
        if tr.point_like(t)[k]:
            chips.append(badge("point source", T["border"], T["text"]))
        if chips:
            rows.append(" ".join(chips))
        # issue #11: say where the displayed redshift comes from
        if zi or v:
            if v:
                how = (f"your visual redshift ({v['verdict']}); pipeline: "
                       f"{pretty(zi['line'])} z {zi['z']:.4f}" if zi else
                       "your visual redshift")
            elif abs(self.z - zi["z"]) > 1e-4 or self.line_id != zi["line"]:
                how = "your current choice (not saved yet)"
            else:
                how = zi.get("basis", zi["method"])
                if zi.get("line_lines_only") and \
                        zi["line_lines_only"] != zi["line"]:
                    how += (f"; lines alone prefer "
                            f"{pretty(zi['line_lines_only'])}")
            rows.append(f"<span style='color:{mut}'>z shown:</span> "
                        f"<span style='color:{T['text']}'>{how}</span>")
            self.info.setToolTip(
                "<pre>" + (zi.get("basis_detail", "") if zi else "")
                + "</pre>")
        if rj:
            rows.append(f"<span style='color:{mut}'>"
                        + _reject_tip(rj).replace(" — ", "<br>") + "</span>")
        tcr = getattr(S, "tracecheck", {}).get(ida)
        if tcr:
            if tcr["pred"] < 3:
                msg = "too faint for a visible trace in one exposure"
            elif tcr["pred"] < 10:
                msg = "marginal in one exposure"
            elif tcr["meas"] > 5 and abs(tcr["off"]) < 2:
                msg = "trace found where predicted"
            else:
                msg = "trace NOT where predicted (blended, or check)"
            off_ = (f", offset {tcr['off']:+.1f} px"
                    if np.isfinite(tcr["off"]) and tcr["pred"] >= 10 else "")
            rows.append(f"<span style='color:{mut}'>continuum trace, best "
                        f"exposure: predicted S/N {tcr['pred']:.0f}, "
                        f"measured {tcr['meas']:.0f}{off_} — {msg}; all "
                        f"{tcr['n']} exposures: predicted "
                        f"{tcr['pred_all']:.0f}, measured "
                        f"{tcr['meas_all']:.0f}"
                        + (" (mostly a neighbour's light)"
                           if tcr["contaminated"] else "") + "</span>")
        if zi and zi.get("alt_sources"):
            rows.append(f"<span style='color:{mut}'>the line lies where this "
                        "source's trace overlaps those of "
                        + ", ".join(str(v) for v in zi["alt_sources"][:6])
                        + " (within 1 px): with one roll it may belong to "
                        "one of them</span>")
        if zi and zi.get("in_parent"):
            rows.append(f"<span style='color:{mut}'>part of source "
                        f"{zi['in_parent']} (deblended piece; the line is on "
                        "this piece's own trace)</span>")
        pzi = S.photoz_of(ida)
        if pzi is not None:
            zp, z16, z84, zgrid, pz = pzi
            txt = (f"<span style='color:{mut}'>photo-z</span> {zp:.2f} "
                   f"<span style='color:{mut}'>[{z16:.2f}–{z84:.2f}]</span>")
            if zi and zi.get("hypotheses"):
                from romangrism.photoz import p_at
                hz = [(h["name"], h["z"]) for h in zi["hypotheses"]]
                ph = p_at(zgrid, pz, [z for _, z in hz])
                j = int(np.argmax(ph))
                txt += (f" <span style='color:{mut}'>· favours</span> "
                        f"{pretty(hz[j][0])} "
                        f"<span style='color:{mut}'>(z {hz[j][1]:.2f})"
                        f"</span>")
            rows.append(txt)
        self._draw_pz(pzi, zi)
        rows.append(
            f"<span style='color:{mut}'>RA, Dec</span> {t['ra'][k]:.6f}, "
            f"{t['dec'][k]:.6f} &nbsp; <span style='color:{mut}'>x, y</span> "
            f"{S.xr[k]:.1f}, {S.yr[k]:.1f}")
        rows.append(
            f"<span style='color:{mut}'>{' · '.join(S.bands)} [DN/s]</span> "
            + " · ".join(fx(b) for b in S.bands))
        rows.append(
            f"<span style='color:{mut}'>contam ratio</span> "
            f"{t['contam_ratio'][k]:.2f} &nbsp; <span style='color:{mut}'>"
            f"on detector</span> {t['frac_on_detector'][k]:.2f} &nbsp; "
            f"<span style='color:{mut}'>model scale</span> "
            f"{t['fm_scale'][k]:.2f} &nbsp; <span style='color:{mut}'>"
            f"concentration</span> {conc:.2f}")
        og = S.origin_group(k)
        if og != S.group:
            acc2 = T["accent2"]
            rows.append(f"<span style='color:{acc2}'>seen only in "
                        f"{og}</span> <span style='color:{mut}'>(not in the "
                        f"{S.group} catalog: direct images from {S.group} "
                        "may not cover it)</span>")
        if S.lines is not None:
            L = S.lines[S.lines["id"] == ida]
            if len(L) and "status" in L.colnames:
                # field mode: cross-roll evidence of every line
                stc = {"multi-roll": T["good"], "confirmed": T["good"],
                       "rescued": T["maybe"], "conflict": T["bad"],
                       "single-roll": mut}
                rows.append(f"<span style='color:{mut}'>lines (rolls)"
                            "</span> " + " · ".join(
                                f"{r['wave']:.0f} Å <span style='color:"
                                f"{mut}'>S/N {r[_snr_col(L)]:.0f}</span> "
                                f"<span style='color:"
                                f"{stc.get(str(r['status']), mut)}'>"
                                f"{r['status']}</span>" for r in L))
            elif len(L):
                nexp = int(L["n_exp"][0]) if "n_exp" in L.colnames else 2
                rows.append(f"<span style='color:{mut}'>lines (found in "
                            f"{nexp} exposure{'s' if nexp > 1 else ''})"
                            "</span> " + " · ".join(
                                f"{w:.0f} Å <span style='color:{mut}'>S/N "
                                f"{s:.0f}</span>" for w, s in
                                zip(L["wave"], L[_snr_col(L)])))
        if v and str(v.get("comment", "")) not in ("", "--", "None"):
            rows.append(f"<span style='color:{mut}'>comment</span> "
                        f"{v['comment']}")
        self.info.setText("<br>".join(rows))

    def _draw_pz(self, pzi, zi):
        """The photo-z p(z) panel in the source card."""
        pzp = self.pzw.getPlotItem()
        for m in self.pz_marks:
            pzp.removeItem(m)
        self.pz_marks = []
        if pzi is None:
            self.pz_curve.setData([], [])
            self.pz_now.setValue(self.z)
            return
        zgrid, pz = pzi[3], pzi[4]
        self.pz_curve.setData(zgrid, pz / max(pz.max(), 1e-30))
        for h in (zi or {}).get("hypotheses", []):
            if h["z"] < 6:
                ln = pg.InfiniteLine(pos=h["z"], angle=90, pen=pg.mkPen(
                    LINE_FAMILY.get(h["name"], self.T["muted"]), width=2))
                pzp.addItem(ln)
                self.pz_marks.append(ln)
        self.pz_now.setValue(self.z)
        pzp.setYRange(0, 1.05, padding=0)

    def _dc_home(self):
        """Direct-image view for the selected source: centred on it, sized
        to its footprint (at least 40 px, at most 400 px across)."""
        t, k = self.S.cat, self.k
        x, y = float(self.S.xr[k]), float(self.S.yr[k])
        try:
            w = max(float(t["bbox_xmax"][k] - t["bbox_xmin"][k]),
                    float(t["bbox_ymax"][k] - t["bbox_ymin"][k])) + 1
        except KeyError:
            w = 10.0
        h = float(np.clip(1.5 * w + 8, 20, 200))
        return (x - h, x + h), (y - h, y + h)

    def _draw_direct(self):
        T = self.T
        t = self.S.cat
        k = self.k
        x, y = float(self.S.xr[k]), float(self.S.yr[k])
        ny, nx = self.S.direct.shape
        # stretch from the neighbourhood of the source
        h = 60
        ix, iy = int(round(x)), int(round(y))
        y0, y1 = int(np.clip(iy - h, 0, ny)), int(np.clip(iy + h + 1, 0, ny))
        x0, x1 = int(np.clip(ix - h, 0, nx)), int(np.clip(ix + h + 1, 0, nx))
        band = getattr(self, "_dc_band", self.S.refband)
        disp = getattr(self, "_disp_cache", {}).get(band, self.S.direct_disp)
        if band != "RGB":                  # RGB: fixed stretch
            vals = disp[y0:y1, x0:x1]
            if not np.isfinite(vals).any():
                vals = disp[::16, ::16]
            self._register_levels("dc", self.dc_img, vals, 8)
        # segmentation outline of the selected source
        if y1 > y0 and x1 > x0 and self.show_seg:
            seg = self.S.segm[y0:y1, x0:x1] == int(t["id"][k])
            from scipy.ndimage import binary_erosion
            edge = seg & ~binary_erosion(seg)
            rgba = np.zeros(edge.shape + (4,), np.uint8)
            c = QtGui.QColor(T["accent"])
            rgba[edge] = (c.red(), c.green(), c.blue(), 255)
            self.dc_seg.setImage(rgba)
            self.dc_seg.setRect(QtCore.QRectF(x0 - 0.5, y0 - 0.5, x1 - x0,
                                              y1 - y0))
        else:
            self.dc_seg.clear()
        self.dc_mark.setData([x], [y])
        self.ov_sel.setData([x], [y])

    def showEvent(self, ev):
        """The first time the window is shown: draw what needs the forward
        models only now, so that the window appears at once and their
        progress can be seen."""
        super().showEvent(ev)
        if not self._ready:
            self._ready = True
            QtCore.QTimer.singleShot(0, self._start)

    def _start(self):
        if hasattr(self, "k"):
            self._draw_2d()
            self._draw_grism()

    @staticmethod
    def _mmss(sec):
        sec = int(round(max(sec, 0)))
        return f"{sec // 60}:{sec % 60:02d}"

    def _ensure_models(self, exps):
        """Build the forward models of the exposures that do not have one
        yet, showing which one is being built, the time elapsed and an
        estimate of the time left (from the models built so far in this
        session). Returns False if nothing may be built yet."""
        if not self._ready:
            return False
        need = [e for e in dict.fromkeys(exps) if self.S._fm[e] is None]
        if not need:
            return True
        app = QtWidgets.QApplication
        self.busy_bar.setRange(0, len(need))
        self.busy_bar.setValue(0)
        self.busy_lab.show()
        self.busy_bar.show()
        app.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
        t0 = time.time()
        try:
            for i, e in enumerate(need):
                left = len(need) - i
                per = (float(np.median(self._fm_secs)) if self._fm_secs
                       else None)
                eta = (f"about {self._mmss(per * left)} left" if per
                       else "estimating the time left…")
                msg = (f"Building forward models (first time only): "
                       f"{i + 1} of {len(need)} · {self.S.names[e]} · "
                       f"{self._mmss(time.time() - t0)} elapsed · {eta}")
                self.busy_lab.setText(msg)
                self.status.showMessage("Working…  the window does not "
                                        "respond while a model is built")
                print("\r" + msg + "   ", end="", flush=True)
                app.processEvents()
                t1 = time.time()
                self.S.model(e)
                self._fm_secs.append(time.time() - t1)
                self.busy_bar.setValue(i + 1)
                app.processEvents()
        finally:
            app.restoreOverrideCursor()
            self.busy_lab.hide()
            self.busy_bar.hide()
            self.status.showMessage(self.HELP)
            print(f"\rforward models: {len(need)} built in "
                  f"{self._mmss(time.time() - t0)}" + " " * 90, flush=True)
        return True

    def _cut_for(self, e):
        k = self.S.row(e, int(self.S.ids[self.k]))
        if k is None or not self._ensure_models([e]):
            return None, None
        return self.S.cutout(e, k), k

    def _draw_2d(self):
        self._cuts = {}
        from scipy.ndimage import gaussian_filter

        from romangrism.extract import extraction_window
        win_on = self.win_btn.isChecked()
        # only the exposures that hold this source (with several rolls a
        # source may fall outside some exposures, or exist in one roll)
        sid = int(self.S.ids[self.k])
        on = [self.S.row(e, sid) is not None for _, _, e, _, _ in self.p2d]
        for row, vis in zip(self.p2d_rows, on):
            row.setVisible(vis)
        nv = int(sum(on))
        if nv:
            self.p2d_split.setMinimumHeight(
                nv * int((self.P2D_MIN_H + 4) * self.fscale)
                + len(self.p2d_stack)
                * int((1.6 * self.P2D_MIN_H + 4) * self.fscale))
        ne = len({e for (_, _, e, _, _), v in zip(self.p2d, on) if v})
        self.p2d_note.setText(
            f"{ne} of {self.S.n_exp} exposure(s) hold this source · "
            f"{nv} panels" + (" · scroll for more" if nv > 6 else "")
            if ne < self.S.n_exp else
            (f"{ne} exposure(s) × {len(self.p2d_kinds)} = {nv} panels · "
             "scroll for more" if nv > 6 else ""))
        self._ensure_models(
            [e for e in range(self.S.n_exp)
             if self.S.row(e, sid) is not None
             and (any(e == q[2] for q in self.p2d)
                  or any(e in st["exps"] for st in self.p2d_stack))])
        for p, im, e, j, lines in self.p2d:
            if e not in self._cuts:
                self._cuts[e] = self._cut_for(e)
            c, k = self._cuts[e]
            key = f"p2d_{e}_{j}"
            if c is None:
                im.clear()
                for ln in lines:
                    ln.property_ok = False
                    ln.setVisible(False)
                continue
            if j == 3:
                # issue #10: the data as observed (no background or
                # contamination subtraction), asinh stretch about the
                # cutout's own sky level and noise
                raw = np.asarray(c["raw"], float)
                fin = np.isfinite(raw)
                med = np.nanmedian(raw[fin]) if fin.any() else 0.0
                sig = 1.4826 * np.nanmedian(np.abs(raw[fin] - med)) \
                    if fin.any() else 1.0
                sig = sig if sig > 0 else 1.0
                arr = np.arcsinh((np.where(fin, raw, med) - med)
                                 / (2.0 * sig)).T
                if self.smooth2d:
                    arr = gaussian_filter(arr, 0.8)
                im.setImage(arr, autoLevels=False)
                self._register_levels(key, im, arr[fin.T], 1)
            else:
                arr = {0: c["sci"] + c["others"], 1: c["others"],
                       2: c["sci"]}[j]
                arr = np.where(c["good"], arr, 0.0).T    # (cols, rows)
                clean = np.where(c["good"], c["sci"], 0.0)
                if self.smooth2d:
                    arr = gaussian_filter(arr, 0.8)
                    clean = gaussian_filter(clean, 0.8)
                im.setImage(arr, autoLevels=False)
                if j == 1:
                    self._register_levels(key, im, arr[arr > 0], 0,
                                          abs_lo=0.0)
                else:
                    self._register_levels(key, im, clean[c["good"]], 2)
            # issue #8: the extraction window
            lo, hi = extraction_window(c)
            for ln, v in zip(lines, (lo, hi)):
                ln.setValue(v)
                ln.property_ok = True
                ln.setVisible(win_on)
        self._draw_stacks()
        self._place_2d()

    def _draw_stacks(self):
        """Inverse-variance stacks of the clean cutouts, per roll angle."""
        from scipy.ndimage import gaussian_filter
        for st in self.p2d_stack:
            cuts = []
            for e in st["exps"]:
                if e not in self._cuts:
                    self._cuts[e] = self._cut_for(e)
                c, k = self._cuts[e]
                if c is None:
                    continue
                w = self.S.spec[e]["WAVE"][k].astype(float)
                if np.isfinite(w).sum() > 2:
                    cuts.append((e, c, w))
            row = self.p2d_stack_rows[self.p2d_stack.index(st)]
            row.setVisible(len(cuts) >= 2)
            st["ref"] = None
            if len(cuts) < 2:
                st["im"].clear()
                continue
            e0, c0, w0 = cuts[0]
            half = min(c["half"] for _, c, _ in cuts)
            nr = c0["sci"].shape[0]
            num = np.zeros((nr, 2 * half + 1))
            den = np.zeros_like(num)
            ok0 = np.isfinite(w0)
            for e, c, w in cuts:
                h = c["half"]
                sl = slice(h - half, h + half + 1)
                wt = np.where(c["good"][:, sl] & (c["var"][:, sl] > 0),
                              1.0 / np.where(c["var"][:, sl] > 0,
                                             c["var"][:, sl], 1.0), 0.0)
                sw = np.where(wt > 0, c["sci"][:, sl], 0.0) * wt
                # this exposure's rows at the reference rows' wavelengths
                ok = np.isfinite(w)
                o = np.argsort(w[ok])
                pos = np.interp(w0[ok0], w[ok][o],
                                np.where(ok)[0][o].astype(float),
                                left=np.nan, right=np.nan)
                good = np.isfinite(pos)
                i0 = np.clip(np.floor(pos[good]).astype(int), 0,
                             sw.shape[0] - 2)
                f = (pos[good] - i0)[:, None]
                rows0 = np.where(ok0)[0][good]
                num[rows0] += (1 - f) * sw[i0] + f * sw[i0 + 1]
                den[rows0] += (1 - f) * wt[i0] + f * wt[i0 + 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                img = np.where(den > 0, num / den, 0.0)
            # only the rows with data (no blank ends)
            cov = np.where(den.sum(1) > 0)[0]
            r0, r1 = (int(cov[0]), int(cov[-1]) + 1) if len(cov) else (0, 0)
            img, den = img[r0:r1], den[r0:r1]
            if not len(img):
                st["im"].clear()
                continue
            arr = img.T
            if self.smooth2d:
                arr = gaussian_filter(arr, 0.8)
            st["im"].setImage(arr, autoLevels=False)
            self._register_levels(st["key"], st["im"], img[den > 0], 2)
            st["ref"] = (e0, self._cuts[e0][1], half, r0)
            if st["lab"] is not None:
                st["lab"].setText(f"stack ×{len(cuts)}\n{st['roll']:.1f}°")

    def _place_2d(self):
        """Map each 2D image's row axis onto the current wavelength axis."""
        # the wavelength range the 2D images cover (observed frame), for
        # the default x-range of the spectra
        ext = []
        for st in getattr(self, "p2d_stack", []):
            if st["ref"] is None or st["im"].image is None:
                continue
            e, k, half, r0 = st["ref"]
            w = self.S.spec[e]["WAVE"][k].astype(float)
            ok = np.isfinite(w)
            i0, i1 = np.where(ok)[0][[0, -1]]
            dl = (w[i1] - w[i0]) / (i1 - i0)
            l0 = w[i0] - i0 * dl + r0 * dl
            f = 1.0 / (1 + self.z) if self.rest else 1.0
            nr = st["im"].image.shape[1]
            st["im"].setRect(QtCore.QRectF(
                (l0 - 0.5 * dl) * f, -half - 0.5, nr * dl * f,
                2 * half + 1))
            st["p"].setYRange(-half - 0.5, half + 0.5, padding=0)
            ext.append((l0 - 0.5 * dl, l0 + (nr - 0.5) * dl))
        for p, im, e, j, _ in self.p2d:
            c, k = self._cuts.get(e, (None, None))
            if c is None or im.image is None:
                continue
            w = self.S.spec[e]["WAVE"][k].astype(float)
            ok = np.isfinite(w)
            if ok.sum() < 2:
                continue
            i0, i1 = np.where(ok)[0][[0, -1]]
            dl = (w[i1] - w[i0]) / (i1 - i0)
            l0 = w[i0] - i0 * dl
            f = 1.0 / (1 + self.z) if self.rest else 1.0
            nr = im.image.shape[1]
            half = c["half"]
            im.setRect(QtCore.QRectF((l0 - 0.5 * dl) * f, -half - 0.5,
                                     nr * dl * f, 2 * half + 1))
            p.setYRange(-half - 0.5, half + 0.5, padding=0)
            # the part of this cutout with data
            gd = np.where(np.asarray(c["good"]).any(1)
                          & np.isfinite(w))[0]
            if len(gd):
                ext.append((l0 + (gd[0] - 0.5) * dl,
                            l0 + (gd[-1] + 0.5) * dl))
        self._x_extent = ((min(a for a, _ in ext), max(b for _, b in ext))
                          if ext else None)

    def _draw_spectra(self):
        from romangrism import zguess as zg
        S, k, T = self.S, self.k, self.T
        p = self.p1
        p.clear()
        self._labels = []
        f = 1.0 / (1 + self.z) if self.rest else 1.0
        lab = {"color": T["muted"], "font-size": f"{self.fs(9):.1f}pt",
               "font-family": self.font.family()}
        p.setLabel("bottom", "rest wavelength [Å]" if self.rest
                   else "observed wavelength [Å]", **lab)
        if hasattr(self, "_cuts"):
            self._place_2d()
        p.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen(T["zero"],
                                                           width=1)))
        # line markers at rest wavelengths
        for name in zg.DISPLAY_LINES:
            lr = zg.REST[name]
            lobs = lr * (1 + self.z)
            if not (9900.0 < lobs < 19400.0) or self.z <= 0:
                continue
            col = QtGui.QColor(LINE_FAMILY.get(name, T["muted"]))
            pen = pg.mkPen(col, width=1.2, style=QtCore.Qt.PenStyle.DashLine)
            col_l = QtGui.QColor(col)
            col_l.setAlpha(120)
            pen.setColor(col_l)
            xpos = lr if self.rest else lobs
            p.addItem(pg.InfiniteLine(xpos, angle=90, pen=pen))
            if name in NO_LABEL:
                continue
            ti = pg.TextItem(pretty(name), color=col, anchor=(1.0, 1.0),
                             angle=90, fill=pg.mkBrush(*T["label_fill"]))
            ti.setFont(pick_font(self.fs(8), QtGui.QFont.Weight.DemiBold))
            p.addItem(ti, ignoreBounds=True)
            self._labels.append((ti, xpos))
        sid = int(S.ids[k])
        ks = [(e, S.row(e, sid)) for e in range(S.n_exp)]
        # inverse-variance stack of all exposures (bold), and the 1-sigma
        # noise of what is shown as the reference spectrum, in red
        # (issue #12)
        from romangrism.combine import stack_spectra
        have = [(e, kk) for e, kk in ks if kk is not None and e < len(S.spec)]
        stk = (stack_spectra([(S.spec[e]["WAVE"][kk], S.spec[e]["FLAM"][kk],
                               S.spec[e]["FLAM_ERR"][kk]) for e, kk in have])
               if len(have) > 1 else None)
        for e, kk in ks:
            if kk is None or e >= len(S.spec):
                continue
            A = S.spec[e]
            w = A["WAVE"][kk].astype(float)
            fl = A["FLAM"][kk].astype(float) * 1e19
            er = A["FLAM_ERR"][kk].astype(float) * 1e19
            mo = A["FLAM_MODEL"][kk].astype(float) * 1e19
            with np.errstate(all="ignore"):
                R = A["COUNTS"][kk] / np.where(A["FLAM"][kk] != 0,
                                               A["FLAM"][kk], np.nan)
                co = A["CONTAM"][kk] / R * 1e19
            if self.smooth > 1:
                kern = np.ones(self.smooth) / self.smooth
                fl = np.convolve(np.nan_to_num(fl), kern, "same")
                er = er / np.sqrt(self.smooth)
            ok = np.isfinite(w) & np.isfinite(fl)
            x = w[ok] * f
            if e == 0:
                if stk is None:
                    oke = ok & np.isfinite(er)
                    p.plot(w[oke] * f, er[oke], pen=pg.mkPen(
                        T["noise"], width=1.2), name="1σ noise")
                okc = ok & np.isfinite(co)
                p.plot(w[okc] * f, co[okc], pen=pg.mkPen(T["contam"],
                                                        width=1.2),
                       name="contamination (subtracted)")
                okm = ok & np.isfinite(mo)
                p.plot(w[okm] * f, mo[okm], pen=pg.mkPen(
                    T["model"], width=1.8, style=QtCore.Qt.PenStyle.DashLine),
                    name="continuum model")
            p.plot(x, fl[ok], pen=pg.mkPen(T["exp"][e % len(T["exp"])],
                                           width=1.1 if stk is None else 0.9),
                   name=f"exposure {e + 1}")
        if stk is not None:
            ws, fs_, es = stk["wave"], stk["flam"] * 1e19, stk["err"] * 1e19
            if self.smooth > 1:
                kern = np.ones(self.smooth) / self.smooth
                fs_ = np.convolve(np.nan_to_num(fs_), kern, "same")
                es = es / np.sqrt(self.smooth)
            oks = np.isfinite(fs_) & np.isfinite(es)
            p.plot(ws[oks] * f, es[oks], pen=pg.mkPen(T["noise"], width=1.3),
                   name="1σ noise (stack)")
            p.plot(ws[oks] * f, fs_[oks], pen=pg.mkPen(T["stack"], width=2.6),
                   name="stack")
        if self.picked_obs is not None:
            p.addItem(pg.InfiniteLine(self.picked_obs * f, angle=90,
                                      pen=pg.mkPen(T["pick"], width=1.5)))
        title = (f"<span style='color:{T['text']}; "
                 f"font-size:{self.fs(11):.1f}pt'>"
                 f"z = {self.z:.4f}</span> <span style='color:{T['muted']}'>"
                 f"&nbsp;{pretty(self.line_id)}</span>" if self.z > 0 else
                 f"<span style='color:{T['muted']}'>no redshift — observed "
                 f"frame</span>")
        sw = lambda c, txt, dash=False: (
            f"&nbsp;&nbsp;<span style='color:{c}'>"
            f"{'╌╌' if dash else '━━'}</span>"
            f"<span style='color:{T['muted']}; font-size:"
            f"{self.fs(8.5):.1f}pt'> {txt}</span>")
        title += ("&nbsp;&nbsp;&nbsp;" + "".join(
            sw(T["exp"][e % len(T["exp"])], f"exposure {e + 1}")
            for e in range(S.n_exp))
                  + (sw(T["stack"], "<b>inverse-variance stack</b>")
                     if stk is not None else "")
                  + sw(T["noise"], "1σ noise" + (" (stack)" if stk is not None
                                                 else ""))
                  + sw(T["model"], "continuum model", True)
                  + sw(T["contam"], "subtracted contamination")
                  + sw(T["pick"], "picked feature"))
        p.setTitle(title)
        self._place_labels()

    def _place_labels(self, *args):
        """Keep line labels just inside the top of the 1D plot."""
        if not getattr(self, "_labels", None):
            return
        (x0, x1), (y0, y1) = self.p1.vb.viewRange()
        for ti, x in self._labels:
            ti.setPos(x, y1 - 0.02 * (y1 - y0))


def _snr_col(L):
    """S/N column of a line table: the line's combined S/N if present."""
    return "snr_line" if "snr_line" in L.colnames else "snr_min"


REJECT_TEXT = {
    "fragment": "fragment of a larger object (traces not separable)",
    "masked": "line on masked (DQ) pixels",
    "off_trace": "line light not centred on this source's trace",
    "spike": "single-pixel spike (hot pixel / cosmic ray)",
    "elongated": "longer along the dispersion than the source (trace "
                 "edge)",
    "zeroth": "inside a zeroth-order image (a source's predicted zeroth "
              "order, or a suspected one from a source above the field)",
    "bright_feature": "beside a very bright unexplained feature (saturated "
                      "star pattern) and also on other sources' traces",
    "artefact": "the source itself is spurious (direct-image streak or "
                "saturated-star halo)",
    "shared": "same detector feature in other sources' spectra",
    "sideband": "light beside the trace too",
    "structure": "unmodelled structure in the residual",
    "contam_feature": "a neighbour's trace edge or feature",
    "broad": "broader than a line",
    "unconfirmed": "not confirmed by a second exposure",
}


def _reject_label(rj):
    """Short flag for a rejected source in the source list."""
    f = [x for x in str(rj["failed"]).split(",") if x]
    first = f[0] if f else "rejected"
    return {"off_trace": "off trace", "contam_feature": "contam",
            "unconfirmed": "1 exp"}.get(first, first)


def _reject_tip(rj):
    f = [x for x in str(rj["failed"]).split(",") if x]
    txt = "; ".join(REJECT_TEXT.get(x, x) for x in f)
    if rj.get("fragment_of"):
        txt += f" (part of source {rj['fragment_of']})"
    return (f"rejected: strongest candidate at {rj['wave']:.0f} Å, "
            f"S/N {rj['snr']:.1f} in one exposure — {txt}")


def _rgb_array(images, x, y, half, stretch="log", levels=None):
    """8-bit RGB cutout, as in the PDF report's colour stamp."""
    from romangrism import plotting as pl_
    return pl_.rgb_cutout(images, x, y, half, stretch=stretch,
                          levels=levels)[0]


def _robust_range(vals, lo=0.5, hi=99.8, pad=0.15):
    v = vals[np.isfinite(vals)]
    if v.size < 10:
        return None
    a, b = np.percentile(v, [lo, hi])
    d = (b - a) or 1.0
    return a - pad * d, b + 2.5 * pad * d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2",
                    help="directory of L2 *_cal.asdf files (searched "
                         "recursively; default data/L2)")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--subset", default=None,
                    choices=["lines + visible traces", "lines",
                             "unvetted lines", "visible traces",
                             "galaxies", "stars", "all"],
                    help="source list to open with (default: 'lines + "
                         "visible traces' if scripts/check_traces.py was "
                         "run, else 'lines')")
    ap.add_argument("--start", type=int, default=None,
                    help="source ID to show first")
    ap.add_argument("--theme", default="dark", choices=list(THEMES))
    ap.add_argument("--group", default=None,
                    help="exposure group (detector + roll, e.g. "
                         "wfi01_pa164p9); default: the first")
    ap.add_argument("--bkg", choices=["auto", "model", "median"],
                    default="auto",
                    help="which extraction to show: median-filter "
                         "background ('median', products with suffix _mf) "
                         "or forward model ('model'); 'auto' (default): "
                         "median when its products exist")
    ap.add_argument("--single-roll", action="store_true",
                    help="show only the chosen group even when "
                         "field_assoc.fits (from combine) exists")
    ap.add_argument("--no-photoz-prior", action="store_true",
                    help="choose between single-line identifications from "
                         "the line evidence and prior only (default: also "
                         "use the photo-z p(z), when available)")
    ap.add_argument("--screenshot", default=None,
                    help="render the start source to this PNG and exit")
    args = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    app.setFont(pick_font(10 * DEFAULT_FONT_SCALE))
    app.setStyle("Fusion")
    print("loading pipeline products...")
    from romangrism import extract as ex_
    S = Session(args.datadir, args.outdir, group=args.group,
                photoz_prior=not args.no_photoz_prior,
                bkg_mode=ex_.resolve_bkg(args.outdir, args.bkg),
                field=not args.single_roll)
    if len(S.groups) > 1:
        print(f"groups: {', '.join(S.groups)}; showing {S.group} "
              "(use --group to choose)")
    w = Inspector(S, subset=args.subset, start=args.start, theme=args.theme)
    w.show()
    if args.screenshot:
        for _ in range(5):
            app.processEvents()
        w.grab().save(args.screenshot)
        print("wrote", args.screenshot)
        return
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
