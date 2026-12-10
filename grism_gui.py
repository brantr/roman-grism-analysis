#!/usr/bin/env python
"""Visual inspection GUI for Roman grism sources and spectra.

    python grism_gui.py data/L2 -o outputs [--subset lines] [--start ID]

Run after the pipeline steps (detect, trace, calibrate, model, extract,
lines). Spectra are shown in REST wavelength using the current redshift
(from the line identifications; change it with the controls below).

Panels
  overview   F106 image of the detector; click to select the nearest source
  direct     F106 cutout with the segmentation outline
  2D         for each exposure: data - background, contamination model,
             and cleaned (data - background - other sources), on the same
             rest-wavelength axis as the 1D plot
  1D         both exposures, +-1 sigma band, forward-model continuum,
             subtracted contamination, line markers

Keys
  Right / n   next source            Left / p    previous source
  g / m / b   verdict good / maybe / bad (saved immediately)
  click 1D    choose a feature, then press a line key to set z from it:
              h = H-alpha, o = [OIII]5007, 2 = [OII], l = Ly-alpha,
              e = H-beta, s = [SIII]9531
  r           toggle rest / observed wavelength
  1 / 3 / 5   1D smoothing (boxcar rows)    d   toggle 2D display smoothing
  Ctrl+S      save verdicts (also saved on every verdict)
Verdicts are written to <outdir>/inspection.fits and inspection.csv.
"""
import argparse
import datetime
import os
import sys

import numpy as np

os.environ.setdefault("PYQTGRAPH_QT_LIB", "PyQt6")
import pyqtgraph as pg                                    # noqa: E402
from PyQt6 import QtCore, QtGui, QtWidgets                # noqa: E402

pg.setConfigOptions(imageAxisOrder="row-major", antialias=True,
                    background="w", foreground="k")

KEY_LINES = {"h": "Ha", "o": "[OIII]", "2": "[OII]", "l": "Lya",
             "e": "Hb", "s": "[SIII]9531"}
EXP_COLORS = [(0, 0, 0), (30, 90, 220)]


# ------------------------------------------------------------------ data
class Session:
    """All pipeline products needed by the GUI, loaded lazily."""

    def __init__(self, datadir, outdir):
        from astropy.io import fits
        from astropy.table import Table

        import grism_extract as ge
        from romangrism import CALIB_VERSION
        self.calver = CALIB_VERSION
        self.datadir, self.outdir = datadir, outdir
        self.plans = ge.plan(datadir)
        self.names = [ge.tag(p["grism"]) for p in self.plans]
        self.t = [Table.read(os.path.join(outdir, f"sources_{n}.fits"))
                  for n in self.names]
        self.spec = [fits.getdata(os.path.join(outdir, f"spec1d_{n}.fits"))
                     for n in self.names]
        self._fm = [None] * len(self.names)
        self._img = [None] * len(self.names)
        self.match = self._match()
        lc = os.path.join(outdir, "line_candidates.fits")
        self.lines = Table.read(lc) if os.path.exists(lc) else None
        self.zinfo = self._zguess()
        self.verdicts = self._load_verdicts()
        p0 = self.plans[0]
        from romangrism import io as rio
        ref = rio.load(p0["direct"][p0["ref"]]["path"])
        self.direct = np.nan_to_num(ref.data)
        self.segm = fits.getdata(os.path.join(outdir,
                                              f"segm_{self.names[0]}.fits"))

    def _match(self):
        """index in exposure 0 -> index in exposure 1 (sky match)."""
        if len(self.spec) < 2:
            return {}
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        a, b = self.spec[0], self.spec[1]
        ca = SkyCoord(a["RA"] * u.deg, a["DEC"] * u.deg)
        cb = SkyCoord(b["RA"] * u.deg, b["DEC"] * u.deg)
        j, sep, _ = ca.match_to_catalog_sky(cb)
        return {k: int(j[k]) for k in range(len(a)) if sep[k].arcsec < 0.15}

    def _zguess(self):
        if self.lines is None or len(self.spec) < 2:
            return {}
        from romangrism import zguess as zg
        C = self.lines[~self.lines["is_star"]]
        return zg.source_redshifts(C, self.spec[0], self.spec[1], self.t[0],
                                   self.match)

    # forward model + images for 2D cutouts (built on first use)
    def model(self, e):
        if self._fm[e] is None:
            from romangrism import extract as ex
            fm, g, bkg, cal = ex.load_model(self.plans[e], self.names[e],
                                            self.outdir)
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
        return ex.cutout(fm, k, data, bkg, err, bad)

    # verdicts
    def _vpath(self, ext):
        return os.path.join(self.outdir, f"inspection.{ext}")

    def _load_verdicts(self):
        from astropy.table import Table
        out = {}
        if os.path.exists(self._vpath("fits")):
            for r in Table.read(self._vpath("fits")):
                out[int(r["id_a"])] = {c: r[c] for c in r.colnames}
        return out

    def save_verdicts(self):
        from astropy.table import Table
        if not self.verdicts:
            return
        rows = [self.verdicts[k] for k in sorted(self.verdicts)]
        T = Table(rows=rows)
        T.meta["CALVER"] = self.calver
        T.write(self._vpath("fits"), overwrite=True)
        T.write(self._vpath("csv"), overwrite=True)


# ------------------------------------------------------------------ GUI
class Inspector(QtWidgets.QMainWindow):
    def __init__(self, S, subset="lines", start=None):
        super().__init__()
        from romangrism import zguess as zg
        self.zg = zg
        self.S = S
        self.rest = True
        self.smooth = 1
        self.z = 0.0
        self.picked_obs = None
        self.smooth2d = True
        self.setWindowTitle("Roman grism inspector")
        self._build()
        self.set_subset(subset)
        if start is not None:
            ids = [int(S.spec[0]["ID"][k]) for k in self.order]
            if start in ids:
                self.goto(ids.index(start))
                return
        self.goto(0)

    # ---------------------------------------------------------- layout
    def _build(self):
        cw = QtWidgets.QWidget()
        self.setCentralWidget(cw)
        hl = QtWidgets.QHBoxLayout(cw)
        # left: list + filter
        left = QtWidgets.QVBoxLayout()
        self.subset_box = QtWidgets.QComboBox()
        self.subset_box.addItems(["lines", "galaxies", "stars", "all",
                                  "unvetted lines"])
        self.subset_box.currentTextChanged.connect(self.set_subset)
        left.addWidget(self.subset_box)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["ID", "F106", "z", "line", "S/N", "verdict"])
        self.table.setSelectionBehavior(
            QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(
            QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.cellClicked.connect(lambda r, c: self.goto(r))
        self.table.setMinimumWidth(330)
        left.addWidget(self.table)
        hl.addLayout(left, 0)

        right = QtWidgets.QVBoxLayout()
        hl.addLayout(right, 1)
        # top row: overview, direct cutout, info
        top = QtWidgets.QHBoxLayout()
        right.addLayout(top, 0)
        self.ov = pg.PlotWidget()
        self.ov.setAspectLocked(True)
        self.ov.setFixedSize(300, 300)
        self.ov.hideAxis("left")
        self.ov.hideAxis("bottom")
        b = 4
        img = self.S.direct
        n = img.shape[0] // b * b
        small = img[:n, :n].reshape(n // b, b, n // b, b).mean((1, 3))
        self.ov_img = pg.ImageItem(np.arcsinh(np.clip(small, 0, None) / 0.05))
        self.ov_img.setRect(QtCore.QRectF(0, 0, n, n))
        self.ov.addItem(self.ov_img)
        lo, hi = np.percentile(self.ov_img.image, [30, 99.7])
        self.ov_img.setLevels([lo, hi])
        self.ov_img.setLookupTable(self._gray_r())
        self.ov_marks = pg.ScatterPlotItem(size=5, pen=pg.mkPen("g"),
                                           brush=None)
        self.ov.addItem(self.ov_marks)
        self.ov_sel = pg.ScatterPlotItem(size=16, pen=pg.mkPen("r", width=2),
                                         brush=None, symbol="s")
        self.ov.addItem(self.ov_sel)
        self.ov.scene().sigMouseClicked.connect(self._ov_click)
        top.addWidget(self.ov)
        self.dc = pg.PlotWidget()
        self.dc.setAspectLocked(True)
        self.dc.setFixedSize(300, 300)
        self.dc_img = pg.ImageItem()
        self.dc_seg = pg.ImageItem()
        self.dc.addItem(self.dc_img)
        self.dc.addItem(self.dc_seg)
        top.addWidget(self.dc)
        info = QtWidgets.QVBoxLayout()
        top.addLayout(info, 1)
        self.info = QtWidgets.QLabel()
        self.info.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        self.info.setWordWrap(True)
        info.addWidget(self.info, 1)
        # redshift controls
        zrow = QtWidgets.QHBoxLayout()
        zrow.addWidget(QtWidgets.QLabel("z"))
        self.zspin = QtWidgets.QDoubleSpinBox()
        self.zspin.setDecimals(4)
        self.zspin.setRange(0.0, 16.0)
        self.zspin.setSingleStep(0.001)
        self.zspin.valueChanged.connect(self._z_changed)
        zrow.addWidget(self.zspin)
        self.hyp = QtWidgets.QComboBox()
        self.hyp.activated.connect(self._hyp_chosen)
        zrow.addWidget(self.hyp, 1)
        self.rest_btn = QtWidgets.QPushButton("rest frame")
        self.rest_btn.setCheckable(True)
        self.rest_btn.setChecked(True)
        self.rest_btn.toggled.connect(self._toggle_rest)
        zrow.addWidget(self.rest_btn)
        info.addLayout(zrow)
        vrow = QtWidgets.QHBoxLayout()
        for lab, v in (("good (g)", "good"), ("maybe (m)", "maybe"),
                       ("bad (b)", "bad")):
            btn = QtWidgets.QPushButton(lab)
            btn.clicked.connect(lambda _, v=v: self.set_verdict(v))
            vrow.addWidget(btn)
        self.comment = QtWidgets.QLineEdit()
        self.comment.setPlaceholderText("comment (saved with verdict); "
                                        "Enter returns to the plots")
        self.comment.returnPressed.connect(lambda: self.glw.setFocus())
        vrow.addWidget(self.comment, 1)
        info.addLayout(vrow)
        nrow = QtWidgets.QHBoxLayout()
        for lab, fn in (("< prev", self.prev), ("next >", self.next)):
            btn = QtWidgets.QPushButton(lab)
            btn.clicked.connect(fn)
            nrow.addWidget(btn)
        self.status = QtWidgets.QLabel("")
        nrow.addWidget(self.status, 1)
        info.addLayout(nrow)

        # 2D + 1D panels share the wavelength axis
        self.glw = pg.GraphicsLayoutWidget()
        right.addWidget(self.glw, 1)
        self.p2d = []
        labels = ["data - bkg", "contamination", "cleaned"]
        for e, name in enumerate(self.S.names):
            for j, lab in enumerate(labels):
                p = self.glw.addPlot(row=len(self.p2d), col=0)
                p.hideAxis("bottom")
                p.setLabel("left", f"{name[-5:]}<br>{lab}")
                p.getAxis("left").setWidth(70)
                p.setMouseEnabled(x=True, y=False)
                im = pg.ImageItem()
                im.setLookupTable(self._gray_r())
                p.addItem(im)
                self.p2d.append((p, im, e, j))
        self.p1 = self.glw.addPlot(row=len(self.p2d), col=0)
        self.p1.getAxis("left").setWidth(70)
        self.p1.setLabel("left", "f_lambda [1e-19 cgs]")
        self.p1.showGrid(x=True, y=False, alpha=0.2)
        for r in range(len(self.p2d)):
            self.glw.ci.layout.setRowStretchFactor(r, 1)
        self.glw.ci.layout.setRowStretchFactor(len(self.p2d), 7)
        for p, _, _, _ in self.p2d:
            p.setXLink(self.p1)
        self.p1.scene().sigMouseClicked.connect(self._spec_click)

        # shortcuts
        sc = {"Right": self.next, "n": self.next, "Left": self.prev,
              "p": self.prev, "g": lambda: self.set_verdict("good"),
              "m": lambda: self.set_verdict("maybe"),
              "b": lambda: self.set_verdict("bad"),
              "r": lambda: self.rest_btn.toggle(),
              "1": lambda: self._set_smooth(1),
              "3": lambda: self._set_smooth(3),
              "5": lambda: self._set_smooth(5),
              "d": self._toggle_smooth2d,
              "Ctrl+S": self.S.save_verdicts}
        for k in KEY_LINES:
            sc[k] = (lambda k=k: self._line_key(k))
        for key, fn in sc.items():
            s = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            s.activated.connect(fn)
        self.resize(1600, 1000)

    @staticmethod
    def _gray_r():
        return np.repeat(np.arange(255, -1, -1, dtype=np.uint8)[:, None], 3,
                         axis=1)

    # ---------------------------------------------------------- subsets
    def set_subset(self, mode):
        S = self.S
        t, A = S.t[0], S.spec[0]
        n = len(A)
        conc = np.asarray(t["concentration"])
        star = ((conc > 0.83) & (conc < 0.92)) | (np.asarray(t["nsat"]) > 0)
        id2k = {int(v): k for k, v in enumerate(A["ID"])}
        line_k = [id2k[i] for i in S.zinfo]
        if mode == "lines":
            order = sorted(line_k, key=lambda k: -S.zinfo[int(A["ID"][k])][
                "snr_primary"])
        elif mode == "unvetted lines":
            order = [k for k in sorted(line_k, key=lambda k: -S.zinfo[int(
                A["ID"][k])]["snr_primary"]) if int(A["ID"][k])
                not in S.verdicts]
        elif mode == "stars":
            order = list(np.where(star)[0][np.argsort(
                -np.asarray(t["flux_F106"])[star])])
        elif mode == "galaxies":
            order = list(np.where(~star)[0][np.argsort(
                -np.asarray(t["flux_F106"])[~star])])
        else:
            order = list(np.argsort(-np.asarray(t["flux_F106"])))
        self.order = [int(k) for k in order] or list(range(n))
        self._fill_table()
        if hasattr(self, "cur"):
            self.goto(0)

    def _fill_table(self):
        S = self.S
        A, t = S.spec[0], S.t[0]
        self.table.setRowCount(len(self.order))
        for r, k in enumerate(self.order):
            ida = int(A["ID"][k])
            zi = S.zinfo.get(ida)
            v = S.verdicts.get(ida, {})
            vals = [str(ida), f"{t['flux_F106'][k]:.1f}",
                    f"{v.get('z_visual', zi['z'] if zi else np.nan):.3f}"
                    if (zi or v) else "",
                    str(v.get("line_id", zi["line"] if zi else "")),
                    f"{zi['snr_primary']:.0f}" if zi else "",
                    str(v.get("verdict", ""))]
            for c, s in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(s))
        self.table.resizeColumnsToContents()
        # overview markers for line sources
        ks = [k for k in self.order if int(A["ID"][k]) in S.zinfo]
        self.ov_marks.setData(np.asarray(t["x"])[ks], np.asarray(t["y"])[ks])

    # ------------------------------------------------------ navigation
    def goto(self, row):
        if not self.order:
            return
        row = int(np.clip(row, 0, len(self.order) - 1))
        self.cur = row
        self.k = self.order[row]
        self.table.selectRow(row)
        A = self.S.spec[0]
        ida = int(A["ID"][self.k])
        v = self.S.verdicts.get(ida)
        zi = self.S.zinfo.get(ida)
        self.hyp.blockSignals(True)
        self.hyp.clear()
        if zi:
            for h in zi["hypotheses"]:
                self.hyp.addItem(f"{h['name']}  z={h['z']:.4f}  "
                                 f"score {h['score']:.1f}  prior "
                                 f"{h['prior']:.0f}", (h["name"], h["z"]))
            if "+" in zi["line"]:
                self.hyp.insertItem(0, f"{zi['line']}  z={zi['z']:.4f} "
                                    "(line pair)", (zi["line"], zi["z"]))
            names = [self.hyp.itemData(i)[0] for i in range(self.hyp.count())]
            want = v["line_id"] if v else zi["line"]
            if want in names:
                self.hyp.setCurrentIndex(names.index(want))
        self.hyp.blockSignals(False)
        self.line_id = (v["line_id"] if v else (zi["line"] if zi else ""))
        z = float(v["z_visual"]) if v else (zi["z"] if zi else 0.0)
        self.comment.setText(str(v["comment"]) if v else "")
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
        t = self.S.t[0]
        d = (np.asarray(t["x"]) - pos.x()) ** 2 + (
            np.asarray(t["y"]) - pos.y()) ** 2
        k = int(np.argmin(d))
        if k not in self.order:
            self.subset_box.setCurrentText("all")
        self.goto(self.order.index(k))

    # ---------------------------------------------------- z handling
    def _z_changed(self, z):
        self.z = float(z)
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
        self.status.setText(f"picked {lam_obs:.0f} A (obs) - press h/o/2/"
                            "l/e/s to identify")
        self._draw_spectra()

    def _line_key(self, key):
        if self.picked_obs is None:
            return
        name = KEY_LINES[key]
        z = self.picked_obs / self.zg.REST[name] - 1
        if z < 0:
            self.status.setText(f"{name} would give z<0")
            return
        self.line_id = name
        self.zspin.setValue(z)
        self.status.setText(f"{self.picked_obs:.0f} A = {name}: z={z:.4f}")

    def _toggle_rest(self, on):
        self.rest = bool(on)
        self.rest_btn.setText("rest frame" if on else "observed")
        self._draw_spectra()
        self.p1.autoRange()

    def _toggle_smooth2d(self):
        self.smooth2d = not self.smooth2d
        self._draw_2d()

    def _set_smooth(self, n):
        self.smooth = n
        self._draw_spectra()

    def set_verdict(self, verdict):
        A = self.S.spec[0]
        k = self.k
        ida = int(A["ID"][k])
        kb = self.S.match.get(k)
        self.S.verdicts[ida] = dict(
            id_a=ida, id_b=int(self.S.spec[1]["ID"][kb]) if kb is not None
            else -1, ra=float(A["RA"][k]), dec=float(A["DEC"][k]),
            x=float(A["X"][k]), y=float(A["Y"][k]), z_visual=float(self.z),
            line_id=str(self.line_id), verdict=verdict,
            comment=self.comment.text(),
            time=datetime.datetime.now().isoformat(timespec="seconds"),
            calib_version=self.S.calver)
        self.S.save_verdicts()
        self.table.setItem(self.cur, 5, QtWidgets.QTableWidgetItem(verdict))
        self.table.setItem(self.cur, 2, QtWidgets.QTableWidgetItem(
            f"{self.z:.3f}"))
        self.table.setItem(self.cur, 3, QtWidgets.QTableWidgetItem(
            str(self.line_id)))
        self.status.setText(f"saved {verdict} for {ida}")
        self.next()

    # --------------------------------------------------------- drawing
    def _robust_yrange(self):
        """y-range from the trace interior (avoids edge spikes)."""
        A = self.S.spec[0]
        k = self.k
        w = A["WAVE"][k].astype(float)
        fl = A["FLAM"][k].astype(float) * 1e19
        if self.smooth > 1:
            kern = np.ones(self.smooth) / self.smooth
            fl = np.convolve(np.nan_to_num(fl), kern, "same")
        inner = np.isfinite(w) & (w > 10250) & (w < 19050)
        return _robust_range(fl[inner])

    def _draw_all(self):
        self._draw_info()
        self._draw_direct()
        self._draw_2d()
        self._draw_spectra()
        self.p1.enableAutoRange(axis="x")
        self.p1.autoRange()
        if getattr(self, "_yrange", None) is not None:
            self.p1.setYRange(*self._yrange, padding=0)

    def _draw_info(self):
        S, k = self.S, self.k
        t, A = S.t[0], S.spec[0]
        ida = int(A["ID"][k])
        zi = S.zinfo.get(ida)
        mag = lambda b: (f"{t['flux_' + b][k]:.2f}"
                         if np.isfinite(t["flux_" + b][k]) else "nan")
        lines = ""
        if S.lines is not None:
            L = S.lines[S.lines["id_a"] == ida]
            lines = ", ".join(f"{w:.0f} A (S/N {s:.0f})"
                              for w, s in zip(L["wave"], L["snr_min"]))
        txt = (f"<b>ID {ida}</b> ({self.cur + 1}/{len(self.order)})"
               f" &nbsp; RA {A['RA'][k]:.6f} Dec {A['DEC'][k]:.6f}"
               f" &nbsp; x,y = {A['X'][k]:.1f}, {A['Y'][k]:.1f}<br>"
               f"F106/F146/F158/F213 [DN/s]: {mag('F106')} / {mag('F146')}"
               f" / {mag('F158')} / {mag('F213')} &nbsp; conc "
               f"{t['concentration'][k]:.2f}<br>"
               f"contam ratio {t['contam_ratio'][k]:.2f} &nbsp; on-detector "
               f"{t['frac_on_detector'][k]:.2f} &nbsp; model scale "
               f"{t['fm_scale'][k]:.2f}<br>")
        if lines:
            txt += f"lines (both exposures): {lines}<br>"
        if zi:
            txt += (f"line z: <b>{zi['z']:.4f}</b> ({zi['line']}; "
                    f"{zi['method']}{'; AMBIGUOUS' if zi['ambiguous'] else ''}"
                    ")<br>")
        v = S.verdicts.get(ida)
        if v:
            txt += (f"verdict: <b>{v['verdict']}</b> z={v['z_visual']:.4f} "
                    f"{v['line_id']} {v['comment']}")
        self.info.setText(txt)

    def _draw_direct(self):
        t = self.S.t[0]
        k = self.k
        x, y = float(t["x"][k]), float(t["y"][k])
        h = 40
        ix, iy = int(round(x)), int(round(y))
        y0, y1 = max(iy - h, 0), min(iy + h + 1, self.S.direct.shape[0])
        x0, x1 = max(ix - h, 0), min(ix + h + 1, self.S.direct.shape[1])
        cut = self.S.direct[y0:y1, x0:x1]
        self.dc_img.setImage(np.arcsinh(np.clip(cut, -1, None) / 0.05))
        self.dc_img.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        lo, hi = np.percentile(self.dc_img.image, [5, 99.8])
        self.dc_img.setLevels([lo, hi])
        self.dc_img.setLookupTable(self._gray_r())
        seg = self.S.segm[y0:y1, x0:x1] == int(t["id"][k])
        from scipy.ndimage import binary_erosion
        edge = seg & ~binary_erosion(seg)
        rgba = np.zeros(edge.shape + (4,), np.uint8)
        rgba[edge] = (230, 30, 30, 255)
        self.dc_seg.setImage(rgba)
        self.dc_seg.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        self.dc.setTitle(f"F106 {x1 - x0}x{y1 - y0} px")
        self.ov_sel.setData([x], [y])

    def _cut_for(self, e):
        k = self.k if e == 0 else self.S.match.get(self.k)
        if k is None:
            return None, None
        self.status.setText("building forward model (first time only)...")
        QtWidgets.QApplication.processEvents()
        c = self.S.cutout(e, k)
        self.status.setText("")
        return c, k

    def _draw_2d(self):
        self._cuts = {}
        for p, im, e, j in self.p2d:
            if e not in self._cuts:
                self._cuts[e] = self._cut_for(e)
            c, k = self._cuts[e]
            if c is None:
                im.clear()
                continue
            arr = {0: c["sci"] + c["others"], 1: c["others"],
                   2: c["sci"]}[j]
            arr = np.where(c["good"], arr, 0.0).T        # (cols, rows)
            if self.smooth2d:
                from scipy.ndimage import gaussian_filter
                arr = gaussian_filter(arr, 0.8)
            im.setImage(arr)
            clean = c["sci"][c["good"]]
            if self.smooth2d:
                from scipy.ndimage import gaussian_filter
                clean = gaussian_filter(np.where(c["good"], c["sci"], 0.0),
                                        0.8)[c["good"]]
            lo, hi = np.percentile(clean, [2, 99.7]) if clean.size else (0, 1)
            im.setLevels([lo, hi + 1e-6])
        self._place_2d()

    def _place_2d(self):
        """Map each 2D image's row axis onto the current wavelength axis."""
        for p, im, e, j in self.p2d:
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

    def _draw_spectra(self):
        from romangrism import zguess as zg
        S, k = self.S, self.k
        p = self.p1
        p.clear()
        f = 1.0 / (1 + self.z) if self.rest else 1.0
        p.setLabel("bottom", "rest wavelength [A]" if self.rest
                   else "observed wavelength [A]")
        if hasattr(self, "_cuts"):
            self._place_2d()
        ks = [(0, k), (1, S.match.get(k))]
        ymax = []
        for e, kk in ks:
            if kk is None or e >= len(S.spec):
                continue
            A = S.spec[e]
            w = A["WAVE"][kk].astype(float)
            fl = A["FLAM"][kk].astype(float) * 1e19
            er = A["FLAM_ERR"][kk].astype(float) * 1e19
            mo = A["FLAM_MODEL"][kk].astype(float) * 1e19
            R = A["COUNTS"][kk] / np.where(A["FLAM"][kk] != 0,
                                           A["FLAM"][kk], np.nan)
            co = A["CONTAM"][kk] / R * 1e19
            if self.smooth > 1:
                kern = np.ones(self.smooth) / self.smooth
                fl = np.convolve(np.nan_to_num(fl), kern, "same")
                er = er / np.sqrt(self.smooth)
            ok = np.isfinite(w) & np.isfinite(fl)
            x = w[ok] * f
            col = EXP_COLORS[e]
            if e == 0:
                band = pg.FillBetweenItem(
                    pg.PlotDataItem(x, (fl - er)[ok]),
                    pg.PlotDataItem(x, (fl + er)[ok]),
                    brush=pg.mkBrush(0, 0, 0, 30))
                p.addItem(band)
                okc = ok & np.isfinite(co)
                p.plot(w[okc] * f, co[okc], pen=pg.mkPen((150, 150, 150),
                                                        width=1),
                       name="contamination")
                okm = ok & np.isfinite(mo)
                p.plot(w[okm] * f, mo[okm], pen=pg.mkPen((220, 40, 40),
                                                        width=1.5,
                                                        style=QtCore.Qt.
                                                        PenStyle.DashLine))
            p.plot(x, fl[ok], pen=pg.mkPen(col, width=1.2))
            ymax.append(np.nanpercentile(fl[ok], 99.5) if ok.any() else 1)
        p.addItem(pg.InfiniteLine(0, angle=0, pen=pg.mkPen((180, 180, 180))))
        # line markers at rest wavelengths
        lo_obs, hi_obs = 9900.0, 19400.0
        for name in zg.DISPLAY_LINES:
            lr = zg.REST[name]
            lobs = lr * (1 + self.z)
            if not (lo_obs < lobs < hi_obs):
                continue
            xpos = lr if self.rest else lobs
            ln = pg.InfiniteLine(xpos, angle=90, pen=pg.mkPen(
                (40, 160, 40), width=1, style=QtCore.Qt.PenStyle.DotLine),
                label=name, labelOpts=dict(position=0.93, color=(40, 120, 40),
                                           rotateAxis=(1, 0)))
            p.addItem(ln)
        if self.picked_obs is not None:
            xp = self.picked_obs * f
            p.addItem(pg.InfiniteLine(xp, angle=90, pen=pg.mkPen(
                (230, 120, 0), width=1)))
        if ymax:
            self._yrange = self._robust_yrange()
            if self._yrange is not None:
                p.setYRange(*self._yrange, padding=0)
        title = (f"z = {self.z:.4f} ({self.line_id})" if self.z > 0
                 else "no redshift (z = 0: observed frame)")
        p.setTitle(title + "  -  black: exp 1, blue: exp 2, red dashed: "
                   "continuum model, grey: subtracted contamination")


def _robust_range(vals, lo=0.5, hi=99.8, pad=0.15):
    v = vals[np.isfinite(vals)]
    if v.size < 10:
        return None
    a, b = np.percentile(v, [lo, hi])
    d = (b - a) or 1.0
    return a - pad * d, b + 2 * pad * d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("datadir")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("--subset", default="lines",
                    choices=["lines", "galaxies", "stars", "all",
                             "unvetted lines"])
    ap.add_argument("--start", type=int, default=None,
                    help="source ID to show first")
    ap.add_argument("--screenshot", default=None,
                    help="render the start source to this PNG and exit")
    args = ap.parse_args()
    app = QtWidgets.QApplication(sys.argv)
    print("loading pipeline products...")
    S = Session(args.datadir, args.outdir)
    w = Inspector(S, subset=args.subset, start=args.start)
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
