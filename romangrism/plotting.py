"""Static (matplotlib) plots of sources and their spectra, for print.

Spectra are drawn in REST wavelength by default, using the redshift from
the emission lines, with an observed-wavelength axis on top. The building
blocks (1D spectrum, 2D cutouts, direct-image stamp, photo-z p(z)) are
combined per source by `source_block`, which fills any SubplotSpec, so the
same block works for one source per page or many.
"""
import numpy as np

from . import zguess as zg

SANS = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "Roboto",
        "Fira Sans", "Liberation Sans", "DejaVu Sans"]

# print-friendly line-family colours (same families as the GUI)
LINE_COLORS = {"Lya": "#1c7ed6", "CIV": "#1c7ed6", "MgII": "#1c7ed6",
               "[OII]": "#7048e8", "[NeIII]": "#7048e8",
               "Hg": "#d6336c", "Hb": "#d6336c", "Ha": "#d6336c",
               "[OIII]4959": "#2b8a3e", "[OIII]": "#2b8a3e",
               "[NII]": "#b08800", "[SII]": "#b08800",
               "[SIII]9069": "#d9480f", "[SIII]9531": "#d9480f",
               "HeI5877": "#0c8599", "HeI10830": "#0c8599",
               "Pag": "#9c4221", "Pab": "#9c4221", "Paa": "#9c4221"}
EXP_COLORS = ["#212529", "#1971c2", "#2f9e44", "#e8590c", "#7048e8",
              "#c2255c"]
PRETTY = {"Ha": "Hα", "Hb": "Hβ", "Hg": "Hγ", "Lya": "Lyα", "Pag": "Paγ",
          "Pab": "Paβ", "Paa": "Paα", "[OIII]4959": "[OIII]4959",
          "HeI5877": "HeI", "HeI10830": "HeI"}


SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def pretty(name):
    return "+".join(PRETTY.get(n, n) for n in str(name).split("+"))


def setup_style(base=10.0):
    """Sans-serif fonts and print sizes, scaled from `base` (pt)."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": SANS,
        "font.size": base, "axes.titlesize": base,
        "axes.labelsize": base * 0.92, "xtick.labelsize": base * 0.82,
        "ytick.labelsize": base * 0.82, "legend.fontsize": base * 0.8,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7,
        "ytick.major.width": 0.7, "xtick.direction": "in",
        "ytick.direction": "in", "xtick.top": False, "ytick.right": True,
        "axes.spines.top": True, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": None, "figure.dpi": 100,
        "axes.unicode_minus": True, "mathtext.fontset": "custom",
        "mathtext.rm": "sans", "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold", "mathtext.cal": "sans",
        "mathtext.sf": "sans", "mathtext.tt": "sans"})


def _smooth(fl, n):
    if n <= 1:
        return fl
    k = np.ones(n) / n
    return np.convolve(np.nan_to_num(fl), k, "same")


NOISE_COLOR = "#e03131"
STACK_COLOR = "#000000"


def plot_spectrum(ax, spectra, z, title="", line_label="", rest=True,
                  smooth=1, show_model=True, units=1e-19,
                  lam_obs_range=(9900.0, 19400.0), fs=None, top_axis=True,
                  line_names=True, stack=None):
    """One source's 1D spectra.

    spectra: list of dict(wave, flam, err, model=None, label, color) in
    observed Å and erg/s/cm²/Å. z: redshift (0 -> observed frame).
    stack: optional dict(wave, flam, err) — the inverse-variance stack of
    the exposures, drawn bold; its 1-sigma noise is drawn in red (without
    a stack, the noise of the first spectrum is). fs: font size (pt) for
    labels; default from rcParams."""
    import matplotlib as mpl
    fs = fs or mpl.rcParams["font.size"]
    f = 1.0 / (1 + z) if (rest and z > 0) else 1.0
    ys = []
    for i, s in enumerate(spectra):
        w = np.asarray(s["wave"], float)
        fl = _smooth(np.asarray(s["flam"], float) / units, smooth)
        er = (np.asarray(s["err"], float) / units / np.sqrt(max(smooth, 1))
              if s.get("err") is not None else None)
        ok = np.isfinite(w) & np.isfinite(fl)
        if i == 0 and er is not None and stack is None:
            oke = ok & np.isfinite(er)
            ax.plot(w[oke] * f, er[oke], color=NOISE_COLOR, lw=0.9,
                    label="1σ noise", drawstyle="steps-mid")
        ax.plot(w[ok] * f, fl[ok], color=s.get("color", "k"),
                lw=0.8 if stack is None else 0.6,
                alpha=1.0 if stack is None else 0.75,
                label=s.get("label"), drawstyle="steps-mid")
        if show_model and s.get("model") is not None and i == 0:
            mo = np.asarray(s["model"], float) / units
            okm = ok & np.isfinite(mo)
            ax.plot(w[okm] * f, mo[okm], color="#e03131", lw=1.0, ls="--",
                    label="continuum model")
        inner = ok & (w > lam_obs_range[0] + 350) & (w < lam_obs_range[1]
                                                     - 350)
        ys.append(fl[inner])
    if stack is not None:
        ws = np.asarray(stack["wave"], float)
        fsk = _smooth(np.asarray(stack["flam"], float) / units, smooth)
        esk = np.asarray(stack["err"], float) / units / np.sqrt(
            max(smooth, 1))
        oks = np.isfinite(ws) & np.isfinite(fsk) & np.isfinite(esk)
        ax.plot(ws[oks] * f, esk[oks], color=NOISE_COLOR, lw=0.9,
                label="1σ noise (stack)", drawstyle="steps-mid")
        ax.plot(ws[oks] * f, fsk[oks], color=STACK_COLOR, lw=1.7,
                label="inverse-variance stack", drawstyle="steps-mid",
                zorder=5)
        inner = oks & (ws > lam_obs_range[0] + 350) & (
            ws < lam_obs_range[1] - 350)
        ys.append(fsk[inner])
    ax.axhline(0, color="0.6", lw=0.6)
    yy = np.concatenate(ys) if ys else np.array([0, 1])
    yy = yy[np.isfinite(yy)]
    if yy.size:
        lo, hi = np.percentile(yy, [0.5, 99.8])
        d = (hi - lo) or 1
        ax.set_ylim(lo - 0.12 * d, hi + 0.42 * d)
    ax.set_xlim(lam_obs_range[0] * f, lam_obs_range[1] * f)
    if z > 0:
        for name in zg.DISPLAY_LINES:
            lr = zg.REST[name]
            if lam_obs_range[0] < lr * (1 + z) < lam_obs_range[1]:
                x = lr if rest else lr * (1 + z)
                c = LINE_COLORS.get(name, "0.4")
                ax.axvline(x, color=c, ls=":", lw=0.9, alpha=0.9)
                if line_names:
                    ax.text(x, 0.975, pretty(name), rotation=90, va="top",
                            ha="right", fontsize=0.72 * fs, color=c,
                            transform=ax.get_xaxis_transform())
    if rest and z > 0:
        ax.set_xlabel("rest wavelength [Å]")
        if top_axis:
            sec = ax.secondary_xaxis(
                "top", functions=(lambda x: x * (1 + z),
                                  lambda x: x / (1 + z)))
            sec.tick_params(labelsize=0.75 * fs, direction="in")
            sec.set_xlabel("observed wavelength [Å]", fontsize=0.78 * fs)
    else:
        ax.set_xlabel("observed wavelength [Å]")
    sup = str(int(np.log10(units))).translate(SUPERSCRIPT)
    ax.set_ylabel(f"fλ  [10{sup} erg s⁻¹ cm⁻² Å⁻¹]", fontsize=0.8 * fs)
    if title or line_label:
        ztxt = f"z = {z:.4f} ({line_label})" if z > 0 else "z unknown"
        ax.set_title(f"{title}   {ztxt}".strip())
    return ax


def wave_extent(wave, z, rest=True):
    """Linear wavelength mapping of a cutout's rows (as in the GUI):
    (x of the first row's left edge, x of the last row's right edge)."""
    w = np.asarray(wave, float)
    ok = np.isfinite(w)
    i0, i1 = np.where(ok)[0][[0, -1]]
    dl = (w[i1] - w[i0]) / (i1 - i0)
    l0 = w[i0] - i0 * dl
    f = 1.0 / (1 + z) if (rest and z > 0) else 1.0
    return (l0 - 0.5 * dl) * f, (l0 + (len(w) - 0.5) * dl) * f


def plot_2d(ax, arr, good, wave, z, half, vmin, vmax, cmap="magma",
            rest=True, smooth=0.8):
    """A 2D cutout (rows along dispersion) drawn with dispersion
    horizontal, on the same wavelength axis as the 1D spectrum."""
    from scipy.ndimage import gaussian_filter
    a = np.where(good, arr, 0.0)
    if smooth:
        a = gaussian_filter(a, smooth)
    a = np.where(good, a, np.nan).T
    x0, x1 = wave_extent(wave, z, rest)
    import matplotlib as mpl
    cm = mpl.colormaps[cmap].copy()
    cm.set_bad("#6c6f7d")          # masked pixels / off the detector
    ax.set_facecolor("#6c6f7d")
    ax.imshow(a, origin="lower", aspect="auto", cmap=cm,
              extent=[x0, x1, -half - 0.5, half + 0.5], vmin=vmin,
              vmax=vmax, interpolation="nearest")
    ax.set_yticks([-half + 2, 0, half - 2])
    ax.tick_params(labelbottom=False, length=2)


def plot_stamp(ax, img, x, y, segm=None, sid=None, half=24, label="",
               scalebar=True):
    """Direct-image stamp centred on (x, y) with the segment outlined."""
    ny, nx = img.shape
    ix, iy = int(round(x)), int(round(y))
    y0, y1 = max(iy - half, 0), min(iy + half + 1, ny)
    x0, x1 = max(ix - half, 0), min(ix + half + 1, nx)
    cut = img[y0:y1, x0:x1]
    v = np.arcsinh(np.clip(np.nan_to_num(cut), -1, None) / 0.05)
    lo, hi = np.percentile(v, [10, 99.7])
    ax.imshow(v, origin="lower", cmap="gray_r", vmin=lo, vmax=hi,
              extent=[x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5],
              interpolation="nearest")
    if segm is not None and sid is not None:
        s = (segm[y0:y1, x0:x1] == sid).astype(float)
        if s.any():
            ax.contour(np.arange(x0, x1), np.arange(y0, y1), s, levels=[0.5],
                       colors="#e8590c", linewidths=0.9)
    ax.set_xlim(ix - half - 0.5, ix + half + 0.5)
    ax.set_ylim(iy - half - 0.5, iy + half + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    if scalebar:
        # 1 arcsec scale bar (0.11 arcsec/px)
        bx, by = ix - half + 3, iy - half + 3
        ax.plot([bx, bx + 1 / 0.11], [by, by], color="k", lw=1.8)
        ax.text(bx + 0.5 / 0.11, by + 1.5, '1"', ha="center", va="bottom",
                fontsize="small")
    if label:
        ax.set_title(label, fontsize="medium")


RGB_BANDS = (("F213", "F184", "F158"), ("F158", "F146", "F129"),
             ("F106", "F087", "F129", "F146"))


def pick_rgb_bands(available):
    """(red, green, blue) filters from those available: the reddest,
    a middle and the bluest band; None if fewer than three."""
    av = list(available)
    if len(av) < 3:
        return None
    r = next((b for b in RGB_BANDS[0] if b in av), None)
    bl = next((b for b in RGB_BANDS[2] if b in av and b != r), None)
    g = next((b for b in RGB_BANDS[1] if b in av and b not in (r, bl)),
             None)
    if None in (r, g, bl):
        lam = sorted(av, key=lambda b: int(b[1:]))
        r, g, bl = lam[-1], lam[len(lam) // 2], lam[0]
    return r, g, bl


def mode_sigma(img, step=3):
    """(mode, sigma) of an image's pixel values: the mode from a smoothed
    histogram of the finite, non-zero pixels, and sigma the rms about the
    mode of the pixels within 2 rms of it (the rms from the median
    absolute deviation)."""
    v = np.asarray(img, np.float32)[::step, ::step]
    v = v[np.isfinite(v) & (v != 0)]
    if v.size < 100:
        return 0.0, 1.0
    med = float(np.median(v))
    rms = 1.4826 * float(np.median(np.abs(v - med))) or float(np.std(v)) \
        or 1.0
    h, e = np.histogram(v, bins=64, range=(med - 4 * rms, med + 4 * rms))
    hs = np.convolve(h, np.ones(5) / 5, mode="same")
    j = int(np.clip(np.argmax(hs), 1, len(hs) - 2))
    d = hs[j - 1] - 2 * hs[j] + hs[j + 1]
    dj = 0.5 * (hs[j - 1] - hs[j + 1]) / d if d < 0 else 0.0
    mode = float(0.5 * (e[j] + e[j + 1]) + np.clip(dj, -1, 1) * (e[1] - e[0]))
    near = v[np.abs(v - mode) < 2 * rms]
    sig = float(np.sqrt(np.mean((near - mode) ** 2))) if near.size else rms
    return mode, (sig if np.isfinite(sig) and sig > 0 else rms)


def log_levels(img, white_frac=0.1, pct=99.9):
    """Black and white points of the logarithmic colour stretch for one
    band: black = mode + 1 sigma (sigma from the pixels within 2 rms of
    the mode); white = `white_frac` x the `pct` percentile of the
    mode-subtracted image (the faintest of its brightest 0.1 % pixels),
    at least 10 sigma above the mode. Returns (mode, black, white) in the
    image's units."""
    mode, sig = mode_sigma(img)
    v = np.asarray(img, np.float32)[::3, ::3]
    v = v[np.isfinite(v) & (v != 0)] - mode
    top = float(np.percentile(v, pct)) if v.size else 10 * sig
    white = max(white_frac * top, 10 * sig)
    return mode, mode + sig, mode + white


def rgb_log(images, levels=None, region=None):
    """8-bit colour image (red = first image) with a logarithmic stretch of
    each band between its own black and white points (`log_levels`):
    value = log(x / black) / log(white / black) after subtracting the
    mode, clipped to 0-1. `levels`: per band (mode, black, white), from the
    full frames so cutouts match the full image; `region` (x0, x1, y0, y1)
    restricts the output. Returns rgb [ny, nx, 3] uint8."""
    if levels is None:
        levels = [log_levels(im) for im in images]
    out = []
    for im, (mode, black, white) in zip(images, levels):
        c = np.asarray(im if region is None else
                       im[region[2]:region[3], region[0]:region[1]],
                       np.float32)
        c = np.nan_to_num(c, nan=mode) - mode
        b, w = black - mode, white - mode
        with np.errstate(invalid="ignore", divide="ignore"):
            u = np.log(np.maximum(c, b) / b) / np.log(w / b)
        out.append(np.clip(np.nan_to_num(u), 0, 1))
    return (np.stack(out, -1) * 255 + 0.5).astype(np.uint8)


def rgb_full(images, Q=6.0, smooth=0.9, stretch_sig=4.0):
    """8-bit colour image of whole frames (red = longest wavelength), as
    rgb_cutout but with a stretch set by the noise (stretch_sig x the mean
    background sigma), the same for every source."""
    from astropy.stats import sigma_clipped_stats
    from astropy.visualization import make_lupton_rgb
    from scipy.ndimage import gaussian_filter
    chans, sig = [], []
    for im in images:
        c = np.nan_to_num(np.asarray(im, np.float32))
        if smooth:
            c = gaussian_filter(c, smooth)
        _, med, sd = sigma_clipped_stats(c[::7, ::7], sigma=2.5)
        chans.append(c - med)
        sig.append(sd)
    chans = [np.clip(c - 1.0 * s_, 0, None) for c, s_ in zip(chans, sig)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return make_lupton_rgb(chans[0], chans[1], chans[2], minimum=0.0,
                               stretch=max(stretch_sig * float(np.mean(sig)),
                                           1e-6), Q=Q)


def rgb_cutout(images, x, y, half=24, Q=6.0, smooth=0.9, stretch="log",
               levels=None):
    """8-bit colour cutout centred on (x, y) from three images in the same
    flux units (red = longest wavelength), Lupton et al. (2004) asinh
    stretch. A local background is removed per band and each band's black
    point is set at ~1 sigma of its own noise, so the noisier (redder)
    bands do not speckle the background; the stretch follows the source's
    brightness. Returns (rgb [ny, nx, 3] uint8, (x0, x1, y0, y1)).

    stretch="log" (the default) uses instead the logarithmic stretch of
    `rgb_log` with each band's black/white points from its whole frame
    (`levels`, computed if not given), so every cutout has the same
    stretch."""
    from astropy.stats import sigma_clipped_stats
    from astropy.visualization import make_lupton_rgb
    from scipy.ndimage import gaussian_filter
    ny, nx = images[0].shape
    ix, iy = int(round(x)), int(round(y))
    y0, y1 = max(iy - half, 0), min(iy + half + 1, ny)
    x0, x1 = max(ix - half, 0), min(ix + half + 1, nx)
    if stretch == "log":
        return (rgb_log(images, levels, region=(x0, x1, y0, y1)),
                (x0, x1, y0, y1))
    chans, sig = [], []
    for im in images:
        c = np.nan_to_num(np.asarray(im[y0:y1, x0:x1], float))
        if smooth:
            c = gaussian_filter(c, smooth)
        _, med, sd = sigma_clipped_stats(c, sigma=2.5)
        chans.append(c - med)
        sig.append(sd)
    chans = [np.clip(c - 1.0 * s_, 0, None) for c, s_ in zip(chans, sig)]
    tot = (chans[0] + chans[1] + chans[2]) / 3
    cy, cx = iy - y0, ix - x0
    core = tot[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4]
    peak = np.nanmax(core) if core.size else np.nanmax(tot)
    stretch = max(0.12 * peak, 2.0 * float(np.mean(sig)), 1e-6)
    with np.errstate(invalid="ignore", divide="ignore"):  # 0/0 = black
        rgb = make_lupton_rgb(chans[0], chans[1], chans[2], minimum=0.0,
                              stretch=stretch, Q=Q)
    return rgb, (x0, x1, y0, y1)


def plot_rgb(ax, images, x, y, half=24, bands=("R", "G", "B"), Q=6.0,
             smooth=0.9, label=True, stretch="log", levels=None):
    """Draw `rgb_cutout` on a matplotlib axis, with a 1" scale bar."""
    rgb, (x0, x1, y0, y1) = rgb_cutout(images, x, y, half, Q, smooth,
                                       stretch=stretch, levels=levels)
    ix, iy = int(round(x)), int(round(y))
    ax.imshow(rgb, origin="lower", interpolation="nearest",
              extent=[x0 - 0.5, x1 - 0.5, y0 - 0.5, y1 - 0.5])
    ax.set_xlim(ix - half - 0.5, ix + half + 0.5)
    ax.set_ylim(iy - half - 0.5, iy + half + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("black")
    if label:
        cols = ("#ff6b6b", "#69db7c", "#74c0fc")
        for j, (b, c) in enumerate(zip(bands, cols)):
            ax.text(0.04 + 0.27 * j, 0.95, b, color=c, fontsize="x-small",
                    fontweight="bold", ha="left", va="top",
                    transform=ax.transAxes)
    bx, by = ix - half + 3, iy - half + 3
    ax.plot([bx, bx + 1 / 0.11], [by, by], color="white", lw=1.8)


def plot_pz(ax, zgrid, pz, hyps=(), z_now=None, zmax=6.0):
    """Photo-z p(z) with the line hypotheses (coloured) and the adopted z
    (dashed)."""
    p = np.asarray(pz, float)
    p = p / max(p.max(), 1e-30)
    ax.fill_between(zgrid, 0, p, color="0.82", lw=0)
    ax.plot(zgrid, p, color="0.25", lw=0.8)
    for name, z in hyps:
        if z < zmax:
            c = LINE_COLORS.get(name, "0.4")
            ax.axvline(z, color=c, lw=1.6, alpha=0.9)
            ax.text(z + 0.06, 1.04, pretty(name), rotation=90, ha="left",
                    va="top", fontsize="x-small", color=c)
    if z_now is not None and z_now < zmax:
        ax.axvline(z_now, color="k", lw=1.0, ls="--")
    ax.set_xlim(0, zmax)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([])
    ax.set_xlabel("redshift")


def source_block(fig, spec, S, sid, zi, fs, rest=True, smooth=1,
                 smooth2d=0.8, kinds=(0, 1, 2), cuts=None, rows2d=None):
    """Everything about one line source in a SubplotSpec: header, direct
    stamp, photo-z p(z), each exposure's 2D cutouts (data − background,
    contamination model, cleaned) and the 1D spectra, sharing the
    rest-wavelength axis.

    S: a grism_gui.Session; cuts: dict exposure -> cutout (optional
    cache)."""
    from matplotlib import gridspec
    cat = getattr(S, "cat", S.t[0])
    k0 = S.k_of[int(sid)] if hasattr(S, "k_of") else S.row(0, sid)
    v = S.verdicts.get(sid)
    z = float(v["z_visual"]) if v else float(zi["z"])
    line = str(v["line_id"]) if v else zi["line"]
    rows = [(e, k) for e, k in zi["rows"]]
    # 2D panels for these exposures (all by default); the 1D panel always
    # shows every exposure and their stack
    rows2d = rows if rows2d is None else [(e, k) for e, k in rows
                                          if e in rows2d]
    n2d = len(rows2d) * len(kinds)
    # fixed (inch) heights for text rows, scaled with the font, so the
    # block works at any size: header, the 2D title and the 1D legend
    bh = spec.get_position(fig).height * fig.get_figheight()
    pt = fs / 72.0
    head_in = 6.3 * pt
    title_in = 1.9 * pt
    leg_in = 2.0 * pt
    body_in = max(bh - head_in, 1.0)
    outer = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=spec, height_ratios=[head_in, body_in],
        width_ratios=[0.25, 0.75], wspace=0.17, hspace=0.0)
    # header
    hax = fig.add_subplot(outer[0, :])
    hax.axis("off")
    flags = []
    if not v and zi.get("ambiguous"):
        flags.append("ambiguous ID")
    if zi.get("single_exposure"):
        flags.append("single exposure")
    if v:
        flags.append(f"verdict: {v['verdict']}")
    method = "line pair" if zi["method"] == "line pair" else "single line"
    rk = getattr(S, "rank", {}).get(sid)
    head = ((f"#{rk[0]}   ·   " if rk else "")
            + f"ID {sid}   ·   z = {z:.4f}  ({pretty(line)}, {method}, "
            f"S/N {zi.get('snr_primary', float('nan')):.0f})")
    lc = LINE_COLORS.get(line.split("+")[0], "k")
    hax.text(0.0, 0.88, head, fontsize=1.25 * fs, fontweight="bold",
             color=lc, va="center", transform=hax.transAxes)
    t = cat
    fl = "  ".join(f"{b} {t['flux_' + b][k0]:.2f}" for b in S.bands
                   if np.isfinite(t["flux_" + b][k0]))
    pzi = S.photoz_of(sid) if hasattr(S, "photoz_of") else None
    l1 = (f"RA, Dec {t['ra'][k0]:.6f}, {t['dec'][k0]:.6f}"
          f"   ·   x, y (ref. frame) {S.xr[k0]:.0f}, {S.yr[k0]:.0f}"
          f"   ·   flux [DN/s]  {fl}")
    st = _line_status(S, sid)
    l2 = "lines: " + ", ".join(
        f"{w:.0f} Å (S/N {s:.0f}" + (f", {st[i]}" if st else "") + ")"
        for i, (w, s) in enumerate(zip(*_lines_of(S, sid))))
    og = (str(cat["group"][k0]) if "group" in cat.colnames else S.group)
    if og != S.group:
        flags.append(f"only in {og}")
    if pzi is not None:
        l2 += f"   ·   photo-z {pzi[0]:.2f}  [{pzi[1]:.2f}–{pzi[2]:.2f}]"
    hax.text(0.0, 0.60, l1, fontsize=0.8 * fs, color="0.3", va="center",
             transform=hax.transAxes)
    hax.text(0.0, 0.40, l2, fontsize=0.8 * fs, color="0.3", va="center",
             transform=hax.transAxes)
    # issue #11: how the redshift shown was chosen
    if v:
        how = (f"your visual redshift (verdict {v['verdict']}); pipeline: "
               f"{pretty(zi['line'])} z {zi['z']:.4f}, "
               f"{zi.get('basis', zi['method'])}")
    else:
        how = zi.get("basis", zi["method"])
        if zi.get("line_lines_only") and zi["line_lines_only"] != zi["line"]:
            how += (f" — lines alone would prefer "
                    f"{pretty(zi['line_lines_only'])} "
                    f"(z {zi['z_lines_only']:.4f})")
    hax.text(0.0, 0.20, "z shown: " + how, fontsize=0.8 * fs, color="0.15",
             va="center", transform=hax.transAxes)
    if flags:
        hax.text(1.0, 0.88, "   ".join(flags).upper(), fontsize=0.85 * fs,
                 color="white", fontweight="bold", ha="right", va="center",
                 transform=hax.transAxes,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#e67700",
                           ec="none"))
    # left column: stamp + p(z)
    pz_in = 0.34 * body_in
    stamp_in = max(body_in - 2.9 * title_in - pz_in - 2.8 * pt, 0.5)
    left = gridspec.GridSpecFromSubplotSpec(
        5, 1, subplot_spec=outer[1, 0],
        height_ratios=[title_in, stamp_in, 1.9 * title_in, pz_in,
                       2.8 * pt], hspace=0.0)
    w_src = max(float(t["bbox_xmax"][k0] - t["bbox_xmin"][k0]),
                float(t["bbox_ymax"][k0] - t["bbox_ymin"][k0])) + 1
    half = int(np.clip(1.6 * w_src + 6, 14, 40))
    # issue #13: a stamp in every band (drop-outs show), plus colour
    rgbb = pick_rgb_bands(S.bands) if hasattr(S, "band_image") else None
    ims = [S.band_image(b) for b in rgbb] if rgbb else None
    if ims is not None and any(im is None for im in ims):
        ims = None
    tiles = list(S.bands) + (["RGB"] if ims is not None else [])
    ncol = 3 if len(tiles) > 4 else 2 if len(tiles) > 1 else 1
    nrow = int(np.ceil(len(tiles) / ncol))
    st = gridspec.GridSpecFromSubplotSpec(nrow, ncol, subplot_spec=left[1],
                                          wspace=0.06, hspace=0.18)
    sax = rax = None
    for j, b in enumerate(tiles):
        ax_ = fig.add_subplot(st[j // ncol, j % ncol])
        if b == "RGB":
            plot_rgb(ax_, ims, S.xr[k0], S.yr[k0], half=half, bands=rgbb,
                     label=False,
                     levels=([S.rgb_levels(b) for b in rgbb]
                             if hasattr(S, "rgb_levels") else None))
            ax_.set_title("RGB " + "/".join(x[1:] for x in rgbb),
                          fontsize=0.7 * fs, pad=0.2 * fs)
            rax = ax_
        else:
            img = S.direct if b == S.refband else (
                S.band_image(b) if hasattr(S, "band_image") else None)
            if img is None:
                ax_.axis("off")
                continue
            plot_stamp(ax_, img, S.xr[k0], S.yr[k0],
                       S.segm if b == S.refband else None, sid, half=half,
                       label="", scalebar=(j == 0))
            f_, fe_ = float(t[f"flux_{b}"][k0]), float(t[f"fluxerr_{b}"][k0])
            sn = f_ / fe_ if np.isfinite(fe_) and fe_ > 0 else np.nan
            drop = np.isfinite(sn) and sn < 3
            ax_.set_title(f"{b} · S/N {sn:.0f}" if np.isfinite(sn) else b,
                          fontsize=0.7 * fs, pad=0.2 * fs,
                          color="#c92a2a" if drop else "0.1",
                          fontweight="bold" if drop else "normal")
            if sax is None:
                sax = ax_
        ax_.set_aspect("equal", adjustable="box")
    pax = fig.add_subplot(left[3])
    if pzi is not None:
        hyps = [(h["name"], h["z"]) for h in zi.get("hypotheses", [])]
        plot_pz(pax, pzi[3], pzi[4], hyps, z_now=z)
        pax.set_title("photo-z p(z) and line hypotheses",
                      fontsize=0.85 * fs, pad=0.35 * fs)
        pax.tick_params(labelsize=0.75 * fs)
    else:
        pax.axis("off")
        pax.text(0.5, 0.5, "no photo-z\n(run grism_extract.py photoz)",
                 ha="center", va="center", fontsize=0.75 * fs,
                 color="0.4", transform=pax.transAxes)
    # right column: 2D panels + 1D
    avail = body_in - title_in - leg_in - 2.6 * pt   # minus x-axis labels
    h1d = max(0.48 * avail, 1.0)
    h2d = max((avail - h1d) / max(n2d, 1), 0.12)
    right = gridspec.GridSpecFromSubplotSpec(
        n2d + 4, 1, subplot_spec=outer[1, 1],
        height_ratios=[title_in] + [h2d] * n2d + [leg_in, h1d, 2.6 * pt],
        hspace=0.0)
    ax1 = fig.add_subplot(right[n2d + 2])
    axes2d = _draw_tracks(fig, right, 1, ax1, S, rows2d, kinds, z, rest,
                          smooth2d, cuts, fs)
    specs = []
    for j, (e, k) in enumerate(rows):
        A = S.spec[e]
        specs.append(dict(wave=A["WAVE"][k], flam=A["FLAM"][k],
                          err=A["FLAM_ERR"][k] if j == 0 else None,
                          model=A["FLAM_MODEL"][k] if j == 0 else None,
                          label=f"exp {e + 1} ({S.names[e]})",
                          color=EXP_COLORS[e % 6]))
    from .combine import stack_spectra
    stk = (stack_spectra([(S.spec[e]["WAVE"][k], S.spec[e]["FLAM"][k],
                           S.spec[e]["FLAM_ERR"][k]) for e, k in rows])
           if len(rows) > 1 else None)
    if stk is not None:
        for sp in specs:
            sp["err"] = None
    plot_spectrum(ax1, specs, z, rest=rest, smooth=smooth, fs=fs,
                  top_axis=False, stack=stk)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0),
               ncol=min(len(specs) + 4, 7), frameon=False,
               fontsize=0.75 * fs, handlelength=1.6, columnspacing=1.2,
               borderaxespad=0.15)
    return dict(header=hax, stamp=sax, rgb=rax, pz=pax, spec=ax1,
                panels2d=axes2d)


def _draw_tracks(fig, gs, first, ax1, S, rows2d, kinds, z, rest, smooth2d,
                 cuts, fs):
    """2D panels (exposures x kinds) in rows first.. of GridSpec gs,
    sharing ax1's wavelength axis."""
    labels = {0: "data − background", 1: "contamination model",
              2: "cleaned (data − bkg − contamination)",
              3: "data, no subtraction (asinh)"}
    from .extract import extraction_window
    axes2d = []
    ip = 0
    for e, k in rows2d:
        c = cuts.get(e) if cuts is not None else None
        if c is None:
            c = S.cutout(e, k)
            if cuts is not None:
                cuts[e] = c
        if c is None:
            ip += len(kinds)
            continue
        good = c["good"]
        clean = np.where(good, c["sci"], np.nan)
        vals = clean[np.isfinite(clean)]
        vmin, vmax = (np.percentile(vals, [3, 99.6]) if vals.size
                      else (0, 1))
        roll = (S.exposure_pa(e) if hasattr(S, "exposure_pa")
                else (np.nan, np.nan))
        lo_w, hi_w = extraction_window(c)
        for j in kinds:
            ax = fig.add_subplot(gs[ip + first], sharex=ax1)
            if j == 3:
                raw = np.asarray(c["raw"], float)
                fin = np.isfinite(raw)
                med = np.nanmedian(raw[fin]) if fin.any() else 0.0
                sg = (1.4826 * np.nanmedian(np.abs(raw[fin] - med))
                      if fin.any() else 1.0) or 1.0
                arr = np.arcsinh((np.where(fin, raw, med) - med) / (2 * sg))
                plot_2d(ax, arr, fin, S.spec[e]["WAVE"][k], z, c["half"],
                        np.percentile(arr[fin], 1) if fin.any() else 0,
                        np.percentile(arr[fin], 99.7) if fin.any() else 1,
                        cmap="gray", rest=rest, smooth=smooth2d)
            else:
                arr = {0: c["sci"] + c["others"], 1: c["others"],
                       2: c["sci"]}[j]
                plot_2d(ax, arr, good, S.spec[e]["WAVE"][k], z, c["half"],
                        vmin, vmax, cmap="magma", rest=rest,
                        smooth=smooth2d)
            # issue #8: extraction window (90 % of the model profile)
            for yv in (lo_w, hi_w):
                ax.axhline(yv, color="#66d9e8", lw=0.8, ls=(0, (4, 3)))
            pa_txt = (f" · PA {roll[0]:.1f}°" if np.isfinite(roll[0])
                      else "")
            ax.text(0.004, 0.9, f"exp {e + 1}{pa_txt} · {labels[j]}",
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=0.72 * fs, color="white",
                    bbox=dict(boxstyle="round,pad=0.18",
                              fc=EXP_COLORS[e % 6], ec="none", alpha=0.85))
            ax.tick_params(labelleft=False, labelbottom=False)
            if ip == 0:
                ax.set_title(f"extracted 2D spectra · ±{c['half']} px · "
                             "same stretch per exposure · dashed: "
                             "extraction window · PA: telescope position "
                             "angle", fontsize=0.78 * fs,
                             loc="left", color="0.3", pad=0.35 * fs)
            axes2d.append(ax)
            ip += 1
    return axes2d


def tracks_block(fig, spec, S, sid, zi, fs, rest=True, smooth=1,
                 smooth2d=0.8, kinds=(0, 1, 2), cuts=None):
    """A page of every exposure's 2D track for one source (all rolls),
    with the stacked 1D spectrum below for reference: the second page of
    a source in the line-candidate report when there are many tracks."""
    from matplotlib import gridspec

    from .combine import stack_spectra
    v = S.verdicts.get(sid)
    z = float(v["z_visual"]) if v else float(zi["z"])
    line = str(v["line_id"]) if v else zi["line"]
    rows = [(e, k) for e, k in zi["rows"]]
    n2d = len(rows) * len(kinds)
    bh = spec.get_position(fig).height * fig.get_figheight()
    pt = fs / 72.0
    head_in, title_in, leg_in = 3.2 * pt, 1.9 * pt, 2.0 * pt
    avail = bh - head_in - title_in - leg_in - 2.6 * pt
    h1d = max(0.26 * avail, 0.9)
    h2d = max((avail - h1d) / max(n2d, 1), 0.08)
    gs = gridspec.GridSpecFromSubplotSpec(
        n2d + 5, 1, subplot_spec=spec,
        height_ratios=[head_in, title_in] + [h2d] * n2d
        + [leg_in, h1d, 2.6 * pt], hspace=0.0)
    hax = fig.add_subplot(gs[0])
    hax.axis("off")
    rolls = sorted({S.exposure_pa(e)[0] for e, _ in rows}) if hasattr(
        S, "exposure_pa") else []
    hax.text(0.0, 0.6, f"ID {sid}   ·   z = {z:.4f} ({pretty(line)})   ·   "
             f"all 2D tracks: {len(rows)} exposure(s), "
             f"{len(rolls)} roll angle(s)"
             + (" (PA " + ", ".join(f"{r:.1f}°" for r in rolls) + ")"
                if rolls else ""),
             fontsize=1.1 * fs, fontweight="bold",
             color=LINE_COLORS.get(line.split("+")[0], "k"),
             va="center", transform=hax.transAxes)
    ax1 = fig.add_subplot(gs[n2d + 3])
    axes2d = _draw_tracks(fig, gs, 2, ax1, S, rows, kinds, z, rest,
                          smooth2d, cuts, fs)
    if axes2d:
        axes2d[0].set_title("")
    stk = stack_spectra([(S.spec[e]["WAVE"][k], S.spec[e]["FLAM"][k],
                          S.spec[e]["FLAM_ERR"][k]) for e, k in rows])
    plot_spectrum(ax1, [], z, rest=rest, smooth=smooth, fs=fs,
                  top_axis=False, stack=stk, line_names=False)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2,
               frameon=False, fontsize=0.75 * fs)
    return dict(header=hax, spec=ax1, panels2d=axes2d)


def _line_status(S, sid):
    """Cross-roll status of each line of sid (after combine), else []."""
    if S.lines is None or "status" not in S.lines.colnames:
        return []
    return [str(v) for v in S.lines["status"][S.lines["id"] == sid]]


def _lines_of(S, sid):
    if S.lines is None:
        return [], []
    L = S.lines[S.lines["id"] == sid]
    col = "snr_line" if "snr_line" in L.colnames else "snr_min"
    return list(L["wave"]), list(L[col])
