"""Static (matplotlib) spectrum plots. Spectra are drawn in REST
wavelength by default, using the redshift from the emission lines, with an
observed-wavelength axis on top."""
import numpy as np

from . import zguess as zg


def plot_spectrum(ax, spectra, z, title="", line_label="", rest=True,
                  smooth=1, show_model=True, units=1e-19,
                  lam_obs_range=(9900.0, 19400.0)):
    """Plot one source's spectra.

    spectra: list of dict(wave, flam, err, model=None, label, color) in
    observed Angstrom and erg/s/cm2/A. z: redshift (0 -> observed frame).
    """
    f = 1.0 / (1 + z) if (rest and z > 0) else 1.0
    ys = []
    for i, s in enumerate(spectra):
        w = np.asarray(s["wave"], float)
        fl = np.asarray(s["flam"], float) / units
        er = np.asarray(s["err"], float) / units if s.get("err") is not None \
            else None
        if smooth > 1:
            k = np.ones(smooth) / smooth
            fl = np.convolve(np.nan_to_num(fl), k, "same")
            if er is not None:
                er = er / np.sqrt(smooth)
        ok = np.isfinite(w) & np.isfinite(fl)
        if i == 0 and er is not None:
            ax.fill_between(w[ok] * f, (fl - er)[ok], (fl + er)[ok],
                            color="0.85", lw=0)
        ax.plot(w[ok] * f, fl[ok], color=s.get("color", "k"), lw=0.7,
                label=s.get("label"))
        if show_model and s.get("model") is not None and i == 0:
            mo = np.asarray(s["model"], float) / units
            okm = ok & np.isfinite(mo)
            ax.plot(w[okm] * f, mo[okm], color="r", lw=0.8, ls="--",
                    label="continuum model")
        inner = ok & (w > lam_obs_range[0] + 350) & (w < lam_obs_range[1]
                                                     - 350)
        ys.append(fl[inner])
    ax.axhline(0, color="0.7", lw=0.5)
    yy = np.concatenate(ys) if ys else np.array([0, 1])
    yy = yy[np.isfinite(yy)]
    if yy.size:
        lo, hi = np.percentile(yy, [0.5, 99.8])
        d = (hi - lo) or 1
        ax.set_ylim(lo - 0.15 * d, hi + 0.35 * d)
    ax.set_xlim(lam_obs_range[0] * f, lam_obs_range[1] * f)
    if z > 0:
        for name in zg.DISPLAY_LINES:
            lr = zg.REST[name]
            if lam_obs_range[0] < lr * (1 + z) < lam_obs_range[1]:
                x = lr if rest else lr * (1 + z)
                ax.axvline(x, color="g", ls=":", lw=0.8)
                ax.text(x, 0.97, name, rotation=90, va="top", ha="right",
                        fontsize=6, color="darkgreen",
                        transform=ax.get_xaxis_transform())
    if rest and z > 0:
        ax.set_xlabel("rest wavelength [A]", fontsize=8)
        sec = ax.secondary_xaxis("top", functions=(lambda x: x * (1 + z),
                                                   lambda x: x / (1 + z)))
        sec.tick_params(labelsize=6)
        sec.set_xlabel("observed [A]", fontsize=6)
    else:
        ax.set_xlabel("observed wavelength [A]", fontsize=8)
    ax.set_ylabel(f"f_lambda [{units:.0e}]", fontsize=7)
    ax.tick_params(labelsize=7)
    ztxt = f"z = {z:.4f} ({line_label})" if z > 0 else "z unknown"
    ax.set_title(f"{title}   {ztxt}", fontsize=8)
    return ax
