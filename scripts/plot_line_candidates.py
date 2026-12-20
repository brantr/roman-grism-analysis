#!/usr/bin/env python
"""Rest-frame plots of the emission-line sources, for print or the web.

    python scripts/plot_line_candidates.py -i data/L2 -o outputs [-n 12]
    python scripts/plot_line_candidates.py -i data/L2 -o outputs \\
           --per-page 1 --landscape            # one source per page (PDF)
    python scripts/plot_line_candidates.py -i data/L2 -o outputs \\
           --per-page 3 --paper a4 --ids 4419 1879 1752

Each source gets a block with
  - a header: ID, redshift and line identification (flagged if
    ambiguous), position, fluxes, detected lines and photo-z;
  - the reference-band direct-image stamp with the segment outlined;
  - the photo-z p(z) with the line hypotheses marked (if `grism_extract.py
    photoz` has been run);
  - for every exposure, the extracted 2D grism spectrum: data − background,
    the contamination model and the cleaned spectrum (same stretch within
    an exposure);
  - the 1D spectra of all exposures with the continuum model and line
    markers, on the same rest-wavelength axis as the 2D panels.

Single-line sources are shown under the default (prior-weighted)
identification or the visual one from the GUI, if vetted.

Output
  --per-page 0 (default): all sources in one tall figure,
      <outdir>/line_candidates_rest_<group>.png (or .pdf with --format pdf)
  --per-page N: pages of N sources on --paper (letter or a4), portrait or
      --landscape; one multi-page <outdir>/line_candidates_<group>.pdf, or
      numbered PNGs with --format png.
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

PAPER = {"letter": (8.5, 11.0), "a4": (8.27, 11.69)}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("-i", "--input", dest="datadir", default="data/L2",
                    help="directory of L2 *_cal.asdf files (searched "
                         "recursively; default data/L2)")
    ap.add_argument("-o", "--outdir", default="outputs")
    ap.add_argument("-n", type=int, default=12,
                    help="number of sources (strongest first; 0 = all)")
    ap.add_argument("--ids", type=int, nargs="+", default=None,
                    help="plot these source IDs (in this order)")
    ap.add_argument("--group", default=None)
    ap.add_argument("--per-page", type=int, default=0,
                    help="sources per page (0 = one tall figure)")
    ap.add_argument("--landscape", action="store_true",
                    help="landscape pages (with --per-page)")
    ap.add_argument("--paper", choices=sorted(PAPER), default="letter")
    ap.add_argument("--format", choices=["pdf", "png"], default=None,
                    help="default: pdf for pages, png for one figure")
    ap.add_argument("--dpi", type=int, default=200,
                    help="resolution of PNG output (default 200)")
    ap.add_argument("--font-size", type=float, default=None,
                    help="base font size in pt (default chosen from the "
                         "layout)")
    ap.add_argument("--observed", action="store_true",
                    help="observed instead of rest wavelength")
    ap.add_argument("--smooth", type=int, default=1,
                    help="1D boxcar smoothing (pixels)")
    ap.add_argument("--no-smooth2d", action="store_true",
                    help="do not smooth the 2D cutouts")
    ap.add_argument("--panels", default="all",
                    help="2D panels per exposure: 'all' (data, contam, "
                         "cleaned), or a comma list of raw, data, contam, "
                         "cleaned (raw = no subtraction, asinh stretch); "
                         "'data+cleaned' and 'cleaned' also work")
    ap.add_argument("--tracks-page", choices=["auto", "always", "never"],
                    default="auto",
                    help="with --per-page 1: a second page per source with "
                         "every exposure's 2D track (all roll angles); "
                         "'auto' = when there are more than two exposures "
                         "or several rolls")
    ap.add_argument("--bkg", choices=["auto", "model", "median"],
                    default="auto",
                    help="median-filter (_mf) or forward-model products; "
                         "'auto' (default): median-filter ones when they "
                         "exist")
    ap.add_argument("--single-roll", action="store_true",
                    help="only the chosen group, even after combine")
    ap.add_argument("--no-photoz-prior", action="store_true",
                    help="choose single-line identifications from the line "
                         "evidence and prior only (default: also use the "
                         "photo-z p(z) when available)")
    ap.add_argument("--out", default=None, help="output file name")
    a = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib.backends.backend_pdf import PdfPages

    import grism_gui as gg
    from romangrism import plotting as pl

    from romangrism.extract import resolve_bkg
    S = gg.Session(a.datadir, a.outdir, group=a.group,
                   photoz_prior=not a.no_photoz_prior,
                   bkg_mode=resolve_bkg(a.outdir, a.bkg),
                   field=not a.single_roll)
    if a.ids:
        missing = [i for i in a.ids if i not in S.zinfo]
        if missing:
            print("no line redshift for IDs", missing, "(skipped)")
        items = [(i, S.zinfo[i]) for i in a.ids if i in S.zinfo]
    else:
        # the GUI's candidate rank: line pairs, then confirmed single
        # lines, ambiguous IDs and single-exposure lines, each by the S/N
        # of the identifying line
        items = sorted(S.zinfo.items(), key=lambda kv: S.rank.get(
            kv[0], (10 ** 9, 0))[0])
        if a.n > 0:
            items = items[:a.n]
    if not items:
        print("no line candidates to plot")
        return
    names = {"raw": 3, "data": 0, "contam": 1, "cleaned": 2}
    if a.panels == "all":
        kinds = (0, 1, 2)
    else:
        try:
            kinds = tuple(names[x.strip()] for x in
                          a.panels.replace("+", ",").split(",") if x.strip())
        except KeyError as err:
            sys.exit(f"--panels: unknown panel {err}; use raw, data, "
                     "contam, cleaned")
    many = S.n_exp > 2 or len(getattr(S, "field_groups", [S.group])) > 1
    tracks = (a.per_page == 1 and (a.tracks_page == "always"
                                   or (a.tracks_page == "auto" and many)))
    kinds_tracks = kinds
    rows2d = None
    if tracks:
        # page 1: the cleaned spectrum of the first exposure of each roll;
        # page 2: every exposure's tracks
        first = {}
        for e, g in enumerate(getattr(S, "expgroup", [S.group] * S.n_exp)):
            first.setdefault(g, e)
        rows2d = set(first.values())
        kinds = (2,)
    elif S.n_exp > 2 and a.panels == "all":
        kinds = (0, 2)          # keep blocks readable with many exposures
    n2d = S.n_exp * len(kinds)
    fmt = a.format or ("pdf" if a.per_page else "png")
    rest = not a.observed
    smooth2d = 0 if a.no_smooth2d else 0.8
    cuts = {}

    def block(fig, spec, sid, zi, fs):
        c = cuts.setdefault(sid, {})
        pl.source_block(fig, spec, S, sid, zi, fs, rest=rest,
                        smooth=a.smooth, smooth2d=smooth2d, kinds=kinds,
                        cuts=c, rows2d=rows2d)

    t0 = time.time()
    if a.per_page <= 0:
        # one tall figure, a fixed-height block per source
        fs = a.font_size or 10.5
        pl.setup_style(fs)
        bh = 1.35 + 0.42 * n2d + 2.1
        fig = plt.figure(figsize=(15, bh * len(items)))
        gs = gridspec.GridSpec(len(items), 1, figure=fig, hspace=0.45 / bh,
                               left=0.075, right=0.985,
                               top=1 - 0.25 / (bh * len(items)),
                               bottom=0.55 / (bh * len(items)))
        for j, (sid, zi) in enumerate(items):
            block(fig, gs[j], sid, zi, fs)
        out = a.out or os.path.join(
            a.outdir, f"line_candidates_rest_{S.group}.{fmt}")
        fig.savefig(out, dpi=a.dpi)
        plt.close(fig)
        print(f"wrote {out} ({len(items)} sources, {time.time() - t0:.0f}s)")
        return

    W, H = PAPER[a.paper]
    if a.landscape:
        W, H = H, W
    per = a.per_page
    fs = a.font_size or (11.0 if per == 1 else 9.5 if per == 2 else 8.0)
    pl.setup_style(fs)
    pages = [items[i:i + per] for i in range(0, len(items), per)]
    stem = a.out or os.path.join(a.outdir, f"line_candidates_{S.group}")
    if stem.endswith((".pdf", ".png")):
        stem = stem[:-4]
    pdf = PdfPages(stem + ".pdf") if fmt == "pdf" else None
    m = 0.45                                   # page margins (inch)
    outs = []
    for ip, page in enumerate(pages):
        fig = plt.figure(figsize=(W, H))
        usable = H - (2 * m + 0.55)
        gap = 0.35                              # inch between blocks
        bh = (usable - gap * (per - 1)) / per
        gs = gridspec.GridSpec(
            per, 1, figure=fig, hspace=gap / bh if per > 1 else 0.0,
            left=(m + 0.1) / W, right=1 - m / W, top=1 - m / H,
            bottom=(m + 0.55) / H)
        for j, (sid, zi) in enumerate(page):
            block(fig, gs[j], sid, zi, fs)
        fig.text(1 - m / W, 0.3 / H, f"{S.group} · page {ip + 1} of "
                 f"{len(pages)}", ha="right", va="bottom",
                 fontsize=0.7 * fs, color="0.45")
        fig.text(m / W, 0.3 / H, "Roman grism line candidates · "
                 f"calibration {S.calver}", ha="left", va="bottom",
                 fontsize=0.7 * fs, color="0.45")
        figs = [fig]
        if tracks:
            sid, zi = page[0]
            f2 = plt.figure(figsize=(W, H))
            gs2 = gridspec.GridSpec(1, 1, figure=f2, left=(m + 0.1) / W,
                                    right=1 - m / W, top=1 - m / H,
                                    bottom=(m + 0.55) / H)
            pl.tracks_block(f2, gs2[0], S, sid, zi, fs, rest=rest,
                            smooth=a.smooth, smooth2d=smooth2d,
                            kinds=kinds_tracks, cuts=cuts.setdefault(sid, {}))
            f2.text(1 - m / W, 0.3 / H, f"{S.group} · page {ip + 1}b of "
                    f"{len(pages)} (all 2D tracks)", ha="right", va="bottom",
                    fontsize=0.7 * fs, color="0.45")
            figs.append(f2)
        for jf, ff in enumerate(figs):
            if pdf is not None:
                pdf.savefig(ff)
            else:
                out = f"{stem}_p{ip + 1:03d}{'b' if jf else ''}.png"
                ff.savefig(out, dpi=a.dpi)
                outs.append(out)
            plt.close(ff)
    if pdf is not None:
        pdf.close()
        outs = [stem + ".pdf"]
    print(f"wrote {', '.join(outs) if len(outs) < 4 else outs[0] + ' …'} "
          f"({len(items)} sources on {len(pages)} page(s), "
          f"{a.paper} {'landscape' if a.landscape else 'portrait'}, "
          f"{time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
