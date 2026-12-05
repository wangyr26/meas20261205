from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from style import INK, INK2, MUTED, SERIES, WIDTH_2COL, plt, save, setup

W, H = 175, 96
FILL = {"n": ("#f6f5f2", INK2), "w": ("#e6effa", SERIES[0]), "r": ("#fdeee6", SERIES[1]), "t": ("#e5f6ef", SERIES[2])}


def box(ax, x, y, w, h, text, kind="n", fs=6.4, ls="-", bold_first=False):
    fc, ec = FILL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6", fc=fc, ec=ec, lw=0.8, ls=ls))
    lines = text.split("\n")
    lh = fs * 0.3528 * 1.38
    for i, t in enumerate(lines):
        yy = y + h / 2 + ((len(lines) - 1) / 2 - i) * lh
        bold = bold_first and i == 0
        ax.text(x + w / 2, yy, t, ha="center", va="center", fontsize=fs if bold or not bold_first else fs - 0.3,
                fontweight="bold" if bold else "normal", color=INK)
    return dict(l=(x, y + h / 2), r=(x + w, y + h / 2), t=(x + w / 2, y + h), b=(x + w / 2, y))


def arrow(ax, p, q, color=INK2, ls="-", rad=0.0, lw=0.9):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0.5, shrinkB=0.5))


def note(ax, x, y, s, color=INK2, ha="left", fs=6.0, style="normal"):
    ax.text(x, y, s, ha=ha, va="center", fontsize=fs, color=color, style=style, linespacing=1.25)


def main():
    setup()
    fig = plt.figure(figsize=(WIDTH_2COL, H / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_axis_off()

    ax.text(1.5, 93.5, "a", fontsize=9, fontweight="bold", va="center")
    ax.text(6, 93.5, "calibration chain and where restoration enters", fontsize=7.2, color=INK2, va="center")
    y1, h1 = 76, 11.5
    b1 = box(ax, 2, y1, 29, h1, "SI metre\ncertified thin-film\nvalue assignment", fs=6.5, bold_first=True)
    b2 = box(ax, 37, y1, 34, h1, "reference value (CRM)\nAu{111}: $d_\\mathrm{ref}$ = 0.2322 nm\n$U$ = 0.0030 nm ($k$ = 2)",
             fs=6.5, bold_first=True)
    b3 = box(ax, 98, y1, 32, h1, "magnification factor\n$K = d_\\mathrm{ref}\\,/\\,(D\\,p_\\mathrm{nom})$\nper nominal $M$",
             kind="w", fs=6.5, bold_first=True)
    b4 = box(ax, 140, y1, 33, h1, "later length results\n$L = K\\,p_\\mathrm{nom}\\,\\ell_\\mathrm{px}$\n(spacings, strain, sizes)",
             fs=6.5, bold_first=True)
    arrow(ax, b1["r"], b2["l"])
    arrow(ax, b2["r"], b3["l"])
    arrow(ax, b3["r"], b4["l"])

    y2, h2 = 55, 12.2
    c1 = box(ax, 2, y2, 31, h2, "lattice image\nat nominal $M$\nlow dose: Poisson noise", fs=6.5, bold_first=True)
    c2 = box(ax, 41.5, y2, 42, h2, "restoration (optional)\nvendor deconvolution, linear filters,\nBM3D, Noise2Void / Noise2Noise",
             kind="r", fs=6.5, ls=(0, (3, 2)), bold_first=True)
    c3 = box(ax, 91.5, y2, 44.5, h2, "spacing estimator → $D$ (px)\nall {111} fringes, full field, Q ≥ 30\nGauss128, BgSub128, DTFT, GPA",
             kind="w", fs=6.5, bold_first=True)
    arrow(ax, c1["r"], c2["l"], color=SERIES[1], ls=(0, (3, 2)))
    arrow(ax, c2["r"], c3["l"], color=SERIES[1], ls=(0, (3, 2)))
    ax.add_patch(FancyArrowPatch((c1["t"][0] + 8, y2 + h2), (c3["t"][0] - 14, y2 + h2), arrowstyle="-|>",
                                 mutation_scale=7, color=INK2, lw=0.9, connectionstyle="arc3,rad=-0.1", shrinkA=0,
                                 shrinkB=0))
    note(ax, 62.5, 72.5, "measured directly", color=INK2, ha="center", fs=6.4)
    arrow(ax, (c3["t"][0], y2 + h2), (b3["b"][0] - 2, y1))
    c4 = box(ax, 141, y2 - 1, 32, h2 + 2, "uncertainty budget\nGUM + Monte Carlo\n$d_\\mathrm{ref}$, repeatability,\nCTF, vendor, readout",
             kind="w", fs=6.3, bold_first=True)
    arrow(ax, (c4["l"][0] + 5, y2 + h2 + 1), (b3["r"][0] - 3, y1))
    note(ax, 43, 46.8, "restoration tilts the background:\nbias scales with slope η(k$_0$), window width\n"
         "peak quality Q and estimator support", color=SERIES[1], fs=6.3)
    note(ax, 94.5, 46.8, "certificate route: 3 readings, manual, real space\nthis work: automated, full field, every fringe",
         color=SERIES[0], fs=6.3)

    ax.plot([2, 173], [40.5, 40.5], color="#d9d8d3", lw=0.6)

    ax.text(1.5, 37.5, "b", fontsize=9, fontweight="bold", va="center")
    ax.text(6, 37.5, "measuring the restoration bias: matched peaks on dose-thinned real frames (and synthetic truth)",
            fontsize=7.3, color=INK2, va="center")
    y3, h3 = 17, 12.2
    e1 = box(ax, 2, y3, 27.5, h3, "full-dose raw frame\n2026 Au, 12 frames\n400k–800k", kind="t", fs=6.5, bold_first=True)
    e2 = box(ax, 36, y3 + 7, 30.5, h3 - 1, "reference peaks\nfound once, Q ≥ 30\n(position fixed)", fs=6.5, bold_first=True)
    e3 = box(ax, 36, y3 - 8, 30.5, h3 - 1, "binomial thinning\nretain p = 0.03 … 0.001\n175 … 6 quanta/px", fs=6.5, bold_first=True)
    e4 = box(ax, 74, y3 - 8, 33.5, h3 - 1, "restoration\nP1–P3, BM3D (P4), N2V, N2N\n(P0 = unprocessed)", kind="r",
             fs=6.5, bold_first=True)
    e5 = box(ax, 114.5, y3, 26.5, h3, "re-measure\nsame peaks +\nscratch E2E check", kind="w", fs=6.5, bold_first=True)
    e6 = box(ax, 148, y3, 25, h3, "Δd/d (%)\nrestored vs P0\n+ retention (%)", kind="w", fs=6.5, bold_first=True)
    arrow(ax, e1["r"], e2["l"])
    arrow(ax, e1["r"], e3["l"])
    arrow(ax, e3["r"], e4["l"])
    arrow(ax, e4["r"], e5["l"])
    arrow(ax, e2["r"], e5["l"])
    arrow(ax, e5["r"], e6["l"])
    note(ax, 2, 4.3, "synthetic truth (known spacing): analytic + PSF-correlated lattices, 4 magnifications × 5 doses;"
         " multislice (abTEM) for CTF bounds", color=INK2, fs=6.3)
    return save(fig, "fig1_schematic")


if __name__ == "__main__":
    print(main())
