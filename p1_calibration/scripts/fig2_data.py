import csv
import gzip
import sys

import numpy as np
from matplotlib.patches import Circle, Rectangle

from style import INK2, MUTED, REPO, ROOT, SERIES, WIDTH_2COL, panel_label, plt, save, setup

sys.path.insert(0, str(REPO / "src"))
from jlmetro.io import all_meta, load, select
from jlmetro.spectral import prep_tile

GROUP, SEQ, MAG = "A25b", 11, 500000
N, STEP, QMIN, HW = 128, 64, 30.0, 0.065


def rows(p):
    with open(ROOT / p) as f:
        return list(csv.DictReader(f))


def scalebar(ax, px_nm, nm, x0, y0, h, color="white", label=None):
    L = nm / px_nm
    ax.add_patch(Rectangle((x0, y0), L, h, color=color, lw=0))
    ax.text(x0 + L / 2, y0 - 1.2 * h, label or f"{nm:g} nm", color=color, ha="center", va="bottom", fontsize=7)


def main():
    setup()
    m = [x for x in select(all_meta(), GROUP, MAG) if x["seq"] == SEQ][0]
    img, px = load(m["path"]), m["px_nm"]
    pk = [r for r in csv.DictReader(gzip.open(ROOT / "results/E1_v2_cert25/tiles.csv.gz", "rt"))
          if r["group"] == GROUP and int(r["seq"]) == SEQ]
    for r in pk:
        for k in ("y0", "x0"):
            r[k] = int(r[k])
        for k in ("snr", "phi", "d_dtft", "d_gauss"):
            r[k] = float(r[k])
    acc = [r for r in pk if r["band"] == "111" and r["snr"] >= QMIN and np.isfinite(r["d_gauss"])]
    pi = [r for r in rows("results/E1_v2_cert25/per_image.csv") if r["group"] == GROUP and int(r["seq"]) == SEQ][0]
    pm = [r for r in rows("results/E1_v2_cert25/per_mag.csv") if int(r["mag_k"]) == MAG // 1000][0]
    d111_px = float(pi["d111_band_nm"]) / px

    best = max(acc, key=lambda r: r["snr"])
    y0, x0 = best["y0"], best["x0"]
    tile = img[y0:y0 + N, x0:x0 + N]
    tpk = [r for r in pk if (r["y0"], r["x0"]) == (y0, x0)]

    fig = plt.figure(figsize=(WIDTH_2COL, 100 / 25.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 0.82], hspace=0.42)
    g0 = gs[0].subgridspec(1, 3, wspace=0.42)
    g1 = gs[1].subgridspec(1, 2, width_ratios=[1, 2.1], wspace=0.42)
    aA, aB, aC = (fig.add_subplot(g0[0, j]) for j in range(3))
    aD, aE = fig.add_subplot(g1[0, 0]), fig.add_subplot(g1[0, 1])

    lo, hi = np.percentile(img, [0.5, 99.5])
    aA.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    aA.add_patch(Rectangle((x0, y0), N, N, fill=False, ec=SERIES[3], lw=1.2))
    scalebar(aA, px, 10, 1500, 1880, 28)
    aA.set_axis_off()
    aA.set_title(f"500k, nominal {px * 1000:.1f} pm/px", loc="left", fontsize=7.5, color=INK2)
    panel_label(aA, "a")

    nc = img.shape[0] // STEP
    qmap = np.full((nc, nc), np.nan)
    for r in acc:
        for dy in (0, 1):
            for dx in (0, 1):
                iy, ix = r["y0"] // STEP + dy, r["x0"] // STEP + dx
                if iy < nc and ix < nc:
                    qmap[iy, ix] = np.nanmax([qmap[iy, ix], r["snr"]])
    aB.imshow(np.full_like(qmap, 1.0), cmap="gray", vmin=0, vmax=1.15, extent=(0, img.shape[1], img.shape[0], 0))
    im = aB.imshow(np.log10(qmap), cmap="viridis", vmin=np.log10(QMIN), vmax=3.5,
                   extent=(0, img.shape[1], img.shape[0], 0), interpolation="nearest")
    aB.add_patch(Rectangle((x0, y0), N, N, fill=False, ec=SERIES[3], lw=1.2))
    aB.set_xticks([])
    aB.set_yticks([])
    for s in aB.spines.values():
        s.set_visible(True)
        s.set_color(MUTED)
    cb = fig.colorbar(im, ax=aB, fraction=0.046, pad=0.03)
    cb.set_ticks(np.log10([30, 100, 300, 1000, 3000]))
    cb.set_ticklabels(["30", "100", "300", "1k", "3k"])
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("max Q", fontsize=6.5, labelpad=1)
    cb.outline.set_linewidth(0.4)
    aB.set_title(f"quality map, {len(acc)} peaks", loc="left", fontsize=7.5, color=INK2)
    panel_label(aB, "b")

    lo, hi = np.percentile(tile, [0.5, 99.5])
    aC.imshow(tile, cmap="gray", vmin=lo, vmax=hi, interpolation="lanczos")
    scalebar(aC, px, 1, 8, 116, 3.5)
    aC.set_axis_off()
    aC.set_title(f"tile {N} × {N} px", loc="left", fontsize=7.5, color=INK2)
    panel_label(aC, "c")

    P = np.abs(np.fft.fftshift(np.fft.fft2(prep_tile(tile), s=(2 * N, 2 * N)))) ** 2
    f = np.fft.fftshift(np.fft.fftfreq(2 * N)) / px
    e = (f[0], f[-1], f[-1], f[0])
    aD.imshow(np.log10(P + P.max() * 1e-7), cmap="gray_r", extent=e, interpolation="nearest",
              vmin=np.percentile(np.log10(P), 90), vmax=np.log10(P.max()))
    k111, k200 = 1 / (d111_px * px), 1 / (np.sqrt(3) / 2 * d111_px * px)
    for kc, col, lab, ang in ((k111, SERIES[0], "{111}", -118), (k200, SERIES[1], "{200}", -55)):
        aD.add_patch(Circle((0, 0), kc, fill=False, ec=col, lw=0.7, ls=(0, (2, 2))))
        a_ = np.radians(ang)
        aD.text(kc * np.cos(a_), kc * np.sin(a_) - 0.15, lab, color=col, fontsize=6.5,
                ha="right" if lab == "{111}" else "left", va="bottom")
    for r in tpk:
        kk = 1 / (r["d_dtft"] * px)
        ky, kx = kk * np.sin(np.radians(r["phi"])), kk * np.cos(np.radians(r["phi"]))
        col = SERIES[0] if r["band"] == "111" else SERIES[1]
        for s in (1, -1):
            aD.add_patch(Circle((s * kx, s * ky), 0.6, fill=False, ec=col, lw=1.0))
    lim = 1.35 * k200
    aD.set_xlim(-lim, lim)
    aD.set_ylim(lim, -lim)
    aD.set_xlabel("k$_x$ (nm$^{-1}$)")
    aD.set_ylabel("k$_y$ (nm$^{-1}$)")
    aD.grid(False)
    aD.set_title("|FFT|² of (c), 2× zero-padded", loc="left", fontsize=7.5, color=INK2)
    panel_label(aD, "d")

    phi = np.array([r["phi"] for r in acc])
    d = np.array([r["d_gauss"] for r in acc]) * px
    q = np.array([r["snr"] for r in acc])
    sc = aE.scatter(phi, d, s=5, c=np.log10(q), cmap="viridis", vmin=np.log10(QMIN), vmax=3.5, lw=0, alpha=0.8)
    eps, phi0, d_iso = float(pm["eps_pct"]) / 100, float(pm["phi0_deg"]), float(pi["d_iso_nm"])
    t = np.linspace(0, 180, 361)
    aE.plot(t, d_iso * np.exp(eps * np.cos(2 * np.radians(t - phi0))), color=SERIES[1], lw=1.5,
            label=f"fit: ε = {100 * eps:.2f} %, φ$_0$ = {phi0:.0f}°")
    aE.axhline(d_iso, color=SERIES[1], lw=0.8, ls=(0, (3, 2)), label=f"d$_{{iso}}$ = {d_iso:.4f} nm (this image)")
    aE.set_xlim(0, 180)
    aE.set_xticks(range(0, 181, 30))
    aE.set_xlabel("fringe-normal direction φ (°)")
    aE.set_ylabel("d$_{111}$ at nominal pixel size (nm)")
    aE.set_ylim(np.percentile(d, 0.5) - 0.001, np.percentile(d, 99.5) + 0.006)
    aE.legend(loc="upper right", fontsize=6.5, ncol=2)
    aE.set_title("every accepted {111} peak of (a), coloured by Q (scale in b)", loc="left", fontsize=7.5,
                 color=INK2)
    panel_label(aE, "e")
    print(f"tile (y0, x0) = ({y0}, {x0}); peaks in tile: {[(r['band'], round(r['snr'])) for r in tpk]}; "
          f"accepted {len(acc)}; d range {d.min():.4f}-{d.max():.4f} nm")
    return save(fig, "fig2_data")


if __name__ == "__main__":
    print(main())
