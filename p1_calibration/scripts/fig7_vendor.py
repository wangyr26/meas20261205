import csv
import json

import numpy as np

from style import INK2, MUTED, ROOT, SERIES, WIDTH_2COL, panel_label, plt, save, setup

BATCH_COL = {"A25": SERIES[0], "A25b": SERIES[2]}


def main():
    setup()
    T = json.load(open(ROOT / "results" / "E5" / "transfer.json"))
    S = [r for r in csv.DictReader(open(ROOT / "results" / "E5" / "summary.csv")) if r["applied_times"] == "1"]
    from scipy.ndimage import gaussian_filter1d
    V3 = list(csv.DictReader(open(ROOT / "results" / "E_review_1128" / "cert_diagnostics" / "vendor_extrapolations.csv")))
    v3_exp = {(r["group"], int(r["mag_k"])): float(r["mean_shift_pct"]) for r in V3 if r["model"] == "exp_mtf"}
    v3_exp_beta = {(r["group"], int(r["mag_k"])): json.loads(r["fit_parameters"]) for r in V3 if r["model"] == "exp_mtf"}
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH_2COL, 75 / 25.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a = ax[0]
    a.axvspan(0.065, 0.16, color="#f0efec", lw=0, zorder=0)
    a.text(0.112, 1.6e-3, "Au {111} at\n400k–800k:\ndirect ratio\ncontaminated", ha="center", va="bottom",
           fontsize=6.4, color=MUTED)
    done = set()
    ext_curves = []
    f_ref = None
    for key, v in T.items():
        g, mag_s = key.split("_")
        mag_i = int(mag_s.rstrip("k"))
        f = np.array(v["f"])
        f_ref = f
        R_raw = np.array(v["R"])
        R = R_raw / np.nanmean(R_raw[(f >= 0.25) & (f <= 0.30)])
        a.plot(f, R, color=MUTED, lw=0.6, alpha=0.6, label="direct ratio, per magnification" if not done else None)
        done.add("R")
        for m in ("ext1", "ext2"):
            c_m = np.array(v[m]) ** 2
            ext_curves.append(c_m)
            a.plot(f, c_m, color=SERIES[1], lw=0.7, ls=(0, (3, 2)),
                   label="extrapolated family (0.25–0.45 cyc/px)" if "ext" not in done else None)
            done.add("ext")
        beta = v3_exp_beta.get((g, mag_i))
        if beta is not None:
            lr = np.where(np.isfinite(R_raw) & (R_raw > 0), np.log(np.maximum(R_raw, 1e-12)), np.nan)
            ok = np.isfinite(lr)
            lr_s = np.interp(f, f[ok], gaussian_filter1d(np.interp(f, f[ok], lr[ok]), 1.0)[ok])
            norm = lr_s[(f >= 0.25) & (f <= 0.30)].mean()
            e_exp = beta[0] + beta[1] * f ** 2 + beta[2] * (f ** 2) * np.exp(-(f ** 2) / 0.06)
            h = lr_s.copy()
            h[f < 0.25] = e_exp[f < 0.25] - (e_exp[(f >= 0.25) & (f <= 0.30)].mean() - norm)
            c_exp = np.exp(h - norm)
            ext_curves.append(c_exp)
            a.plot(f, c_exp, color=SERIES[1], lw=0.75, ls=":")
        if g not in done:
            a.plot(f, np.array(v["pooled"]) ** 2, color=BATCH_COL[g], lw=1.8,
                   label=f"pooled estimate, 2025 ({'σ=1, α=0.59' if g == 'A25' else 'σ=1, α=0.55'})")
            done.add(g)
    ext_arr = np.vstack(ext_curves)
    a.fill_between(f_ref, ext_arr.min(axis=0), ext_arr.max(axis=0), color=SERIES[1], alpha=0.13, lw=0, zorder=1)
    top = a.secondary_xaxis("top")
    kk = {int(r["mag_k"]): float(r["k111_cyc_px"]) for r in S}
    top.set_xticks(list(kk.values()))
    top.set_xticklabels([f"{m}k" for m in kk], rotation=90, fontsize=6.4)
    top.tick_params(length=3, pad=1, colors=INK2)
    a.set_yscale("log")
    a.set_ylim(1e-3, 30)
    a.set_xlim(0, 0.5)
    a.set_xlabel("spatial frequency (cyc/px)")
    a.set_ylabel("effective |H|²")
    panel_label(a, "a")

    b = ax[1]
    b.axhspan(-0.32, 0.32, color="#f0efec", lw=0, zorder=0)
    b.axhline(0, color=MUTED, lw=0.6)
    x = np.arange(len(S))
    for i, r in enumerate(S):
        col = BATCH_COL[r["batch"]]
        b.plot([i], [float(r["dd_pooled_pct"])], "o", color=col, ms=5, mec="white", mew=0.6, zorder=3,
               label="pooled estimate" if i == 0 else None)
        for j, m in enumerate(("ext1", "ext2")):
            b.plot([i + 0.14 * (2 * j - 1)], [float(r[f"dd_{m}_pct"])], "o", mfc="none", mec=SERIES[1], ms=4,
                   mew=0.9, zorder=3)
        exp_val = v3_exp.get((r["batch"], int(r["mag_k"])))
        if exp_val is not None:
            b.plot([i], [exp_val], "^", mfc="none", mec=SERIES[1], ms=4.2, mew=0.9, zorder=3)
        b.plot([i], [float(r["dd_measured_pct"])], "x", color=MUTED, ms=4.2, mew=1.0, zorder=2,
               label="direct ratio (contaminated)" if i == 0 else None)
    b.set_xticks(x)
    b.set_xticklabels([f"{r['mag_k']}k\n{'(1, 0.59)' if r['batch'] == 'A25' else '(1, 0.55)'}" for r in S], fontsize=6.5)
    b.set_ylim(-0.55, 0.75)
    b.set_ylabel("Δd/d from the deconvolution (%)")
    b.grid(axis="x", visible=False)
    b.text(len(S) - 0.55, 0.33, "budget interval ±0.32 %", ha="right", va="bottom", fontsize=6.5, color=MUTED)
    panel_label(b, "b")
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.lines import Line2D
    L = lambda **k: Line2D([], [], **k)
    hh = [(L(color=MUTED, lw=0.8), L(ls="", marker="x", color=MUTED, ms=4.2, mew=1.0)),
          (L(color=SERIES[1], lw=0.8, ls=(0, (3, 2))), L(ls="", marker="o", mfc="none", mec=SERIES[1], ms=4, mew=0.9),
           L(ls="", marker="^", mfc="none", mec=SERIES[1], ms=4, mew=0.9)),
          (L(color=BATCH_COL["A25"], lw=1.8), L(ls="", marker="o", color=BATCH_COL["A25"], mec="white", ms=5)),
          (L(color=BATCH_COL["A25b"], lw=1.8), L(ls="", marker="o", color=BATCH_COL["A25b"], mec="white", ms=5))]
    ll = ["direct ratio (contaminated at Au rings)", "extrapolated family (poly1/poly2/exp MTF)",
          "pooled estimate, 2025 (σ=1, α=0.59)", "pooled estimate, 2025 (σ=1, α=0.55)"]
    fig.legend(hh, ll, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.5)}, loc="lower center", ncol=2,
               fontsize=6.6, handlelength=3.3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.14, 1, 1), w_pad=2.0)
    return save(fig, "fig7_vendor")


if __name__ == "__main__":
    print(main())
