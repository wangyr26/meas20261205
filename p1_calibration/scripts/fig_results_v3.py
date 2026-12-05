import csv
import os
import sys

import numpy as np

from style import (EST_COLOR, EST_LABEL, INK2, METHOD_COLOR, METHOD_LABEL, METHOD_MARK, MUTED, ROOT, SERIES,
                   WIDTH_2COL, panel_label, plt, save, setup, threshold_band)

R1 = "results/E_review_round1"
R2 = "results/E_review_round2"
R3 = "results/E_review_1128"
GRIDLIKE = "#d9d8d3"


def rows(p):
    with open(ROOT / p) as f:
        return list(csv.DictReader(f))


def fnum(v):
    return float(v) if v not in ("", "nan", None) else np.nan


def pick(rr, **kw):
    return [r for r in rr if all(str(r[k]) == str(v) for k, v in kw.items())]


def symlog_axis(ax, lin=0.2, ticks=(-1, -0.3, -0.1, 0, 0.1, 0.3, 1, 3)):
    ax.set_yscale("symlog", linthresh=lin, linscale=0.6)
    ax.set_yticks(list(ticks))
    ax.set_yticklabels([f"{t:g}" for t in ticks])


SETS = [("E1_v2_cert25", "cert25", [800, 600, 500, 400], (0.2365, 0.2605), "2025"),
        ("E1_v2_cert26", "cert26", [1000, 800, 600, 500, 400], (0.2205, 0.2640), "2026")]


def cert_row(ax, res, cert_vals, mags, ylim, year, letters, legend):
    pm = {int(r["mag_k"]): r for r in rows(f"results/{res}/per_mag.csv")}
    cc = {int(r["mag_k"]): r for r in rows(f"results/{res}/cert_comparison.csv")}
    man = {int(r["mag_k"]): r for r in rows(f"results/{res}/manual.csv")}
    img = rows(f"results/{res}/per_image.csv")
    a = ax[0]
    for j, mk in enumerate(mags):
        img_mk = [r for r in img if int(r["mag_k"]) == mk]
        d_img = [float(r["d_iso_nm"]) for r in img_mk]
        jit = np.linspace(-0.055, 0.055, len(d_img))
        a.scatter(j - 0.22 + jit, d_img, s=9, color=SERIES[0], alpha=0.55, lw=0, zorder=3)
        if year == "2026" and mk == 1000:
            out_r = [r for r in img_mk if int(r["seq"]) == 20]
            if out_r:
                y_out = float(out_r[0]["d_iso_nm"])
                a.plot(j - 0.22, y_out, "D", ms=4.6, mfc="none", mec=SERIES[0], mew=0.9, zorder=5)
                a.annotate("anomalous", xy=(j - 0.17, y_out), xytext=(j + 0.04, y_out - 0.0004),
                           fontsize=6.0, color=INK2, va="center")
                y_ex = float(np.mean([float(r["d_iso_nm"]) for r in img_mk if int(r["seq"]) != 20]))
                a.plot(j - 0.33, y_ex, "o", ms=4.0, mfc="white", mec=SERIES[0], mew=1.0, zorder=5)
        da, Ua = float(pm[mk]["d_auto_nm"]), float(pm[mk]["U_auto_meas_nm"])
        a.errorbar(j - 0.22, da, yerr=Ua, fmt="o", ms=4.5, color=SERIES[0], mec="white", mew=0.8, capsize=2, lw=1.2,
                   zorder=4, label="automated: per image, mean ± 2(u$_{rep}^2$+u$_{est}^2$)$^{1/2}$" if j == 0 else None)
        cv = cert_vals[mk]
        a.scatter([j + 0.19 + d for d in (-0.035, 0, 0.035)], cv, s=8, color=SERIES[1], alpha=0.6, lw=0, zorder=3)
        dc, Uc = float(cc[mk]["d_cert_nm"]), float(cc[mk]["U_cert_meas_nm"])
        a.errorbar(j + 0.09, dc, yerr=2.1513 * Uc, fmt="none", ecolor=SERIES[1], alpha=0.38, capsize=1.5, lw=0.8,
                   zorder=3, label="certificate 95 % t-interval (±4.30 s$_{cert}$/√3)" if j == 0 else None)
        a.errorbar(j + 0.09, dc, yerr=Uc, fmt="s", ms=4, color=SERIES[1], mec="white", mew=0.8, capsize=2, lw=1.2,
                   zorder=4, label="certificate: 3 readings, mean ± 2 s$_{cert}$/√3" if j == 0 else None)
        mm = float(man[mk]["manual_mean_nm"])
        lo, hi = float(man[mk]["manual_p2_5_nm"]), float(man[mk]["manual_p97_5_nm"])
        a.errorbar(j + 0.34, mm, yerr=[[mm - lo], [hi - mm]], fmt="_", ms=6, color=MUTED, capsize=2, lw=1.0,
                   label="manual-style simulation: mean, 2.5–97.5 %" if j == 0 else None)
    a.set_xticks(range(len(mags)))
    a.set_xticklabels([f"{m}k" if m < 1000 else "1M" for m in mags])
    a.set_xlim(-0.55, len(mags) - 0.45)
    a.set_ylim(*ylim)
    a.set_ylabel("d$_{111}$ at nominal pixel size (nm)")
    a.set_title(f"{year} images, {year} certificate", fontsize=8)
    if legend:
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=6.4)
    a.grid(axis="x", visible=False)
    panel_label(a, letters[0])

    b = ax[1]
    y = np.arange(len(mags))[::-1]
    for i, mk in enumerate(mags):
        da = float(pm[mk]["d_auto_nm"])
        rel = lambda d: 100 * (d / da - 1)
        lo, hi = rel(float(man[mk]["manual_p2_5_nm"])), rel(float(man[mk]["manual_p97_5_nm"]))
        b.plot([lo, hi], [y[i] + 0.18] * 2, color=SERIES[2], lw=4, solid_capstyle="butt", alpha=0.8,
               label="manual-style simulation, 2.5–97.5 %" if (legend and i == 0) else None)
        b.plot([rel(float(man[mk]["manual_mean_nm"]))] * 2, [y[i] + 0.06, y[i] + 0.30], color=INK2, lw=1)
        eps = float(pm[mk]["eps_pct"])
        b.plot([-eps, eps], [y[i] - 0.02] * 2, color=SERIES[6], lw=4, solid_capstyle="butt", alpha=0.8,
               label="single measuring direction, ±ε" if (legend and i == 0) else None)
        dc, Uc = float(cc[mk]["d_cert_nm"]), float(cc[mk]["U_cert_meas_nm"])
        b.errorbar(rel(dc), y[i] - 0.22, xerr=2.1513 * 100 * Uc / da, fmt="none", ecolor=SERIES[1], alpha=0.38,
                   capsize=1.5, lw=0.8)
        b.errorbar(rel(dc), y[i] - 0.22, xerr=100 * Uc / da, fmt="s", ms=4, color=SERIES[1], mec="white", mew=0.8,
                   capsize=2, lw=1.2, label="certificate mean ± 2 s$_{cert}$/√3 (thin: ±4.30)" if (legend and i == 0) else None)
    b.axvline(0, color=SERIES[0], lw=1.0)
    b.text(0.02, 1.0, "automated", transform=b.get_xaxis_transform(), color=SERIES[0], fontsize=6.5, va="bottom")
    b.set_yticks(y)
    b.set_yticklabels([f"{m}k" if m < 1000 else "1M" for m in mags])
    b.set_xlabel("relative to the automated spacing (%)")
    b.grid(axis="y", visible=False)
    if legend:
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=6.4)
    panel_label(b, letters[1])


def fig3_certificate_v3():
    if not os.environ.get("JL_METRO_CERTIFICATE_READINGS"):
        return ROOT / "figures" / "fig3_certificate_v3.pdf"

    sys.path.insert(0, str(ROOT / "experiments"))
    from certificate_input import private_readings

    certificate = {name: private_readings(name, mags) for _, name, mags, _, _ in SETS}
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH_2COL, 136 / 25.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    for r, (res, set_name, mags, ylim, year) in enumerate(SETS):
        cert_row(ax[r], res, certificate[set_name], mags, ylim, year, "ab" if r == 0 else "cd", legend=(r == 1))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.22, wspace=0.28, hspace=0.34)
    return save(fig, "fig3_certificate_v3")


def fig4_dose_v3():
    s = pick(rows(f"{R1}/restat/summary.csv"), part="real", group="pooled", support="pairwise")
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH_2COL, 98 / 25.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.9, 1]))
    meths = ["P1", "P2", "P3", "P4", "N2V-self", "N2N-self"]
    for j, (est, title) in enumerate([("gauss128", "Gauss128 (N = 128 px, primary)"),
                                      ("dtft256", "DTFT256 (N = 256 px, narrow-band)")]):
        a, f = ax[0, j], ax[1, j]
        threshold_band(a)
        for k, m in enumerate(meths):
            rr = sorted(pick(s, method=m, estimator=est), key=lambda r: fnum(r["neq"]))
            x = np.array([fnum(r["neq"]) for r in rr]) * (1 + 0.04 * (k - 2.5))
            y = np.array([fnum(r["shift_mean_pct"]) for r in rr])
            lo = np.array([fnum(r["ci95_lo_pct"]) for r in rr])
            hi = np.array([fnum(r["ci95_hi_pct"]) for r in rr])
            a.errorbar(x, y, yerr=[y - lo, hi - y], color=METHOD_COLOR[m], marker=METHOD_MARK[m], ms=4, lw=1.2,
                       capsize=1.8, mec="white", mew=0.6, label=METHOD_LABEL[m], zorder=3)
            f.plot(x, [100 * fnum(r["retained_fraction"]) for r in rr], color=METHOD_COLOR[m], marker=METHOD_MARK[m],
                   ms=3.6, lw=1.0, mec="white", mew=0.5)
        a.set_xscale("log")
        symlog_axis(a)
        a.set_ylim(-0.6, 4.2)
        a.set_title(title, loc="left", fontsize=8, color=INK2)
        panel_label(a, "ab"[j])
        f.set_ylim(50, 101)
        f.set_xlabel("equivalent quanta per pixel (thinned)")
        panel_label(f, "cd"[j])
    ax[0, 0].set_ylabel("paired shift (%)")
    ax[1, 0].set_ylabel("peaks retained (%)")
    ax[0, 1].legend(loc="upper right", ncol=2, fontsize=6.6)
    ax[0, 0].text(7, 0.13, "±0.2 %", fontsize=6.6, color=MUTED)
    fig.tight_layout(w_pad=1.5, h_pad=0.6)
    return save(fig, "fig4_dose_v3")


def fig5_estimator_v3():
    r = pick(rows(f"{R1}/restat/summary.csv"), part="real", group="pooled", support="pairwise")
    s = pick(rows(f"{R1}/restat/summary.csv"), part="synthetic", support="pairwise")
    old_s = {(z["group"], z["dose"], z["method"], z["estimator"]): z for z in rows("results/E3c/summary.csv")}
    crossed = f"{R2}/crossed_all/summary.csv"
    have_all = os.path.exists(ROOT / crossed)
    c = rows(crossed) if have_all else rows(f"{R1}/crossed/summary.csv")
    mit = pick(rows(f"{R3}/mitigation/mitigation_summary.csv"), group="pooled", method="N2V-self", estimator="bgsub128")
    psnr_traj = pick(rows(f"{R3}/correlated_noise/psnr_fixed_trajectory.csv"), estimator="gauss128")

    fig, ax = plt.subplots(1, 3, figsize=(WIDTH_2COL, 88 / 25.4), gridspec_kw=dict(width_ratios=[1.12, 1.05, 1.08]))
    a = ax[0]
    threshold_band(a)
    for k, est in enumerate(["gauss128", "dtft256", "gpa08", "gpa15", "cent15"]):
        rr = sorted(pick(r, method="N2V-self", estimator=est), key=lambda x: fnum(x["neq"]))
        x = np.array([fnum(z["neq"]) for z in rr]) * (1 + 0.035 * (k - 2))
        y = np.array([fnum(z["shift_mean_pct"]) for z in rr])
        lo = np.array([fnum(z["ci95_lo_pct"]) for z in rr])
        hi = np.array([fnum(z["ci95_hi_pct"]) for z in rr])
        a.errorbar(x, y, yerr=[y - lo, hi - y], color=EST_COLOR[est], marker="o", ms=3.5, lw=1.2, capsize=1.5,
                   mec="white", mew=0.6, label=EST_LABEL[est].replace(" (frozen protocol)", ""))
    if mit:
        neq_map = {"0.03": 175.3, "0.001": 5.84}
        mit_s = sorted(mit, key=lambda z: float(z["p"]))
        xm = np.array([neq_map[z["p"]] for z in mit_s]) * 0.94
        ym = np.array([fnum(z["shift_mean_pct"]) for z in mit_s])
        lom = np.array([fnum(z["ci95_lo_pct"]) for z in mit_s])
        him = np.array([fnum(z["ci95_hi_pct"]) for z in mit_s])
        a.errorbar(xm, ym, yerr=[ym - lom, him - ym], color=EST_COLOR["gauss128"], marker="s", mfc="white",
                   mec=EST_COLOR["gauss128"], ms=4.0, lw=1.1, ls=(0, (3, 2)), capsize=1.5, mew=1.0,
                   label="BgSub128 (levelled)")
    a.set_xscale("log")
    symlog_axis(a, ticks=(0, 0.1, 0.3, 1, 3, 10))
    a.set_ylim(-0.05, 10)
    a.set_xlabel("equivalent quanta per pixel")
    a.set_ylabel("paired shift (%)")
    a.set_title("Noise2Void: estimators & mitigation", loc="left", fontsize=8, color=INK2)
    fig.legend(*a.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=2,
               fontsize=6.4, title="panel (a): estimator", title_fontsize=6.5)
    panel_label(a, "a")

    b = ax[1]
    threshold_band(b)
    support = "all_estimators" if have_all else "all_methods_estimators"
    meths = ["P1", "P4", "N2V-self", "N2N-self"] if have_all else ["P1", "P4"]
    ests = ["gauss128", "dtft128", "gauss256", "dtft256"]
    for k, m in enumerate(meths):
        rr = [pick(c, p="0.001", group="pooled", method=m, estimator=e, support=support)[0] for e in ests]
        x = np.arange(4) + 0.12 * (k - (len(meths) - 1) / 2)
        y = np.array([fnum(z["shift_mean_pct"]) for z in rr])
        lo = np.array([fnum(z["ci95_lo_pct"]) for z in rr])
        hi = np.array([fnum(z["ci95_hi_pct"]) for z in rr])
        b.errorbar(x, y, yerr=[y - lo, hi - y], color=METHOD_COLOR[m], marker=METHOD_MARK[m], ms=4.2, lw=0,
                   elinewidth=1.2, capsize=1.5, mec="white", mew=0.6, label=METHOD_LABEL[m])
    b.set_xticks(range(4))
    b.set_xticklabels(["G128", "D128", "G256", "D256"])
    b.set_xlabel("estimator (G Gauss, D DTFT), N")
    symlog_axis(b, ticks=(0, 0.1, 0.3, 1, 3))
    b.set_ylim(-0.05, 3)
    b.set_ylabel("paired shift (%)")
    b.set_title("2×2 common peaks, ≈6 q/px", loc="left", fontsize=8, color=INK2)
    b.grid(axis="x", visible=False)
    panel_label(b, "b")

    d = ax[2]
    threshold_band(d)
    for m in ["P1", "P2", "P3", "P4", "N2V-self", "N2N-self"]:
        rr = pick(s, method=m, estimator="gauss128")
        ps = [fnum(old_s[(z["group"], z["dose"], m, "gauss128")]["psnr_gain"]) for z in rr]
        d.scatter(ps, [fnum(z["shift_mean_pct"]) for z in rr], s=13, color=METHOD_COLOR[m], marker=METHOD_MARK[m],
                  alpha=0.55, edgecolor="white", linewidth=0.4, zorder=2, label=METHOD_LABEL[m])
    for m_tr in ("P1", "P4", "N2V-self"):
        tr = [z for z in psnr_traj if z["method"] == m_tr]
        tr.sort(key=lambda z: float(z["value"]))
        d.plot([fnum(z["psnr_gain_db_mean"]) for z in tr], [fnum(z["shift_pct_mean"]) for z in tr],
               color=METHOD_COLOR[m_tr], lw=1.25, ls="-", marker="o", ms=2.2, mec="white", mew=0.35, zorder=4)
    symlog_axis(d, lin=0.2, ticks=(-0.2, 0, 0.2, 0.5, 1, 2, 4))
    d.set_ylim(-0.32, 4.3)
    d.set_xlabel("PSNR gain (dB)")
    d.set_ylabel("paired shift (%)")
    d.set_title("synthetic PSNR vs shift (Gauss128)", loc="left", fontsize=8, color=INK2)
    d.text(0.04, 0.95, "lines: fixed 400k, 10 q/px\nsmoothing-strength scan", transform=d.transAxes,
           fontsize=5.9, color=INK2, va="top")
    fig.legend(*d.get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.99, 0.0), ncol=3,
               fontsize=6.4, title="panels (b, c): restoration", title_fontsize=6.5)
    panel_label(d, "c")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.36, wspace=0.37)
    return save(fig, "fig5_estimator_v3")


def fig6_mechanism_v3():
    ep_rows = [r for r in rows(f"{R3}/ep_extended/ep_p1_p2_p3_cells.csv")
               if r["estimator"] in ("gauss128", "dtft128", "gauss256", "dtft256")]
    quality_bins = rows("results/E3d/partB_figure6_bins.csv")

    fig, ax = plt.subplots(1, 3, figsize=(WIDTH_2COL, 66 / 25.4))
    a = ax[0]
    lim = (-0.14, 0.16)
    grid_line = np.linspace(lim[0], lim[1], 300)
    a.plot(grid_line, grid_line, color=MUTED, lw=0.9, ls="--", zorder=1, label="1:1 line")
    for flt_name, col, mk_s, lab in (
        ("P1", SERIES[0], "o", "P1 Gaussian (59/64)"),
        ("P2", SERIES[1], "s", "P2 Wiener (60/64)"),
        ("P3", SERIES[2], "^", "P3 passband (60/64)"),
    ):
        rr = [x for x in ep_rows if x["filter"] == flt_name]
        x = np.array([fnum(u["ep_shift_pct"]) for u in rr])
        y = np.array([fnum(u["mc_shift_mean_pct"]) for u in rr])
        lo = np.array([fnum(u["mc_ci95_lo_pct"]) for u in rr])
        hi = np.array([fnum(u["mc_ci95_hi_pct"]) for u in rr])
        a.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], fmt=mk_s, ms=2.8,
                   color=col, mec="white", mew=0.35, elinewidth=0.7, capsize=0, label=lab, zorder=3)
    a.set_xscale("symlog", linthresh=0.01, linscale=0.6)
    a.set_yscale("symlog", linthresh=0.01, linscale=0.6)
    ticks_ep = [-0.1, -0.02, 0, 0.02, 0.1]
    a.set_xticks(ticks_ep)
    a.set_xticklabels([f"{t:g}" for t in ticks_ep])
    a.set_yticks(ticks_ep)
    a.set_yticklabels([f"{t:g}" for t in ticks_ep])
    a.set_xlim(*lim)
    a.set_ylim(*lim)
    a.set_xlabel("expected-spectrum prediction (%)")
    a.set_ylabel("Monte Carlo paired shift (%)")
    a.set_title("controlled tile: P1, P2 and P3", loc="left", fontsize=8, color=INK2)
    a.legend(loc="upper left", fontsize=6.1, borderaxespad=0.25, handletextpad=0.35)
    panel_label(a, "a")

    dose_col = {"0.03": SERIES[0], "0.01": SERIES[2], "0.003": SERIES[3], "0.001": SERIES[1]}
    for j, meth in enumerate(["P1", "N2V-self"]):
        b = ax[1 + j]
        for p, col in dose_col.items():
            bins = [row for row in quality_bins if float(row["p"]) == float(p) and row["method"] == meth]
            qq = [fnum(row["q_median"]) for row in bins]
            yy = [fnum(row["shift_mean_pct"]) for row in bins]
            ee = [fnum(row["se_pct"]) for row in bins]
            b.errorbar(qq, yy, yerr=ee, color=col, marker="o", ms=3, lw=1.2, capsize=1, mec="white", mew=0.5,
                       label=f"p = {p}")
        b.set_xscale("log")
        b.set_yscale("log")
        b.set_ylim(5e-3, 8)
        b.set_xlim(2, 3000)
        if j == 1:
            b.tick_params(labelleft=False)
            b.legend(loc="upper right", fontsize=6.4, title="dilution", title_fontsize=6.4,
                     handlelength=1.5, borderaxespad=0.2)
        else:
            b.set_ylabel("mean shift in Q bin (%)")
        b.set_xlabel("peak quality Q (thinned tile)")
        b.set_title(f"real, per peak: {METHOD_LABEL[meth]}", loc="left", fontsize=8, color=INK2)
        panel_label(b, "bc"[j])
    fig.tight_layout(w_pad=1.2)
    return save(fig, "fig6_mechanism_v3")


def fig8_budget_v3():
    c_old = pick(rows(f"{R1}/budget/components.csv"), year="2025", bounds="observed_range_outward")
    bud_up = rows(f"{R3}/cert_diagnostics/budgets_upgraded.csv")
    cmp_up = rows(f"{R3}/cert_diagnostics/comparisons_upgraded.csv")
    cur_rows = {int(r["mag_k"]): r for r in rows(f"{R3}/cert_diagnostics/cursor_quantization.csv") if r["set"] == "cert25"}
    pm25 = {int(r["mag_k"]): r for r in rows("results/E1_v2_cert25/per_mag.csv")}

    names = {
        "d_ref": "reference value d$_{ref}$",
        "rep_auto": "repeatability, automated",
        "rep_cert": "repeatability, 3 values",
        "est": "estimator agreement",
        "sel": "fringe selection",
        "manual_read": "manual cursor + region",
        "aniso_1dir": "single-dir. anisotropy",
        "ctf": "CTF, full field",
        "ctf_protocol": "CTF, manual vs full field",
        "vendor": "vendor deconvolution",
        "comb": "combined u$_c$(K)",
    }
    order = list(names)
    mags = [800, 600, 500, 400]
    fig = plt.figure(figsize=(WIDTH_2COL, 146 / 25.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1], hspace=0.58,
                          left=0.185, right=0.985, top=0.955, bottom=0.14)
    gs_b = gs[1, :].subgridspec(1, 2, wspace=0.28)
    budgets = [
        ("cert_plus", "cert+ (conditional)", SERIES[3]),
        ("cert_plusplus", "cert++ (symmetric)", SERIES[1]),
        ("auto_real_est", "automated (this work)", SERIES[0]),
    ]
    y = np.arange(len(order))[::-1].astype(float)
    y[-1] -= 1.45

    for j, mk in enumerate(mags):
        a = fig.add_subplot(gs[0, j])
        base_auto = {z["component"]: fnum(z["gum_standard_u_pct"])
                     for z in c_old if int(z["mag_k"]) == mk and z["budget"] == "auto"}
        base_cp = {z["component"]: fnum(z["gum_standard_u_pct"])
                   for z in c_old if int(z["mag_k"]) == mk and z["budget"] == "cert_full"}
        base_auto["vendor"] = 0.32 / np.sqrt(3)
        base_auto["est"] = 0.07 / np.sqrt(3)
        base_cp["vendor"] = 0.32 / np.sqrt(3)
        cur = cur_rows[mk]
        u_cur = float(cur["one_px_span_pct"]) / np.sqrt(3)
        u_reg = abs(100.0 * (float(cur["proxy_mean_nm"]) / float(pm25[mk]["d_auto_nm"]) - 1.0)) / np.sqrt(3)
        base_cpp = dict(base_cp)
        base_cpp["manual_read"] = float(np.hypot(u_cur, u_reg))
        base_cpp["aniso_1dir"] = float(pm25[mk]["eps_pct"]) / np.sqrt(2)

        comp_maps = {"cert_plus": base_cp, "cert_plusplus": base_cpp, "auto_real_est": base_auto}
        for k, (bname, lab, col) in enumerate(budgets):
            v = dict(comp_maps[bname])
            v["comb"] = fnum(pick(bud_up, year="2025", mag_k=mk, subset="all_frames", budget=bname)[0]["u_rel_pct"])
            vals = np.array([v.get(n, np.nan) for n in order])
            ok = np.isfinite(vals)
            off = np.where(np.arange(len(order)) == len(order) - 1, 0.92, 0.26) * (1 - k)
            h_vec = np.where(np.arange(len(order)) == len(order) - 1, 0.56, 0.24)
            a.barh(y[ok] + off[ok], vals[ok], height=h_vec[ok], color=col, edgecolor="white", linewidth=0.5,
                   label=lab if j == 0 else None)
            a.text(vals[-1] + 0.03, y[-1] + off[-1], f"{vals[-1]:.2f}", va="center", fontsize=6.1, color=INK2)
        a.axhline(y[-2] - 0.72, color=MUTED, lw=0.5)
        a.set_title(f"2025, {mk}k", fontsize=8)
        a.set_xlim(0, 1.62)
        a.set_xticks([0, 0.5, 1.0, 1.5])
        a.grid(axis="y", visible=False)
        a.set_xlabel("u$_{rel}$ (%)")
        a.set_yticks(y)
        a.set_yticklabels([names[n] for n in order] if j == 0 else [], fontsize=6.8)
        a.set_ylim(y[-1] - 1.55, y[0] + 0.65)
        if j == 0:
            panel_label(a, "a")
            a.legend(loc="upper center", bbox_to_anchor=(2.25, -0.25), ncol=3, fontsize=6.6)

    for jj, (year, mk_list) in enumerate((("2025", [800, 600, 500, 400]), ("2026", [1000, 800, 600, 500, 400]))):
        b = fig.add_subplot(gs_b[0, jj])
        yy = np.arange(len(mk_list))[::-1]
        for i, mk in enumerate(mk_list):
            cp = pick(cmp_up, year=year, mag_k=mk, subset="all_frames", mode="cert_plus_base")[0]
            cpp = pick(cmp_up, year=year, mag_k=mk, subset="all_frames", mode="cert_plusplus_symmetric")[0]
            x0 = fnum(cp["delta_lnK_pct"])
            b.plot([fnum(cpp["envelope_lo_pct"]), fnum(cpp["envelope_hi_pct"])], [yy[i]] * 2,
                   color=GRIDLIKE, lw=6.5, solid_capstyle="butt", zorder=1,
                   label="cert++ scenario envelope" if i == 0 else None)
            b.errorbar(x0, yy[i] + 0.20,
                       xerr=[[x0 - fnum(cp["gum_lo_pct"])], [fnum(cp["gum_hi_pct"]) - x0]],
                       fmt="o", ms=3.2, color=SERIES[3], mec="white", mew=0.5, capsize=1.8, lw=1.1, zorder=3,
                       label="cert+ GUM 95 %" if i == 0 else None)
            b.errorbar(x0, yy[i],
                       xerr=[[x0 - fnum(cpp["gum_lo_pct"])], [fnum(cpp["gum_hi_pct"]) - x0]],
                       fmt="s", ms=3.2, color=SERIES[0], mec="white", mew=0.5, capsize=1.8, lw=1.1, zorder=4,
                       label="cert++ GUM 95 %" if i == 0 else None)
            b.errorbar(x0, yy[i] - 0.20,
                       xerr=[[x0 - fnum(cpp["student_lo_pct"])], [fnum(cpp["student_hi_pct"]) - x0]],
                       fmt="^", ms=3.2, color=SERIES[1], mec="white", mew=0.5, capsize=1.8, lw=1.1, zorder=3,
                       label="cert++ Student-log 95 %" if i == 0 else None)
            b.text(0.99, yy[i] + 0.31, f"{cp['scenarios_excl_0']} | {cpp['scenarios_excl_0']}",
                   transform=b.get_yaxis_transform(), va="center", ha="right", fontsize=6.0, color=INK2)
        b.axvline(0, color=MUTED, lw=0.8)
        b.set_yticks(yy)
        b.set_yticklabels([f"{m}k" if m < 1000 else "1M" for m in mk_list])
        b.set_xlabel("100 ln(K$_{auto}$/K$_{cert}$) (%)")
        b.set_title(f"{year}: 95 % intervals (cert+ | cert++ excl. 0)", loc="left", fontsize=7.6, color=INK2)
        b.set_ylim(-0.65, len(mk_list) - 0.35)
        b.grid(axis="y", visible=False)
        if jj == 0:
            panel_label(b, "b")
            fig.legend(*b.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.54, 0.0), ncol=4,
                       fontsize=6.4)
        else:
            panel_label(b, "c")
    return save(fig, "fig8_budget_v3")


if __name__ == "__main__":
    setup()
    todo = sys.argv[1:] or ["fig3_certificate_v3", "fig4_dose_v3", "fig5_estimator_v3", "fig6_mechanism_v3",
                            "fig8_budget_v3"]
    for name in todo:
        print(globals()[name]())
