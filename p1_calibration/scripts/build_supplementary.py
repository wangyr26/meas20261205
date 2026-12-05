import csv
import math
import re
from pathlib import Path

import numpy as np

from style import (EST_COLOR, INK2, METHOD_COLOR, METHOD_LABEL, METHOD_MARK, MUTED, ROOT, SERIES,
                   WIDTH_2COL, panel_label, plt, save, setup)

R1 = ROOT / "results/E_review_round1"
R2 = ROOT / "results/E_review_round2"
R3 = ROOT / "results/E_review_1128"
MS = ROOT / "manuscript"


def read_csv(p):
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pick(rows, **kw):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def flt(v):
    return float(v) if v not in ("", "nan", "NaN", None) else float("nan")


def tnum(s):
    return re.sub(r"-(?=\d)", "${-}$", s)


def fmt_v(v, d=3, signed=False):
    if math.isnan(v):
        return "---"
    if round(v, d) == 0:
        v = 0.0
    s = f"{v:+.{d}f}" if (signed and v != 0.0) else f"{v:.{d}f}"
    return tnum(s)


def mag_s(mk):
    if str(mk) == "pooled_12" or str(mk) == "pooled":
        return "pooled"
    m = int(float(mk))
    return f"{m}k" if m < 1000 else "1M"


def build_si_figures():
    setup()
    nps = read_csv(R3 / "correlated_noise/detector_nps_radial.csv")
    vmr = pick(read_csv(R3 / "correlated_noise/detector_vmr_summary.csv"), group="pooled")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH_2COL, 68 / 25.4), gridspec_kw=dict(width_ratios=[1.2, 1]))
    a = ax[0]
    a.axvspan(0.30, 0.50, color="#f0efec", lw=0, zorder=0)
    a.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter, NullLocator
    for grp, col, lw, lab in (
        ("800", SERIES[2], 0.9, "800k"),
        ("600", SERIES[3], 0.9, "600k"),
        ("500", SERIES[5], 0.9, "500k"),
        ("400", SERIES[1], 0.9, "400k"),
        ("pooled", SERIES[0], 1.8, "pooled (15 frames)"),
    ):
        rr = [r for r in nps if r["group"] == grp]
        if rr:
            a.plot([flt(r["f_cyc_px"]) for r in rr], [flt(r["median_nps_norm"]) for r in rr],
                   color=col, lw=lw, label=lab)
    a.set_yscale("log")
    a.set_xlim(0.05, 0.50)
    a.set_ylim(0.7, 300)
    a.set_xlabel("spatial frequency (cyc/px)")
    a.set_ylabel("normalized radial NPS")
    a.set_title("2026 raw flat tiles (norm. 0.42–0.50 cyc/px)", loc="left", fontsize=8, color=INK2)
    a.text(0.40, 1.35, "0.30–0.50 cyc/px:\npooled p-p 1.98 %", fontsize=6.3, color=INK2, ha="center")
    a.legend(loc="upper right", fontsize=6.2, ncol=2)
    panel_label(a, "a")

    b = ax[1]
    vmr_s = sorted(vmr, key=lambda r: float(r["p"]), reverse=True)
    xp = np.arange(len(vmr_s))
    med = np.array([flt(r["median_vmr"]) for r in vmr_s])
    mn = np.array([flt(r["mean_vmr"]) for r in vmr_s])
    lo = np.array([flt(r["ci_lo"]) for r in vmr_s])
    hi = np.array([flt(r["ci_hi"]) for r in vmr_s])
    b.axhline(1.0, color=MUTED, lw=0.8, ls="--")
    b.errorbar(xp - 0.08, mn, yerr=[mn - lo, hi - mn], fmt="o", ms=4, color=SERIES[0], mec="white", mew=0.6,
               capsize=2, lw=1.1, label="frame mean ± 95 % CI")
    b.plot(xp + 0.10, med, "s", ms=4, color=SERIES[1], mec="white", mew=0.6, label="frame median")
    b.set_xticks(xp)
    b.set_xticklabels([r["p"].rstrip("0").rstrip(".") if "." in r["p"] else r["p"] for r in vmr_s])
    b.set_xlabel("binomial retention fraction p")
    b.set_ylabel("high-frequency VMR (0.42–0.50 cyc/px)")
    b.set_title("variance-to-mean ratio across dilutions", loc="left", fontsize=8, color=INK2)
    b.legend(loc="upper right", fontsize=6.4)
    b.grid(axis="x", visible=False)
    panel_label(b, "b")
    fig.tight_layout(w_pad=1.6)
    save(fig, "fig_s1_nps_vmr")

    qc = read_csv(R3 / "q_threshold/q_threshold_curves.csv")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH_2COL, 68 / 25.4), sharey=True)
    for idx_p, (ds, title) in enumerate([("cert26", "2026 raw frames (800k–400k mean)"),
                                         ("syn_ctf", "CTF-modulated synthetic polycrystals")]):
        p_ax = ax[idx_p]
        p_ax.axhline(0, color=MUTED, lw=0.8, ls="--")
        for var, col, mk, lab in (
            ("gauss128", SERIES[0], "o", "Gauss128"),
            ("gauss128_spatial_fixed", SERIES[2], "s", "Gauss128 (fixed spatial)"),
            ("whframe128", SERIES[1], "^", "Gauss128 (frame whitened)"),
            ("dtft256", SERIES[3], "D", "DTFT256"),
        ):
            sub = [r for r in qc if r["dataset"] == ds and r["variant"] == var and int(r["mag_k"]) in (800, 600, 500, 400)]
            q_vals = sorted({int(float(r["qmin"])) for r in sub})
            xs, ys = [], []
            for qv in q_vals:
                vals = [flt(r["shift_vs_q30_pct"]) for r in sub if int(float(r["qmin"])) == qv]
                vals = [v for v in vals if not math.isnan(v)]
                if len(vals) >= 3:
                    xs.append(qv)
                    ys.append(float(np.mean(vals)))
            if xs:
                p_ax.plot(xs, ys, marker=mk, ms=3.8, lw=1.2, color=col, mec="white", mew=0.5, label=lab)
        p_ax.set_xscale("log")
        p_ax.set_xticks([15, 30, 50, 100, 200, 500])
        p_ax.set_xticklabels(["15", "30", "50", "100", "200", "500"])
        p_ax.xaxis.set_minor_locator(NullLocator())
        p_ax.xaxis.set_minor_formatter(NullFormatter())
        p_ax.set_xlabel("minimum quality gate $Q_{\\min}$")
        p_ax.set_title(title, loc="left", fontsize=8, color=INK2)
        if idx_p == 0:
            p_ax.set_ylabel("shift relative to $Q_{\\min}=30$ (%)")
            p_ax.legend(loc="lower left", fontsize=6.3)
        panel_label(p_ax, "ab"[idx_p])
    ax[0].set_ylim(-1.15, 0.35)
    fig.tight_layout(w_pad=1.4)
    save(fig, "fig_s2_q_curves")

    pp = read_csv(R3 / "net_robustness/prior_pull_summary.csv")
    tr = read_csv(R3 / "correlated_noise/psnr_fixed_trajectory.csv")
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH_2COL, 70 / 25.4))
    a = ax[0]
    a.axhline(0, color=MUTED, lw=0.8, ls="--")
    a.axhline(1, color=MUTED, lw=0.6, ls=":")
    for reg, meth, col, mk, ls, lab in (
        ("cross_mag", "N2V-cross", SERIES[0], "o", "-", "N2V (13.6 → 6.9 px)"),
        ("cross_mag", "MSE-cross", SERIES[1], "s", "-", "Supervised MSE (13.6 → 6.9 px)"),
        ("plus5pct", "N2V-cross", SERIES[0], "^", "--", "N2V (400k, +5 % period)"),
        ("plus5pct", "MSE-cross", SERIES[1], "D", "--", "Supervised MSE (400k, +5 % period)"),
    ):
        rr = [r for r in pp if r["scenario"] == reg and r["method"] == meth and r["estimator"] == "Directional256"
              and int(r["test_mag"]) == 400000]
        rr.sort(key=lambda r: float(r["dose"]))
        if rr:
            a.plot([flt(r["dose"]) for r in rr], [flt(r["kappa_mean"]) for r in rr],
                   color=col, marker=mk, ms=4, lw=1.2, ls=ls, mec="white", mew=0.5, label=lab)
    a.set_xscale("log")
    a.set_xticks([3, 10, 30, 100])
    a.set_xticklabels(["3", "10", "30", "100"])
    a.xaxis.set_minor_locator(NullLocator())
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_ylim(-0.08, 1.08)
    a.set_xlabel("test dose (quanta/px)")
    a.set_ylabel("prior-pull coefficient κ")
    a.set_title("out-of-sample period-mismatch test", loc="left", fontsize=8, color=INK2)
    a.legend(loc="upper right", fontsize=6.1)
    panel_label(a, "a")

    b = ax[1]
    b.axhspan(-0.2, 0.2, color="#f0efec", lw=0, zorder=0)
    b.axhline(0, color=MUTED, lw=0.7)
    for m_tr, lab_m in (("P4", "BM3D"), ("N2V-self", "N2V"), ("P1", "Gaussian")):
        for est, ls, mk_e in (("gauss128", "-", "o"), ("bgsub128", "--", "s"), ("dtft256", ":", "^")):
            rr = [r for r in tr if r["method"] == m_tr and r["estimator"] == est]
            rr.sort(key=lambda r: float(r["value"]))
            b.plot([flt(r["psnr_gain_db_mean"]) for r in rr], [flt(r["shift_pct_mean"]) for r in rr],
                   color=METHOD_COLOR[m_tr], ls=ls, marker=mk_e, ms=3.0, lw=1.0)
    leg_handles = [
        Line2D([0], [0], color=METHOD_COLOR["P4"], lw=1.3, label="BM3D"),
        Line2D([0], [0], color=METHOD_COLOR["N2V-self"], lw=1.3, label="Noise2Void"),
        Line2D([0], [0], color=METHOD_COLOR["P1"], lw=1.3, label="Gaussian blur"),
        Line2D([0], [0], color=INK2, ls="-", marker="o", ms=3.0, lw=1.0, label="Gauss128"),
        Line2D([0], [0], color=INK2, ls="--", marker="s", ms=3.0, lw=1.0, label="GaussBgSub128"),
        Line2D([0], [0], color=INK2, ls=":", marker="^", ms=3.0, lw=1.0, label="DTFT256"),
    ]
    b.set_yscale("symlog", linthresh=0.2, linscale=0.6)
    b.set_yticks([0, 0.2, 0.5, 1, 2, 4])
    b.set_yticklabels(["0", "0.2", "0.5", "1", "2", "4"])
    b.yaxis.set_minor_locator(NullLocator())
    b.set_ylim(-0.05, 4.5)
    b.set_xlabel("PSNR gain over P0 (dB)")
    b.set_ylabel("paired shift (%)")
    b.set_title("fixed 400k, 10 q/px smoothing scan", loc="left", fontsize=8, color=INK2)
    b.legend(handles=leg_handles, loc="upper left", fontsize=5.8, ncol=2, columnspacing=0.8)
    panel_label(b, "b")
    fig.tight_layout(w_pad=1.5)
    save(fig, "fig_s3_prior_psnr")


def build_supplementary_tex():
    ep_sum = read_csv(R3 / "ep_extended/ep_summary_by_filter.csv")
    ep_r1_out = [r for r in read_csv(R3 / "ep_extended/round1_p1_64cells_audit.csv") if r["in_ci95"] == "False"]
    q_dil = read_csv(R3 / "ep_extended/q_slope_dilution_simulation.csv")
    ep_scr = read_csv(R3 / "ep_extended/predeployment_screening_demo.csv")

    nps_flat = read_csv(R3 / "correlated_noise/detector_nps_flatness.csv")
    vmr_sum = pick(read_csv(R3 / "correlated_noise/detector_vmr_summary.csv"), group="pooled")
    corr_all = pick(read_csv(R3 / "correlated_noise/correlated_noise_summary.csv"), q_bin="all")
    corr_qbin = [r for r in read_csv(R3 / "correlated_noise/correlated_noise_summary.csv")
                 if (r["mag_k"] == "800" and r["dose_eq_quanta_px"] == "6.0" and r["q_bin"] == "[15, 30)" and r["estimator"] == "gauss128")
                 or (r["mag_k"] == "400" and r["dose_eq_quanta_px"] == "6.0" and r["q_bin"] == "[0, 15)" and r["estimator"] == "gauss128")]

    inv41 = read_csv(R3 / "cert_diagnostics/per_image_41_inventory.csv")
    q_adj = read_csv(R3 / "q_threshold/q_threshold_adjudication.csv")
    cur_q = read_csv(R3 / "cert_diagnostics/cursor_quantization.csv")
    hyp_s = read_csv(R3 / "cert_diagnostics/hyperparameter_sensitivity.csv")

    rest_pm = [r for r in read_csv(R1 / "restat/summary.csv")
               if r["part"] == "real" and r["group"] != "pooled" and r["support"] == "pairwise"
               and r["estimator"] in ("gauss128", "dtft256") and r["dose"] in ("0.03", "0.001")]
    lmm = read_csv(R3 / "net_robustness/lmm_mixed_model.csv")
    mit_all = read_csv(R3 / "mitigation/mitigation_summary.csv")
    e2e = read_csv(R3 / "end_to_end/end_to_end_decomposition.csv")
    ret3 = read_csv(R3 / "end_to_end/retention_3stage_decomposition.csv")
    drop_s = read_csv(R3 / "end_to_end/dtft_dropped_subset_shifts.csv")
    wt_s = read_csv(R3 / "end_to_end/within_image_weighting_sensitivity.csv")
    syn_p0 = [r for r in read_csv(R3 / "end_to_end/synthetic_p0_and_total_bias.csv")
              if r["dose_q_px"] in ("3", "10", "300") and r["method"] in ("P1", "P4", "N2V-self", "N2N-self")]

    seeds5 = read_csv(R3 / "net_robustness/five_seeds_summary.csv")
    reg_cmp = read_csv(R3 / "net_robustness/training_regime_comparison.csv")
    cap_s = read_csv(R3 / "net_robustness/steps_channels_sensitivity.csv")
    pp_sum = [r for r in read_csv(R3 / "net_robustness/prior_pull_summary.csv")
              if r["method"] in ("N2V-cross", "MSE-cross") and r["estimator"] in ("Directional256", "Gauss128", "DTFT256")]
    spear = read_csv(R3 / "correlated_noise/psnr_e3c_spearman.csv")

    go_sum = [r for r in read_csv(R2 / "gain_offset/summary.csv")
              if r["group"] == "pooled" and r["estimator"] in ("gauss128", "dtft256")]
    vend_ext = read_csv(R3 / "cert_diagnostics/vendor_extrapolations.csv")
    bud_up = read_csv(R3 / "cert_diagnostics/budgets_upgraded.csv")
    cmp_up = read_csv(R3 / "cert_diagnostics/comparisons_upgraded.csv")

    tex = []
    A = tex.append

    A(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=20mm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{microtype}
\usepackage{caption}
\usepackage[hidelinks,colorlinks=true,linkcolor=blue,citecolor=blue,urlcolor=blue]{hyperref}

\graphicspath{{../figures/}}
\captionsetup{font=small,labelfont=bf}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\theequation}{S\arabic{equation}}

\newcommand{\NMIfull}{a national metrology institute (NMI)}
\newcommand{\NMIshort}{NMI}
\newcommand{\CRMname}{a certified sputtered polycrystalline gold film}
\newcommand{\CRMcode}{certified}
\newcommand{\TEMcamera}{200~kV field-emission TEM, bottom-mounted scintillator CMOS camera}

\begin{document}

\begin{center}
  {\LARGE\bfseries Supplementary Material\par}
  \vspace{0.5em}
  {\large\bfseries Image-analysis effects in lattice-based TEM magnification calibration\par}
  \vspace{0.6em}
  {\normalsize Anonymous Authors\par}
\end{center}

\vspace{0.5em}
\tableofcontents
\newpage
""")

    A(r"""\section{Expected-Spectrum Derivation, Validation and Pre-Deployment Screening}\label{sec:S1}

\subsection{First-order derivation of the filtered-background shift}\label{sec:S1-deriv}
Consider a radial slice of the expected Hann-windowed power spectrum $\bar{S}(k)=\mathrm{E}[S(k)]$ across an isolated Bragg reflection centered at $k_0>0$ ($\text{cycles px}^{-1}$). Before spatial filtering, write $\bar{S}_0(k) = P_{\mathrm{sig}}(k) + B_0(k)$, where $P_{\mathrm{sig}}(k) = S_0\exp[-(k-k_0)^2/(2w^2)]$ has peak signal power $S_0$, post-windowing radial variance $w^2 = w_A^2 + w_W^2$ combines intrinsic Gaussian grain-envelope variance $w_A^2 = 1/(8\pi^2 L^2)$ with Hann-window mainlobe variance $w_W^2$, and the pre-filter noise floor is locally flat ($B_0'(k_0)\approx 0$). When a smooth, isotropic zero-phase transfer $H(k)$ acts on the full frame prior to tile cropping, window convolution broadens the filtered signal envelope over $w_W^2$ while multiplying the stationary background by $|H(k)|^2$ up to $O(N^{-1})$ boundary terms:
\begin{equation}
  \bar{S}(k) \approx |H(k_0)|^2\left\{S_0\exp\!\left[-\frac{(k-k_0-\eta w_A^2)^2}{2w^2}\right]
  + B_0(k_0)\bigl[1 + \eta(k-k_0)\bigr]\right\}, \qquad
  \eta = \left.\frac{\mathrm{d}\ln|H(k)|^2}{\mathrm{d}k}\right|_{k_0}.
  \label{eq:S-ep-slice}
\end{equation}
Differentiating Eq.~(\ref{eq:S-ep-slice}) with respect to $k$ at $k = k_0 + \delta k$ for $|\eta\delta k|\ll 1$ and $Q_{\mathrm{th}} = S_0/B_0(k_0) \gg |\eta|w$ gives $-(S_0/w^2)(\delta k - \eta w_A^2) + \eta B_0(k_0) \approx 0$, so $\delta k \approx \eta(w_A^2 + w^2/Q_{\mathrm{th}})$. Converting reciprocal shift to relative spacing shift via $\Delta d/d = -\delta k/k_0 + O((\delta k/k_0)^2)$ yields the closed-form scaling law in Eq.~(4) of the main manuscript. This expression assumes an isolated reflection far from DC, locally log-linear $|H(k)|^2$ across $\pm 2w$, isotropic noise within the peak patch, and high effective SNR so second-order periodogram-variance bias $O(Q_{\mathrm{th}}^{-1})$ between $\mathrm{E}[T(S)]$ and $T(\mathrm{E}[S])$ remains small.

\subsection{Exact two-dimensional windowed covariance and nonlinear plug-in approximation}
In Eq.~(5) of the main manuscript, the expected Hann-windowed power spectrum $\mathrm{E}[S(\mathbf{k})]$ on an $N\times N$ tile cropped from a larger filtered micrograph separates into a deterministic filtered-signal term and an additive filtered-noise quadratic form. In spatial-domain filtering prior to tile cropping, $H\mathbf{s}$ and $H\mathbf{n}$ are evaluated on the full $M\times M$ frame ($M=384$~px $\gg N$) before extracting the central $N\times N$ tile, avoiding periodic wrap-around across tile borders. For any zero-phase stationary filter $H(\mathbf{k})$ acting on white or spatially correlated input noise, the exact $N\times N$ windowed covariance quadratic form is governed by the $(2N-1)\times(2N-1)$ lag autocorrelation $R(\Delta\mathbf{r}) = \mathcal{F}^{-1}\{|H_{\mathrm{tot}}(\mathbf{k})|^2\}(\Delta\mathbf{r})$ weighted by the Hann-window autocorrelation, corrected for tile-mean subtraction $(\mathbf{I}-\mathbf{J})$.

Because sub-pixel peak localization $T(S)$ is nonlinear in the random periodogram $S(\mathbf{k})$ (taking logarithms or solving local normal equations), $\mathrm{E}[T(S)]$ differs from the plug-in expected-spectrum evaluation $T(\mathrm{E}[S])$ by second-order Delta-method variance terms proportional to $\mathrm{Cov}(S(\mathbf{k}_1), S(\mathbf{k}_2))/\mathrm{E}[S]^2 \propto (1+2Q_{\mathrm{th}})/(1+Q_{\mathrm{th}})^2 = O(Q_{\mathrm{th}}^{-1})$ at high $Q_{\mathrm{th}}$ (cancelling to $O(Q_{\mathrm{th}}^{-2})$ by parity only for a grid-centered symmetric peak on a flat floor $\eta=0$). Table~\ref{tab:S1} quantifies this plug-in accuracy across all three linear filters (\texttt{P1} Gaussian low-pass, \texttt{P2} Wiener sharpening and \texttt{P3} flat-top Bragg passband; 192 standard estimator cells total), lists the five cells outside 95\% Monte Carlo intervals in the Round-1 \texttt{P1} benchmark, and summarizes the single-tile $Q$-slope dilution simulation. Table~\ref{tab:S2} demonstrates pre-deployment screening directly from an unfiltered full-dose 400k frame without requiring a clean ground-truth signal $\mathbf{s}$.
""")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Extended expected-spectrum (EP) validation across \texttt{P1}, \texttt{P2} and \texttt{P3} (16 single-tile conditions $\times$ 4 standard estimators, 200 realizations per cell), audit of the 5/64 Round-1 \texttt{P1} cells outside 95\% MC intervals, and $\log|\Delta_P|$ versus $\log Q$ slope simulation.}\label{tab:S1}")
    A(r"\begin{tabular}{@{}lrrrrrr@{}}\toprule")
    A(r"Filter & EP in 95\% CI & Median $|\mathrm{MC}{-}\mathrm{EP}|$ & Max $|\mathrm{MC}{-}\mathrm{EP}|$ & \texttt{Gauss128} mean & \texttt{BgSub128} mean & \texttt{DTFT256} mean \\")
    A(r" & (cells) & (\% pt) & (\% pt) & (\%) & (\%) & (\%) \\\midrule")
    for r in ep_sum:
        A(f"{r['filter']} & {r['n_ep_in_ci95']}/{r['n_cells']} & {flt(r['abs_diff_median_pct']):.5f} & "
          f"{flt(r['abs_diff_max_pct']):.5f} & {fmt_v(flt(r['mean_gauss128_pct']), 4, True)} & "
          f"{fmt_v(flt(r['mean_bgsub128_pct']), 4, True)} & {fmt_v(flt(r['mean_dtft256_pct']), 4, True)} \\\\")
    A(r"\midrule\multicolumn{7}{@{}l}{\textbf{Five Round-1 \texttt{P1} cells outside 95\% MC intervals} ($|\mathrm{MC}-\mathrm{EP}| \le 0.0063$ percentage points):} \\")
    for r in ep_r1_out:
        A(rf"\multicolumn{{7}}{{@{{}}l}}{{Cond.\ {r['condition']} ($D={r['period_px']}$~px, $L={r['L_px']}$~px, $Q={r['Q_ref_128']}$, $\sigma_{{\mathrm{{corr}}}}={r['corr_sigma_px']}$~px, \texttt{{{r['estimator']}}}): MC ${fmt_v(flt(r['mc_shift_mean_pct']),4,True)}\%$ ($\pm{flt(r['mc_ci95_halfwidth_pct']):.4f}\%$) vs EP ${fmt_v(flt(r['ep_windowed_pct']),4,True)}\%$}} \\")
    A(r"\midrule\multicolumn{7}{@{}l}{\textbf{Single-tile $\log|\Delta_P|$ vs $\log Q$ slope simulation} (4\,000 simulated reflections, \texttt{P1} $\sigma=1$~px):} \\")
    for r in q_dil:
        A(rf"\multicolumn{{4}}{{@{{}}l}}{{Scenario: \texttt{{{r['scenario'].replace('_', ' ')}}} ({r['n_bins']} bins)}} & \multicolumn{{3}}{{r}}{{Fitted log--log slope $= {fmt_v(flt(r['log_log_slope']), 3, True)}$}} \\")
    A(r"\bottomrule\end{tabular}\end{table}")

    A(r"\begin{table}[!htbp]\centering\scriptsize")
    A(r"\caption{Pre-deployment screening worked example via Eq.~(4) on one unfiltered full-dose 2026 400k frame ($k_0 = 0.1441\text{ cyc px}^{-1}$), estimating shift magnitudes from empirical median peak width $w^2$ given candidate filter log-power slopes $\eta(k_0)$ and target peak SNR $Q_{\mathrm{th}}$ without requiring clean signal $\mathbf{s}$.}\label{tab:S2}")
    A(r"\resizebox{\linewidth}{!}{\setlength{\tabcolsep}{3.0pt}\begin{tabular}{@{}rrlrrrrc@{}}\toprule")
    A(r"Tile $N$ & Measured $w^2$ & Candidate filter & $\eta(k_0)$ & Target $Q_{\mathrm{th}}=10$ & $Q_{\mathrm{th}}=30$ & $Q_{\mathrm{th}}=100$ & Flag ($>0.2\%$ at $Q=10$) \\")
    A(r"(px) & ($\text{cyc}^2\,\text{px}^{-2}$) & & ($\text{cyc}^{-1}\,\text{px}$) & (\%) & (\%) & (\%) & \\\midrule")
    for n_v in ("128", "256"):
        for fn in ("P1_gauss_s1", "P2_wiener", "P3_flat_passband"):
            rr = [x for x in ep_scr if x["tile_N"] == n_v and x["filter"] == fn]
            qmap = {int(float(x["target_Q"])): flt(x["predicted_shift_pct"]) for x in rr}
            r0 = rr[0]
            flg = "yes" if abs(qmap[10]) > 0.2 else "no"
            A(f"{n_v} & {flt(r0['measured_w2_med']):.6f} & \\texttt{{{fn.replace('_', '-')}}} & {fmt_v(flt(r0['eta_cyc_inv']), 2, True)} & "
              f"{fmt_v(qmap[10], 3, True)} & {fmt_v(qmap[30], 3, True)} & {fmt_v(qmap[100], 3, True)} & {flg} \\\\")
    A(r"\bottomrule\end{tabular}}\end{table}")

    A(r"""\newpage
\section{Detector Noise Calibration, Radial NPS Flatness and Correlated Scintillator Noise}\label{sec:S2}

Figure~\ref{fig:S1} and Table~\ref{tab:S3} document the empirical radial noise power spectrum (NPS) of the 15 unprocessed 2026 frames and the high-frequency variance-to-mean ratio (VMR) across all binomial retention fractions $p\in\{1, 0.1, 0.03, 0.01, 0.003, 0.001\}$. Over $0.30$--$0.50\text{ cycles px}^{-1}$, the pooled normalized radial NPS has a peak-to-valley span of $1.98\%$ (maximum deviation $1.03\%$ from unity; per-magnification peak-to-valley spans $3.56\%$--$5.17\%$). Across all thinned series ($p\leq 0.1$), pooled median high-frequency VMR lies within $0.997$--$1.005$.

To assess sensitivity when true low-exposure scintillator blur preserves spatial noise correlations across pixels, Table~\ref{tab:S4} compares independent Poisson shot noise ($\sigma_{\mathrm{PSF}}=0$) against synthetic micrographs convolved with Gaussian scintillator point-spread functions ($\sigma_{\mathrm{PSF}}\in\{0.6, 1.0\}$~px) plus weak readout noise ($\sigma_{\mathrm{read}}=0.3$~quanta) matched to the exact same high-frequency equivalent-quantum targets ($6$ and $30$~eq.\ quanta px$^{-1}$, verified within $\leq 1.24\%$ across all 48 cells). Note two physical regimes in this matched high-frequency design: first, PSF blur simultaneously attenuates clean Bragg signal contrast and correlates low-frequency background noise (at 400k and $6$~eq.\ quanta px$^{-1}$ under non-zero PSF, zero paired reflections pass bilateral $Q\geq 30$ gating, so reported shifts characterize geometrically refined low-$Q$ peaks, where white-noise-calibrated \texttt{BM3D} rises above \texttt{N2V}); second, at $\sigma_{\mathrm{PSF}}=1.0$~px, Gaussian PSF power in $0.42$--$0.50\text{ cycles px}^{-1}$ rolls off strongly, so the additive white readout floor contributes $>99\%$ of the matched high-frequency annulus power (versus $21\%$--$47\%$ at $\sigma_{\mathrm{PSF}}=0.6$~px).
""")
    A(r"""\begin{figure}[!htbp]\centering
\includegraphics[width=\textwidth]{fig_s1_nps_vmr}
\caption{Detector noise characterization on the 15 raw 2026 frames. (a) Median azimuthally averaged radial NPS on flat 128-px tiles normalized to $0.42$--$0.50\text{ cycles px}^{-1}$. (b) High-frequency variance-to-mean ratio across all binomial retention fractions $p$.}\label{fig:S1}
\end{figure}
""")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{High-frequency radial NPS flatness ($0.30$--$0.50\text{ cyc px}^{-1}$) and pooled VMR across binomial retention fractions $p$ on the 15 raw 2026 micrographs (dark-pixel $0.01$th percentiles: $16, 86, 123, 199, 344$~counts at 1M--400k).}\label{tab:S3}")
    A(r"\begin{tabular}{@{}lrrrr|lrrrr@{}}\toprule")
    A(r"NPS group & $n_{\mathrm{img}}$ & Min & Max & P--P (\%) & Thinning $p$ & Median VMR & Mean VMR & 95\% CI lo & 95\% CI hi \\\midrule")
    for i in range(6):
        nf = nps_flat[i] if i < len(nps_flat) else None
        vm = vmr_sum[i] if i < len(vmr_sum) else None
        lhs = f"{nf['group']} & {nf['n_images']} & {flt(nf['min_nps_norm']):.3f} & {flt(nf['max_nps_norm']):.3f} & {flt(nf['peak_to_peak_pct']):.2f}" if nf else " & & & & "
        rhs = f"{vm['p']} & {flt(vm['median_vmr']):.3f} & {flt(vm['mean_vmr']):.3f} & {flt(vm['ci_lo']):.3f} & {flt(vm['ci_hi']):.3f}" if vm else " & & & & "
        A(f"{lhs} & {rhs} \\\\")
    A(r"\bottomrule\end{tabular}\end{table}")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Scintillator PSF-correlated noise versus independent Poisson noise on synthetic polycrystals at matched high-frequency equivalent quanta ($\sigma_{\mathrm{PSF}}\in\{0, 0.6, 1.0\}$~px, 4 frames $\times$ 2 seeds per cell).}\label{tab:S4}")
    A(r"{\setlength{\tabcolsep}{3.0pt}\begin{tabular}{@{}rrrcrrrrrr@{}}\toprule")
    A(r"$M$ & Dose & $\sigma_{\mathrm{PSF}}$ & Mean $Q_{P0}$ & \texttt{P1} (\texttt{G128}) & \texttt{BM3D} (\texttt{G128}) & \texttt{BM3D} (\texttt{BgSub}) & \texttt{BM3D} (\texttt{D256}) & \texttt{N2V} (\texttt{G128}) & \texttt{N2N} (\texttt{G128}) \\")
    A(r" & (eq.\ q/px) & (px) & (\texttt{G128}) & (\%) & (\%) & (\%) & (\%) & (\%) & (\%) \\\midrule")
    for mk in ("800", "400"):
        for ds in ("6.0", "30.0"):
            for psf in ("0.0", "0.6", "1.0"):
                g_p1 = pick(corr_all, mag_k=mk, dose_eq_quanta_px=ds, psf_sigma=psf, method="P1", estimator="gauss128")[0]
                g_bm = pick(corr_all, mag_k=mk, dose_eq_quanta_px=ds, psf_sigma=psf, method="P4", estimator="gauss128")[0]
                bg_bm = pick(corr_all, mag_k=mk, dose_eq_quanta_px=ds, psf_sigma=psf, method="P4", estimator="bgsub128")[0]
                d_bm = pick(corr_all, mag_k=mk, dose_eq_quanta_px=ds, psf_sigma=psf, method="P4", estimator="dtft256")[0]
                g_nv = pick(corr_all, mag_k=mk, dose_eq_quanta_px=ds, psf_sigma=psf, method="N2V-self", estimator="gauss128")[0]
                g_nn = pick(corr_all, mag_k=mk, dose_eq_quanta_px=ds, psf_sigma=psf, method="N2N-self", estimator="gauss128")[0]
                star = r"$^{\dagger}$" if (mk == "400" and ds == "6.0" and psf != "0.0") else ""
                A(f"{mk}k & {float(ds):g} & {psf}{star} & {flt(g_p1['p0_q_mean_mean']):.1f} & "
                  f"{fmt_v(flt(g_p1['shift_pct_mean']), 2, True)} & {fmt_v(flt(g_bm['shift_pct_mean']), 2, True)} & "
                  f"{fmt_v(flt(bg_bm['shift_pct_mean']), 2, True)} & {fmt_v(flt(d_bm['shift_pct_mean']), 2, True)} & "
                  f"{fmt_v(flt(g_nv['shift_pct_mean']), 2, True)} & {fmt_v(flt(g_nn['shift_pct_mean']), 2, True)} \\\\")
    A(r"\midrule\multicolumn{10}{@{}l}{\textbf{Matched empirical $Q_{P0}$-bin check at $6$~eq.\ q/px} (\texttt{Gauss128}, values for $\sigma_{\mathrm{PSF}} = 0\,/\,0.6\,/\,1.0$~px):} \\")
    for mk, qb in (("800", "[15, 30)"), ("400", "[0, 15)")):
        sub_q = [x for x in corr_qbin if x["mag_k"] == mk and x["q_bin"] == qb]
        def _trip(mname):
            vals = [fmt_v(flt(pick(sub_q, psf_sigma=s, method=mname)[0]["shift_pct_mean"]), 2, True) for s in ("0.0", "0.6", "1.0")]
            return " / ".join(vals)
        A(rf"\multicolumn{{10}}{{@{{}}l}}{{{mk}k, $Q_{{P0}}\in{qb}$: \texttt{{BM3D}} {_trip('P4')}\%; \texttt{{N2V}} {_trip('N2V-self')}\%; \texttt{{N2N}} {_trip('N2N-self')}\%}} \\")
    A(r"\bottomrule\end{tabular}}")
    A(r"\par\smallskip\parbox{\linewidth}{\scriptsize $^{\dagger}$At 400k and $6$~eq.\ quanta px$^{-1}$ with $\sigma_{\mathrm{PSF}}\in\{0.6,1.0\}$~px, zero paired peaks pass bilateral $Q\geq 30$; values reflect geometrically refined weak peaks.}\end{table}")

    A(r"""\newpage
\section{Archive Audit, Scale-Free \texorpdfstring{\{200\}/\{111\}}{(200)/(111)} Checks and Protocol Diagnostics}\label{sec:S3}

Table~\ref{tab:S5} lists all 41 archived 16-bit TIFF micrographs audited in this study, including extreme pixel counts, isotropic \texttt{Gauss128} spacings, tile-cluster bootstrap standard errors, single-frame anisotropy $\varepsilon$, field-of-view linear gradients $(g_x, g_y)$ and anisotropy-corrected \texttt{DTFT256} $d_{200}/d_{111}$ ring ratios compared against the strain-free fcc value $\sqrt{3}/2 = 0.866025$. TIFF XML header inspection confirms consistent single-pass built-in deconvolution across all 17 frames of the 2025 certificate set, and 2025 linear min--max export scaling maps $1$--$2$ extreme pixels per frame to $0$ or $65\,535$ ($n_0=2$ on row~13, $n_0=n_{65535}=1$ on all other 2025 frames, zero histogram clipping), leaving spatial frequencies invariant, whereas all 15 frames of 2026 retain raw integer counts ($n_0=n_{65535}=0$). Acquisition timestamps further separate the 2026 frames into a consecutive 16-min afternoon run at 400k--600k, a two-day run at 1M (with an anomalous first-day evening frame at row~20), and 800k frames bracketing magnification switches before and after the 400k--600k run. Comparing narrow-band estimators at $Q\geq 30$ separates fixed-window estimator agreement from tile-size effects: within fixed 128-px tiles, \texttt{DTFT128} agrees with \texttt{Gauss128} within $-0.070\%$ to $+0.011\%$ in 2025 and $-0.049\%$ to $-0.009\%$ in 2026 (supporting the $\pm 0.07\%$ same-window budget term), and within fixed 256-px tiles \texttt{DTFT256} agrees with \texttt{Gauss256} within $-0.028\%$ to $-0.001\%$; changing both tile size and estimator simultaneously from \texttt{Gauss128} to \texttt{DTFT256} shifts $d_{\mathrm{auto}}$ by $-0.105\%$ to $+0.186\%$ in 2025, $-0.009\%$ to $+0.155\%$ across 2026 400k--800k, and $+0.739\%$ at 2026 1M where 128-px tiles span only $\approx 8$ lattice periods. Figure~\ref{fig:S2} and Table~\ref{tab:S6} report the continuous $Q_{\min}$ threshold scans, whole-pixel cursor quantization over a 10-fringe span, and band/KDE/bootstrap/position-weighting sensitivity checks (including equal-position weighting on the unbalanced 2025 800k set, where Position~3 contributes 5 of 7 frames: equal-position weighting shifts the 800k mean by $-0.10\%$ and raises $u_{\mathrm{rep}}$ from $0.174\%$ to $0.340\%$, raising full-field $u_c(K)$ modestly from $0.78\%$ to $0.83\%$).
""")
    A(r"""\begin{figure}[!htbp]\centering
\includegraphics[width=\textwidth]{fig_s2_q_curves}
\caption{Continuous quality-threshold response $d_{\mathrm{auto}}(Q_{\min})$ relative to $Q_{\min}=30$ across $Q_{\min}\in[15,500]$ on (a) the 2026 raw frames (400k--800k mean) and (b) CTF-modulated synthetic polycrystals. Each plotted point averages magnifications within 400k--800k retaining $\geq 10$ accepted peaks and requires at least three valid magnifications (in (b), $N=128$ curves terminate at $Q_{\min}=150$ and \texttt{DTFT256} extends to $Q_{\min}=300$ across 400k--600k).}\label{fig:S2}
\end{figure}
""")

    A(r"{\scriptsize\setlength{\tabcolsep}{2.8pt}")
    A(r"\begin{longtable}{@{}rllrrrrrccrr@{}}")
    A(r"\caption{Complete 41-frame archive audit: extreme-pixel counts, per-frame isotropic spacings, FOV gradients and scale-free $d_{200}/d_{111}$ ring checks ($\text{fcc theory} = 0.866025$).}\label{tab:S5}\\")
    A(r"\toprule \# & Role & $M$ & Pos & $n_0$ & $n_{65535}$ & $d_{\mathrm{iso}}$ (nm) & $\mathrm{SE}_{\mathrm{boot}}$ (\%) & $\varepsilon$ (\%) & $g_x, g_y$ (\%) & $d_{200}/d_{111}$ & $\Delta_{\mathrm{fcc}}$ (\%) \\\midrule\endfirsthead")
    A(r"\toprule \# & Role & $M$ & Pos & $n_0$ & $n_{65535}$ & $d_{\mathrm{iso}}$ (nm) & $\mathrm{SE}_{\mathrm{boot}}$ (\%) & $\varepsilon$ (\%) & $g_x, g_y$ (\%) & $d_{200}/d_{111}$ & $\Delta_{\mathrm{fcc}}$ (\%) \\\midrule\endhead")
    A(r"\bottomrule\endfoot")
    for row_idx, r in enumerate(inv41, 1):
        r256 = flt(r["ratio_d200_d111_d256"])
        dv = flt(r["dev_fcc_d256_pct"])
        eps_f = flt(r["single_img_eps_pct"])
        gx_f, gy_f = flt(r["fov_grad_x_pct"]), flt(r["fov_grad_y_pct"])
        grad_s = f"{fmt_v(gx_f,1,True)}, {fmt_v(gy_f,1,True)}" if not math.isnan(gx_f) else "---"
        A(f"{row_idx} & {r['role']} & {mag_s(r['mag_k'])} & {r['pos']} & "
          f"{r['n_zero_px']} & {r['n_sat65535_px']} & {flt(r['d_iso_nm']):.5f} & "
          f"{flt(r['se_tile_boot_pct']):.2f} & {fmt_v(eps_f, 2)} & "
          f"{grad_s} & "
          f"{fmt_v(r256, 4)} & {fmt_v(dv, 2, True)} \\\\")
    A(r"\end{longtable}}")
    A(r"\par\vspace{-0.4em}{\scriptsize\noindent Note: Single-frame $\varepsilon$ and $(g_x,g_y)$ require $\geq 15$ azimuthally distributed reflections (\texttt{---}: sparse single-frame support; magnification-level fits pool all frames jointly). Row~14 (2025 400k, Pos~1) contains 6 accepted reflections under the frozen pipeline (5 under single-frame re-indexing) and is evaluated within the magnification-level joint fit; excluding it alters the 2025 400k mean by $<0.07\%$.\par}\medskip")

    A(r"\begin{table}[!htbp]\centering\scriptsize")
    A(r"\caption{Summary of real- versus synthetic-image $Q$-threshold adjudication ($Q_{\min}=300$ vs $30$), 10-fringe whole-pixel cursor quantization on 2025 frames, and protocol hyperparameter/bootstrap checks.}\label{tab:S6}")
    A(r"\resizebox{\linewidth}{!}{\setlength{\tabcolsep}{2.2pt}\begin{tabular}{@{}llrrrrr|lrrrr@{}}\toprule")
    A(r"\multicolumn{7}{@{}l|}{\textbf{A. $Q\geq 300$ vs $Q\geq 30$ shift (\%)} (\texttt{---}: sparse support)} & \multicolumn{5}{l}{\textbf{B. 2025 10-fringe cursor quantization \& hyperparams}} \\")
    A(r"Set & $M$ & \texttt{G128} & Spat.\ fix & Whiten & \texttt{BgSub} & \texttt{D256} & $M$ (2025) & $10D$ (px) & $1$~px (\%) & Cert.\ pct.\ (inw.\ $1$~px) & Boot 200/2000 SE \\\midrule")
    q300_rows = [r for r in q_adj if r["q_compare"] == "300" and r["dataset"] in ("cert25", "cert26", "syn_ctf") and int(r["mag_k"]) in (800, 600, 500, 400)]
    cur25 = [r for r in cur_q if r["set"] == "cert25"]
    hyp25 = {int(r["mag_k"]): r for r in hyp_s if r["set"] == "cert25"}
    n_s6 = max(len(q300_rows), len(cur25))
    for i in range(n_s6):
        if i < len(q300_rows):
            qr = q300_rows[i]
            lhs = (f"{qr['dataset'].replace('_', '-')} & {mag_s(qr['mag_k'])} & "
                   f"{fmt_v(flt(qr['gauss128_pct']),2,True)} & {fmt_v(flt(qr['spatial_fixed_pct']),2,True)} & "
                   f"{fmt_v(flt(qr['whframe128_pct']),2,True)} & {fmt_v(flt(qr['bgsub128_pct']),2,True)} & "
                   f"{fmt_v(flt(qr['dtft256_pct']),2,True)}")
        else:
            lhs = " & & & & & & "
        if i < len(cur25):
            cr = cur25[i]
            hr = hyp25[int(cr["mag_k"])]
            rhs = (f"{mag_s(cr['mag_k'])} & {flt(cr['span_10fringes_px']):.1f} & {flt(cr['one_px_span_pct']):.2f} & "
                   f"{flt(cr['cert_pctile_inward1px']):.1f}\\% & "
                   f"{flt(hr['se_boot200_mean_pct']):.3f}/{flt(hr['se_boot2000_mean_pct']):.3f}")
        else:
            rhs = " & & & & "
        A(f"{lhs} & {rhs} \\\\")
    A(r"\bottomrule\end{tabular}}\end{table}")

    A(r"""\newpage
\section{Per-Magnification Restoration Shifts, Mitigation, End-to-End \texorpdfstring{$K$}{K} and Network Audits}\label{sec:S4}

This section provides the complete breakdown underlying Sections~4.2 and~4.3 of the main text:
\begin{itemize}
  \item \textbf{Table~\ref{tab:S7}}: Per-magnification paired shifts across 800k--400k at $p=0.03$ and $0.001$ alongside Linear Mixed-Effects Model (LMM) fixed-magnification estimates and position intraclass correlations ($\mathrm{ICC}_{\mathrm{pos}}$). In a 140-cell pairwise reproduction check against Round~1, classical shifts match within $1.2\times 10^{-5}$ percentage points and non-deterministic GPU retraining of seeds $0,1$ agrees within $\leq 0.073$ percentage points pooled ($\leq 0.233$ percentage points per magnification, changing 1 of 40 per-magnification tolerance labels: 800k \texttt{N2N}/\texttt{DTFT256} at $p=0.001$, $[-0.219\%, -0.068\%]$).
  \item \textbf{Table~\ref{tab:S8}}: Full mitigation ablation comparing \texttt{Gauss128}, \texttt{GaussPlane128} ($11\times 11$ 2D planar pedestal), \texttt{GaussRadialPlane128} (1D radial-slope pedestal), \texttt{GaussBgSub128} (additive radial background levelling) and \texttt{DTFT256}, including per-magnification shifts at $p=0.001$.
  \item \textbf{Table~\ref{tab:S9}}: End-to-end scratch re-detection shift $\Delta K/K_{\mathrm{full}} = 100(d_{\mathrm{full}}/d_P - 1)\%$ decomposed additively on a common $d_{\mathrm{full}}$ denominator into \texttt{P0} selection drift, equal-weighted fixed-peak restoration shift and a combined re-detection-and-aggregation residual, together with 3-stage retention breakdown (separating \texttt{P0} refinement loss, restoration loss/rescue and additional $Q_P\geq 30$ gating), shifts on the weak peaks dropped by \texttt{DTFT256}, within-image $Q$-weighting sensitivity, and synthetic \texttt{P0} absolute versus restored total biases.
  \item \textbf{Figure~\ref{fig:S3} and Table~\ref{tab:S10}}: U-Net architecture parameters, 5-seed variability, single-mag versus 12-frame joint training, leave-one-position-out (LOPO) generalization, training steps $\times$ channel capacity grid, out-of-sample period-mismatch prior-pull $\kappa$ curves, and exact permutation Spearman tests on the 60-cell synthetic PSNR grid.
\end{itemize}
""")
    A(r"""\begin{figure}[!htbp]\centering
\includegraphics[width=\textwidth]{fig_s3_prior_psnr}
\caption{Network period-mismatch prior-pull and fixed-condition PSNR scans. (a) Out-of-sample prior-pull coefficient $\kappa$ across $3$--$100$~quanta px$^{-1}$ comparing self-supervised \texttt{N2V} and supervised \texttt{MSE} under cross-magnification ($13.58\to 6.94$~px) and within-magnification ($+5\%$) period mismatch. (b) Unconfounded fixed-400k, $10$~eq.\ quanta px$^{-1}$ smoothing-strength scan.}\label{fig:S3}
\end{figure}
""")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Per-magnification paired shifts (\%) at $p=0.03$ and $0.001$ (400k--800k) and linear mixed-effects model (magnification fixed, specimen position random) summary at $p=0.001$.}\label{tab:S7}")
    A(r"{\setlength{\tabcolsep}{2.8pt}\begin{tabular}{@{}lllrrrr|rrrr@{}}\toprule")
    A(r"$p$ & Method & Est. & 800k & 600k & 500k & 400k & LMM mean & LMM 95\% CI & $\sigma_{\mathrm{pos}}$ & $\mathrm{ICC}_{\mathrm{pos}}$ \\\midrule")
    for p_v in ("0.03", "0.001"):
        for m_v in ("P1", "P4", "N2V-self", "N2N-self"):
            for est_v in ("gauss128", "bgsub128", "dtft256"):
                if p_v == "0.03" and m_v == "P1" and est_v == "bgsub128":
                    pass
                m_vals = []
                for mk in ("800k", "600k", "500k", "400k"):
                    rr = pick(mit_all, p=p_v, group=mk, method=m_v, estimator=est_v)
                    m_vals.append(fmt_v(flt(rr[0]["shift_mean_pct"]), 2, True) if rr else "---")
                lm = pick(lmm, p=p_v, method=m_v, estimator=est_v)
                if lm:
                    l0 = lm[0]
                    rhs = (f"{fmt_v(flt(l0['lmm_grand_mean_pct']),2,True)} & "
                           f"[{fmt_v(flt(l0['lmm_ci95_lo_pct']),2,True)}, {fmt_v(flt(l0['lmm_ci95_hi_pct']),2,True)}] & "
                           f"{flt(l0['sigma_pos_pct']):.3f} & {flt(l0['icc_pos']):.2f}")
                else:
                    rhs = "--- & --- & --- & ---"
                if p_v == "0.001" or m_v in ("P4", "N2V-self"):
                    A(f"{p_v} & {m_v.replace('-self','')} & \\texttt{{{est_v}}} & " + " & ".join(m_vals) + f" & {rhs} \\\\")
    A(r"\bottomrule\end{tabular}}\end{table}")

    A(r"\begin{table}[!htbp]\centering\scriptsize")
    A(r"\caption{Mitigation estimator ablation on pooled 2026 thinned frames ($p=0.03$ and $0.001$): paired shift (\%) / pairwise retention (\%) / 3-realization repeat SD ratio.}\label{tab:S8}")
    A(r"{\setlength{\tabcolsep}{2.0pt}\begin{tabular}{@{}llccccc@{}}\toprule")
    A(r"$p$ & Method & \texttt{Gauss128} & \texttt{GaussPlane128} & \texttt{RadPlane128} & \texttt{GaussBgSub128} & \texttt{DTFT256} \\\midrule")
    for p_v in ("0.03", "0.001"):
        for m_v in ("P1", "P2", "P3", "P4", "N2V-self", "N2N-self"):
            cells = []
            for est_v in ("gauss128", "plane128", "radplane128", "bgsub128", "dtft256"):
                z = pick(mit_all, p=p_v, group="pooled", method=m_v, estimator=est_v)[0]
                cells.append(f"{fmt_v(flt(z['shift_mean_pct']),2,True)}/{flt(z['retention_pct']):.0f}\\%/{flt(z['sd_ratio']):.2f}")
            A(f"{p_v} & {m_v.replace('-self','')} & " + " & ".join(cells) + r" \\")
        if p_v == "0.03":
            A(r"\midrule")
    A(r"\bottomrule\end{tabular}}\end{table}")

    A(r"\begin{table}[!htbp]\centering\scriptsize")
    A(r"\caption{End-to-end scratch re-detection shift $\Delta K/K_{\mathrm{full}}$ (\%), 3-stage retention breakdown, \texttt{DTFT256}-dropped subset shifts and within-image weighting at $p=0.001$.}\label{tab:S9}")
    A(r"\resizebox{\linewidth}{!}{\setlength{\tabcolsep}{2.2pt}\begin{tabular}{@{}llrrrrr|rrrr@{}}\toprule")
    A(r"Method & Est. & $n_{\mathrm{img}}$ & \texttt{P0} sel. & Fixed pk & Redet.\ + agg. & Net $\Delta K/K$ [95\% CI] & \texttt{P0} fail & Rest.\ fail & Pair.\ ret. & $Q_P{\geq}30$ \\\midrule")
    for m_v in ("P0", "P1", "P4", "N2V-self", "N2N-self"):
        for est_v in ("gauss128", "bgsub128", "dtft256"):
            if m_v == "P0" and est_v != "gauss128":
                continue
            er = pick(e2e, p="0.001", method=m_v, estimator=est_v)[0]
            lhs = (f"{m_v.replace('-self','')} & \\texttt{{{est_v}}} & {er['n_images_valid']}/12 & "
                   f"{fmt_v(flt(er['comp1_K_p0_selection_drift_pct']),2,True)} & "
                   f"{fmt_v(flt(er['comp2_K_fixed_peak_shift_pct']),2,True)} & "
                   f"{fmt_v(flt(er['comp3_K_restoration_redetect_pct']),2,True)} & "
                   f"{fmt_v(flt(er['e2e_K_shift_pct']),2,True)} [{fmt_v(flt(er['e2e_K_ci95_lo_pct']),2)}, {fmt_v(flt(er['e2e_K_ci95_hi_pct']),2)}]")
            rr = pick(ret3, p="0.001", method=m_v, estimator=est_v)
            if rr:
                r0 = rr[0]
                rhs = f"{flt(r0['stage1_p0_fail_pct']):.1f}\\% & {flt(r0['stage2_rest_extra_fail_pct']):.1f}\\% & {flt(r0['pairwise_retained_pct']):.1f}\\% & {flt(r0['retained_with_Qp_ge_30_pct']):.1f}\\%"
            else:
                rhs = "--- & --- & --- & ---"
            A(f"{lhs} & {rhs} \\\\")
    A(r"\bottomrule\end{tabular}}")
    dr_parts = []
    for m_v in ("P4", "N2V-self", "N2N-self"):
        dr = pick(drop_s, p="0.001", method=m_v)[0]
        dr_parts.append(f"{m_v.replace('-self','')}: dropped ({flt(dr['dropped_by_dtft_pct_of_gauss_valid']):.1f}\\%) ${fmt_v(flt(dr['gauss128_shift_on_dtft_dropped_pct']),2,True)}\\%$ vs surv.\\ ${fmt_v(flt(dr['gauss128_shift_on_dtft_survivors_pct']),2,True)}\\%$")
    A(r"\par\smallskip\parbox{\linewidth}{\scriptsize\raggedright "
      r"\textbf{Decomposition definition}: End-to-end scratch $K$ (\texttt{P0} sel.\ and Net $\Delta K/K$) uses anisotropy-corrected Huber IRLS whereas Fixed pk uses equal-weighted per-peak arithmetic means; the residual column (\texttt{Redet.\ + agg.}) therefore captures the combined effect of post-restoration re-detection and aggregation-estimator differences (compare equal-weighted vs.\ Huber fixed-peak means below). "
      r"\textbf{Concentric 256$\to$128 peaks dropped by \texttt{DTFT256} at $p=0.001$} (\texttt{Gauss128} shift): " + "; ".join(dr_parts) + r". "
      r"\textbf{Within-image weighting ($p=0.001$, \texttt{Gauss128}, equal / Huber / $\ln Q$ / $Q$)}: \texttt{BM3D} $+2.70 / +1.32 / +2.36 / +0.93\%$; \texttt{N2V} $+1.81 / +0.92 / +1.61 / +0.69\%$. "
      r"\textbf{Synthetic \texttt{P0} absolute bias}: \texttt{Gauss128} $-0.05\%$ to $+0.10\%$ (at 400k, $3$~q/px: \texttt{P0} $+0.10\%$, restored total bias $+0.99\%$ \texttt{BM3D}, $+1.05\%$ \texttt{N2V}); \texttt{DTFT256} $-0.02\%$ to $+0.04\%$. "
      r"At $p=0.001$, scratch re-detection yields $<10$ valid peaks on all three 400k frames for \texttt{N2V}/\texttt{N2N} (and 3 frames for \texttt{BM3D}), leaving $9/12$ valid frames; fixed-peak evaluation covers all $12/12$ frames.}\end{table}")

    A(r"\begin{table}[!htbp]\centering\scriptsize")
    A(r"\caption{Self-supervised U-Net robustness audits ($p=0.001$ unless noted; baseline 2-pool, 32-channel U-Net has $470\,977$ parameters, $28\times28$-px bottleneck receptive field and $48$--$52$-px full encoder--decoder output support), period-mismatch prior-pull $\kappa$ and exact Spearman tests.}\label{tab:S10}")
    A(r"\resizebox{\linewidth}{!}{\setlength{\tabcolsep}{2.8pt}\begin{tabular}{@{}llrrrrr@{}}\toprule")
    A(r"\multicolumn{7}{@{}l}{\textbf{A. Five-seed variability at $p=0.001$} (3 thinning reps $\times$ 5 training seeds):} \\")
    A(r"Method & Estimator & 2-seed mean (\%) & 5-seed mean (\%) & Inter-seed SD (\% pt) & 5-seed span (\% pt) & $p=0.03$ SD (\% pt) \\\midrule")
    for m_v in ("N2V-self", "N2N-self"):
        for est_v in ("gauss128", "bgsub128", "dtft256"):
            s_lo = pick(seeds5, p="0.001", method=m_v, estimator=est_v)[0]
            s_hi = pick(seeds5, p="0.03", method=m_v, estimator=est_v)[0]
            A(f"{m_v.replace('-self','')} & \\texttt{{{est_v}}} & {fmt_v(flt(s_lo['mean_2seeds_pct']),3,True)} & "
              f"{fmt_v(flt(s_lo['mean_5seeds_pct']),3,True)} & {flt(s_lo['sd_across_5seeds_pct']):.3f} & "
              f"{flt(s_lo['span_5seeds_pct']):.3f} & {flt(s_hi['sd_across_5seeds_pct']):.4f} \\\\")
    A(r"\midrule\multicolumn{7}{@{}l}{\textbf{B. Single-magnification vs 12-frame joint training and LOPO out-of-sample validation} (\texttt{N2V}, $p=0.001$, \texttt{Gauss128}):} \\")
    for aud, mk_k, lbl in (
        ("single_mag_vs_joint", "800", "Single-mag 800k (3 frames)"),
        ("single_mag_vs_joint", "400", "Single-mag 400k (3 frames)"),
        ("lopo_vs_transductive", "800", "LOPO held-out pos.\ (800k)"),
        ("lopo_vs_transductive", "400", "LOPO held-out pos.\ (400k)"),
        ("lopo_vs_transductive", "pooled_12", "LOPO held-out pos.\ (pooled 12)"),
    ):
        rc = pick(reg_cmp, audit=aud, estimator="gauss128", mag_k=mk_k)[0]
        A(rf"\multicolumn{{2}}{{@{{}}l}}{{{lbl}}} & Joint: {fmt_v(flt(rc['baseline_joint_transductive_pct']),2,True)}\% & "
          rf"Variant: {fmt_v(flt(rc['variant_mean_pct']),2,True)}\% & "
          rf"$\Delta$: {fmt_v(flt(rc['diff_variant_minus_base_pct']),2,True)} \% pt & \multicolumn{{2}}{{r@{{}}}}{{($n={rc['n_images']}$ images)}} \\")
    A(r"\bottomrule\end{tabular}}")
    g_caps = [flt(r["pooled_shift_pct"]) for r in cap_s if r["estimator"] == "gauss128"]
    bg_caps = [flt(r["pooled_shift_pct"]) for r in cap_s if r["estimator"] == "bgsub128"]
    dt_caps = [flt(r["pooled_shift_pct"]) for r in cap_s if r["estimator"] == "dtft256"]
    pp_n2v = [abs(flt(r["kappa_mean"])) for r in pp_sum if r["method"] == "N2V-cross"]
    pp_mse = [abs(flt(r["kappa_mean"])) for r in pp_sum if r["method"] == "MSE-cross"]
    sr_ov = [sr for sr in spear if sr["group"] == "overall"][0]
    fixed_sp = ", ".join(
        f"${r['dose']}$~q/px: $\\rho={fmt_v(flt(r['rho']),2,True)}$ ($p={flt(r['p_exact']):.2g}$)"
        for r in spear if r["group"] != "overall"
    )
    A(rf"\par\smallskip\parbox{{\linewidth}}{{\scriptsize\raggedright "
      rf"\textbf{{C. Capacity \& steps grid}} ($p=0.001$, rep 0; 16/32/64 ch $= 118\text{{k}}/471\text{{k}}/1\,882\text{{k}}$ params; steps $1000, 2000, 5000$): "
      rf"pooled \texttt{{N2V}} spans $+{min(g_caps):.2f}\%$ to $+{max(g_caps):.2f}\%$ (\texttt{{Gauss128}}), $+{min(bg_caps):.2f}\%$ to $+{max(bg_caps):.2f}\%$ (\texttt{{BgSub128}}), and $+{min(dt_caps):.2f}\%$ to $+{max(dt_caps):.2f}\%$ (\texttt{{DTFT256}}). "
      rf"\textbf{{D. Out-of-sample period-mismatch prior pull}} ($3$--$100$~q/px across 800k and 400k, Fig.~\ref{{fig:S3}}(a)): under azimuthally normalized directional excess $P_{{\mathrm{{dir}}}}/P_{{\mathrm{{ang}}}}-1$ and matched-peak estimators (\texttt{{Gauss128}}, \texttt{{DTFT256}}), $|\kappa| \le {max(pp_n2v):.3f}$ for \texttt{{N2V}} and $|\kappa| \le {max(pp_mse):.3f}$ for 6-frame supervised \texttt{{MSE}} (at 800k$\to$400k, $3$~q/px, replacing normalized $P_{{\mathrm{{dir}}}}/P_{{\mathrm{{ang}}}}-1$ with unnormalized power difference $P_{{\mathrm{{dir}}}}-P_{{\mathrm{{ang}}}}$ shifts the directional score from $\kappa=-0.002$ to $+0.673$, demonstrating sensitivity to radial background normalization at minimal dose). "
      rf"\textbf{{E. Exact Spearman PSNR correlation}} (60 nonlinear \texttt{{E3c}} synthetic cells using per-frame median shifts, \texttt{{Gauss128}}): overall $\rho = {flt(sr_ov['rho']):+.3f}$ (trajectory-stratified permutation null $\rho_0 = +{flt(sr_ov['exact_null_center_rho']):.3f}$, two-sided $p = {flt(sr_ov['p_exact']):.4f}$); within fixed doses ($n=12$ each), {fixed_sp}.}}\end{{table}}")

    A(r"""\newpage
\section{Detector Gain/Offset Grid, Vendor Extrapolation Models and Uncertainty Scenarios}\label{sec:S5}

Tables~\ref{tab:S11}--\ref{tab:S15} report the complete sensitivity grids supporting Sections~4.3 and~4.5:
\begin{itemize}
  \item \textbf{Table~\ref{tab:S11}}: Pooled shifts across detector gain $g\in\{0.064, 0.073, 0.077\}$~counts per equivalent quantum and offset $o\in\{0, o_{0.01}\}$ under full network retraining (summarizing the 160 non-baseline method$\times$estimator$\times$dose$\times$gain$\times$offset cells).
  \item \textbf{Table~\ref{tab:S12} and Table~\ref{tab:S13}}: Vendor camera deconvolution matched-peak shifts across pooled, polynomial ($k^2, k^4$), rational Pad\'e and physical exponential MTF extrapolations (confirming the conservative $\pm 0.32\%$ bound), alongside controlled single-tile linear-filter mitigation checks.
  \item \textbf{Table~\ref{tab:S14} and Table~\ref{tab:S15}}: Extended session budgets (including tile-bootstrap Type~A floors and local-ROI $K_{\mathrm{local}}$ distortion budgets) and same-session comparison scenario summaries.
\end{itemize}
""")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Detector gain and dark-offset sensitivity on pooled 2026 frames ($p=0.03$ and $0.001$; full network retraining; across all 160 non-baseline cells spanning 4 estimators, 15 borderline cells change tolerance state).}\label{tab:S11}")
    A(r"{\setlength{\tabcolsep}{2.8pt}\begin{tabular}{@{}llcccccc@{}}\toprule")
    A(r"$p$ & Method (\texttt{Est.}) & $(0.064, 0)$ & $(0.073, 0)$ base & $(0.077, 0)$ & $(0.064, o_{0.01})$ & $(0.073, o_{0.01})$ & $(0.077, o_{0.01})$ \\\midrule")
    for p_v in ("0.03", "0.001"):
        for m_v in ("P1", "P4", "N2V-self", "N2N-self"):
            for est_v in ("gauss128", "dtft256"):
                if p_v == "0.03" and est_v == "dtft256" and m_v in ("P1", "N2N-self"):
                    continue
                vals = []
                for off_v in ("zero", "darkest_bound"):
                    for g_v in ("0.064", "0.073", "0.077"):
                        rr = pick(go_sum, p=p_v, method=m_v, estimator=est_v, gain=g_v, offset=off_v)
                        if rr:
                            vals.append(fmt_v(flt(rr[0]["shift_mean_pct"]), 2, True))
                        else:
                            any_r = pick(go_sum, p=p_v, method=m_v, estimator=est_v)[0]
                            vals.append(fmt_v(flt(any_r["baseline_shift_pct"]), 2, True))
                A(f"{p_v} & {m_v.replace('-self','')} (\\texttt{{{est_v}}}) & " + " & ".join(vals) + r" \\")
    A(r"\bottomrule\end{tabular}}\end{table}")

    A(r"\begin{table}[!htbp]\centering\scriptsize")
    A(r"\caption{Vendor deconvolution matched-peak spacing shifts (\%) on 2026 raw frames across pooled, polynomial ($k^2, k^4$), rational Pad\'e and exponential MTF transfer models.}\label{tab:S12}")
    A(r"\resizebox{\linewidth}{!}{\setlength{\tabcolsep}{3.0pt}\begin{tabular}{@{}lllcrrrrrr@{}}\toprule")
    A(r"Batch & Setting & $M$ & In cert25 & Pooled & Poly1 ($k^2$) & Poly2 ($k^4$) & Pad\'e MTF & Exp.\ MTF & Direct (ring-contam.) \\\midrule")
    combos_v = sorted({(r["group"], r["deconv_setting"], int(r["mag_k"]), r["in_cert25"]) for r in vend_ext},
                      key=lambda x: (x[0], -x[2]))
    for grp, dset, mk, inc in combos_v:
        sub_v = [r for r in vend_ext if r["group"] == grp and int(r["mag_k"]) == mk]
        mm = {r["model"]: flt(r["mean_shift_pct"]) for r in sub_v}
        A(f"{grp} & {dset} & {mk}k & {'yes' if inc == 'True' else 'no'} & "
          f"{fmt_v(mm.get('pooled', float('nan')), 3, True)} & {fmt_v(mm.get('ext1', float('nan')), 3, True)} & "
          f"{fmt_v(mm.get('ext2', float('nan')), 3, True)} & {fmt_v(mm.get('pade_mtf', float('nan')), 3, True)} & "
          f"{fmt_v(mm.get('exp_mtf', float('nan')), 3, True)} & {fmt_v(mm.get('measured', float('nan')), 3, True)} \\\\")
    A(r"\bottomrule\end{tabular}}\end{table}")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Controlled single-tile mitigation performance across 16 linear-filter conditions (mean paired shift in \% across periods $6.9, 13.6$~px, $L\in\{40,\infty\}$~px, $Q_{\mathrm{ref}}\in\{30,100\}$ and $\sigma_{\mathrm{corr}}\in\{0,0.7\}$~px).}\label{tab:S13}")
    A(r"\begin{tabular}{@{}lrrrr@{}}\toprule")
    A(r"Filter & \texttt{Gauss128} & \texttt{GaussPlane128} & \texttt{GaussBgSub128} & \texttt{DTFT256} \\\midrule")
    for r in ep_sum:
        A(f"{r['filter']} & {fmt_v(flt(r['mean_gauss128_pct']), 4, True)} & {fmt_v(flt(r['mean_plane128_pct']), 4, True)} & "
          f"{fmt_v(flt(r['mean_bgsub128_pct']), 4, True)} & {fmt_v(flt(r['mean_dtft256_pct']), 4, True)} \\\\")
    A(r"\bottomrule\end{tabular}\end{table}")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Extended standalone uncertainty budgets of $K$ across 2025 and 2026: baseline \texttt{auto}, tile-bootstrap Type~A floor (\texttt{auto\_boot\_floor}), local-subregion $K_{\mathrm{local}}$ (\texttt{auto\_local\_roi}, incorporating FOV gradients and single-direction anisotropy), conditional \texttt{cert+} and symmetric \texttt{cert++} (GUM 95\% $U_{\mathrm{rel}}$ in \%).}\label{tab:S14}")
    A(r"\begin{tabular}{@{}llrrrrrr@{}}\toprule")
    A(r"Year & $M$ & \texttt{auto} & \texttt{auto} (boot floor) & $K_{\mathrm{local}}$ (local ROI) & \texttt{cert} ($k=2$) & \texttt{cert+} & \texttt{cert++} \\\midrule")
    for yr, mags_l in (("2025", [800, 600, 500, 400]), ("2026", [1000, 800, 600, 500, 400])):
        for mk in mags_l:
            def _u(bname, col="U_gum_95_pct", sub="all_frames"):
                return flt(pick(bud_up, year=yr, mag_k=mk, subset=sub, budget=bname)[0][col])
            A(f"{yr} & {mag_s(mk)} & {_u('auto_real_est'):.2f} & {_u('auto_boot_floor'):.2f} & {_u('auto_local_roi'):.2f} & "
              f"{_u('cert_2term', 'U_cert_fixed_k2_exact_pct'):.2f} & {_u('cert_plus'):.2f} & {_u('cert_plusplus'):.2f} \\\\")
    def _u1m(bname, col="U_gum_95_pct"):
        return flt(pick(bud_up, year="2026", mag_k=1000, subset="excl_anomalous_frame", budget=bname)[0][col])
    A(f"2026 & 1M$^*$ & {_u1m('auto_real_est'):.2f} & {_u1m('auto_boot_floor'):.2f} & {_u1m('auto_local_roi'):.2f} & "
      f"{_u1m('cert_2term', 'U_cert_fixed_k2_exact_pct'):.2f} & {_u1m('cert_plus'):.2f} & {_u1m('cert_plusplus'):.2f} \\\\")
    A(r"\bottomrule\end{tabular}")
    A(r"\par\smallskip\parbox{\linewidth}{\scriptsize\raggedright Note: In 2026 1M and 800k, adding infinite-degree-of-freedom Type~B terms ($K_{\mathrm{local}}$) increases $u_c(K)$ ($2.03\% \to 2.24\%$ at 1M) yet lowers the Welch--Satterthwaite GUM expanded uncertainty ($6.98\% \to 6.26\%$) because $\nu_{\mathrm{eff}}$ rises from $2.6$ to $3.9$ and reduces $t_{0.975}(\nu_{\mathrm{eff}})$ (the classical small-$\nu$ Welch--Satterthwaite non-monotonicity). Student-log Monte Carlo 95\% half-widths remain strictly monotonic ($8.22\% \to 8.42\%$ at 1M). Single-direction anisotropy in $K_{\mathrm{local}}$ and \texttt{cert++} is propagated as a U-shaped (arcsine) distribution bounded on $[-\varepsilon,+\varepsilon]$ with standard uncertainty $\varepsilon/\sqrt{2}$.}\end{table}")

    A(r"\begin{table}[!htbp]\centering\footnotesize")
    A(r"\caption{Comparison sensitivity envelopes of $\delta = 100\ln(K_{\mathrm{auto}}/K_{\mathrm{cert}})$ (\%) across all 30 scenarios (2025) and 10 scenarios (2026) under conditional \texttt{cert+} and symmetric \texttt{cert++}.}\label{tab:S15}")
    A(r"\begin{tabular}{@{}llrcccc@{}}\toprule")
    A(r"Year & $M$ & $\delta$ (\%) & \texttt{cert+} excl.\ 0 & \texttt{cert+} envelope (\%) & \texttt{cert++} excl.\ 0 & \texttt{cert++} envelope (\%) \\\midrule")
    for yr, mags_l in (("2025", [800, 600, 500, 400]), ("2026", [1000, 800, 600, 500, 400])):
        for mk in mags_l:
            cp = pick(cmp_up, year=yr, mag_k=mk, subset="all_frames", mode="cert_plus_base")[0]
            cpp = pick(cmp_up, year=yr, mag_k=mk, subset="all_frames", mode="cert_plusplus_symmetric")[0]
            A(f"{yr} & {mag_s(mk)} & {fmt_v(flt(cp['delta_lnK_pct']),2,True)} & {cp['scenarios_excl_0']} & "
              f"[{fmt_v(flt(cp['envelope_lo_pct']),2,True)}, {fmt_v(flt(cp['envelope_hi_pct']),2,True)}] & "
              f"{cpp['scenarios_excl_0']} & [{fmt_v(flt(cpp['envelope_lo_pct']),2,True)}, {fmt_v(flt(cpp['envelope_hi_pct']),2,True)}] \\\\")
    cp1 = pick(cmp_up, year="2026", mag_k=1000, subset="excl_anomalous_frame", mode="cert_plus_base")[0]
    cpp1 = pick(cmp_up, year="2026", mag_k=1000, subset="excl_anomalous_frame", mode="cert_plusplus_symmetric")[0]
    A(f"2026 & 1M$^*$ & {fmt_v(flt(cp1['delta_lnK_pct']),2,True)} & {cp1['scenarios_excl_0']} & "
      f"[{fmt_v(flt(cp1['envelope_lo_pct']),2,True)}, {fmt_v(flt(cp1['envelope_hi_pct']),2,True)}] & "
      f"{cpp1['scenarios_excl_0']} & [{fmt_v(flt(cpp1['envelope_lo_pct']),2,True)}, {fmt_v(flt(cpp1['envelope_hi_pct']),2,True)}] \\\\")
    A(r"\bottomrule\end{tabular}")
    A(r"\par\smallskip\parbox{\linewidth}{\scriptsize\raggedright Note: In \texttt{cert++}, 10-fringe whole-pixel cursor quantization ($\pm 1/(10D)$, rectangular $a/\sqrt{3}$) and single-direction anisotropy (U-shaped $\varepsilon/\sqrt{2}$) model systematic unrecorded endpoint-definition and fixed-orientation habits across the three certificate readings. Sensitivity check on 2025 Student-log 95\% intervals: replacing rectangular cursor quantization with a symmetric two-endpoint triangular distribution ($a/\sqrt{6}$) still reconciles three of four magnifications with zero (800k $[-2.95, +0.14]\%$, 600k $[-3.74, -0.80]\%$, 500k $[-4.26, +0.41]\%$, 400k $[-4.69, +0.73]\%$); additionally dividing both cursor and anisotropy terms by $\sqrt{3}$ under an idealized assumption of three fully independent random draws leaves 500k and 400k reconciled with zero and places 800k marginally outside ($[-2.78, -0.03]\%$).}\end{table}")

    A(r"""\newpage
\section{Reproducibility Package, Software Environment and Anonymized Derived Peak Dataset}\label{sec:S6}

All numerical analyses, neural-network trainings and multislice optical simulations were executed using Python~3.11, NumPy~2.4, SciPy~1.17, PyTorch~2.11, \texttt{bm3d}~4.0.3 and \texttt{abTEM}~1.0. To support independent verification during double-anonymized peer review and permanent archiving upon acceptance without exposing restricted raw archive files, the accompanying anonymized reproducibility archive submitted alongside the manuscript includes:
\begin{enumerate}\sloppy
  \item \textbf{Core Python library (\texttt{src/jlmetro/}) and experiment scripts}: Synthetic polycrystalline lattice and CTF generators, all sub-pixel estimators (\texttt{Gauss128}, \texttt{GaussPlane128}, \texttt{GaussBgSub128}, \texttt{DTFT}, \texttt{GPA}, \texttt{Centroid}, real-space profile), binomial dose-thinning and restoration wrappers (\texttt{P1}--\texttt{P3}, Anscombe \texttt{BM3D}, 32-channel U-Net \texttt{N2V} and \texttt{N2N}), exact 2D windowed expected-spectrum calculators, and GUM / Student-log Monte Carlo uncertainty propagation.
  \item \textbf{Derived CSV tables}: The archive contains the numerical summaries and plotting inputs used to reproduce the reported tables and figures. Reproduction settings are in the included configurations.
  \item \textbf{Anonymized 2026 full-dose reference-peak table} (\nolinkurl{reference_peaks_2026_12frames_anonymized.csv}): Contains all $9\,082$ indexed $128\times 128$-px reference Au\{111\} reflections across the 12 raw 2026 micrographs (400k--800k), recording frame index ($0$--$11$), nominal magnification, specimen position ID ($1$--$3$), normalized tile centre $(y/2048, x/2048)$, refined reciprocal coordinates $(k_y, k_x)$ in $\text{cycles px}^{-1}$, and full-dose quality ratio $Q$.
\end{enumerate}

\end{document}
""")

    out_tex = MS / "supplementary.tex"
    out_tex.write_text("\n".join(tex), encoding="utf-8")
    print(f"Wrote {out_tex} ({len(tex)} lines)")


def main():
    build_si_figures()
    build_supplementary_tex()


if __name__ == "__main__":
    main()
