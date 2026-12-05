import collections
import csv
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tables"
R1 = ROOT / "results/E_review_round1"
R2 = ROOT / "results/E_review_round2"
R3 = ROOT / "results/E_review_1128"
MAGS_25 = [800, 600, 500, 400]
MAGS_26 = [1000, 800, 600, 500, 400]

STATE = {
    "within": "within",
    "exceeds": "exceeds",
    "indeterminate": "indet.",
    "insufficient": "insuff.",
}
METHOD = {
    "P1": "Gaussian (P1)",
    "P2": "Wiener (P2)",
    "P3": "Bragg mask (P3)",
    "P4": "BM3D (P4)",
    "N2V-self": "N2V",
    "N2N-self": "N2N",
}


def read_csv(rel_or_path):
    p = Path(rel_or_path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def pick(rows, **kw):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def flt(x):
    return float(x)


def mag_str(mk):
    mk = int(mk)
    return f"{mk}k" if mk < 1000 else "1M"


def tex_num(s):
    return re.sub(r"-(?=\d)", "${-}$", s)


def tex_ci_compact(mean_v, lo_v, hi_v, digits=2):
    mean_r = 0.0 if round(mean_v, digits) == 0 else mean_v
    lo_r = 0.0 if round(lo_v, digits) == 0 else lo_v
    hi_r = 0.0 if round(hi_v, digits) == 0 else hi_v
    m_s = f"{0.0:.{digits}f}" if mean_r == 0.0 else tex_num(f"{mean_r:+.{digits}f}")
    lo_s = tex_num(f"{lo_r:.{digits}f}")
    hi_s = tex_num(f"{hi_r:.{digits}f}")
    return rf"{m_s}\,[{lo_s},\,{hi_s}]"


def note_box(tex_note):
    return (
        r"\par\smallskip\parbox{\linewidth}{\footnotesize\raggedright "
        + tex_note
        + "}"
    )


def md_table(md, title, headers, rows, note=""):
    md.append(f"## {title}\n")
    md.append("| " + " | ".join(headers) + " |")
    md.append("|" + "|".join("---" for _ in headers) + "|")
    for r in rows:
        md.append("| " + " | ".join(str(c).replace("|", r"\|") for c in r) + " |")
    if note:
        md.append(f"\n{note}")
    md.append("")


def fmt_df(df_val):
    if math.isinf(df_val) or df_val >= 1e4:
        return r"${>}10^{4}$", ">10^4"
    if df_val < 10:
        return f"{df_val:.1f}", f"{df_val:.1f}"
    return f"{df_val:.0f}", f"{df_val:.0f}"


def build_table1(md):
    inventory = read_csv(R3 / "cert_diagnostics/per_image_41_inventory.csv")
    exposure = read_csv("results/exposure_groups.csv")
    rows_25 = [row for row in inventory if row["role"] in ("cert25", "extra25")]
    rows_26 = [row for row in inventory if row["role"] == "cert26"]

    blocks = [
        (
            "2025",
            [r for r in rows_25 if r["group"] == "A25" and int(r["mag_k"]) in (800, 400)],
            r"\raggedright Vendor deconv.\\ $(\sigma,\alpha)=(1,0.59)$",
            "Vendor deconv. (1, 0.59)",
            r"\raggedright 2025 certificate comparison; vendor-transfer check",
            "2025 certificate comparison; vendor-transfer check",
        ),
        (
            "",
            [r for r in rows_25 if r["group"] == "A25b"],
            r"\raggedright Vendor deconv.\\ $(\sigma,\alpha)=(1,0.55)$",
            "Vendor deconv. (1, 0.55)",
            r"\raggedright 2025 certificate comparison; vendor-transfer check",
            "2025 certificate comparison; vendor-transfer check",
        ),
        (
            "",
            [r for r in rows_25 if r["group"] == "A25" and int(r["mag_k"]) in (600, 500)],
            r"\raggedright Vendor deconv.\\ $(\sigma,\alpha)=(1,0.59)$",
            "Vendor deconv. (1, 0.59)",
            r"\raggedright Additional 2025 images: repeatability and vendor-transfer checks",
            "Additional 2025 images: repeatability and vendor-transfer checks",
        ),
        (
            "2026",
            rows_26,
            r"\raggedright None\\ (raw counts)",
            "None (raw counts)",
            (
                r"\raggedright Protocol selection, detector gain, paired dose/restoration "
                r"(400k--800k, 12 images) and 2026 certificate comparison"
            ),
            "Protocol selection, detector gain, paired dose/restoration (400k–800k, 12 images) and 2026 certificate comparison",
        ),
    ]

    tex_rows = []
    md_rows = []
    for yr_s, sub, proc_tex, proc_md, role_tex, role_md in blocks:
        cnt = collections.Counter(int(r["mag_k"]) for r in sub)
        mag_items = [f"{mag_str(k)}$\\times${v}" for k, v in sorted(cnt.items(), reverse=True)]
        mag_items_md = [f"{mag_str(k)}×{v}" for k, v in sorted(cnt.items(), reverse=True)]
        if len(mag_items) >= 4:
            mags_tex = r"\raggedright " + ", ".join(mag_items[:3]) + r",\\ " + ", ".join(mag_items[3:])
        else:
            mags_tex = r"\raggedright " + ", ".join(mag_items)
        mags_md = ", ".join(mag_items_md)
        subset = "auxiliary" if sub[0]["role"] == "extra25" else "certificate"
        settings = sorted({(float(r["exp_ms"]), int(r["frames"])) for r in exposure
                           if r["group"] == sub[0]["group"] and r["mag_subset"] == subset})
        exposure_frames = [f"{ms:g} / {frames}" for ms, frames in settings]
        settings_tex = r"\raggedright " + r"\\ ".join(exposure_frames)
        tex_rows.append(rf"{yr_s} & {mags_tex} & {settings_tex} & {proc_tex} & {role_tex} \tabularnewline")
        md_rows.append([yr_s or "2025", mags_md, ", ".join(exposure_frames), proc_md, role_md])

    note_tex = (
        r"Nominal specimen pixel sizes $p_{\mathrm{nom}}$ are 14.43, 18.04, 24.05, 28.86 and 36.08~pm at "
        r"1M, 800k, 600k, 500k and 400k. The 2025 and 2026 \NMIshort\ certificates evaluate the corresponding "
        r"certificate image sets using \CRMname\ ($d_{\mathrm{ref}}=0.2322$~nm, $U=0.0030$~nm, $k=2$). "
        r"The 2025 exports include camera deconvolution and linear dynamic-range scaling without histogram clipping, "
        r"whereas the 2026 frames retain raw integer counts (gain $0.073$ counts per equivalent quantum); "
        r"per-frame header and pixel-count audits are tabulated in Supplementary Table~S5."
    )

    lines = [
        r"\begin{table}[!t]\centering",
        (
            r"\caption{Image-set inventory for the \CRMcode\ Au\{111\} micrographs "
            r"(\TEMcamera, $2048\times2048$~px).}\label{tab:data}"
        ),
        r"\smallskip",
        r"{\setlength{\tabcolsep}{3.8pt}\begin{tabular}{@{}lp{3.00cm}p{2.55cm}p{2.75cm}p{4.90cm}@{}}",
        r"\toprule",
        r"Year & Images by mag. & \raggedright Exposure (ms) / integrated frames & Camera processing & Role in this study \tabularnewline",
        r"\midrule",
        tex_rows[0],
        r"\addlinespace[2.0pt]",
        tex_rows[1],
        r"\addlinespace[2.0pt]",
        tex_rows[2],
        r"\midrule",
        tex_rows[3],
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 1 (tab:data): Image-set inventory",
        ["Year", "Images by mag.", "Exposure (ms) / integrated frames", "Camera processing", "Role in this study"],
        md_rows,
    )
    return "\n".join(lines) + "\n"


def build_table2(md):
    est_rows = [
        (r"\texttt{Gauss128} (primary)", "128", r"2$\times$ padded FFT, $7\times7$ patch",
         "2D elliptical Gaussian + constant pedestal", r"$\leq 4\times 10^{-4}$"),
        (r"\texttt{GaussPlane128}", "128", r"2$\times$ padded FFT, $11\times11$ patch",
         "2D elliptical Gaussian + tilted planar pedestal", r"$\leq 2\times 10^{-3}$"),
        (r"\texttt{GaussBgSub128}", "128", r"2$\times$ padded FFT, $7\times7$ patch",
         r"Outlier-clipped radial shell subtraction + \texttt{Gauss128}", r"$\leq 2\times 10^{-5}$"),
        (r"\texttt{DTFT256} / \texttt{DTFT128}", "256 / 128", r"Continuous $|\mathrm{DTFT}|^2$ peak",
         r"Iterated $5\times5$ local log-quadratic maximum", r"$\leq 10^{-9}$"),
        (r"\texttt{GPA08} / \texttt{GPA15}", "256", r"Gaussian mask $\sigma_k = 0.08, 0.15|\mathbf{g}|$",
         "Iterated real-space geometric phase gradient", r"$\leq 4\times 10^{-4}$"),
        (r"\texttt{Cent15}", "256", r"Gaussian mask $\sigma_k = 0.15|\mathbf{g}|$",
         "Iterated power-weighted spectral centroid", r"$\leq 4\times 10^{-4}$"),
    ]
    proc_rows = [
        (r"\texttt{P0} (baseline)", "Unprocessed", "Thinned count map without restoration", r"$\eta = 0$"),
        (r"\texttt{P1} (Gaussian)", "Linear low-pass", r"Isotropic Gaussian blur, $\sigma = 1.0$~px", r"$\eta < 0$"),
        (r"\texttt{P2} (Wiener)", "Linear sharpen", r"Gaussian inverse ($\sigma = 1.0$~px, $\alpha = 0.1$, $|H|_{\max}=1.7$)", r"$\eta > 0$"),
        (r"\texttt{P3} (Bragg mask)", "Linear passband", r"Flat-top annulus ($0.75\,k_{111}$--$1.25\,k_{200}$, $0.1\,k_{111}$ taper)", r"$\eta = 0$"),
        (r"\texttt{P4} (\texttt{BM3D})", "Patch collaborative", "Anscombe VST + unit-variance BM3D + exact unbiased inverse", "Adaptive"),
        (r"\texttt{N2V} (self-sup.)", "Blind-spot U-Net", r"32-ch, 2-pool U-Net (471k params), $2\%$ masked in $5\times5$", "Adaptive"),
        (r"\texttt{N2N} (self-sup.)", "Split-frame U-Net", "Binomial half-dose split, bidirectional 32-ch U-Net, summed output", "Adaptive"),
    ]

    tex_est = [rf"{a} & {b} & \raggedright {c} & \raggedright {d} & {e} \tabularnewline" for a, b, c, d, e in est_rows]
    tex_proc = [rf"{a} & {b} & \multicolumn{{2}}{{l}}{{{c}}} & {d} \tabularnewline" for a, b, c, d in proc_rows]

    note_tex = (
        r"Sinusoid baseline error gives the maximum relative period error $100|\hat{D}-D|/D$ (\%) on noise-free "
        r"Hann-windowed sinusoids across orientations and non-integer frequencies ($6.9$--$13.6$~px period). "
        r"$\eta = \mathrm{d}\ln|H(k)|^2/\mathrm{d}k|_{k_{111}}$ denotes the local log-power transfer slope across the "
        r"Au\{111\} band ($0.07$--$0.15\text{ cycles px}^{-1}$). \texttt{GaussPlane128} uses an $11\times11$ padded "
        r"neighbourhood ($\pm 2.5$ unpadded bins) so patch borders sample background outside the $\pm 2$-bin Hann mainlobe."
    )

    lines = [
        r"\begin{table}[!t]\centering",
        r"\caption{Summary of sub-pixel spacing estimators and image-processing conditions.}\label{tab:methods}",
        r"\smallskip",
        r"{\setlength{\tabcolsep}{3.0pt}\begin{tabular}{@{}llp{3.70cm}p{5.10cm}r@{}}",
        r"\toprule",
        r"Estimator code & Tile $N$ (px) & Spectral support & Localization / background model & Sinusoid err.\ (\%) \tabularnewline",
        r"\midrule",
        *tex_est,
        r"\midrule",
        r"Processing code & Category & \multicolumn{2}{l}{Operation and key hyperparameters} & Slope $\eta(k_{111})$ \tabularnewline",
        r"\midrule",
        *tex_proc,
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 2 (tab:methods): Estimators and restoration conditions",
        ["Code", "Tile / Category", "Support / Operation", "Model", "Baseline / Slope"],
        [list(r) for r in est_rows] + [[a, b, c, "", d] for a, b, c, d in proc_rows],
    )
    return "\n".join(lines) + "\n"


def build_table3(md):
    bud = read_csv(R3 / "cert_diagnostics/budgets_upgraded.csv")

    row_specs = (
        [("2025", mk, "all_frames", "") for mk in MAGS_25]
        + [("2026", mk, "all_frames", "") for mk in MAGS_26]
        + [("2026", 1000, "excl_anomalous_frame", r"$^{*}$")]
    )

    tex_rows = []
    md_rows = []
    prev_yr = None
    for year, mk, sub, tag in row_specs:
        if prev_yr is not None and year != prev_yr and sub == "all_frames":
            tex_rows.append(r"\midrule")
        if sub == "excl_anomalous_frame":
            tex_rows.append(r"\addlinespace[1.5pt]")

        a = pick(bud, year=year, mag_k=mk, subset=sub, budget="auto_real_est")[0]
        c2 = pick(bud, year=year, mag_k=mk, subset=sub, budget="cert_2term")[0]
        cpp = pick(bud, year=year, mag_k=mk, subset=sub, budget="cert_plusplus")[0]

        yr_cell = year if (year != prev_yr and sub == "all_frames") else ""
        prev_yr = year
        m_cell = mag_str(mk) + tag
        m_md = mag_str(mk) + ("*" if tag else "")
        n_img = a["n_img"]
        d_auto = f"{flt(a['d_auto_nm']):.5f}"
        d_cert = f"{flt(a['d_cert_nm']):.5f}"
        s_cert_s = f"{flt(a['s_cert_nm']):.5f}"
        k_auto = f"{flt(a['K']):.4f}"
        u_rel = f"{flt(a['u_rel_pct']):.2f}"
        nu_tex, nu_md = fmt_df(flt(a["nu_eff"]))
        U_gum = f"{flt(a['U_gum_95_pct']):.2f}"
        st_raw = f"[{flt(a['student_log_lo_pct']):.2f}, {flt(a['student_log_hi_pct']):+.2f}]"
        st_iv = tex_num(st_raw)
        k_cert = f"{flt(c2['K']):.4f}"
        U_prt = f"{flt(c2['U_cert_fixed_k2_exact_pct']):.2f}"
        U_ws = f"{flt(c2['U_gum_95_pct']):.2f}"
        U_cpp = f"{flt(cpp['U_gum_95_pct']):.2f}"

        tex_rows.append(
            f"{yr_cell} & {m_cell} & {n_img} & {d_auto} & {d_cert} & {s_cert_s} & "
            f"{k_auto} & {u_rel} & {nu_tex} & {U_gum} & {st_iv} & "
            f"{k_cert} & {U_prt} & {U_ws} & {U_cpp} \\\\"
        )
        md_rows.append(
            [year, m_md, n_img, d_auto, d_cert, s_cert_s, k_auto, u_rel, nu_md, U_gum, st_raw, k_cert, U_prt, U_ws, U_cpp]
        )

    cp25 = ", ".join(
        f"{flt(pick(bud, year='2025', mag_k=m, subset='all_frames', budget='cert_plus')[0]['U_gum_95_pct']):.2f}"
        for m in MAGS_25
    )
    cp26 = ", ".join(
        f"{flt(pick(bud, year='2026', mag_k=m, subset='all_frames', budget='cert_plus')[0]['U_gum_95_pct']):.2f}"
        for m in MAGS_26
    )
    note_tex = (
        r"Spacings $d$ are evaluated at $p_{\mathrm{nom}}$ (calibrated pixel size $= K p_{\mathrm{nom}}$; magnification "
        r"ratio $= 1/K$). For 2026 1M and 800k, distinct certificate readings ($0.2354, 0.2295, 0.2303$~nm and "
        r"$0.2305, 0.2342, 0.2305$~nm) both sum to $0.6952$~nm, giving identical five-digit means $0.23173$~nm with "
        r"different $s_{\mathrm{cert}}$. Automated budgets combine $u(d_{\mathrm{ref}})=U/2$, image repeatability, "
        r"same-window narrow-band estimator agreement (\texttt{Gauss128} vs.\ \texttt{DTFT128}, $\pm 0.07\%$), fringe selection, simulated CTF ($\pm 0.54\%$), conservative "
        r"2025 vendor deconvolution ($\pm 0.32\%$) and temperature (Table~\ref{tab:budget}). $U_{\mathrm{rel}}^{k=2}$ "
        r"evaluates the two-term relative formula for $K$ at fixed $k=2$, $2[u_{\mathrm{rel}}^2(d_{\mathrm{ref}}) + "
        r"s_{\mathrm{cert}}^2/(3d_{\mathrm{cert}}^2)]^{1/2}$ (differing by $0.05$--$0.09$ percentage points from the "
        r"certificates' absolute-spacing formula divided by $d_{\mathrm{cert}}$), whereas "
        r"$U_{\mathrm{rel}}^{\mathrm{2\text{-}term}}$ uses Welch--Satterthwaite $t_{0.975}(\nu_{\mathrm{eff}})$ and "
        r"$U_{\mathrm{rel}}^{\mathrm{cert++}}$ adds manual cursor/region and single-direction anisotropy terms "
        rf"(conditional \texttt{{cert+}} gives ${cp25}\%$ in 2025 and ${cp26}\%$ in 2026; Supplementary Table~S14). "
        r"1M$^{*}$: two-frame concordant 2026 1M subset excluding the anomalous evening 1M frame "
        r"($0.22236$~nm, $3.1\%$ single-frame ellipticity)."
    )

    lines = [
        r"\begin{table}[!t]\centering",
        (
            r"\caption{Automated full-field and certificate Au\{111\} spacings and pixel-size correction factors "
            r"$K = d_{\mathrm{ref}}/d_{\mathrm{nom}}$ with relative uncertainties.}\label{tab:K}"
        ),
        r"\smallskip",
        r"{\setlength{\tabcolsep}{2.1pt}\begin{tabular}{@{}llrrrrrrrrrrrrr@{}}",
        r"\toprule",
        (
            r" & & & \multicolumn{3}{c}{Spacing at $p_{\mathrm{nom}}$ (nm)} & "
            r"\multicolumn{5}{c}{Automated $K_{\mathrm{auto}}$ (uncertainties in \%)} & "
            r"\multicolumn{4}{c}{Certificate $K_{\mathrm{cert}}$ (\%)} \\"
        ),
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-11}\cmidrule(lr){12-15}",
        (
            r"Set & $M$ & $n$ & $d_{\mathrm{auto}}$ & $d_{\mathrm{cert}}$ & $s_{\mathrm{cert}}$ & "
            r"$K_{\mathrm{auto}}$ & $u_{\mathrm{rel}}$ & $\nu_{\mathrm{eff}}$ & $U_{\mathrm{rel}}$ & "
            r"Student-log 95\% & $K_{\mathrm{cert}}$ & $U_{\mathrm{rel}}^{k=2}$ & "
            r"$U_{\mathrm{rel}}^{\mathrm{2\text{-}term}}$ & $U_{\mathrm{rel}}^{\mathrm{cert++}}$ \\"
        ),
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 3 (tab:K): Automated and certificate spacings and correction factors",
        [
            "Set", "M", "n", "d_auto (nm)", "d_cert (nm)", "s_cert (nm)",
            "K_auto", "u_rel (%)", "nu_eff", "U_rel GUM (%)", "Student-log 95% (%)",
            "K_cert", "U_print k=2 (%)", "U_2term WS (%)", "U_cert++ (%)",
        ],
        md_rows,
    )
    return "\n".join(lines) + "\n"


def build_table4(md):
    r1_sum = [r for r in read_csv(R1 / "restat/summary.csv") if r["part"] == "real" and r["support"] == "pairwise"]
    r1_rep = read_csv(R1 / "restat/repeatability.csv")
    mit = read_csv(R3 / "mitigation/mitigation_summary.csv")

    tex_rows = []
    md_rows = []
    for d_idx, (dose, neq_s) in enumerate((("0.03", "175"), ("0.001", "5.8"))):
        if d_idx > 0:
            tex_rows.append(r"\midrule")
        for m_idx, m in enumerate(("P1", "P2", "P3", "P4", "N2V-self", "N2N-self")):
            p_cell = f"{dose} ({neq_s})" if m_idx == 0 else ""
            g = pick(r1_sum, dose=dose, group="pooled", method=m, estimator="gauss128")[0]
            bg = pick(mit, p=dose, group="pooled", method=m, estimator="bgsub128")[0]
            dt = pick(r1_sum, dose=dose, group="pooled", method=m, estimator="dtft256")[0]
            rep_dt = pick(r1_rep, dose=dose, group="pooled", method=m, estimator="dtft256")[0]

            g_sh = tex_ci_compact(flt(g["shift_mean_pct"]), flt(g["ci95_lo_pct"]), flt(g["ci95_hi_pct"]), 2)
            g_ret = f"{100.0 * flt(g['retained_fraction']):.0f}"
            g_st = f"{STATE[g['state']]} / {STATE[g['position_state']]}"

            bg_sh = tex_ci_compact(flt(bg["shift_mean_pct"]), flt(bg["ci95_lo_pct"]), flt(bg["ci95_hi_pct"]), 2)
            bg_ret = f"{flt(bg['retention_pct']):.0f}"
            bg_st = STATE[bg["state_3pos_t2"]]

            dt_sh = tex_ci_compact(flt(dt["shift_mean_pct"]), flt(dt["ci95_lo_pct"]), flt(dt["ci95_hi_pct"]), 2)
            dt_ret = f"{100.0 * flt(dt['retained_fraction']):.0f}"
            dt_sd = f"{flt(rep_dt['rms_sd_ratio']):.2f}"

            tex_rows.append(
                f"{p_cell} & {METHOD[m]} & {g_sh} & {g_ret} & {g_st} & "
                f"{bg_sh} & {bg_ret} & {bg_st} & {dt_sh} & {dt_ret} & {dt_sd} \\\\"
            )
            md_rows.append([
                f"{dose} ({neq_s})" if m_idx == 0 else "", METHOD[m],
                f"{flt(g['shift_mean_pct']):+.2f} [{flt(g['ci95_lo_pct']):.2f}, {flt(g['ci95_hi_pct']):.2f}]",
                g_ret, g_st,
                f"{flt(bg['shift_mean_pct']):+.2f} [{flt(bg['ci95_lo_pct']):.2f}, {flt(bg['ci95_hi_pct']):.2f}]",
                bg_ret, bg_st,
                f"{flt(dt['shift_mean_pct']):+.2f} [{flt(dt['ci95_lo_pct']):.2f}, {flt(dt['ci95_hi_pct']):.2f}]",
                dt_ret, dt_sd,
            ])

    tex_rows.append(r"\midrule")
    tex_rows.append(
        r"\multicolumn{11}{@{}l}{\textit{Per-magnification mean shifts (\%) across 800k\,/\,600k\,/\,500k\,/\,400k at $p=0.001$ ($2.8 / 4.2 / 6.2 / 10.1$~q/px; full table in Supplementary Table~S7):}} \\"
    )
    for m_idx, m in enumerate(("P4", "N2V-self")):
        mags_k = ("800k", "600k", "500k", "400k")
        g_quad = "/".join(tex_num(f"{flt(pick(r1_sum, dose='0.001', group=mk, method=m, estimator='gauss128')[0]['shift_mean_pct']):+.2f}") for mk in mags_k)
        bg_quad = "/".join(tex_num(f"{flt(pick(mit, p='0.001', group=mk, method=m, estimator='bgsub128')[0]['shift_mean_pct']):+.2f}") for mk in mags_k)
        dt_quad = "/".join(tex_num(f"{flt(pick(r1_sum, dose='0.001', group=mk, method=m, estimator='dtft256')[0]['shift_mean_pct']):+.2f}") for mk in mags_k)
        p_lbl = "0.001 by $M$" if m_idx == 0 else ""
        tex_rows.append(
            rf"{p_lbl} & {METHOD[m]} & \multicolumn{{3}}{{c}}{{{g_quad}}} & \multicolumn{{3}}{{c}}{{{bg_quad}}} & \multicolumn{{3}}{{c}}{{{dt_quad}}} \\"
        )
        md_rows.append([
            "0.001 by M" if m_idx == 0 else "", METHOD[m],
            "/".join(f"{flt(pick(r1_sum, dose='0.001', group=mk, method=m, estimator='gauss128')[0]['shift_mean_pct']):+.2f}" for mk in mags_k), "—", "—",
            "/".join(f"{flt(pick(mit, p='0.001', group=mk, method=m, estimator='bgsub128')[0]['shift_mean_pct']):+.2f}" for mk in mags_k), "—", "—",
            "/".join(f"{flt(pick(r1_sum, dose='0.001', group=mk, method=m, estimator='dtft256')[0]['shift_mean_pct']):+.2f}" for mk in mags_k), "—", "—",
        ])

    note_tex = (
        r"Paired shift $\Delta_P = 100(k_{P0}/k_P - 1)$ (Eq.~(\ref{eq:dP0})) on identical thinned realizations "
        r"(three dilutions per $p$; seeds $0,1$ for \texttt{N2V}/\texttt{N2N}). \texttt{Gauss128} and \texttt{DTFT256} "
        r"report the frozen baseline series matching Fig.~\ref{fig:dose}; \texttt{GaussBgSub128} is evaluated on the "
        r"paired mitigation run (retrained network baselines agree within $\leq 0.07$ percentage points, Supplementary "
        r"Section~S4). Parentheses after $p$ give pooled mean equivalent quanta px$^{-1}$ ($84$--$302$~q/px at $p=0.03$; "
        r"$2.8$--$10.1$~q/px at $p=0.001$). Bracketed intervals are 12-image 95\% $t$-intervals; \texttt{Gauss128} State "
        r"reports \texttt{12-img / 3-pos $t_2$} classifications against $\pm 0.2\%$, and \texttt{GaussBgSub128} gives the "
        r"3-position $t_2$ state. Ret.: pairwise retained percentage of full-dose reference peaks. SD: 3-realization "
        r"fixed-peak repeat SD ratio under \texttt{DTFT256} (under \texttt{Gauss128} at $p=0.001$, SD ratios are "
        r"$1.38, 1.07, 0.98$ for \texttt{BM3D}, \texttt{N2V}, \texttt{N2N})."
    )

    lines = [
        r"\begin{table}[!t]\centering",
        (
            r"\caption{Paired restoration spacing shifts, 3-position $t_2$ states and radial background-levelling "
            r"mitigation on dose-thinned 2026 raw frames (12 images, 400k--800k).}\label{tab:shift}"
        ),
        r"\smallskip",
        r"{\setlength{\tabcolsep}{1.9pt}\begin{tabular}{@{}llrrlrrlrrr@{}}",
        r"\toprule",
        (
            r" & & \multicolumn{3}{c}{\texttt{Gauss128} (primary)} & "
            r"\multicolumn{3}{c}{\texttt{GaussBgSub128} (levelled)} & "
            r"\multicolumn{3}{c}{\texttt{DTFT256} ($N=256$)} \\"
        ),
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
        (
            r"$p$ (q/px) & Method & Shift (\%) [95\% CI] & Ret. & State (img/$t_2$) & "
            r"Shift (\%) [95\% CI] & Ret. & $t_2$ & Shift (\%) [95\% CI] & Ret. & SD \\"
        ),
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 4 (tab:shift): Paired restoration shifts and mitigation",
        ["p (q/px)", "Method", "Gauss128 [95% CI]", "Ret.", "State (img/t2)",
         "GaussBgSub128 [95% CI]", "Ret.", "t2 State", "DTFT256 [95% CI]", "Ret.", "SD"],
        md_rows,
    )
    return "\n".join(lines) + "\n"


def build_table5(md):
    c = read_csv(R2 / "crossed_all/summary.csv")
    ests = ("gauss128", "dtft128", "gauss256", "dtft256")

    tex_rows = []
    md_rows = []
    for d_idx, dose in enumerate(("0.03", "0.001")):
        if d_idx > 0:
            tex_rows.append(r"\midrule")
        for m_idx, m in enumerate(("P1", "P4", "N2V-self", "N2N-self")):
            zz = [pick(c, p=dose, group="pooled", method=m, estimator=e, support="all_estimators")[0] for e in ests]
            row_tex = [dose if m_idx == 0 else "", METHOD[m]]
            row_md = [dose if m_idx == 0 else "", METHOD[m]]
            for z in zz:
                raw = f"{flt(z['shift_mean_pct']):+.3f} [{flt(z['ci95_lo_pct']):.3f}, {flt(z['ci95_hi_pct']):.3f}]"
                m_s = tex_num(f"{flt(z['shift_mean_pct']):+.3f}")
                lo_s = tex_num(f"{flt(z['ci95_lo_pct']):.3f}")
                hi_s = tex_num(f"{flt(z['ci95_hi_pct']):.3f}")
                sh_tex = rf"{m_s}\,[{lo_s},{hi_s}]"
                sup_tex = r"$^{a}$" if z["state"] == "insufficient" else ""
                sup_md = "^a" if z["state"] == "insufficient" else ""
                row_tex.append(sh_tex + sup_tex)
                row_md.append(raw + sup_md)
            ret_s = f"{100 * flt(zz[0]['retained_fraction']):.0f}"
            img_s = f"{zz[0]['n_images']}/{zz[0]['n_images_expected']}"
            row_tex += [ret_s, img_s]
            row_md += [ret_s, img_s]
            tex_rows.append(" & ".join(row_tex) + r" \\")
            md_rows.append(row_md)

    note_tex = (
        r"Reference peaks are fixed on full-dose frames on non-overlapping 256-px tiles; each concentric 128-px tile "
        r"shares the exact same centre (Section~\ref{sec:metrics}). Within each row, all four columns evaluate the "
        r"identical four-way common peak set valid in the reference, unprocessed (\texttt{P0}) and restored frames "
        r"(Ret., in \%; note that different methods retain slightly different common subsets). $^{a}$11 of 12 images "
        r"retained $\geq 10$ four-way common peaks; interval computed over the 11 valid images."
    )

    lines = [
        r"\begin{table}[!t]\centering",
        (
            r"\caption{Crossed estimator $\times$ tile-size experiment: paired spacing shifts (\%) [95\% CI] "
            r"on concentric tile centres and common reflections.}\label{tab:crossed}"
        ),
        r"\smallskip",
        r"{\setlength{\tabcolsep}{2.2pt}\begin{tabular}{@{}llrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Paired shift (\%) [95\% CI] on four-way common support} & & \\",
        r"\cmidrule(lr){3-6}",
        r"$p$ & Method & \texttt{Gauss128} & \texttt{DTFT128} & \texttt{Gauss256} & \texttt{DTFT256} & Ret. & $n_{\mathrm{img}}$ \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 5 (tab:crossed): Crossed estimator x tile-size experiment",
        ["p", "Method", "Gauss128", "DTFT128", "Gauss256", "DTFT256", "Ret. (%)", "n_img"],
        md_rows,
    )
    return "\n".join(lines) + "\n"


def build_table6(md):
    c_old = pick(read_csv(R1 / "budget/components.csv"), year="2025", bounds="observed_range_outward")
    bud_up = pick(read_csv(R3 / "cert_diagnostics/budgets_upgraded.csv"), year="2025", subset="all_frames")
    cur_map = {int(r["mag_k"]): r for r in read_csv(R3 / "cert_diagnostics/cursor_quantization.csv") if r["set"] == "cert25"}
    pm25 = {int(r["mag_k"]): r for r in read_csv("results/E1_v2_cert25/per_mag.csv")}

    comp_data = {}
    for mk in MAGS_25:
        a_d = {z["component"]: flt(z["gum_standard_u_pct"]) for z in c_old if int(z["mag_k"]) == mk and z["budget"] == "auto"}
        cp_d = {z["component"]: flt(z["gum_standard_u_pct"]) for z in c_old if int(z["mag_k"]) == mk and z["budget"] == "cert_full"}
        a_d["est"] = 0.07 / math.sqrt(3.0)
        a_d["vendor"] = 0.32 / math.sqrt(3.0)
        cp_d["vendor"] = 0.32 / math.sqrt(3.0)
        cur = cur_map[mk]
        u_cur = flt(cur["one_px_span_pct"]) / math.sqrt(3.0)
        u_reg = abs(100.0 * (flt(cur["proxy_mean_nm"]) / flt(pm25[mk]["d_auto_nm"]) - 1.0)) / math.sqrt(3.0)
        cpp_d = dict(cp_d)
        cpp_d["manual_cursor"] = u_cur
        cpp_d["manual_region"] = u_reg
        cpp_d["aniso_1dir"] = flt(pm25[mk]["eps_pct"]) / math.sqrt(2.0)
        comp_data[mk] = {"auto_real_est": a_d, "cert_plus": cp_d, "cert_plusplus": cpp_d}

    spec = [
        ("d_ref", r"\raggedright Reference $d_{\mathrm{ref}}$", "B, norm.", r"Cert.\ $U/2$"),
        ("rep_auto", r"\raggedright Repeatability, auto", "A, $t$", r"$s_{\mathrm{img}}/\sqrt{n}$"),
        ("rep_cert", r"\raggedright Repeatability, cert.", "A, $t$", r"$s_{\mathrm{cert}}/\sqrt{3}$"),
        ("est", r"\raggedright Estimator agreement", "B, rect.", r"$\pm 0.07\%$ (128~px)"),
        ("sel", r"\raggedright Fringe selection", "B, rect.", r"$|Q{\geq}300 - Q{\geq}30|$"),
        ("manual_cursor", r"\raggedright Cursor 1-px span", "B, rect.", r"$\pm 1/(10D)$"),
        ("manual_region", r"\raggedright Manual region proxy", "B, rect.", r"Proxy offset"),
        ("aniso_1dir", r"\raggedright Single-dir.\ aniso.", "B, U-sh.", r"$\pm\varepsilon$ ($\div\sqrt{2}$)"),
        ("ctf", r"\raggedright CTF, full field", "B, rect.", r"$\pm 0.54\%$ (sim.)"),
        ("ctf_protocol", r"\raggedright CTF, differential", "B, rect.", r"$\pm 0.50\%$ (sim.)"),
        ("vendor", r"\raggedright Vendor deconv.", "B, rect.", r"$\pm 0.32\%$ (E5)"),
        ("temp", r"\raggedright Temperature", "B, rect.", r"$\pm 1.4\times10^{-3}\%$"),
    ]

    tex_rows = []
    md_rows = []
    for r_idx, (key, lab_t, typ, bas) in enumerate(spec):
        if r_idx > 0:
            tex_rows.append(r"\addlinespace[1.2pt]")
        vals_t, vals_m = [], []
        for b in ("auto_real_est", "cert_plus", "cert_plusplus"):
            for mk in MAGS_25:
                v = comp_data[mk][b].get(key)
                if v is None:
                    vals_t.append("---")
                    vals_m.append("—")
                else:
                    s_u = f"{v:.3f}" if v >= 0.01 else f"{v:.4f}"
                    vals_t.append(s_u)
                    vals_m.append(s_u)
        tex_rows.append(" & ".join([lab_t, typ, bas] + vals_t) + r" \tabularnewline")
        md_rows.append([key, typ, bas] + vals_m)

    comb_t, comb_m = [], []
    for b in ("auto_real_est", "cert_plus", "cert_plusplus"):
        for mk in MAGS_25:
            u_c = f"{flt(pick(bud_up, mag_k=mk, budget=b)[0]['u_rel_pct']):.2f}"
            comb_t.append(u_c)
            comb_m.append(u_c)
    tex_rows.append(r"\midrule")
    tex_rows.append(r"\multicolumn{3}{@{}l}{Combined $u_c(K)$ (\%)} & " + " & ".join(comb_t) + r" \tabularnewline")
    md_rows.append(["Combined u_c(K)", "", ""] + comb_m)

    note_tex = (
        r"\texttt{auto}: automated full-field \texttt{Gauss128} procedure (same-window narrow-band agreement compares "
        r"\texttt{Gauss128} against \texttt{DTFT128} on 128-px tiles, $\pm 0.07\%$; simultaneous window-and-estimator "
        r"differences against \texttt{DTFT256} are reported separately in Section~\ref{sec:res-cert} and Supplementary "
        r"Section~S3, while wide-mask \texttt{GPA15}/\texttt{Cent15} carry up to $1.4\%$ background-slope bias and are "
        r"excluded). \texttt{cert+}: conditional certificate budget "
        r"adding shared optical and vendor terms while omitting unrecorded manual readout terms. \texttt{cert++}: "
        r"symmetric certificate budget incorporating systematic whole-pixel cursor quantization over a 10-fringe span, "
        r"manual high-$Q$ region-selection offset and unaveraged single-direction anisotropy modelled as a U-shaped "
        r"(arcsine) distribution with standard uncertainty $\varepsilon/\sqrt{2}$. Rectangular half-widths are divided by "
        r"$\sqrt{3}$; temperature covers $\pm 1$~K ambient drift (beam-induced gold-film heating of a few K adds "
        r"$\lesssim 0.02\%$ and remains negligible relative to $u(d_{\mathrm{ref}})$). In $K_{\mathrm{auto}}/K_{\mathrm{cert}}$ "
        r"comparisons (Table~\ref{tab:compare}), common $d_{\mathrm{ref}}$, full-field CTF, common vendor transfer and "
        r"temperature cancel. Applying $K$ to a local subregion rather than the full frame adds residual FOV distortion "
        r"gradients and single-direction anisotropy ($u_c = 0.86$--$1.00\%$, $U_{\mathrm{rel}} = 1.69$--$1.96\%$ in 2025; "
        r"Supplementary Table~S14). Replacing the very small 2025 500k inter-image repeatability ($0.0055\%$) "
        r"with its tile-bootstrap floor ($0.041\%$) changes $U_{\mathrm{rel}}$ by $<0.01$ percentage points."
    )

    lines = [
        r"\begin{table}[!t]\centering",
        (
            r"\caption{Within-session relative standard uncertainty budgets of $K$ (\%) for the 2025 certificate "
            r"image set under \texttt{auto}, conditional \texttt{cert+} and symmetric \texttt{cert++}.}\label{tab:budget}"
        ),
        r"\smallskip",
        r"{\setlength{\tabcolsep}{1.9pt}\begin{tabular}{@{}p{2.25cm}lp{1.85cm}rrrrrrrrrrrr@{}}",
        r"\toprule",
        (
            r" & & & \multicolumn{4}{c}{\texttt{auto} (\%)} & "
            r"\multicolumn{4}{c}{\texttt{cert+} (\%)} & "
            r"\multicolumn{4}{c}{\texttt{cert++} (\%)} \tabularnewline"
        ),
        r"\cmidrule(lr){4-7}\cmidrule(lr){8-11}\cmidrule(lr){12-15}",
        (
            r"Component & Type & Basis & "
            r"800k & 600k & 500k & 400k & 800k & 600k & 500k & 400k & 800k & 600k & 500k & 400k \tabularnewline"
        ),
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 6 (tab:budget): 2025 session uncertainty budget (auto, cert+, cert++)",
        ["Component", "Type", "Basis"]
        + [f"{b} {m}k" for b in ("auto", "cert+", "cert++") for m in MAGS_25],
        md_rows,
    )
    return "\n".join(lines) + "\n"


def build_table7(md):
    cmp_up = read_csv(R3 / "cert_diagnostics/comparisons_upgraded.csv")

    row_specs = (
        [("2025", mk, "all_frames", "") for mk in MAGS_25]
        + [("2026", mk, "all_frames", "") for mk in MAGS_26]
        + [("2026", 1000, "excl_anomalous_frame", r"$^{*}$")]
    )

    tex_rows = []
    md_rows = []
    prev_yr = None
    for year, mk, sub, tag in row_specs:
        if prev_yr is not None and year != prev_yr and sub == "all_frames":
            tex_rows.append(r"\midrule")
        if sub == "excl_anomalous_frame":
            tex_rows.append(r"\addlinespace[1.5pt]")

        cp = pick(cmp_up, year=year, mag_k=mk, subset=sub, mode="cert_plus_base")[0]
        cpp = pick(cmp_up, year=year, mag_k=mk, subset=sub, mode="cert_plusplus_symmetric")[0]

        yr_cell = year if (year != prev_yr and sub == "all_frames") else ""
        prev_yr = year
        m_cell = mag_str(mk) + tag
        m_md = mag_str(mk) + ("*" if tag else "")
        dl = tex_num(f"{flt(cp['delta_lnK_pct']):+.2f}")

        cp_nu, cp_nu_m = fmt_df(flt(cp["nu_eff"]))
        cp_k = f"{flt(cp['k_gum']):.2f}"
        cp_st = tex_num(f"[{flt(cp['student_lo_pct']):+.2f}, {flt(cp['student_hi_pct']):+.2f}]")
        cp_sc = cp["scenarios_excl_0"]

        cpp_u = f"{flt(cpp['u_diff_pct']):.2f}"
        cpp_nu, cpp_nu_m = fmt_df(flt(cpp["nu_eff"]))
        cpp_k = f"{flt(cpp['k_gum']):.2f}"
        cpp_gm_lo = flt(cpp['gum_lo_pct'])
        cpp_gm_hi = flt(cpp['gum_hi_pct'])
        cpp_gm_hi_s = f"{cpp_gm_hi:+.3f}" if (abs(cpp_gm_hi) < 0.005 and cpp_gm_hi != 0) else f"{cpp_gm_hi:+.2f}"
        cpp_gm = tex_num(f"[{cpp_gm_lo:+.2f}, {cpp_gm_hi_s}]")
        cpp_st = tex_num(f"[{flt(cpp['student_lo_pct']):+.2f}, {flt(cpp['student_hi_pct']):+.2f}]")
        cpp_sc = cpp["scenarios_excl_0"]

        tex_rows.append(
            f"{yr_cell} & {m_cell} & {dl} & "
            f"{cp_nu} / {cp_k} & {cp_st} & {cp_sc} & "
            f"{cpp_u} & {cpp_nu} / {cpp_k} & {cpp_gm} & {cpp_st} & {cpp_sc} \\\\"
        )
        md_rows.append([
            year, m_md, f"{flt(cp['delta_lnK_pct']):+.2f}",
            f"{cp_nu_m} / {cp_k}", f"[{flt(cp['student_lo_pct']):+.2f}, {flt(cp['student_hi_pct']):+.2f}]", cp_sc,
            cpp_u, f"{cpp_nu_m} / {cpp_k}", f"[{flt(cpp['gum_lo_pct']):+.2f}, {flt(cpp['gum_hi_pct']):+.2f}]",
            f"[{flt(cpp['student_lo_pct']):+.2f}, {flt(cpp['student_hi_pct']):+.2f}]", cpp_sc,
        ])

    note_tex = (
        r"Because $K \propto 1/d$, $d_{\mathrm{auto}} > d_{\mathrm{cert}}$ corresponds to negative "
        r"$\delta = 100\ln(K_{\mathrm{auto}}/K_{\mathrm{cert}})$. Base settings use independent repeatabilities "
        r"($\rho=0$), differential CTF $\pm 0.50\%$ and zero differential vendor term; scenario grids (30 in 2025; "
        r"10 in 2026) cross propagation route (GUM with $k=t_{0.975}(\nu_{\mathrm{eff}})$; Normal-log MC with "
        r"$\rho=0,0.5,1$; Student-log MC), differential CTF ($\pm 0.50\%$ or $\pm 1.08\%$) and 2025 differential vendor "
        r"transfer ($0$, $\pm 0.32\%$, $\pm 0.64\%$). 1M$^{*}$: excluding the anomalous evening 1M frame. "
        r"Full scenario envelopes are plotted in Fig.~\ref{fig:budget}(b,c) and tabulated in Supplementary Table~S15."
    )

    lines = [
        r"\begin{table}[!tp]\centering",
        (
            r"\caption{Same-image-set comparisons $\delta = 100\ln(K_{\mathrm{auto}}/K_{\mathrm{cert}})$ "
            r"under conditional \texttt{cert+} and symmetric \texttt{cert++}.}\label{tab:compare}"
        ),
        r"\smallskip",
        r"{\setlength{\tabcolsep}{2.4pt}\begin{tabular}{@{}llrcrrcrrrr@{}}",
        r"\toprule",
        (
            r" & & & \multicolumn{3}{c}{Conditional \texttt{cert+}} & "
            r"\multicolumn{5}{c}{Symmetric \texttt{cert++} (with manual readout \& anisotropy)} \\"
        ),
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-11}",
        (
            r"Set & $M$ & $\delta$ (\%) & $\nu_{\mathrm{eff}} / k$ & Student-log 95\% & Excl.\ 0 & "
            r"$u(\delta)$ & $\nu_{\mathrm{eff}} / k$ & GUM 95\% & Student-log 95\% & Excl.\ 0 \\"
        ),
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}}",
        note_box(note_tex),
        r"\end{table}",
    ]
    md_table(
        md,
        "Table 7 (tab:compare): Automated vs certificate comparison (cert+ and cert++)",
        [
            "Set", "M", "delta (%)", "cert+ nu/k", "cert+ Student-log 95%", "cert+ Excl. 0",
            "cert++ u(delta)", "cert++ nu/k", "cert++ GUM 95%", "cert++ Student-log 95%", "cert++ Excl. 0",
        ],
        md_rows,
    )
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Consolidated Manuscript Tables (generated by p1_calibration/scripts/tables_ms.py)\n"]
    builders = [
        ("ms_table1", build_table1),
        ("ms_table2", build_table2),
        ("ms_table3", build_table3),
        ("ms_table4", build_table4),
        ("ms_table5", build_table5),
        ("ms_table6", build_table6),
        ("ms_table7", build_table7),
    ]
    for name, fn in builders:
        tex_content = fn(md)
        (OUT / f"{name}.tex").write_text(tex_content, encoding="utf-8")
    (OUT / "ms_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {len(builders)} tables to {OUT}/ms_table1.tex..ms_table7.tex and {OUT}/ms_tables.md")


if __name__ == "__main__":
    main()
