import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from e3d_mechanism import crop, signal_frame
from jlmetro.estimators import measure_at, peak_width2
from jlmetro.lattice import (
    measure_at_bgsub_gauss,
    measure_at_gauss,
    measure_at_gauss_plane,
    padded_power,
    refine_gauss_fft,
)
from jlmetro.restoration.linear import bragg_ring, gauss, ring_mask_H, wiener, wiener_gauss_H
from jlmetro.runmeta import write_meta
from jlmetro.spectral import dtft_power, hann2, prep_tile
from review_common import interval, paired_shift, read_csv, valid_frequency, write_csv

CFG_PATH = P1 / "configs/E_review_1128.yaml"


class Exact2DWindowedNoise:

    def __init__(self, n, H_total_on_grid):
        self.n = n
        W = hann2(n)
        self.W = W
        M_fft = H_total_on_grid.shape[0]
        R_full = np.fft.ifft2(np.abs(H_total_on_grid) ** 2).real
        indices = np.arange(-(n - 1), n) % M_fft
        R = R_full[np.ix_(indices, indices)]
        A = fftconvolve(W, W[::-1, ::-1], mode="full")
        self.AR = A * R
        self.lags = np.arange(-(n - 1), n, dtype=float)
        self.coords = np.arange(n, dtype=float)
        ones = np.ones((n, n), dtype=float)
        S_full = fftconvolve(ones, R, mode="full")
        self.S_R = S_full[n - 1:2 * n - 1, n - 1:2 * n - 1]
        self.WS_R = W * self.S_R
        self.S_tot = float(self.S_R.sum())

    def power_grid_points(self, fy, fx):
        fy = np.atleast_1d(fy)
        fx = np.atleast_1d(fx)
        ey_lag = np.exp(-2j * np.pi * np.outer(fy, self.lags))
        ex_lag = np.exp(-2j * np.pi * np.outer(self.lags, fx))
        term1 = np.real(ey_lag @ self.AR @ ex_lag)

        ey_c = np.exp(-2j * np.pi * np.outer(fy, self.coords))
        ex_c = np.exp(-2j * np.pi * np.outer(self.coords, fx))
        W_hat = ey_c @ self.W @ ex_c
        B_hat = ey_c @ self.WS_R @ ex_c
        sz = float(self.n ** 2)
        out = term1 - 2.0 * np.real(np.conj(W_hat) * B_hat) / sz + (np.abs(W_hat) ** 2) * (self.S_tot / (sz ** 2))
        return np.maximum(out, 0.0)

    def padded_expected_noise(self, pad=2):
        m = pad * self.n
        arr = np.zeros((m, m), dtype=float)
        L = 2 * self.n - 1
        start = m // 2 - (self.n - 1)
        arr[start:start + L, start:start + L] = self.AR
        term1 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(arr))).real

        W_hat = np.fft.fftshift(np.fft.fft2(self.W, s=(m, m)))
        B_hat = np.fft.fftshift(np.fft.fft2(self.WS_R, s=(m, m)))
        sz = float(self.n ** 2)
        out = term1 - 2.0 * np.real(np.conj(W_hat) * B_hat) / sz + (np.abs(W_hat) ** 2) * (self.S_tot / (sz ** 2))
        return np.maximum(out, 0.0)


def expected_dtft_2d(w_sig, ky0, kx0, noise_obj, noise_var):
    from jlmetro.estimators import _A_PINV, _G, _U, _V
    n = w_sig.shape[0]
    h = 0.5 / n
    ky, kx = float(ky0), float(kx0)
    for _ in range(80):
        fy, fx = ky + _G * h, kx + _G * h
        P = dtft_power(w_sig, fy, fx) + noise_var * noise_obj.power_grid_points(fy, fx)
        if not np.all(P > 0):
            return np.nan
        c = _A_PINV @ np.log(P).ravel()
        H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
        if np.linalg.eigvalsh(H).max() < 0:
            u, v = np.linalg.solve(H, -c[1:3])
        else:
            i = int(np.argmax(P))
            u, v = _U.ravel()[i], _V.ravel()[i]
        u, v = float(np.clip(u, -2, 2)), float(np.clip(v, -2, 2))
        ky, kx = ky + u * h, kx + v * h
        if np.hypot(ky - ky0, kx - kx0) > 1.5 / n:
            return np.nan
        if max(abs(u), abs(v)) < 0.5:
            if h < 2e-7:
                return float(np.hypot(ky, kx))
            h /= 4.0
    return np.nan


def _filter_H_grid(fname, M_fft, period, p2_cfg, p3_cfg, p1_sigma=1.0):
    fy = np.fft.fftfreq(M_fft)[:, None]
    fx = np.fft.fftfreq(M_fft)[None, :]
    k = np.hypot(fy, fx)
    if fname == "P0":
        return np.ones_like(k)
    if fname == "P1":
        return _gaussian_transfer(M_fft, p1_sigma)
    if fname == "P2":
        return wiener_gauss_H(k, p2_cfg["sigma"], p2_cfg["alpha"])
    if fname == "P3":
        k111 = 1.0 / period
        k200 = k111 / 0.8660254
        lo, hi = k111 * (1.0 - p3_cfg["halfwidth"]), k200 * (1.0 + p3_cfg["halfwidth"])
        tap = p3_cfg["taper_frac"] * k111
        return ring_mask_H(k, lo, hi, tap, keep_dc_k=0.5 * tap)
    raise ValueError(fname)


def _gaussian_transfer(size, sigma):
    if sigma == 0:
        return np.ones((size, size))
    impulse = np.zeros(size)
    impulse[0] = 1.0
    transfer = np.fft.fft(gaussian_filter1d(impulse, sigma, mode="wrap")).real
    return np.outer(transfer, transfer)


def _apply_filter(img, fname, period, p2_cfg, p3_cfg, p1_sigma=1.0):
    if fname == "P1":
        return gauss(img, p1_sigma)
    if fname == "P2":
        return wiener(img, p2_cfg["sigma"], p2_cfg["alpha"])
    if fname == "P3":
        return bragg_ring(img, period, p3_cfg["halfwidth"], p3_cfg["taper_frac"])
    raise ValueError(fname)


def _worker_ep_cell(job):
    idx, fname, period, L, Q_ref, corr_sigma, r1_cfg, r5_cfg = job
    M_cfg = r1_cfg["mechanism"]
    M_frame = M_cfg["frame_size"]
    M_fft = M_frame
    rng = np.random.default_rng(r1_cfg["seed"] + idx * 1009 + {"P1": 0, "P2": 70000, "P3": 140000}[fname])

    s, (ky, kx) = signal_frame(M_frame, M_cfg["reference_tile"], period, M_cfg["angle_deg"], L, M_cfg["contrast"], 0.0)
    sf = _apply_filter(s, fname, period, r5_cfg["p2"], r5_cfg["p3"], M_cfg["filter_sigma"])

    H_col = _gaussian_transfer(M_fft, corr_sigma)
    H_col = H_col / np.sqrt(np.mean(np.abs(H_col) ** 2))
    H_flt = _filter_H_grid(fname, M_fft, period, r5_cfg["p2"], r5_cfg["p3"], M_cfg["filter_sigma"])

    ref_n = M_cfg["reference_tile"]
    ref_noise = Exact2DWindowedNoise(ref_n, H_col)
    psig = float(dtft_power(prep_tile(crop(s, ref_n)), ky, kx)[0, 0])
    pbg_unit = float(ref_noise.power_grid_points(ky, kx)[0, 0])
    noise_var = psig / (Q_ref * pbg_unit)

    ep_shifts = {}
    for n in M_cfg["tiles"]:
        n_p0 = Exact2DWindowedNoise(n, H_col)
        n_pf = Exact2DWindowedNoise(n, H_col * H_flt)
        ws0 = prep_tile(crop(s, n))
        wsf = prep_tile(crop(sf, n))
        E0 = padded_power(ws0, 2) + noise_var * n_p0.padded_expected_noise(2)
        Ef = padded_power(wsf, 2) + noise_var * n_pf.padded_expected_noise(2)
        g0 = refine_gauss_fft(E0, ky, kx)
        gf = refine_gauss_fft(Ef, ky, kx)
        ep_shifts[f"gauss{n}"] = float(100 * (np.hypot(*g0) / np.hypot(*gf) - 1)) if (g0 and gf) else np.nan
        d0 = expected_dtft_2d(ws0, ky, kx, n_p0, noise_var)
        df = expected_dtft_2d(wsf, ky, kx, n_pf, noise_var)
        ep_shifts[f"dtft{n}"] = float(100 * (d0 / df - 1)) if (np.isfinite(d0) and np.isfinite(df)) else np.nan

    n_real = r5_cfg["n_real"]
    est_names = ["gauss128", "dtft128", "gauss256", "dtft256", "plane128", "radplane128", "bgsub128"]
    k0_mc = {e: np.full(n_real, np.nan) for e in est_names}
    kf_mc = {e: np.full(n_real, np.nan) for e in est_names}

    col_transfer = H_col[:, :M_fft // 2 + 1]
    filtered_transfer = (H_col * H_flt)[:, :M_fft // 2 + 1]
    for r_i in range(n_real):
        white = rng.normal(0.0, np.sqrt(noise_var), (M_frame, M_frame))
        wf = np.fft.rfft2(white)
        x0 = s + np.fft.irfft2(wf * col_transfer, s=white.shape)
        xf = sf + np.fft.irfft2(wf * filtered_transfer, s=white.shape)
        for n in M_cfg["tiles"]:
            pk = [dict(y0=(M_frame - n) // 2, x0=(M_frame - n) // 2, ky=ky, kx=kx, snr=Q_ref)]
            k0_mc[f"gauss{n}"][r_i] = measure_at_gauss(x0, pk, n)[0]
            kf_mc[f"gauss{n}"][r_i] = measure_at_gauss(xf, pk, n)[0]
            k0_mc[f"dtft{n}"][r_i] = measure_at(x0, pk, n)[0]
            kf_mc[f"dtft{n}"][r_i] = measure_at(xf, pk, n)[0]
            if n == 128:
                k0_mc["plane128"][r_i] = measure_at_gauss_plane(x0, pk, 128, half=5)[0]
                kf_mc["plane128"][r_i] = measure_at_gauss_plane(xf, pk, 128, half=5)[0]
                k0_mc["radplane128"][r_i] = measure_at_gauss_plane(x0, pk, 128, half=5, radial_only=True)[0]
                kf_mc["radplane128"][r_i] = measure_at_gauss_plane(xf, pk, 128, half=5, radial_only=True)[0]
                k0_mc["bgsub128"][r_i] = measure_at_bgsub_gauss(x0, pk, 128)[0]
                kf_mc["bgsub128"][r_i] = measure_at_bgsub_gauss(xf, pk, 128)[0]

    rows = []
    k_true = float(np.hypot(ky, kx))
    for est in est_names:
        ok = valid_frequency(k0_mc[est], kf_mc[est])
        sh = paired_shift(kf_mc[est][ok], k0_mc[est][ok])
        ci = interval(sh, 0.95)
        ep_val = ep_shifts.get(est, np.nan)
        in_ci = bool(ci["lo"] <= ep_val <= ci["hi"]) if np.isfinite(ep_val) else False
        b0 = 100.0 * (k_true / k0_mc[est][ok] - 1.0)
        bf = 100.0 * (k_true / kf_mc[est][ok] - 1.0)
        rows.append(dict(
            filter=fname,
            condition=idx,
            period_px=period,
            L_px=L if np.isfinite(L) else "inf",
            Q_ref_128=Q_ref,
            corr_sigma_px=corr_sigma,
            estimator=est,
            n_valid=int(ok.sum()),
            mc_shift_mean_pct=round(ci["mean"], 5),
            mc_ci95_lo_pct=round(ci["lo"], 5),
            mc_ci95_hi_pct=round(ci["hi"], 5),
            mc_repeat_sd_pct=round(float(sh.std(ddof=1)), 5) if len(sh) > 1 else np.nan,
            ep_shift_pct=round(ep_val, 5) if np.isfinite(ep_val) else np.nan,
            abs_mc_minus_ep_pct=round(abs(ci["mean"] - ep_val), 5) if np.isfinite(ep_val) else np.nan,
            mc_over_ep_ratio=round(ci["mean"] / ep_val, 4) if (np.isfinite(ep_val) and abs(ep_val) > 1e-4) else np.nan,
            ep_in_mc_ci95=in_ci,
            p0_true_bias_pct=round(float(b0.mean()), 5),
            pf_true_bias_pct=round(float(bf.mean()), 5),
        ))
    return rows


def audit_round1_p1_outliers():
    r1_rows = [r for r in read_csv(P1 / "results/E_review_round1/mechanism/summary.csv")
               if r["support"] == "pairwise"]
    out = []
    diffs = []
    for r in r1_rows:
        mc_m = float(r["shift_mean_pct"])
        lo, hi = float(r["ci95_lo_pct"]), float(r["ci95_hi_pct"])
        ep = float(r["ep_exact_pct"])
        in_ci = (lo <= ep <= hi)
        diff = mc_m - ep
        diffs.append(abs(diff))
        out.append(dict(
            condition=r["cell"],
            period_px=r["period_px"],
            L_px=r["L_px"],
            Q_ref_128=r["Q_ref"],
            corr_sigma_px=r["noise_correlation_sigma"],
            estimator=r["estimator"],
            mc_shift_mean_pct=round(mc_m, 5),
            mc_ci95_halfwidth_pct=round(0.5 * (hi - lo), 5),
            ep_windowed_pct=round(ep, 5),
            ep_local_pct=round(float(r["ep_local_pct"]), 5),
            mc_minus_ep_pct=round(diff, 5),
            abs_diff_pct=round(abs(diff), 5),
            in_ci95=in_ci,
        ))
    arr = np.asarray(diffs)
    summary_stats = dict(
        n_total=len(out),
        n_in_ci95=sum(1 for x in out if x["in_ci95"]),
        n_outside_ci95=sum(1 for x in out if not x["in_ci95"]),
        abs_err_median_pct=float(np.median(arr)),
        abs_err_iqr_lo_pct=float(np.percentile(arr, 25)),
        abs_err_iqr_hi_pct=float(np.percentile(arr, 75)),
        abs_err_p95_pct=float(np.percentile(arr, 95)),
        abs_err_max_pct=float(np.max(arr)),
    )
    return out, summary_stats


def explain_q_slope_dilution(seed, n_peaks):
    rng = np.random.default_rng(seed)
    k0 = 1.0 / 8.8
    eta = -8.0 * np.pi ** 2 * (1.0 ** 2) * k0
    grain_sizes = rng.uniform(35.0, 95.0, n_peaks)
    base_q = np.exp(rng.uniform(np.log(1.5), np.log(350.0), n_peaks))
    shift_noise = rng.standard_normal(n_peaks)
    z_re, z_im = rng.normal(0.0, np.sqrt(0.5), (2, n_peaks))
    bg_med = np.maximum(rng.normal(np.log(2.0), 0.08, n_peaks), 0.15)

    results = []
    for scenario in ("infinite_L_true_Q", "fixed_L_true_Q", "fixed_L_noisy_Qemp",
                     "variable_L_independent_Qemp", "variable_L_noisy_Qemp"):
        if "fixed_L" in scenario:
            L_px = np.full(n_peaks, 65.0)
        elif scenario == "infinite_L_true_Q":
            L_px = np.full(n_peaks, np.inf)
        else:
            L_px = grain_sizes
        w_win2 = (0.63 / 128.0) ** 2
        w_A2 = 1.0 / (8.0 * np.pi ** 2 * L_px ** 2)
        w2 = w_win2 + w_A2

        if scenario == "variable_L_noisy_Qemp":
            Q_th = base_q * (L_px / 65.0) ** 1.5
        else:
            Q_th = base_q

        b_true_pct = 100.0 * (-eta / k0) * (w_A2 + w2 / Q_th)
        meas_shift_pct = b_true_pct + (0.45 / np.sqrt(np.maximum(Q_th, 1.0))) * shift_noise

        P_peak = (np.sqrt(Q_th) + z_re) ** 2 + z_im ** 2
        Q_emp = P_peak / bg_med

        x_q = Q_th if scenario.endswith("true_Q") else Q_emp
        if scenario == "infinite_L_true_Q":
            meas_shift_pct = b_true_pct
        edges = 2.0 ** np.arange(1.0, 10.5, 0.5)
        med_qs, mean_shifts = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (x_q >= lo) & (x_q < hi)
            if sel.sum() >= 30 and np.median(x_q[sel]) >= 2.0 and np.mean(meas_shift_pct[sel]) > 0:
                med_qs.append(float(np.median(x_q[sel])))
                mean_shifts.append(float(np.mean(meas_shift_pct[sel])))
        slope, icpt = np.polyfit(np.log(med_qs), np.log(mean_shifts), 1)
        results.append(dict(
            scenario=scenario,
            n_bins=len(med_qs),
            log_log_slope=round(float(slope), 4),
            intercept=round(float(icpt), 4),
        ))
    return results


def predeployment_screening_demo():
    from jlmetro.io import all_meta, load, select
    from jlmetro.estimators import find_peaks
    from jlmetro.lattice import self_d111

    m = select(all_meta(), "A26", {400e3})[0]
    img = load(m["path"])
    d111, _, _ = self_d111(img, (0.17 / m["px_nm"], 0.30 / m["px_nm"]))
    k0 = 1.0 / d111
    rows = []
    for n in (128, 256):
        pks = find_peaks(img, n, n // 2, (d111 * 0.935, d111 * 1.065), 100.0, 2)
        w2_list = []
        for p in pks[:40]:
            wt = prep_tile(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n])
            s2 = peak_width2(wt, p["ky"], p["kx"])
            if np.isfinite(s2) and s2 > 0:
                w2_list.append(0.5 * s2)
        w2_med = float(np.median(w2_list))
        w_win2 = (0.63 / n) ** 2
        w_A2_est = max(w2_med - w_win2, 0.0)
        for fname, eta in (
            ("P1_gauss_s1", -8.0 * np.pi ** 2 * 1.0 ** 2 * k0),
            ("P2_wiener", float((np.log(wiener_gauss_H(k0 + 1e-4, 1.0, 0.1) ** 2)
                                 - np.log(wiener_gauss_H(k0 - 1e-4, 1.0, 0.1) ** 2)) / 2e-4)),
            ("P3_flat_passband", 0.0),
        ):
            for q_target in (10.0, 30.0, 100.0):
                b_screen_pct = 100.0 * (-eta / k0) * (w_A2_est + w2_med / q_target)
                rows.append(dict(
                    frame_seq=m["seq"],
                    mag_k=400,
                    tile_N=n,
                    k0_cyc_px=round(k0, 5),
                    measured_w2_med=round(w2_med, 7),
                    filter=fname,
                    eta_cyc_inv=round(eta, 4),
                    target_Q=q_target,
                    predicted_shift_pct=round(b_screen_pct, 4),
                    exceeds_0p2_pct=bool(abs(b_screen_pct) > 0.2),
                ))
    return rows


def main():
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Validate the expected-spectrum prediction and filter screening.")
    parser.add_argument("--reuse-mc", action="store_true", help="Finish tables from this run's saved EP/MC cells")
    args = parser.parse_args()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    r5_cfg = cfg["r5_ep_extended"]
    r1_cfg = yaml.safe_load((P1 / r5_cfg["base_round1"]).read_text())
    M_cfg = r1_cfg["mechanism"]
    out_dir = P1 / cfg["out"] / "ep_extended"
    out_dir.mkdir(parents=True, exist_ok=True)

    conds = list(itertools.product(
        M_cfg["periods"],
        M_cfg["L_px"],
        M_cfg["Q_ref"],
        M_cfg["noise_correlation_sigma"],
    ))
    jobs = [
        (idx, fname, float(p), float(L), float(Q), float(cs), r1_cfg, r5_cfg)
        for fname in r5_cfg["filters"]
        for idx, (p, L, Q, cs) in enumerate(conds)
    ]
    cell_path = out_dir / "ep_p1_p2_p3_cells.csv"
    if args.reuse_mc:
        saved = read_csv(cell_path)
        numeric = ("abs_mc_minus_ep_pct", "mc_over_ep_ratio", "mc_shift_mean_pct")
        all_rows = [{**r, **{k: float(r[k]) for k in numeric}, "ep_in_mc_ci95": r["ep_in_mc_ci95"] == "True"}
                    for r in saved]
        if len(all_rows) != 7 * len(jobs):
            raise ValueError(f"Incomplete EP/MC cells in {cell_path}")
    else:
        print(f"[R5] Running {len(jobs)} single-tile EP vs MC jobs across P1, P2, P3 (+ mitigation estimators)...", flush=True)
        all_rows = []
        with ProcessPoolExecutor(cfg["workers"]) as ex:
            for res in ex.map(_worker_ep_cell, jobs):
                all_rows.extend(res)
        write_csv(cell_path, all_rows)

    sum_rows = []
    for fname in r5_cfg["filters"]:
        sub_4 = [r for r in all_rows if r["filter"] == fname and r["estimator"] in ("gauss128", "dtft128", "gauss256", "dtft256")]
        diffs = np.array([r["abs_mc_minus_ep_pct"] for r in sub_4 if np.isfinite(r["abs_mc_minus_ep_pct"])])
        ratios = np.array([r["mc_over_ep_ratio"] for r in sub_4 if np.isfinite(r["mc_over_ep_ratio"])])
        sum_rows.append(dict(
            filter=fname,
            n_cells=len(sub_4),
            n_ep_in_ci95=sum(1 for r in sub_4 if r["ep_in_mc_ci95"]),
            abs_diff_median_pct=round(float(np.median(diffs)), 5),
            abs_diff_p95_pct=round(float(np.percentile(diffs, 95)), 5),
            abs_diff_max_pct=round(float(np.max(diffs)), 5),
            median_mc_over_ep=round(float(np.median(ratios)), 4) if len(ratios) else np.nan,
            iqr_lo_mc_over_ep=round(float(np.percentile(ratios, 25)), 4) if len(ratios) else np.nan,
            iqr_hi_mc_over_ep=round(float(np.percentile(ratios, 75)), 4) if len(ratios) else np.nan,
            mean_gauss128_pct=round(float(np.mean([r["mc_shift_mean_pct"] for r in all_rows if r["filter"] == fname and r["estimator"] == "gauss128"])), 5),
            mean_plane128_pct=round(float(np.mean([r["mc_shift_mean_pct"] for r in all_rows if r["filter"] == fname and r["estimator"] == "plane128"])), 5),
            mean_radplane128_pct=round(float(np.mean([r["mc_shift_mean_pct"] for r in all_rows if r["filter"] == fname and r["estimator"] == "radplane128"])), 5),
            mean_bgsub128_pct=round(float(np.mean([r["mc_shift_mean_pct"] for r in all_rows if r["filter"] == fname and r["estimator"] == "bgsub128"])), 5),
            mean_dtft256_pct=round(float(np.mean([r["mc_shift_mean_pct"] for r in all_rows if r["filter"] == fname and r["estimator"] == "dtft256"])), 5),
        ))
    write_csv(out_dir / "ep_summary_by_filter.csv", sum_rows)

    r1_audit, r1_stats = audit_round1_p1_outliers()
    write_csv(out_dir / "round1_p1_64cells_audit.csv", r1_audit)

    slope_rows = explain_q_slope_dilution(cfg["seed"], r5_cfg["slope_sim_peaks"])
    write_csv(out_dir / "q_slope_dilution_simulation.csv", slope_rows)

    screen_rows = predeployment_screening_demo()
    write_csv(out_dir / "predeployment_screening_demo.csv", screen_rows)

    write_meta(out_dir, CFG_PATH, cfg["seed"], dict(
        module="R5_ep_extended",
        reused_mc_cells=args.reuse_mc,
        n_mc_per_cell=r5_cfg["n_real"],
        noise_model="Stationary periodic Gaussian noise with identical discrete transfer in EP and MC. Clean signal uses the repository filters.",
        round1_p1_audit=r1_stats,
        slope_dilution=slope_rows,
        runtime_s=round(time.time() - t0, 2),
    ))
    print(f"[R5] Completed in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
