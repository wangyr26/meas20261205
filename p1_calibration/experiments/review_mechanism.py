import os

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
import itertools
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter
from scipy.signal import convolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from e3d_mechanism import crop, signal_frame
from jlmetro.estimators import measure_at
from jlmetro.lattice import measure_at_gauss, padded_power, refine_gauss_fft
from jlmetro.runmeta import write_meta
from jlmetro.spectral import dtft_power, hann2, prep_tile
from review_common import interval, paired_shift, valid_frequency, write_csv

CFG_PATH = P1 / "configs/E_review_round1.yaml"


def gaussian_kernel(sigma):
    if sigma == 0:
        return np.ones(1)
    radius = int(4 * sigma + 0.5)
    xx = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (xx / sigma) ** 2)
    return k / k.sum()


class WindowedNoise:
    def __init__(self, n, kernel):
        self.n = n
        self.w = np.hanning(n)
        self.x = np.arange(n)
        self.cov = np.convolve(kernel, kernel[::-1])
        self.lags = np.arange(-(len(kernel)-1), len(kernel))
        wc = np.correlate(self.w, self.w, mode="full")
        self.cov_window = self.cov * wc[n - 1 + self.lags]
        self.row_sum = convolve(np.ones(n), self.cov, mode="same")

    def _one(self, freq):
        freq = np.atleast_1d(freq)
        lag_exp = np.exp(-2j * np.pi * freq[:, None] * self.lags)
        pix_exp = np.exp(-2j * np.pi * freq[:, None] * self.x)
        a = np.real(lag_exp @ self.cov_window)
        w = pix_exp @ self.w
        b = pix_exp @ (self.w * self.row_sum)
        return a, w, b

    def power(self, ky, kx):
        ay, wy, by = self._one(ky)
        ax, wx, bx = self._one(kx)
        W = np.outer(wy, wx)
        B = np.outer(by, bx)
        size = self.n ** 2
        out = np.outer(ay, ax) - 2 * np.real(np.conj(W) * B) / size
        out += np.abs(W) ** 2 * self.row_sum.sum() ** 2 / size ** 2
        return np.maximum(out, 0)


def expected_dtft_peak(w, ky0, kx0, noise, noise_var):
    from jlmetro.estimators import _A_PINV, _G, _U, _V
    n = w.shape[0]
    h = 0.5 / n
    ky, kx = ky0, kx0
    for _ in range(80):
        fy, fx = ky + _G * h, kx + _G * h
        P = dtft_power(w, fy, fx) + noise_var * noise.power(fy, fx)
        if not np.all(P > 0):
            return np.nan
        c = _A_PINV @ np.log(P).ravel()
        H = np.array([[2*c[3], c[5]], [c[5], 2*c[4]]])
        if np.linalg.eigvalsh(H).max() < 0:
            u, v = np.linalg.solve(H, -c[1:3])
        else:
            i = np.argmax(P)
            u, v = _U.ravel()[i], _V.ravel()[i]
        u, v = float(np.clip(u, -2, 2)), float(np.clip(v, -2, 2))
        ky, kx = ky + u*h, kx + v*h
        if np.hypot(ky-ky0, kx-kx0) > 1.5/n:
            return np.nan
        if max(abs(u), abs(v)) < 0.5:
            if h < 2e-7:
                return float(np.hypot(ky, kx))
            h /= 4
    return np.nan


class LocalNoise:
    def __init__(self, n, kernel):
        self.n = n
        self.kernel = kernel
        self.x = np.arange(len(kernel)) - (len(kernel)-1)/2
        self.window_energy = float(np.sum(hann2(n) ** 2))

    def power(self, ky, kx):
        hy = np.exp(-2j*np.pi*np.atleast_1d(ky)[:, None]*self.x) @ self.kernel
        hx = np.exp(-2j*np.pi*np.atleast_1d(kx)[:, None]*self.x) @ self.kernel
        return self.window_energy * np.outer(abs(hy)**2, abs(hx)**2)


def cell(job):
    idx, period, L, Q, corr_sigma, cfg = job
    C = cfg["mechanism"]
    rng = np.random.default_rng(cfg["seed"] + idx * 1009)
    s, (ky, kx) = signal_frame(C["frame_size"], C["reference_tile"], period,
                              C["angle_deg"], L, C["contrast"], C["phase"])
    sf = gaussian_filter(s, C["filter_sigma"], mode="reflect")
    kernel = gaussian_kernel(corr_sigma)
    colour_normalizer = float(np.sum(kernel**2))
    kernel = kernel / np.sqrt(colour_normalizer)
    filtered_kernel = np.convolve(kernel, gaussian_kernel(C["filter_sigma"]))
    ref_n = C["reference_tile"]
    ref_noise = WindowedNoise(ref_n, kernel)
    power_signal = dtft_power(prep_tile(crop(s, ref_n)), ky, kx)[0, 0]
    noise_var = float(power_signal / (Q * ref_noise.power(ky, kx)[0, 0]))
    estimates = {f"{est}{n}": np.full((C["n_real"], 2), np.nan)
                 for n in C["tiles"] for est in ("gauss", "dtft")}
    predictions = {}
    for n in C["tiles"]:
        for label, noise_class in (("exact_window", WindowedNoise), ("local_psd", LocalNoise)):
            ep = {est: [] for est in ("gauss", "dtft")}
            for clean, kern in ((s, kernel), (sf, filtered_kernel)):
                w = prep_tile(crop(clean, n))
                nm = noise_class(n, kern)
                freq = (np.arange(2*n)-n)/(2*n)
                P = padded_power(w) + noise_var * nm.power(freq, freq)
                g = refine_gauss_fft(P, ky, kx)
                ep["gauss"].append(float(np.hypot(*g)) if g is not None else np.nan)
                ep["dtft"].append(expected_dtft_peak(w, ky, kx, nm, noise_var))
            for est, (k0, k1) in ep.items():
                predictions[(f"{est}{n}", label)] = float(paired_shift(k1, k0))
    pk = [dict(y0=0, x0=0, ky=ky, kx=kx)]
    for repeat in range(C["n_real"]):
        eps = rng.normal(size=s.shape)
        if corr_sigma > 0:
            eps = gaussian_filter(eps, corr_sigma, mode="reflect") / colour_normalizer
        x = s + np.sqrt(noise_var) * eps
        xf = gaussian_filter(x, C["filter_sigma"], mode="reflect")
        for n in C["tiles"]:
            for m, image in enumerate((x, xf)):
                tile = crop(image, n)
                estimates[f"gauss{n}"][repeat, m] = measure_at_gauss(tile, pk, n)[0]
                estimates[f"dtft{n}"][repeat, m] = measure_at(tile, pk, n)[0]
    common = np.logical_and.reduce([np.all(valid_frequency(k), axis=1) for k in estimates.values()])
    rows = []
    for est, k in estimates.items():
        for support in ("pairwise", "all_estimators"):
            ok = np.all(valid_frequency(k), axis=1) if support == "pairwise" else common
            shifts = paired_shift(k[ok, 1], k[ok, 0])
            ci = interval(shifts, cfg["confidence"])
            err = 100 * ((1/period) / k[ok] - 1)
            ep = predictions[(est, "exact_window")]
            row = dict(cell=idx, period_px=period, L_px=L, Q_ref=Q, noise_correlation_sigma=corr_sigma,
                       estimator=est, support=support, n_success=ci["n"], n_repeats=C["n_real"],
                       failure_fraction=float(1-ok.mean()), shift_mean_pct=ci["mean"],
                       ci95_lo_pct=ci["lo"], ci95_hi_pct=ci["hi"],
                       ep_exact_pct=ep, ep_local_pct=predictions[(est, "local_psd")],
                       mean_minus_ep_pct=ci["mean"]-ep, ep_in_mean_ci=bool(ci["lo"] <= ep <= ci["hi"]),
                       mean_over_ep=ci["mean"]/ep if abs(ep) > 1e-10 else np.nan)
            for j, label in enumerate(("p0", "p1")):
                row[f"{label}_true_bias_pct"] = float(err[:, j].mean()) if len(err) else np.nan
                row[f"{label}_repeat_sd_pct"] = float(err[:, j].std(ddof=1)) if len(err)>1 else np.nan
                row[f"{label}_true_rmse_pct"] = float(np.sqrt(np.mean(err[:, j]**2))) if len(err) else np.nan
            row["sd_ratio"] = row["p1_repeat_sd_pct"] / row["p0_repeat_sd_pct"]
            rows.append(row)
    return rows, estimates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    started = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["mechanism"]
    if args.smoke:
        C.update(periods=C["periods"][:1], L_px=C["L_px"][:1], Q_ref=C["Q_ref"][:1],
                 noise_correlation_sigma=C["noise_correlation_sigma"][:1], n_real=8)
    jobs = [(i, *params, cfg) for i, params in enumerate(itertools.product(
        C["periods"], C["L_px"], C["Q_ref"], C["noise_correlation_sigma"]))]
    out = P1 / cfg["out"] / ("mechanism_smoke" if args.smoke else "mechanism")
    out.mkdir(parents=True, exist_ok=True)
    rows, raw = [], {}
    with ThreadPoolExecutor(cfg["workers"]) as pool:
        futures = {pool.submit(cell, job): job[0] for job in jobs}
        for future in as_completed(futures):
            idx = futures[future]
            rr, estimates = future.result()
            rows.extend(rr)
            raw.update({f"{idx}|{name}": k for name, k in estimates.items()})
            print(f"cell {idx} done; elapsed {time.time()-started:.0f}s", flush=True)
    rows.sort(key=lambda r: (r["cell"], r["estimator"], r["support"]))
    write_csv(out / "summary.csv", rows)
    np.savez_compressed(out / "peaks.npz", **raw)
    write_meta(out, CFG_PATH, cfg["seed"], dict(runtime_s=round(time.time()-started, 2), smoke=args.smoke,
        design="fixed phase and structure; identical noise for both filters and all windows/estimators",
        ep="discrete stationary covariance through sample-mean subtraction and Hann window",
        limitations="linear Gaussian restoration only; per-cell Monte Carlo CI, not new experimental specimens"))


if __name__ == "__main__":
    main()
