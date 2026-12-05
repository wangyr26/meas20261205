import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlmetro.constants import ROOT as REPO
ROOT = P1

warnings.filterwarnings("ignore")
CFG_PATH = ROOT / "configs" / "E3d.yaml"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def signal_frame(M, N, period, angle, L, contrast, phase):
    yy, xx = np.mgrid[0:M, 0:M].astype(float)
    c = (M - 1) / 2
    k = 1.0 / period
    ky, kx = k * np.sin(np.radians(angle)), k * np.cos(np.radians(angle))
    env = np.ones((M, M)) if not np.isfinite(L) else np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2 * L ** 2))
    return contrast * env * np.cos(2 * np.pi * (ky * (yy - c) + kx * (xx - c)) + phase), (ky, kx)


def crop(a, N):
    o = (a.shape[0] - N) // 2
    return a[o:o + N, o:o + N]


def radial_argmax(w, ky, kx, bg, span, n=4001):
    from jlmetro.spectral import dtft_power
    k0 = np.hypot(ky, kx)
    u = np.array([ky, kx]) / k0
    ks = k0 + np.linspace(-span, span, n)
    P = np.array([dtft_power(w, k * u[0], k * u[1])[0, 0] for k in ks]) + bg(ks)
    i = int(np.argmax(P))
    if 0 < i < n - 1:
        a, b, c = P[i - 1], P[i], P[i + 1]
        return ks[i] + 0.5 * (a - c) / (a - 2 * b + c) * (ks[1] - ks[0])
    return ks[i]


def expected_padded(w_sig, pad, bg_of_k):
    from jlmetro.lattice import padded_power
    P = padded_power(w_sig, pad)
    m = P.shape[0]
    f = (np.arange(m) - m // 2) / m
    return P + bg_of_k(np.hypot(f[:, None], f[None, :]))


def cell_A(args):
    cfg, N, L, Qp, period = args
    from jlmetro.estimators import (measure_at, measure_at_centroid, measure_at_gpa, peak_width2, refine_centroid)
    from jlmetro.lattice import measure_at_gauss, refine_gauss_fft
    from jlmetro.spectral import dtft_power, hann2, prep_tile
    A = cfg["A"]
    sig_f = A["filter_sigma"]
    M = N + 2 * A["pad"]
    rng = np.random.default_rng(abs(hash((N, L, Qp, period, A["seed"]))) % 2 ** 32)
    s0, (ky, kx) = signal_frame(M, N, period, A["angle"], L, A["contrast"], 0.0)
    k0 = np.hypot(ky, kx)
    Nr = A["N_ref"]
    s_ref, _ = signal_frame(Nr + 2 * A["pad"], Nr, period, A["angle"], L, A["contrast"], 0.0)
    sn2 = float(dtft_power(prep_tile(crop(s_ref, Nr)), ky, kx)[0, 0]) / (Qp * float((hann2(Nr) ** 2).sum()))
    w2sum = float((hann2(N) ** 2).sum())
    Psig = float(dtft_power(prep_tile(crop(s0, N)), ky, kx)[0, 0])
    Q_here = Psig / (sn2 * w2sum)
    H2 = lambda k: np.exp(-4 * np.pi ** 2 * sig_f ** 2 * k ** 2)
    bg0 = lambda k: sn2 * w2sum + 0 * k
    bg1 = lambda k: sn2 * w2sum * H2(k)
    nob = lambda k: 0 * k
    span = 3.0 / min(N, 4 * L if np.isfinite(L) else N)
    w_s0 = prep_tile(crop(s0, N))
    w_s1 = prep_tile(crop(gaussian_filter(s0, sig_f, mode="reflect"), N))
    pred = {}
    kH1 = radial_argmax(w_s1, ky, kx, nob, span) - radial_argmax(w_s0, ky, kx, nob, span)
    pred["H1"] = -100 * kH1 / k0
    pred["EP_dtft"] = -100 * (radial_argmax(w_s1, ky, kx, bg1, span) - radial_argmax(w_s0, ky, kx, bg0, span)) / k0
    g1 = refine_gauss_fft(expected_padded(w_s1, 2, bg1), ky, kx)
    g0 = refine_gauss_fft(expected_padded(w_s0, 2, bg0), ky, kx)
    pred["EP_gauss"] = (100 * (np.hypot(*g0) / np.hypot(*g1) - 1)) if g1 is not None and g0 is not None else np.nan
    c1 = refine_centroid(expected_padded(w_s1, 4, bg1), ky, kx, 0.15 * k0)
    c0 = refine_centroid(expected_padded(w_s0, 4, bg0), ky, kx, 0.15 * k0)
    pred["EP_cent15"] = (100 * (np.hypot(*c0) / np.hypot(*c1) - 1)) if c1 is not None and c0 is not None else np.nan
    wtot2 = peak_width2(w_s0, ky, kx)
    pk = [dict(y0=0, x0=0, ky=ky, kx=kx, snr=0.0)]
    ests = {"dtft": lambda t: measure_at(t, pk, N)[0], "gauss": lambda t: measure_at_gauss(t, pk, N)[0],
            "gpa08": lambda t: measure_at_gpa(t, pk, N, 0.08)[0], "cent15": lambda t: measure_at_centroid(t, pk, N, 0.15)[0]}
    out = {e: [] for e in ests}
    for _ in range(A["n_real"]):
        phase = rng.uniform(0, 2 * np.pi)
        s, _ = signal_frame(M, N, period, A["angle"], L, A["contrast"], phase)
        x = s + rng.normal(0, np.sqrt(sn2), (M, M))
        t0, t1 = crop(x, N), crop(gaussian_filter(x, sig_f, mode="reflect"), N)
        for e, f in ests.items():
            a, b = f(t0), f(t1)
            out[e].append(100 * (a / b - 1) if np.isfinite(a) and np.isfinite(b) else np.nan)
    rows = []
    for e, v in out.items():
        v = np.array(v)
        ok = np.isfinite(v)
        rows.append(dict(N=N, L=L, Qp_ref=Qp, Q_tile=Q_here, period=period, est=e, n=int(ok.sum()),
                         fail=float(1 - ok.mean()), mean=float(np.nanmean(v)),
                         se=float(np.nanstd(v, ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else np.nan,
                         median=float(np.nanmedian(v)), pred_H1=pred["H1"],
                         pred_EP=pred.get(f"EP_{e}", np.nan), wtot2=wtot2, k0=k0))
    return rows


def run_A(cfg, pool):
    A = cfg["A"]
    jobs = [(cfg, N, float(L), float(Q), float(p)) for N in A["tiles"] for L in A["L_px"] for Q in A["Qp"]
            for p in A["periods"]]
    rows = []
    for r in pool.map(cell_A, jobs):
        rows += r
    return rows


def peak_q(img, peaks, n, d111, hw):
    from jlmetro.spectral import dtft_power, freq_grid, half_plane, power, prep_tile
    _, _, r = freq_grid(n)
    ring = (r > 1.0 / (d111 * (1 + hw))) & (r < 1.0 / (d111 * (1 - hw))) & half_plane(n)
    q = np.full(len(peaks), np.nan)
    key = None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            w = prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float))
            bg = float(np.median(power(w)[ring]))
        q[i] = float(dtft_power(w, p["ky"], p["kx"])[0, 0]) / bg if bg > 0 else np.nan
    return q


def frame_B(args):
    i, cfg = args
    from e4_dose_series import load_frames
    from jlmetro.estimators import find_peaks
    E4 = yaml.safe_load(open(ROOT / "configs" / "E4.yaml"))
    frames = load_frames(E4)
    fr = frames[i]
    d, hw = fr["d111"], cfg["B"]["band_halfwidth"]
    q = fr["q"].astype(np.float64)
    pks = {name: find_peaks(q, n, n // 2, (d * (1 - hw), d * (1 + hw)), cfg["B"]["qmin_ref"], 3)
           for name, n in (("n128", 128), ("n256", 256))}
    out = {name: dict(q_full=peak_q(q, pks[name], n, d, hw), q_thin={}) for name, n in (("n128", 128), ("n256", 256))}
    for a, p in enumerate(E4["p"]):
        rng = np.random.default_rng(E4["seed"] + 100 * a + 0)
        for j in range(i + 1):
            x = rng.binomial(frames[j]["q"], p)
        th = x.astype(np.float64)
        for name, n in (("n128", 128), ("n256", 256)):
            out[name]["q_thin"][p] = peak_q(th, pks[name], n, d, hw)
    return i, fr["mag"], out


def run_B(cfg, pool):
    B = cfg["B"]
    z = np.load(ROOT / "results" / "E4c" / "peaks.npz")
    E4 = yaml.safe_load(open(ROOT / "configs" / "E4.yaml"))
    res = {i: (mag, o) for i, mag, o in pool.map(frame_B, [(i, cfg) for i in range(12)])}
    rows = []
    for p in E4["p"]:
        for est, pkn in (("gauss128", "n128"), ("dtft256", "n256"), ("gpa15", "n256")):
            for meth, sd in B["methods"]:
                for i in range(12):
                    mag, o = res[i]
                    kr = z[f"ref|{p}|{i}|{est}"]
                    k0 = z[f"{p}|P0|-1|{i}|0|{est}"]
                    k = z[f"{p}|{meth}|{sd}|{i}|0|{est}"]
                    qf, qt = o[pkn]["q_full"], o[pkn]["q_thin"][p]
                    ok = np.isfinite(kr) & np.isfinite(k0) & np.isfinite(k) & np.isfinite(qt) & (qt > 0)
                    sh = 100 * ((kr[ok] / k[ok] - 1) - (kr[ok] / k0[ok] - 1))
                    for s, a_, b_ in zip(sh, qf[ok], qt[ok]):
                        rows.append((p, est, meth, mag // 1000, i, float(s), float(a_), float(b_)))
    return rows


def summarize_B(rows, cfg):
    import collections
    edges = np.array(cfg["B"]["q_edges"], float)
    by = collections.defaultdict(list)
    for p, est, meth, mk, i, s, qf, qt in rows:
        by[(est, meth, p)].append((s, qt))
    bins, fits = [], []
    for (est, meth, p), v in sorted(by.items()):
        s, qt = np.array(v).T
        for j in range(len(edges) - 1):
            m = (qt >= edges[j]) & (qt < edges[j + 1])
            if m.sum() >= cfg["B"]["min_per_bin"]:
                bins.append(dict(est=est, method=meth, p=p, q_lo=edges[j], q_hi=edges[j + 1], q_med=float(np.median(qt[m])),
                                 n=int(m.sum()), mean=float(s[m].mean()), se=float(s[m].std(ddof=1) / np.sqrt(m.sum())),
                                 median=float(np.median(s[m]))))
    for est in dict.fromkeys(b["est"] for b in bins):
        for meth in dict.fromkeys(b["method"] for b in bins):
            bb = [b for b in bins if b["est"] == est and b["method"] == meth]
            if len(bb) < 3:
                continue
            x = np.array([1 / b["q_med"] for b in bb])
            y = np.array([b["mean"] for b in bb])
            w = 1 / np.array([max(b["se"], 1e-6) for b in bb]) ** 2
            c = float((w * x * y).sum() / (w * x * x).sum())
            pred = c * x
            r2 = 1 - (w * (y - pred) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
            ps = np.array([b["p"] for b in bb])
            pred_p = np.array([np.average(y[ps == pp], weights=w[ps == pp]) for pp in ps])
            r2_p = 1 - (w * (y - pred_p) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
            pred_qp = np.empty_like(y)
            for pp in np.unique(ps):
                m = ps == pp
                cp = (w[m] * x[m] * y[m]).sum() / (w[m] * x[m] * x[m]).sum()
                pred_qp[m] = cp * x[m]
            r2_qp = 1 - (w * (y - pred_qp) ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()
            fits.append(dict(est=est, method=meth, c_pct=c, r2_c_over_Q=float(r2), r2_dose_only=float(r2_p),
                             r2_c_p_over_Q=float(r2_qp), n_bins=len(bb)))
    return bins, fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["A", "B"], default="A")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CFG_PATH))
    if a.smoke:
        cfg["A"].update(cfg["smoke"]["A"])
    out = ROOT / "results" / ("E3d_smoke" if a.smoke else "E3d")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.part == "B":
        with ProcessPoolExecutor(12, mp_context=mp.get_context("spawn")) as pool:
            rows = run_B(cfg, pool)
        with open(out / "partB_peaks.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["p", "est", "method", "mag_k", "frame", "shift_pct", "q_full", "q_thin"])
            w.writerows(rows)
        bins, fits = summarize_B(rows, cfg)
        for name, rr in (("partB_bins.csv", bins), ("partB_fits.csv", fits)):
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
        from jlmetro.runmeta import write_meta
        write_meta(out, CFG_PATH, None, dict(part="B", runtime_s=round(time.time() - t0)), name="meta_B.json")
        for r in fits:
            log(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
        log(f"done in {time.time() - t0:.0f}s -> {out}")
        return
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        rows = run_A(cfg, pool)
    with open(out / "partA.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from jlmetro.runmeta import write_meta
    write_meta(out, CFG_PATH, cfg["A"]["seed"], dict(part=a.part, smoke=a.smoke, runtime_s=round(time.time() - t0)))
    for r in rows:
        log(f"N={r['N']:3d} L={r['L']:6.1f} Q'={r['Qp_ref']:6.0f} (tile Q {r['Q_tile']:7.1f}) d={r['period']:5.2f} "
            f"{r['est']:6s} MC {r['mean']:+.4f}±{r['se']:.4f} med {r['median']:+.4f} | H1 {r['pred_H1']:+.4f} "
            f"EP {r['pred_EP']:+.4f} fail {r['fail']:.2f}")
    log(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
