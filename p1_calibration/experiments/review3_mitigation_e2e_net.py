import argparse
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import multiprocessing as mp
import sys
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from e4_dose_series import load_frames
from jlmetro.estimators import find_peaks, measure_at
from jlmetro.io import all_meta, select
from jlmetro.lattice import (
    _line_angle,
    fit_aniso,
    level_power_radial,
    measure_at_bgsub_gauss,
    measure_at_gauss,
    measure_at_gauss_plane,
    padded_power,
    refine_gauss_fft,
    refine_gauss_plane_fft,
    self_d111,
)
from jlmetro.runmeta import write_meta
from jlmetro.spectral import dtft_power, freq_grid, half_plane, power, prep_tile
from review_common import finite_mean, interval, paired_shift, read_csv, tolerance_state, valid_frequency, write_csv

CFG_PATH = P1 / "configs/E_review_1128.yaml"
ROUND1_BASELINE = P1 / "results/E_review_round1/restat/summary.csv"
MIT_ESTS = ("gauss128", "plane128", "radplane128", "bgsub128", "dtft256")
NET_ESTS = ("gauss128", "plane128", "bgsub128", "dtft256")


def _peak_q_on_img(img, peaks, n, d111_px, hw=0.065):
    _, _, r = freq_grid(n)
    lo, hi = d111_px * (1.0 - hw), d111_px * (1.0 + hw)
    ring = (r > 1.0 / hi) & (r < 1.0 / lo) & half_plane(n)
    qs = np.full(len(peaks), np.nan)
    key, w, bg = None, None, 0.0
    for idx, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            w = prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float))
            P = power(w)
            bg = float(np.median(P[ring]))
        if bg > 0:
            qs[idx] = float(dtft_power(w, p["ky"], p["kx"])[0, 0]) / bg
    return qs


def _scratch_d_iso(img, d111_fallback, px_nm):
    d_sd, ok_sd, _ = self_d111(img, (0.17 / px_nm, 0.30 / px_nm), n=256, qmin=100.0)
    d_center = d_sd if (ok_sd and np.isfinite(d_sd)) else d111_fallback
    hw = 0.065
    out = dict(self_d111_ok=bool(ok_sd), d111_center_nm=float(d_center * px_nm))

    pks128 = find_peaks(img, 128, 64, (d_center * (1 - hw), d_center * (1 + hw)), 30.0, 3)
    phis128, dg, dpl, dbg = [], [], [], []
    key = None
    P = Plev = None
    for p in pks128:
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            t = np.asarray(img[p["y0"]:p["y0"] + 128, p["x0"]:p["x0"] + 128], float)
            P = padded_power(prep_tile(t))
            Plev = level_power_radial(P, pad=2)
        phi = _line_angle(p)
        phis128.append(phi)
        g0 = refine_gauss_fft(P, p["ky"], p["kx"])
        gp = refine_gauss_plane_fft(P, p["ky"], p["kx"], half=5)
        gl = refine_gauss_fft(Plev, p["ky"], p["kx"])
        dg.append(px_nm / np.hypot(*g0) if g0 else np.nan)
        dpl.append(px_nm / np.hypot(*gp) if gp else np.nan)
        dbg.append(px_nm / np.hypot(*gl) if gl else np.nan)

    for tag, arr in (("gauss128", dg), ("plane128", dpl), ("bgsub128", dbg)):
        arr = np.asarray(arr, float)
        ph = np.asarray(phis128, float)
        v = np.isfinite(arr)
        out[f"n_scratch_{tag}"] = int(v.sum())
        if v.sum() >= 10:
            fa = fit_aniso(np.zeros(int(v.sum()), int), ph[v], arr[v])
            out[f"d_scratch_{tag}_nm"] = float(np.exp(fa["a"][0]))
        else:
            out[f"d_scratch_{tag}_nm"] = np.nan

    if abs(d_center - d111_fallback) / d111_fallback > 1e-6:
        pks128_fb = find_peaks(img, 128, 64, (d111_fallback * (1 - hw), d111_fallback * (1 + hw)), 30.0, 3)
        kg_fb = measure_at_gauss(img, pks128_fb, 128)
        vfb = np.isfinite(kg_fb) & (kg_fb > 0)
        if vfb.sum() >= 10:
            ph_fb = np.array([_line_angle(p) for p in pks128_fb])[vfb]
            fa_fb = fit_aniso(np.zeros(int(vfb.sum()), int), ph_fb, px_nm / kg_fb[vfb])
            out["d_scratch_fixedband_gauss128_nm"] = float(np.exp(fa_fb["a"][0]))
        else:
            out["d_scratch_fixedband_gauss128_nm"] = np.nan
    else:
        out["d_scratch_fixedband_gauss128_nm"] = out["d_scratch_gauss128_nm"]

    pks256 = find_peaks(img, 256, 128, (d_center * (1 - hw), d_center * (1 + hw)), 30.0, 3)
    if len(pks256) >= 10:
        ph256 = np.array([_line_angle(p) for p in pks256])
        d256 = np.array([px_nm / np.hypot(p["ky"], p["kx"]) for p in pks256])
        fa256 = fit_aniso(np.zeros(len(pks256), int), ph256, d256)
        out["d_scratch_dtft256_nm"] = float(np.exp(fa256["a"][0]))
    else:
        out["d_scratch_dtft256_nm"] = np.nan
    out["n_scratch_dtft256"] = len(pks256)
    return out


def _worker_ref_frame(args):
    img, d111, px_nm = args
    hw = 0.065
    band = (d111 * (1 - hw), d111 * (1 + hw))
    r128 = find_peaks(img, 128, 64, band, 30.0, 3)
    r256 = find_peaks(img, 256, 128, band, 30.0, 3)
    r256_conc128 = [dict(p, y0=p["y0"] + 64, x0=p["x0"] + 64) for p in r256]
    k_ref = {
        "gauss128": measure_at_gauss(img, r128, 128),
        "plane128": measure_at_gauss_plane(img, r128, 128, half=5, radial_only=False),
        "radplane128": measure_at_gauss_plane(img, r128, 128, half=5, radial_only=True),
        "bgsub128": measure_at_bgsub_gauss(img, r128, 128),
        "dtft256": measure_at(img, r256, 256),
        "conc_gauss128_on_256": measure_at_gauss(img, r256_conc128, 128),
        "conc_bgsub128_on_256": measure_at_bgsub_gauss(img, r256_conc128, 128),
    }
    q_ref_128 = np.array([p["snr"] for p in r128], float)
    q_ref_256 = np.array([p["snr"] for p in r256], float)
    scr_full = _scratch_d_iso(img, d111, px_nm)
    return dict(r128=r128, r256=r256, r256_conc128=r256_conc128, k_ref=k_ref,
                q_ref_128=q_ref_128, q_ref_256=q_ref_256, scr_full=scr_full)


def _worker_eval_version(args):
    img, ref_bundle, d111, px_nm, do_scratch = args
    img = np.asarray(img, float)
    r128 = ref_bundle["r128"]
    r256 = ref_bundle["r256"]
    r256_c = ref_bundle["r256_conc128"]
    ks = {
        "gauss128": measure_at_gauss(img, r128, 128),
        "plane128": measure_at_gauss_plane(img, r128, 128, half=5, radial_only=False),
        "radplane128": measure_at_gauss_plane(img, r128, 128, half=5, radial_only=True),
        "bgsub128": measure_at_bgsub_gauss(img, r128, 128),
        "dtft256": measure_at(img, r256, 256),
        "conc_gauss128_on_256": measure_at_gauss(img, r256_c, 128),
        "conc_bgsub128_on_256": measure_at_bgsub_gauss(img, r256_c, 128),
    }
    q128 = _peak_q_on_img(img, r128, 128, d111)
    q256 = _peak_q_on_img(img, r256, 256, d111)
    scr = _scratch_d_iso(img, d111, px_nm) if do_scratch else None
    return dict(ks=ks, q128=q128, q256=q256, scr=scr)


def _restore_classical_one(x, meth, d111, e3c_cfg):
    from jlmetro.restoration.bm3d_vst import bm3d_poisson
    from jlmetro.restoration.linear import bragg_ring, gauss, wiener
    if meth == "P0":
        return x
    if meth == "P1":
        return gauss(x, e3c_cfg["p1_sigma"])
    if meth == "P2":
        return wiener(x, e3c_cfg["p2"]["sigma"], e3c_cfg["p2"]["alpha"])
    if meth == "P3":
        return bragg_ring(x, d111, e3c_cfg["p3"]["halfwidth"], e3c_cfg["p3"]["taper_frac"])
    if meth == "P4":
        return bm3d_poisson(x, e3c_cfg["p4"]["profile"])
    raise ValueError(meth)


def _worker_classical_eval(args):
    x, methods, ref_bundle, d111, px_nm, e3c_cfg = args
    return {
        method: _worker_eval_version((_restore_classical_one(x, method, d111, e3c_cfg),
                                      ref_bundle, d111, px_nm, True))
        for method in methods
    }


def _worker_regime_eval(img, ref):
    img = np.asarray(img, float)
    peaks = ref["r128"]
    return {
        "gauss128": measure_at_gauss(img, peaks, 128),
        "plane128": measure_at_gauss_plane(img, peaks, 128, half=5),
        "bgsub128": measure_at_bgsub_gauss(img, peaks, 128),
        "dtft256": measure_at(img, ref["r256"], 256),
    }


def _predict_regime(n2v, pool, model, thinned, refs, indices):
    futures = {
        i: pool.submit(_worker_regime_eval, n2v.predict(model, thinned[i], "cuda").astype(np.float32), refs[i])
        for i in indices
    }
    return {i: future.result() for i, future in futures.items()}


def _load_checkpoint(path, resume):
    if resume and path.exists():
        with np.load(path, allow_pickle=True) as cached:
            return cached["value"].item()
    return None


def _save_checkpoint(path, value):
    tmp = path.with_suffix(".tmp")
    payload = np.empty((), dtype=object)
    payload[()] = value
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, value=payload)
    tmp.replace(path)


def export_baseline_comparison(out, cfg, frames, refs, eval_store):
    historical = {
        (float(row["dose"]), row["group"], row["method"], row["estimator"]): row
        for row in read_csv(ROUND1_BASELINE)
        if row["part"] == "real" and row["support"] == "pairwise"
    }
    groups = {"pooled": list(range(len(frames)))}
    for i, frame in enumerate(frames):
        groups.setdefault(f"{frame['mag'] // 1000}k", []).append(i)

    doses = cfg["r3_mitigation"]["p_values"]
    reps = range(cfg["r3_mitigation"]["n_thin"])
    methods = {method for _, _, method, _, _ in eval_store}
    rows = []
    for p, method, est in product(sorted(doses, reverse=True), sorted(methods), ("dtft256", "gauss128")):
        learned = method in ("N2V-self", "N2N-self")
        seeds = (0, 1) if learned else (-1,)
        image_shifts, image_retention = [], []
        for i, ref in enumerate(refs):
            valid_ref = valid_frequency(ref["k_ref"][est])
            ref_count = valid_ref.sum()
            repeat_shifts, repeat_retention = [], []
            for rep in reps:
                k0 = eval_store[p, rep, "P0", -1, i]["ks"][est]
                shifts, retained = [], []
                for seed in seeds:
                    k = eval_store[p, rep, method, seed, i]["ks"][est]
                    ok = valid_ref & valid_frequency(k, k0)
                    if ok.sum() >= cfg["min_peaks"]:
                        shifts.append(float(paired_shift(k[ok], k0[ok]).mean()))
                    retained.append(100 * ok.sum() / ref_count if ref_count else np.nan)
                repeat_shifts.append(finite_mean(shifts))
                repeat_retention.append(finite_mean(retained))
            image_shifts.append(finite_mean(repeat_shifts))
            image_retention.append(finite_mean(repeat_retention))

        for group, indices in groups.items():
            prev = historical[p, group, method, est]
            current = interval([image_shifts[i] for i in indices], cfg["confidence"])
            retained = finite_mean([image_retention[i] for i in indices])
            old_shift, old_retention = float(prev["shift_mean_pct"]), 100 * float(prev["retained_fraction"])
            state = tolerance_state(current["lo"], current["hi"], cfg["threshold_pct"])
            if current["n"] != len(indices):
                state = "insufficient"
            rows.append(dict(
                p=p, group=group, method=method, estimator=est, n_images=current["n"],
                n_thinning_repetitions=len(reps), train_seeds="0,1" if learned else "",
                round1_shift_pct=old_shift, review1128_shift_pct=current["mean"],
                diff_review1128_minus_round1_shift_pp=current["mean"] - old_shift,
                round1_ci95_lo_pct=float(prev["ci95_lo_pct"]), round1_ci95_hi_pct=float(prev["ci95_hi_pct"]),
                review1128_ci95_lo_pct=current["lo"], review1128_ci95_hi_pct=current["hi"],
                round1_retention_pct=old_retention, review1128_retention_pct=retained,
                diff_review1128_minus_round1_retention_pp=retained - old_retention,
                round1_state=prev["state"], review1128_state=state, state_changed=state != prev["state"],
            ))

    def metrics(selection):
        finite_shift = [abs(row["diff_review1128_minus_round1_shift_pp"]) for row in selection
                        if np.isfinite(row["diff_review1128_minus_round1_shift_pp"])]
        finite_retention = [abs(row["diff_review1128_minus_round1_retention_pp"]) for row in selection
                            if np.isfinite(row["diff_review1128_minus_round1_retention_pp"])]
        return dict(n_rows=len(selection), n_state_changes=sum(row["state_changed"] for row in selection),
                    max_abs_shift_diff_pp=max(finite_shift, default=None),
                    max_abs_retention_diff_pp=max(finite_retention, default=None))

    write_csv(out / "baseline_vs_round1_pairwise.csv", rows)
    provenance = dict(
        module="R3_baseline_comparison", script=str(Path(__file__).relative_to(P1)),
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        historical_summary=str(ROUND1_BASELINE.relative_to(P1)),
        historical_support="pairwise", historical_part="real", training_seeds=[0, 1],
        aggregation="mean of seeds within thinning, thinnings within image, and images within group",
        all=metrics(rows),
        classical=metrics([row for row in rows if not row["train_seeds"]]),
        learned=metrics([row for row in rows if row["train_seeds"]]),
        learned_pooled=metrics([row for row in rows if row["train_seeds"] and row["group"] == "pooled"]),
    )
    write_meta(out, CFG_PATH, cfg["seed"], provenance, name="baseline_comparison.meta.json")
    return provenance


def _pos_t2_interval(img_vals, positions):
    by_p = defaultdict(list)
    for v, pos in zip(img_vals, positions):
        if np.isfinite(v):
            by_p[pos].append(v)
    pmeans = [float(np.mean(vs)) for _, vs in sorted(by_p.items()) if vs]
    return interval(pmeans, 0.95)


def fit_lmm_random_intercept(y, mag_k, pos):
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, float)
    mags = sorted(set(mag_k), reverse=True)
    positions = sorted(set(pos))
    X = np.zeros((len(y), len(mags)))
    for c_i, m in enumerate(mags):
        X[:, c_i] = (np.asarray(mag_k) == m).astype(float)
    Z = np.zeros((len(y), len(positions)))
    for c_i, p in enumerate(positions):
        Z[:, c_i] = (np.asarray(pos) == p).astype(float)
    n, q = X.shape

    def neg_reml(log_ratio):
        lam = np.exp(log_ratio)
        V = np.eye(n) + lam * (Z @ Z.T)
        Vinv = np.linalg.inv(V)
        XtViX = X.T @ Vinv @ X
        beta = np.linalg.solve(XtViX, X.T @ Vinv @ y)
        r = y - X @ beta
        rss = float(r @ Vinv @ r)
        sig2 = max(rss / (n - q), 1e-12)
        sign_v, logdet_v = np.linalg.slogdet(V)
        sign_x, logdet_x = np.linalg.slogdet(XtViX)
        return 0.5 * ((n - q) * np.log(sig2) + logdet_v + logdet_x)

    opt = minimize_scalar(neg_reml, bounds=(-12.0, 8.0), method="bounded")
    lam = float(np.exp(opt.x))
    V = np.eye(n) + lam * (Z @ Z.T)
    Vinv = np.linalg.inv(V)
    XtViX = X.T @ Vinv @ X
    beta = np.linalg.solve(XtViX, X.T @ Vinv @ y)
    r = y - X @ beta
    sig2_e = float((r @ Vinv @ r) / (n - q))
    sig2_pos = lam * sig2_e
    cov_beta = sig2_e * np.linalg.inv(XtViX)
    se_beta = np.sqrt(np.diag(cov_beta))
    w = np.full(len(mags), 1.0 / len(mags))
    grand_mean = float(w @ beta)
    grand_se = float(np.sqrt(w @ cov_beta @ w))
    df_grand = 2.0 if sig2_pos > 0.2 * sig2_e else float(n - q)
    t_crit = float(stats.t.ppf(0.975, df_grand))
    return dict(
        grand_mean=grand_mean,
        grand_se=grand_se,
        grand_ci_lo=grand_mean - t_crit * grand_se,
        grand_ci_hi=grand_mean + t_crit * grand_se,
        sigma_pos=float(np.sqrt(sig2_pos)),
        sigma_resid=float(np.sqrt(sig2_e)),
        icc=float(sig2_pos / max(sig2_pos + sig2_e, 1e-12)),
        per_mag={m: (float(beta[i]), float(se_beta[i])) for i, m in enumerate(mags)},
    )


def analyze_synthetic_p0_from_committed():
    e3c_cfg = yaml.safe_load((P1 / "configs/E3c.yaml").read_text())
    cal = {int(k) // 1000: v for k, v in json.loads((P1 / e3c_cfg["synthetic"]["calibration"]).read_text()).items()}
    rows = []
    with np.load(P1 / "results/E3c/peaks.npz") as z:
        for mk in (800, 600, 500, 400):
            k_true = 1.0 / float(cal[mk]["d111"])
            for dose in e3c_cfg["synthetic"]["doses"]:
                cell_str = f"({mk}, {dose})"
                for est in ("gauss128", "dtft256"):
                    for meth in ("P0", "P1", "P2", "P3", "P4", "N2V-self", "N2N-self"):
                        seeds = [-1] if meth in ("P0", "P1", "P2", "P3", "P4") else [0, 1]
                        img_p0_b, img_tot_b, img_dp0 = [], [], []
                        for i in range(4):
                            k0 = z[f"{cell_str}|P0|-1|{i}|0|{est}"]
                            s_p0, s_tot, s_dp = [], [], []
                            for sd in seeds:
                                kp = z[f"{cell_str}|{meth}|{sd}|{i}|0|{est}"]
                                ok = np.isfinite(k0) & np.isfinite(kp) & (k0 > 0) & (kp > 0)
                                if ok.sum() >= 10:
                                    b0 = 100.0 * (k_true / k0[ok] - 1.0)
                                    bp = 100.0 * (k_true / kp[ok] - 1.0)
                                    dp = 100.0 * (k0[ok] / kp[ok] - 1.0)
                                    s_p0.append(float(b0.mean()))
                                    s_tot.append(float(bp.mean()))
                                    s_dp.append(float(dp.mean()))
                            if s_tot:
                                img_p0_b.append(float(np.mean(s_p0)))
                                img_tot_b.append(float(np.mean(s_tot)))
                                img_dp0.append(float(np.mean(s_dp)))
                        rows.append(dict(
                            mag_k=mk,
                            dose_q_px=dose,
                            estimator=est,
                            method=meth,
                            p0_abs_bias_mean_pct=round(float(np.mean(img_p0_b)), 4),
                            paired_shift_dP0_pct=round(float(np.mean(img_dp0)), 4),
                            total_abs_bias_mean_pct=round(float(np.mean(img_tot_b)), 4),
                        ))
    return rows


def main():
    ap = argparse.ArgumentParser(description="Evaluate restoration, background mitigation, and neural-network robustness.")
    ap.add_argument("--resume", action="store_true", help="Reuse this run's saved reference and training checkpoints")
    args = ap.parse_args()
    t0 = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    e4_cfg = yaml.safe_load((P1 / cfg["r3_mitigation"]["e4_config"]).read_text())
    e3c_cfg = yaml.safe_load((P1 / cfg["r3_mitigation"]["e3c_config"]).read_text())
    from jlmetro.restoration import n2v

    out_mit = P1 / cfg["out"] / "mitigation"
    out_e2e = P1 / cfg["out"] / "end_to_end"
    out_net = P1 / cfg["out"] / "net_robustness"
    si_dir = P1 / cfg["out"] / "si_derived_tables"
    checkpoint = P1 / cfg["out"] / "real_checkpoints"
    for d in (out_mit, out_e2e, out_net, si_dir, checkpoint):
        d.mkdir(parents=True, exist_ok=True)

    frames = load_frames(e4_cfg)
    metas_map = {(int(m["mag"]), int(m["seq"])): m for m in select(all_meta(), "A26", set(e4_cfg["mags"]))}
    for fr in frames:
        m = metas_map[(fr["mag"], fr["seq"])]
        fr["pos"] = int(m["pos"])
        fr["px_nm"] = float(m["px_nm"])

    pool = ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn"))
    refs_path = checkpoint / "references.npz"
    refs = _load_checkpoint(refs_path, args.resume)
    if refs is None:
        print("[R3/R4/R7] Extracting full-dose reference peaks and baseline scratch spacings on 12 frames...", flush=True)
        refs = list(pool.map(_worker_ref_frame, [(fr["q"].astype(float), fr["d111"], fr["px_nm"]) for fr in frames]))
        _save_checkpoint(refs_path, refs)

    p_all = list(e4_cfg["p"])
    p_run = cfg["r3_mitigation"]["p_values"]
    n_thin = cfg["r3_mitigation"]["n_thin"]
    seeds_5 = cfg["r7_net_robustness"]["seeds_5"]
    T = e3c_cfg["train"]
    tkw = dict(steps=T["steps"], batch=T["batch"], patch=T["patch"], lr=T["lr"],
               mask_frac=T["mask_frac"], channels=T["channels"], device="cuda")

    eval_store = {}
    classical_meths = ["P0", "P1", "P2", "P3", "P4"]

    for p in p_run:
        a_idx = p_all.index(p)
        for rep in range(n_thin):
            rep_path = checkpoint / f"p{p}_rep{rep}.npz"
            completed = _load_checkpoint(rep_path, args.resume)
            if completed is not None:
                eval_store.update(completed)
                print(f"[R3/R4/R7] p={p} rep={rep} restored from checkpoint", flush=True)
                continue
            tp = time.time()
            rng = np.random.default_rng(e4_cfg["seed"] + 100 * a_idx + rep)
            thinned = [rng.binomial(fr["q"], p).astype(np.float64) for fr in frames]

            c_futs = [pool.submit(_worker_classical_eval, (x, classical_meths, refs[i], frames[i]["d111"],
                                                          frames[i]["px_nm"], e3c_cfg))
                      for i, x in enumerate(thinned)]

            completed = {}
            l_futs = []
            for seed in seeds_5:
                do_scr = (seed in (0, 1))
                m_n2v = n2v.train(thinned, seed=100 + 1000 * rep + seed, **tkw)
                preds_n2v = [n2v.predict(m_n2v, x, "cuda").astype(np.float32) for x in thinned]
                del m_n2v
                n2v.torch.cuda.empty_cache()
                for i, y in enumerate(preds_n2v):
                    l_futs.append((
                        (p, rep, "N2V-self", seed, i),
                        pool.submit(_worker_eval_version, (y, refs[i], frames[i]["d111"], frames[i]["px_nm"], do_scr)),
                    ))

                srng = np.random.default_rng(e4_cfg["seed"] + 7 + 1000 * rep + seed)
                halves = [(h, x - h) for x in thinned for h in [srng.binomial(x.astype(np.int64), 0.5).astype(np.float64)]]
                m_n2n = n2v.train([h[0] for h in halves] + [h[1] for h in halves],
                                  [h[1] for h in halves] + [h[0] for h in halves],
                                  seed=200 + 1000 * rep + seed, **tkw)
                preds_n2n = [(n2v.predict(m_n2n, h0, "cuda") + n2v.predict(m_n2n, h1, "cuda")).astype(np.float32)
                             for h0, h1 in halves]
                del m_n2n
                n2v.torch.cuda.empty_cache()
                for i, y in enumerate(preds_n2n):
                    l_futs.append((
                        (p, rep, "N2N-self", seed, i),
                        pool.submit(_worker_eval_version, (y, refs[i], frames[i]["d111"], frames[i]["px_nm"], do_scr)),
                    ))
                for key, fut in l_futs[:-2 * len(frames)]:
                    completed[key] = fut.result()
                l_futs = l_futs[-2 * len(frames):]

            for i, fut in enumerate(c_futs):
                for meth, result in fut.result().items():
                    completed[(p, rep, meth, -1, i)] = result
            for key, fut in l_futs:
                completed[key] = fut.result()
            _save_checkpoint(rep_path, completed)
            eval_store.update(completed)
            print(f"[R3/R4/R7] p={p} rep={rep} (classical + 5-seed N2V/N2N) done in {time.time() - tp:.1f}s", flush=True)

    print("[R7] Running single-mag vs joint training, LOPO out-of-sample, and steps x channels grid at p=0.001...", flush=True)
    p_low = 0.001
    a_low = p_all.index(p_low)
    net_regime_rows = []
    regimes = [
        ("single_mag_vs_joint", f"single_{mk}k", 100,
         [i for i, fr in enumerate(frames) if fr["mag"] // 1000 == mk],
         [i for i, fr in enumerate(frames) if fr["mag"] // 1000 == mk])
        for mk in (800, 400)
    ] + [
        ("lopo_vs_transductive", f"held_pos_{held_pos}", 500 + 10 * held_pos,
         [i for i, fr in enumerate(frames) if fr["pos"] != held_pos],
         [i for i, fr in enumerate(frames) if fr["pos"] == held_pos])
        for held_pos in (1, 2, 3)
    ]
    for rep in range(n_thin):
        rng = np.random.default_rng(e4_cfg["seed"] + 100 * a_low + rep)
        thinned = [rng.binomial(fr["q"], p_low).astype(np.float64) for fr in frames]
        for seed in (0, 1):
            for audit, setting, seed_base, tr_idx, te_idx in regimes:
                path = checkpoint / f"regime_{setting}_rep{rep}_seed{seed}.npz"
                rows = _load_checkpoint(path, args.resume)
                if rows is not None:
                    net_regime_rows.extend(rows)
                    continue
                model = n2v.train([thinned[i] for i in tr_idx], seed=seed_base + 1000 * rep + seed, **tkw)
                measured = _predict_regime(n2v, pool, model, thinned, refs, te_idx)
                del model
                n2v.torch.cuda.empty_cache()
                rows = []
                for i, ks in measured.items():
                    for est in NET_ESTS:
                        k0 = eval_store[(p_low, rep, "P0", -1, i)]["ks"][est]
                        kr = refs[i]["k_ref"][est]
                        kp = ks[est]
                        kp_joint = eval_store[(p_low, rep, "N2V-self", seed, i)]["ks"][est]
                        ok = valid_frequency(kr, k0, kp, kp_joint)
                        rows.append(dict(
                            audit=audit,
                            setting=setting,
                            rep=rep,
                            seed=seed,
                            image=i,
                            mag_k=frames[i]["mag"] // 1000,
                            pos=frames[i]["pos"],
                            estimator=est,
                            shift_pct=float(paired_shift(kp[ok], k0[ok]).mean()),
                            baseline_joint_shift_pct=float(paired_shift(kp_joint[ok], k0[ok]).mean()),
                        ))
                _save_checkpoint(path, rows)
                net_regime_rows.extend(rows)
                print(f"[R7] {setting} rep={rep} seed={seed} completed", flush=True)

    rng0 = np.random.default_rng(e4_cfg["seed"] + 100 * a_low + 0)
    thinned0 = [rng0.binomial(fr["q"], p_low).astype(np.float64) for fr in frames]
    cap_rows = []
    grid_combos = product(cfg["r7_net_robustness"]["steps_grid"], cfg["r7_net_robustness"]["channels_grid"])
    for steps_v, ch_v in grid_combos:
        n_params = sum(par.numel() for par in n2v.UNet(ch_v).parameters())
        seed_img_shifts = defaultdict(list)
        for seed in (0, 1):
            path = checkpoint / f"capacity_{steps_v}_{ch_v}_seed{seed}.npz"
            shifts = _load_checkpoint(path, args.resume)
            if shifts is None:
                kw_c = dict(tkw, steps=steps_v, channels=ch_v)
                m_c = n2v.train(thinned0, seed=100 + seed, **kw_c)
                measured = _predict_regime(n2v, pool, m_c, thinned0, refs, range(len(frames)))
                del m_c
                n2v.torch.cuda.empty_cache()
                shifts = {}
                for i, ks in measured.items():
                    for est in NET_ESTS:
                        k0 = eval_store[(p_low, 0, "P0", -1, i)]["ks"][est]
                        kr = refs[i]["k_ref"][est]
                        kp = ks[est]
                        ok = valid_frequency(kr, k0, kp)
                        shifts[est, i] = float(paired_shift(kp[ok], k0[ok]).mean())
                _save_checkpoint(path, shifts)
                print(f"[R7] steps={steps_v} channels={ch_v} seed={seed} completed", flush=True)
            for key, shift in shifts.items():
                seed_img_shifts[key].append(shift)
        for est in ("gauss128", "plane128", "bgsub128", "dtft256"):
            im_vals = [float(np.mean(seed_img_shifts[(est, i)])) for i in range(len(frames))]
            ci = interval(im_vals, 0.95)
            cap_rows.append(dict(
                steps=steps_v,
                channels=ch_v,
                n_params=int(n_params),
                estimator=est,
                pooled_shift_pct=round(ci["mean"], 4),
                ci95_lo_pct=round(ci["lo"], 4),
                ci95_hi_pct=round(ci["hi"], 4),
                shift_800k_pct=round(float(np.mean([im_vals[i] for i in range(12) if frames[i]["mag"] == 800000])), 4),
                shift_400k_pct=round(float(np.mean([im_vals[i] for i in range(12) if frames[i]["mag"] == 400000])), 4),
            ))
    pool.shutdown(wait=True)

    print("[R3] Summarizing mitigation performance across Gauss128, Plane128, RadPlane128, BgSub128, DTFT256...", flush=True)
    all_methods = ["P1", "P2", "P3", "P4", "N2V-self", "N2N-self"]
    mit_summary_rows = []
    per_image_mit_rows = []
    lmm_rows = []

    for p in p_run:
        for meth in all_methods:
            seeds_use = [-1] if meth in classical_meths else [0, 1]
            for est in MIT_ESTS:
                img_shifts, img_rets, img_sd_ratios = [], [], []
                for i, fr in enumerate(frames):
                    kr = refs[i]["k_ref"][est]
                    fin_ref = valid_frequency(kr)
                    rep_shifts, rep_rets = [], []
                    k_p0_reps = np.vstack([eval_store[(p, r, "P0", -1, i)]["ks"][est] for r in range(n_thin)])
                    sd_ratios_seed = []
                    for sd in seeds_use:
                        k_p_reps = np.vstack([eval_store[(p, r, meth, sd, i)]["ks"][est] for r in range(n_thin)])
                        ok3 = fin_ref & np.all(np.isfinite(k_p0_reps) & (k_p0_reps > 0) & np.isfinite(k_p_reps) & (k_p_reps > 0), axis=0)
                        if ok3.sum() >= 10:
                            d0_3 = 1.0 / k_p0_reps[:, ok3]
                            dp_3 = 1.0 / k_p_reps[:, ok3]
                            rms0 = float(np.sqrt(np.mean(np.var(d0_3, axis=0, ddof=1))))
                            rmsp = float(np.sqrt(np.mean(np.var(dp_3, axis=0, ddof=1))))
                            sd_ratios_seed.append(rmsp / max(rms0, 1e-15))
                        for r in range(n_thin):
                            k0 = k_p0_reps[r]
                            kp = k_p_reps[r]
                            ok = fin_ref & valid_frequency(k0, kp)
                            rep_rets.append(100.0 * float(ok.sum()) / max(int(fin_ref.sum()), 1))
                            if ok.sum() >= 10:
                                rep_shifts.append(float(paired_shift(kp[ok], k0[ok]).mean()))
                    im_sh = finite_mean(rep_shifts)
                    im_rt = finite_mean(rep_rets)
                    im_sdr = finite_mean(sd_ratios_seed)
                    img_shifts.append(im_sh)
                    img_rets.append(im_rt)
                    img_sd_ratios.append(im_sdr)
                    per_image_mit_rows.append(dict(
                        p=p, method=meth, estimator=est, image=i, mag_k=fr["mag"] // 1000, pos=fr["pos"],
                        shift_pct=round(im_sh, 5) if np.isfinite(im_sh) else np.nan,
                        retention_pct=round(im_rt, 3),
                        sd_ratio=round(im_sdr, 4) if np.isfinite(im_sdr) else np.nan,
                    ))

                ci_pool = interval(img_shifts, 0.95)
                ci_pos = _pos_t2_interval(img_shifts, [fr["pos"] for fr in frames])
                for grp_label, sel_idx in (
                    [("pooled", list(range(12)))]
                    + [(f"{mk}k", [j for j in range(12) if frames[j]["mag"] // 1000 == mk]) for mk in (800, 600, 500, 400)]
                ):
                    sub_sh = [img_shifts[j] for j in sel_idx]
                    ci_g = interval(sub_sh, 0.95)
                    st_img = tolerance_state(ci_g["lo"], ci_g["hi"], 0.2)
                    st_t2 = tolerance_state(ci_pos["lo"], ci_pos["hi"], 0.2) if grp_label == "pooled" else "—"
                    mit_summary_rows.append(dict(
                        p=p,
                        group=grp_label,
                        method=meth,
                        estimator=est,
                        n_images=ci_g["n"],
                        shift_mean_pct=round(ci_g["mean"], 4),
                        ci95_lo_pct=round(ci_g["lo"], 4),
                        ci95_hi_pct=round(ci_g["hi"], 4),
                        state_12img=st_img,
                        t2_pos_lo_pct=round(ci_pos["lo"], 4) if grp_label == "pooled" else np.nan,
                        t2_pos_hi_pct=round(ci_pos["hi"], 4) if grp_label == "pooled" else np.nan,
                        state_3pos_t2=st_t2,
                        retention_pct=round(finite_mean([img_rets[j] for j in sel_idx]), 2),
                        sd_ratio=round(finite_mean([img_sd_ratios[j] for j in sel_idx]), 3),
                    ))

                if all(np.isfinite(img_shifts)):
                    lmm = fit_lmm_random_intercept(
                        img_shifts,
                        [fr["mag"] // 1000 for fr in frames],
                        [fr["pos"] for fr in frames],
                    )
                    lmm_rows.append(dict(
                        p=p,
                        method=meth,
                        estimator=est,
                        lmm_grand_mean_pct=round(lmm["grand_mean"], 4),
                        lmm_grand_se_pct=round(lmm["grand_se"], 4),
                        lmm_ci95_lo_pct=round(lmm["grand_ci_lo"], 4),
                        lmm_ci95_hi_pct=round(lmm["grand_ci_hi"], 4),
                        lmm_state=tolerance_state(lmm["grand_ci_lo"], lmm["grand_ci_hi"], 0.2),
                        sigma_pos_pct=round(lmm["sigma_pos"], 4),
                        sigma_resid_pct=round(lmm["sigma_resid"], 4),
                        icc_pos=round(lmm["icc"], 4),
                        est_800k_pct=round(lmm["per_mag"][800][0], 4),
                        est_600k_pct=round(lmm["per_mag"][600][0], 4),
                        est_500k_pct=round(lmm["per_mag"][500][0], 4),
                        est_400k_pct=round(lmm["per_mag"][400][0], 4),
                    ))

    write_csv(out_mit / "mitigation_summary.csv", mit_summary_rows)
    write_csv(out_mit / "mitigation_per_image.csv", per_image_mit_rows)
    write_csv(out_net / "lmm_mixed_model.csv", lmm_rows)

    print("[R4] Summarizing end-to-end scratch K shifts, 3-stage retention, dropped peaks, and Q-weighting...", flush=True)
    e2e_rows = []
    for p in p_run:
        for meth in ["P0"] + all_methods:
            seeds_use = [-1] if meth in classical_meths else [0, 1]
            for est in ("gauss128", "plane128", "bgsub128", "dtft256"):
                img_components, n_peaks_imgs, fallback_runs = [], [], []
                n_paired_runs = 0
                for i, fr in enumerate(frames):
                    d_full = refs[i]["scr_full"][f"d_scratch_{est}_nm"]
                    kr = refs[i]["k_ref"][est]
                    fin_ref = valid_frequency(kr)
                    replicate_components, n_r = [], []
                    for r in range(n_thin):
                        raw = eval_store[(p, r, "P0", -1, i)]
                        d_p0_scr = raw["scr"][f"d_scratch_{est}_nm"]
                        k0 = raw["ks"][est]
                        for sd in seeds_use:
                            ev = eval_store[(p, r, meth, sd, i)]
                            d_p_scr = ev["scr"][f"d_scratch_{est}_nm"]
                            n_r.append(ev["scr"][f"n_scratch_{est}"])
                            kp = ev["ks"][est]
                            ok = fin_ref & valid_frequency(k0, kp)
                            if not (np.isfinite([d_full, d_p0_scr, d_p_scr]).all() and ok.sum() >= cfg["min_peaks"]):
                                continue
                            d0_ratio, dp_ratio = d_p0_scr / d_full, d_p_scr / d_full
                            d_total = 100.0 * (dp_ratio - 1)
                            d_select = 100.0 * (d0_ratio - 1)
                            d_fixed = d0_ratio * float(paired_shift(kp[ok], k0[ok]).mean())
                            k_total = 100.0 * (1.0 / dp_ratio - 1)
                            k_select = 100.0 * (1.0 / d0_ratio - 1)
                            k_fixed = 100.0 / d0_ratio * float(np.mean(kp[ok] / k0[ok] - 1))
                            replicate_components.append((d_total, d_select, d_fixed, d_total - d_select - d_fixed,
                                                         k_total, k_select, k_fixed, k_total - k_select - k_fixed))
                            fallback_runs.append(not (refs[i]["scr_full"]["self_d111_ok"]
                                                      and raw["scr"]["self_d111_ok"] and ev["scr"]["self_d111_ok"]))
                    if replicate_components:
                        img_components.append(np.mean(replicate_components, axis=0))
                        n_paired_runs += len(replicate_components)
                    n_peaks_imgs.append(finite_mean(n_r))

                values = np.asarray(img_components).reshape(-1, 8)
                ci_tot = interval(values[:, 0], cfg["confidence"])
                ci_k = interval(values[:, 4], cfg["confidence"])
                e2e_rows.append(dict(
                    p=p,
                    method=meth,
                    estimator=est,
                    n_images_valid=ci_tot["n"],
                    n_paired_runs=n_paired_runs,
                    band_fallback_pct=round(100 * finite_mean(fallback_runs), 2),
                    mean_scratch_peaks=round(finite_mean(n_peaks_imgs), 1),
                    e2e_d_shift_pct=round(ci_tot["mean"], 4),
                    e2e_d_ci95_lo_pct=round(ci_tot["lo"], 4),
                    e2e_d_ci95_hi_pct=round(ci_tot["hi"], 4),
                    e2e_K_shift_pct=round(ci_k["mean"], 4),
                    e2e_K_ci95_lo_pct=round(ci_k["lo"], 4),
                    e2e_K_ci95_hi_pct=round(ci_k["hi"], 4),
                    comp1_p0_selection_drift_pct=round(finite_mean(values[:, 1]), 4),
                    comp2_fixed_peak_shift_pct=round(finite_mean(values[:, 2]), 4),
                    comp3_restoration_redetect_pct=round(finite_mean(values[:, 3]), 4),
                    comp1_K_p0_selection_drift_pct=round(finite_mean(values[:, 5]), 4),
                    comp2_K_fixed_peak_shift_pct=round(finite_mean(values[:, 6]), 4),
                    comp3_K_restoration_redetect_pct=round(finite_mean(values[:, 7]), 4),
                ))
    write_csv(out_e2e / "end_to_end_decomposition.csv", e2e_rows)

    ret_rows = []
    dropped_rows = []
    for p in p_run:
        for meth in all_methods:
            seeds_use = [-1] if meth in classical_meths else [0, 1]
            for est, qkey in (("gauss128", "q128"), ("plane128", "q128"), ("bgsub128", "q128"), ("dtft256", "q256")):
                st_p0_loss, st_rest_add_loss, st_rescued, st_pair_ret, st_q30_ret = [], [], [], [], []
                for i in range(12):
                    kr = refs[i]["k_ref"][est]
                    fin_r = valid_frequency(kr)
                    n_ref = max(int(fin_r.sum()), 1)
                    for r in range(n_thin):
                        v0 = valid_frequency(eval_store[(p, r, "P0", -1, i)]["ks"][est]) & fin_r
                        for sd in seeds_use:
                            ev = eval_store[(p, r, meth, sd, i)]
                            vp = valid_frequency(ev["ks"][est]) & fin_r
                            qp = ev[qkey] >= 30.0
                            st_p0_loss.append(100.0 * float((fin_r & ~v0).sum()) / n_ref)
                            st_rest_add_loss.append(100.0 * float((v0 & ~vp).sum()) / n_ref)
                            st_rescued.append(100.0 * float((~v0 & vp).sum()) / n_ref)
                            st_pair_ret.append(100.0 * float((v0 & vp).sum()) / n_ref)
                            st_q30_ret.append(100.0 * float((v0 & vp & qp).sum()) / n_ref)
                ret_rows.append(dict(
                    p=p,
                    method=meth,
                    estimator=est,
                    stage1_p0_fail_pct=round(float(np.mean(st_p0_loss)), 2),
                    stage2_rest_extra_fail_pct=round(float(np.mean(st_rest_add_loss)), 2),
                    rescued_on_restored_pct=round(float(np.mean(st_rescued)), 2),
                    pairwise_retained_pct=round(float(np.mean(st_pair_ret)), 2),
                    stage3_rest_Q_lt_30_loss_pct=round(float(np.mean(st_pair_ret) - np.mean(st_q30_ret)), 2),
                    retained_with_Qp_ge_30_pct=round(float(np.mean(st_q30_ret)), 2),
                ))

            surv_imgs, drop_imgs, drop_fracs = [], [], []
            for i in range(12):
                kr_g = refs[i]["k_ref"]["conc_gauss128_on_256"]
                kr_d = refs[i]["k_ref"]["dtft256"]
                fin_both = valid_frequency(kr_g, kr_d)
                s_sv, s_dr, df_r = [], [], []
                for r in range(n_thin):
                    k0_g = eval_store[(p, r, "P0", -1, i)]["ks"]["conc_gauss128_on_256"]
                    k0_d = eval_store[(p, r, "P0", -1, i)]["ks"]["dtft256"]
                    for sd in seeds_use:
                        kp_g = eval_store[(p, r, meth, sd, i)]["ks"]["conc_gauss128_on_256"]
                        kp_d = eval_store[(p, r, meth, sd, i)]["ks"]["dtft256"]
                        ok_g = fin_both & valid_frequency(k0_g, kp_g)
                        ok_d = fin_both & valid_frequency(k0_d, kp_d)
                        surv = ok_g & ok_d
                        drop = ok_g & (~ok_d)
                        df_r.append(100.0 * float(drop.sum()) / max(int(ok_g.sum()), 1))
                        if surv.sum() >= 5:
                            s_sv.append(float(paired_shift(kp_g[surv], k0_g[surv]).mean()))
                        if drop.sum() >= 5:
                            s_dr.append(float(paired_shift(kp_g[drop], k0_g[drop]).mean()))
                surv_imgs.append(finite_mean(s_sv))
                drop_imgs.append(finite_mean(s_dr))
                drop_fracs.append(finite_mean(df_r))
            dropped_rows.append(dict(
                p=p,
                method=meth,
                dropped_by_dtft_pct_of_gauss_valid=round(finite_mean(drop_fracs), 2),
                gauss128_shift_on_dtft_survivors_pct=round(finite_mean(surv_imgs), 4),
                gauss128_shift_on_dtft_dropped_pct=round(finite_mean(drop_imgs), 4),
            ))
    write_csv(out_e2e / "retention_3stage_decomposition.csv", ret_rows)
    write_csv(out_e2e / "dtft_dropped_subset_shifts.csv", dropped_rows)

    wt_rows = []
    for meth in ("P1", "P4", "N2V-self", "N2N-self"):
        seeds_use = [-1] if meth in classical_meths else [0, 1]
        for est in ("gauss128", "bgsub128", "dtft256"):
            q_ref_arr_key = "q_ref_256" if est == "dtft256" else "q_ref_128"
            by_w = {wname: [] for wname in ("equal_mean", "huber_m", "lnQ_weighted", "Q_weighted")}
            for i in range(12):
                kr = refs[i]["k_ref"][est]
                q_ref_v = refs[i][q_ref_arr_key]
                fin_r = valid_frequency(kr)
                u_w = {wname: [] for wname in by_w}
                for r in range(n_thin):
                    k0 = eval_store[(0.001, r, "P0", -1, i)]["ks"][est]
                    for sd in seeds_use:
                        kp = eval_store[(0.001, r, meth, sd, i)]["ks"][est]
                        ok = fin_r & valid_frequency(k0, kp)
                        if ok.sum() >= 10:
                            v = paired_shift(kp[ok], k0[ok])
                            qv = np.maximum(q_ref_v[ok], 1.1)
                            u_w["equal_mean"].append(float(v.mean()))
                            u_w["lnQ_weighted"].append(float(np.average(v, weights=np.log(qv))))
                            u_w["Q_weighted"].append(float(np.average(v, weights=qv)))
                            mu = float(np.median(v))
                            sc = max(1.4826 * float(np.median(np.abs(v - mu))), 1e-6)
                            for _ in range(10):
                                ww = np.minimum(1.0, 1.345 * sc / np.maximum(np.abs(v - mu), 1e-9))
                                mu = float(np.average(v, weights=ww))
                            u_w["huber_m"].append(mu)
                for wname in by_w:
                    by_w[wname].append(finite_mean(u_w[wname]))
            wt_rows.append(dict(
                p=0.001,
                method=meth,
                estimator=est,
                equal_mean_pct=round(finite_mean(by_w["equal_mean"]), 4),
                huber_m_pct=round(finite_mean(by_w["huber_m"]), 4),
                lnQ_weighted_pct=round(finite_mean(by_w["lnQ_weighted"]), 4),
                Q_weighted_pct=round(finite_mean(by_w["Q_weighted"]), 4),
            ))
    write_csv(out_e2e / "within_image_weighting_sensitivity.csv", wt_rows)
    write_csv(out_e2e / "synthetic_p0_and_total_bias.csv", analyze_synthetic_p0_from_committed())

    seed5_rows = []
    for p in p_run:
        for meth in ("N2V-self", "N2N-self"):
            for est in ("gauss128", "plane128", "bgsub128", "dtft256"):
                per_seed_pooled = []
                for sd in seeds_5:
                    im_means = []
                    for i in range(12):
                        kr = refs[i]["k_ref"][est]
                        fin_r = valid_frequency(kr)
                        rs = []
                        for r in range(n_thin):
                            k0 = eval_store[(p, r, "P0", -1, i)]["ks"][est]
                            kp = eval_store[(p, r, meth, sd, i)]["ks"][est]
                            ok = fin_r & valid_frequency(k0, kp)
                            if ok.sum() >= 10:
                                rs.append(float(paired_shift(kp[ok], k0[ok]).mean()))
                        im_means.append(finite_mean(rs))
                    per_seed_pooled.append(finite_mean(im_means))
                arr_s = np.asarray(per_seed_pooled, float)
                seed5_rows.append(dict(
                    p=p,
                    method=meth,
                    estimator=est,
                    seed0_pct=round(arr_s[0], 4),
                    seed1_pct=round(arr_s[1], 4),
                    seed2_pct=round(arr_s[2], 4),
                    seed3_pct=round(arr_s[3], 4),
                    seed4_pct=round(arr_s[4], 4),
                    mean_2seeds_pct=round(float(arr_s[:2].mean()), 4),
                    mean_5seeds_pct=round(float(arr_s.mean()), 4),
                    sd_across_5seeds_pct=round(float(arr_s.std(ddof=1)), 4),
                    span_5seeds_pct=round(float(arr_s.max() - arr_s.min()), 4),
                    rel_seed_sd_of_mean_pct=round(100.0 * float(arr_s.std(ddof=1)) / max(abs(float(arr_s.mean())), 1e-6), 2),
                ))
    write_csv(out_net / "five_seeds_summary.csv", seed5_rows)

    reg_sum = []
    grouped_reg = defaultdict(list)
    for r in net_regime_rows:
        grouped_reg[(r["audit"], r["estimator"], r["mag_k"], r["image"])].append((r["shift_pct"], r["baseline_joint_shift_pct"]))
    by_audit_est = defaultdict(list)
    for (aud, est, mk, im), pairs in grouped_reg.items():
        by_audit_est[(aud, est, mk)].append((
            float(np.mean([x[0] for x in pairs])),
            float(np.mean([x[1] for x in pairs])),
        ))
    for (aud, est, mk), im_pairs in sorted(by_audit_est.items(), key=lambda x: (x[0][0], x[0][1], -x[0][2])):
        alt_v = np.array([x[0] for x in im_pairs])
        base_v = np.array([x[1] for x in im_pairs])
        reg_sum.append(dict(
            audit=aud,
            estimator=est,
            mag_k=mk,
            n_images=len(im_pairs),
            variant_mean_pct=round(float(alt_v.mean()), 4),
            baseline_joint_transductive_pct=round(float(base_v.mean()), 4),
            diff_variant_minus_base_pct=round(float((alt_v - base_v).mean()), 4),
        ))
    for est in ("gauss128", "plane128", "bgsub128", "dtft256"):
        im_pairs = [p for mk in (800, 600, 500, 400) for p in by_audit_est[("lopo_vs_transductive", est, mk)]]
        alt_v = np.array([x[0] for x in im_pairs])
        base_v = np.array([x[1] for x in im_pairs])
        ci_alt = interval(alt_v, 0.95)
        reg_sum.append(dict(
            audit="lopo_vs_transductive",
            estimator=est,
            mag_k="pooled_12",
            n_images=len(im_pairs),
            variant_mean_pct=round(ci_alt["mean"], 4),
            baseline_joint_transductive_pct=round(float(base_v.mean()), 4),
            diff_variant_minus_base_pct=round(float((alt_v - base_v).mean()), 4),
        ))
    write_csv(out_net / "training_regime_comparison.csv", reg_sum)
    write_csv(out_net / "steps_channels_sensitivity.csv", cap_rows)

    anon_peaks = []
    for i, fr in enumerate(frames):
        for p_idx, pk in enumerate(refs[i]["r128"]):
            anon_peaks.append(dict(
                frame_index=i,
                mag_k=fr["mag"] // 1000,
                position_id=fr["pos"],
                tile_size_px=128,
                peak_index=p_idx,
                tile_y_norm=round((pk["y0"] + 64.0) / 2048.0, 5),
                tile_x_norm=round((pk["x0"] + 64.0) / 2048.0, 5),
                ky_cyc_px=round(float(pk["ky"]), 7),
                kx_cyc_px=round(float(pk["kx"]), 7),
                Q_full_dose=round(float(pk["snr"]), 3),
            ))
    write_csv(si_dir / "reference_peaks_2026_12frames_anonymized.csv", anon_peaks)
    export_baseline_comparison(out_mit, cfg, frames, refs, eval_store)

    rt = round(time.time() - t0, 2)
    for d, mod in ((out_mit, "R3_mitigation"), (out_e2e, "R4_end_to_end"),
                   (out_net, "R7_net_robustness_real"), (si_dir, "R4_SI_reference_peaks")):
        write_meta(d, CFG_PATH, cfg["seed"], dict(module=mod, runtime_s=rt,
                   thinning_seed=e4_cfg["seed"], learned_seeds=seeds_5, resumed=args.resume))
    print(f"[R3/R4/R7-real] ALL COMPLETED in {rt:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
