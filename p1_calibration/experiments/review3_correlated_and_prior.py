import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, groupby, permutations
from pathlib import Path

import numpy as np
import yaml
from scipy import stats
from scipy.ndimage import gaussian_filter, map_coordinates, spline_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))

from e3c_methods import psnr, ref_peaks, train_kw
from jlmetro.dose import thin, to_quanta
from jlmetro.estimators import find_peaks, measure_at
from jlmetro.io import all_meta, load, select
from jlmetro.lattice import measure_at_bgsub_gauss, measure_at_gauss, measure_at_gauss_plane, padded_power
from jlmetro.restoration.bm3d_vst import anscombe, bm3d_poisson, inverse_anscombe_unbiased
from jlmetro.restoration.linear import gauss
from jlmetro.runmeta import write_meta
from jlmetro.sim.analytic import poisson, polycrystal
from jlmetro.spectral import freq_grid, nps_tile, prep_tile, tile_origins
from review3_mitigation_e2e_net import _peak_q_on_img
from review_common import finite_mean, interval, paired_shift, read_csv, valid_frequency, write_csv

CFG_PATH = P1 / "configs/E_review_1128.yaml"
ESTIMATORS = ("gauss128", "plane128", "bgsub128", "dtft256")
LEARNED = ("N2V-self", "N2N-self")


def _flat_origins(image, cfg):
    n = cfg["tile"]
    smoothed = gaussian_filter(image, cfg["flat_smooth_sigma"])
    scored = []
    for y, x in tile_origins(image.shape, n, n):
        tile = smoothed[y:y + n, x:x + n]
        scored.append((tile.std() / max(tile.mean(), 1e-9), y, x))
    scored.sort()
    n_flat = max(3, int(len(scored) * cfg["flat_fraction"]))
    return [(y, x) for _, y, x in scored[:n_flat]]


def _band_mask(radii, limits):
    lo, hi = limits
    return (radii >= lo) & (radii < hi)


def _detector_frame(job):
    idx, frame, detector, e4, seed = job
    image = load(frame["path"])
    n = detector["tile"]
    origins = _flat_origins(image, detector)
    _, _, radii = freq_grid(n)
    hf = _band_mask(radii, detector["hf_band"])
    f0, f1 = detector["radial_range"]
    n_bins = round((f1 - f0) / detector["radial_step"])
    edges = np.linspace(f0, f1, n_bins + 1)
    bands = [_band_mask(radii, edges[b:b + 2]) for b in range(n_bins)]
    info = dict(mag_k=int(frame["mag"]) // 1000, pos=frame["pos"], seq=frame["seq"], n_tiles=len(origins))
    profiles = []
    for y, x in origins:
        spectrum = nps_tile(image[y:y + n, x:x + n])
        profiles.append(np.array([spectrum[band].mean() for band in bands]) / spectrum[hf].mean())
    profile = np.median(profiles, axis=0)
    nps_rows = [dict(info, f_lo_cyc_px=edges[j], f_hi_cyc_px=edges[j + 1],
                     f_cyc_px=(edges[j] + edges[j + 1]) / 2, nps_norm=value)
                for j, value in enumerate(profile)]

    q_tiles = [to_quanta(image[y:y + n, x:x + n], e4["gain"]) for y, x in origins]
    vmr_rows = []
    for p_index, p in enumerate(detector["thinning_p"]):
        for rep in range(1 if p == 1 else e4["n_thin"]):
            rng = np.random.default_rng(np.random.SeedSequence([seed, idx, p_index, rep]))
            tiles = q_tiles if p == 1 else [thin(q, p, rng) for q in q_tiles]
            means = np.array([tile.mean() for tile in tiles])
            vmr = [nps_tile(tile)[hf].mean() / mean for tile, mean in zip(tiles, means) if mean > 0]
            vmr_rows.append(dict(info, p=p, rep=rep, n_valid_tiles=len(vmr),
                                 mean_quanta_px=float(means.mean()), median_vmr=float(np.median(vmr))))
    return nps_rows, vmr_rows


def run_detector(cfg, out_dir):
    start = time.monotonic()
    r6 = cfg["r6_correlated_noise"]
    e4 = yaml.safe_load((P1 / r6["e4_config"]).read_text())
    frames = select(all_meta(), e4["group"])
    jobs = [(i, frame, r6["detector"], e4, cfg["seed"]) for i, frame in enumerate(frames)]
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        frame_results = list(pool.map(_detector_frame, jobs))
    nps = [r for frame_nps, _ in frame_results for r in frame_nps]
    vmr = [r for _, frame_vmr in frame_results for r in frame_vmr]
    nps_summary, flatness, vmr_summary = [], [], []
    for group in ["pooled"] + sorted({r["mag_k"] for r in nps}, reverse=True):
        nps_group = [r for r in nps if group in ("pooled", r["mag_k"])]
        vmr_group = [r for r in vmr if group in ("pooled", r["mag_k"])]
        curve = []
        for f in sorted({r["f_cyc_px"] for r in nps_group}):
            sub = [r for r in nps_group if r["f_cyc_px"] == f]
            curve.append(dict(group=group, f_cyc_px=f, f_lo_cyc_px=sub[0]["f_lo_cyc_px"],
                              f_hi_cyc_px=sub[0]["f_hi_cyc_px"], n_images=len(sub),
                              median_nps_norm=float(np.median([r["nps_norm"] for r in sub]))))
        nps_summary.extend(curve)
        f = np.array([r["f_cyc_px"] for r in curve])
        keep = _band_mask(f, r6["detector"]["flatness_band"])
        v = np.array([r["median_nps_norm"] for r in curve])[keep]
        slope = stats.linregress(f[keep], v).slope
        flatness.append(dict(group=group, n_images=curve[0]["n_images"], n_bins=len(v),
                             min_nps_norm=float(v.min()), max_nps_norm=float(v.max()),
                             peak_to_peak_pct=float(100 * np.ptp(v)),
                             max_deviation_from_one_pct=float(100 * max(abs(v - 1))),
                             slope_per_cyc_px=float(slope)))
        for p in r6["detector"]["thinning_p"]:
            by_frame = defaultdict(list)
            sub = [r for r in vmr_group if r["p"] == p]
            for r in sub:
                by_frame[(r["mag_k"], r["pos"], r["seq"])].append(r["median_vmr"])
            frame_means = [np.mean(values) for values in by_frame.values()]
            ci = interval(frame_means, cfg["confidence"])
            vmr_summary.append(dict(group=group, p=p, n_images=ci["n"],
                                    n_image_repeats=len(sub), mean_vmr=ci["mean"],
                                    median_vmr=float(np.median(frame_means)), ci_lo=ci["lo"], ci_hi=ci["hi"]))
    for name, rows in (("detector_nps_per_image", nps), ("detector_nps_radial", nps_summary),
                       ("detector_nps_flatness", flatness), ("detector_vmr_per_image", vmr),
                       ("detector_vmr_summary", vmr_summary)):
        write_csv(out_dir / f"{name}.csv", rows)
    return dict(n_frames=len(frames), gain=e4["gain"], hf_band=r6["detector"]["hf_band"],
                thinning_p=r6["detector"]["thinning_p"], runtime_s=time.monotonic() - start)


def _integer_ranks(x):
    x = np.asarray(x)
    return (2 * stats.rankdata(x) - len(x) - 1).astype(np.int64)


def _exact_assignment_p(score):
    n = len(score)
    half = n // 2
    left_order = np.array(list(permutations(range(half))))
    right_order = np.array(list(permutations(range(n - half))))
    columns = set(range(n))
    centered = n * score
    null_sum = int(score.sum())
    threshold = abs(int(np.trace(centered)) - null_sum)
    if threshold == 0:
        return 1.0
    hits = 0
    for left_col in combinations(range(n), half):
        right_col = tuple(sorted(columns.difference(left_col)))
        left = centered[np.arange(half), np.array(left_col)[left_order]].sum(axis=1)
        right = centered[np.arange(half, n), np.array(right_col)[right_order]].sum(axis=1)
        right.sort()
        hits += int(np.searchsorted(right, null_sum - threshold - left, side="right").sum())
        hits += int((len(right) - np.searchsorted(right, null_sum + threshold - left)).sum())
    return hits / math.factorial(n)


def _spearman_permutation_row(rows, shared_labels):
    keys = sorted({(r["method"], r["mag_k"]) for r in rows})
    doses = sorted({float(r["dose"]) for r in rows})
    indexed = {(float(r["dose"]), r["method"], r["mag_k"]): r for r in rows}
    x, y = (np.array([[float(indexed[dose, *key][col]) for key in keys] for dose in doses])
            for col in ("psnr_gain", "dP0_mean"))
    if x.size != len(rows) or x.shape[1] != 12 or not np.all(np.isfinite([x, y])):
        raise ValueError("Expected one finite E3c result for each dose, method and magnification cell")
    result = stats.spearmanr(x.ravel(), y.ravel())
    rx = _integer_ranks(x.ravel()).reshape(x.shape)
    ry = _integer_ranks(y.ravel()).reshape(y.shape)
    score = rx.T @ ry
    rho_scale = np.linalg.norm(rx) * np.linalg.norm(ry)
    return dict(group="overall" if shared_labels else "within_dose",
                dose="all" if shared_labels else doses[0], n_cells=x.size, rho=float(result.statistic),
                p_asymptotic=float(result.pvalue), p_exact=_exact_assignment_p(score),
                exact_null_center_rho=float(score.sum() / len(keys) / rho_scale),
                n_permutations=math.factorial(len(keys)),
                exact_permutation="shared_method_mag_permutation_across_doses" if shared_labels
                else "all_permutations_within_dose")


def run_spearman(out_dir):
    start = time.monotonic()
    source = P1 / "results/E3c/summary.csv"
    rows = [r for r in read_csv(source) if r["part"] == "synthetic" and r["estimator"] == "gauss128"
            and r["method"] in ("P4", *LEARNED)]
    if len(rows) != 60:
        raise ValueError(f"Expected 60 nonlinear Gauss128 E3c cells, found {len(rows)}")
    result = [_spearman_permutation_row(rows, shared_labels=True)]
    for dose in sorted({float(r["dose"]) for r in rows}):
        result.append(_spearman_permutation_row([r for r in rows if float(r["dose"]) == dose], shared_labels=False))
    write_csv(out_dir / "psnr_e3c_spearman.csv", result)
    return dict(source=str(source.relative_to(P1)), n_cells=len(rows), runtime_s=time.monotonic() - start)


def _clean_frames(cfg, protocol, mag, n_frames, seed):
    r6 = cfg["r6_correlated_noise"]
    calibration = json.loads((P1 / r6["calibration"]).read_text())[str(mag)]
    d111 = calibration["d111"]
    size = r6["size"]
    syn = protocol["synthetic"]
    l_range = tuple(length / calibration["px_nm"] for length in syn["L_nm"])
    count = max(1, round(calibration["grains"] * (size / syn["size"]) ** 2))
    frames = []
    for frame in range(n_frames):
        rng = np.random.default_rng(np.random.SeedSequence([seed, mag, frame]))
        image, _ = polycrystal(size, d111, rng, n_grains=count, L_range=l_range,
                               contrast=calibration["contrast"])
        frames.append(image / image.mean())
    return d111, frames


def _measure_variant(job):
    image, peaks, d111, protocol, measure_q = job
    a, b = peaks["n128"], peaks["n256"]
    frequencies = dict(
        gauss128=measure_at_gauss(image, a, 128),
        plane128=measure_at_gauss_plane(image, a, 128, half=5),
        bgsub128=measure_at_bgsub_gauss(image, a, 128),
        dtft256=measure_at(image, b, 256),
    )
    q = {}
    if measure_q:
        for n, refs in ((128, a), (256, b)):
            q[n] = _peak_q_on_img(image, refs, n, d111, protocol["band_halfwidth"])
    return frequencies, q


def _reference(job):
    image, d111, protocol = job
    peaks = ref_peaks(image, d111, protocol)
    return peaks, _measure_variant((image, peaks, d111, protocol, False))[0]


def _paired_rows(restored, p0, ref, min_peaks, info, q_edges=None, q_gate=None):
    frequencies, _ = restored
    frequencies_p0, q_p0 = p0
    rows = []
    for est in ESTIMATORS:
        k0, k, kr = frequencies_p0[est], frequencies[est], ref[est]
        support = valid_frequency(kr)
        bins = [("all", np.nan, np.nan, support, np.nan)]
        if q_edges is not None:
            n = 256 if est == "dtft256" else 128
            qs = q_p0[n]
            bins[0] = ("all", np.nan, np.nan, support, finite_mean(qs[support]))
            for lo, hi in zip(q_edges[:-1], q_edges[1:]):
                mask = (qs >= lo) & (qs < hi) & support
                bins.append((f"[{lo:g}, {hi:g})", lo, hi, mask, finite_mean(qs[mask])))
        for label, lo, hi, selected, mean_q in bins:
            paired = selected & valid_frequency(k0, k)
            n_ref, n_paired = int(selected.sum()), int(paired.sum())
            row = dict(info, estimator=est, q_bin=label, q_lo=lo, q_hi=hi, p0_q_mean=mean_q,
                       n_reference=n_ref, n_paired=n_paired,
                       shift_pct=float(paired_shift(k[paired], k0[paired]).mean()) if n_paired >= min_peaks else np.nan,
                       retention_pct=100 * n_paired / n_ref if n_ref else np.nan)
            if q_gate is not None:
                qp = restored[1][n]
                retained = paired & (qp >= q_gate) & (qs >= q_gate)
                row.update(n_q_gated=int(retained.sum()),
                           retention_q_gated_pct=100 * retained.sum() / n_ref if n_ref else np.nan)
            rows.append(row)
    return rows


def _summarize_by_frame(rows, group_fields, metrics, confidence):
    by_cell = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        by_cell[key][row["frame"]].append(row)
    out = []
    for key, frames in by_cell.items():
        row = dict(zip(group_fields, key), n_frames=len(frames))
        row["n_reference_total"] = sum(frame[0]["n_reference"] for frame in frames.values())
        row["n_paired_mean_per_frame"] = finite_mean(
            [finite_mean([r["n_paired"] for r in frame]) for frame in frames.values()])
        for metric in metrics:
            ci = interval([finite_mean([r[metric] for r in frame]) for frame in frames.values()], confidence)
            row.update({f"{metric}_{key}": value for key, value in ci.items()})
        out.append(row)
    return out


def _psf_hf_transfer(sigma, detector):
    n = detector["tile"]
    impulse = np.zeros((n, n))
    impulse[n // 2, n // 2] = 1.0
    transfer = np.abs(np.fft.fftshift(np.fft.fft2(gauss(impulse, sigma)))) ** 2
    hf = _band_mask(freq_grid(n)[2], detector["hf_band"])
    return float(transfer[hf].mean())


def _half_pair(clean, equivalent_dose, sigma, read_std, detector, seed):
    a = _psf_hf_transfer(sigma, detector)
    linear = equivalent_dose * a
    incident = (linear + np.sqrt(linear ** 2 + 4 * equivalent_dose * read_std ** 2)) / 2
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    half = []
    for _ in range(2):
        detected = gauss(poisson(clean, incident / 2, rng), sigma)
        if read_std:
            detected += rng.normal(0.0, read_std / np.sqrt(2), size=clean.shape)
        half.append(detected)
    noisy = half[0] + half[1]
    expected = incident * gauss(clean, sigma)
    n = detector["tile"]
    hf = _band_mask(freq_grid(n)[2], detector["hf_band"])
    residual = noisy - expected
    hf_nps = float(np.mean([nps_tile(residual[y:y + n, x:x + n])[hf].mean()
                            for y, x in tile_origins(clean.shape, n, n)]))
    info = dict(incident_quanta_px=float(incident), read_noise_std=read_std, hf_psf_power=a,
                hf_read_fraction=float(read_std ** 2 / (incident * a + read_std ** 2)),
                measured_mean=float(noisy.mean()), measured_residual_nps_hf=hf_nps,
                measured_eq_quanta_px=float(noisy.mean() ** 2 / hf_nps),
                expected_eq_quanta_px=equivalent_dose)
    return noisy, half, info


def _correlated_classical(job):
    image, method, measure_args, protocol = job
    y = (gauss(image, protocol["p1_sigma"]) if method == "P1"
         else bm3d_poisson(image, protocol["p4"]["profile"]))
    return _measure_variant((y, *measure_args))


def _net_config(protocol, device):
    return train_kw(dict(protocol, device=device))


def _restore_n2n(halves, tkw, seed):
    from jlmetro.restoration import n2v

    h0, h1 = map(list, zip(*halves))
    model = n2v.train(h0 + h1, h1 + h0, seed=seed, **tkw)
    return [n2v.predict(model, a, tkw["device"]).astype(np.float32)
            + n2v.predict(model, b, tkw["device"]).astype(np.float32) for a, b in halves]


def _restore_n2v(images, tkw, seed):
    from jlmetro.restoration import n2v

    model = n2v.train(images, seed=seed, **tkw)
    return [n2v.predict(model, image, tkw["device"]).astype(np.float32) for image in images]


def run_correlated(cfg, out_dir, device):
    start = time.monotonic()
    r6 = cfg["r6_correlated_noise"]
    protocol = yaml.safe_load((P1 / r6["e3c_config"]).read_text())
    tkw = _net_config(protocol, device)
    rows, noise_checks = [], []
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        for mag in r6["mags"]:
            d111, clean = _clean_frames(cfg, protocol, mag, r6["n_frames"], cfg["seed"])
            refs = list(pool.map(_reference, [(im, d111, protocol) for im in clean]))
            measurement = [(pks, d111, protocol, True) for pks, _ in refs]
            for dose_i, dose in enumerate(r6["eq_doses"]):
                for sigma_i, sigma in enumerate(r6["psf_sigmas"]):
                    condition = dict(mag_k=mag // 1000, dose_eq_quanta_px=dose, psf_sigma=sigma, d_true_px=d111)
                    read_std = r6["read_noise_std"] if sigma > 0 else 0.0
                    images, halves = [], []
                    for i, im in enumerate(clean):
                        x, pair, audit = _half_pair(im, dose, sigma, read_std, r6["detector"],
                                                    [cfg["seed"], mag, dose_i, sigma_i, i])
                        images.append(x)
                        halves.append(pair)
                        noise_checks.append(dict(condition, frame=i, **audit))
                    p0 = [pool.submit(_measure_variant, (im, *args)) for im, args in zip(images, measurement)]
                    restored = []
                    for meth in ("P1", "P4"):
                        for i, (im, args) in enumerate(zip(images, measurement)):
                            f = pool.submit(_correlated_classical, (im, meth, args, protocol))
                            restored.append((meth, -1, i, f))
                    for seed in r6["seeds"]:
                        for meth, predictions in (
                            ("N2V-self", _restore_n2v(images, tkw, 100 + seed)),
                            ("N2N-self", _restore_n2n(halves, tkw, 200 + seed)),
                        ):
                            for i, (y, args) in enumerate(zip(predictions, measurement)):
                                restored.append((meth, seed, i, pool.submit(_measure_variant, (y, *args))))
                    for meth, seed, i, f in restored:
                        info = dict(condition, method=meth, frame=i, seed=seed)
                        rows.extend(_paired_rows(f.result(), p0[i].result(), refs[i][1],
                                                 cfg["min_peaks"], info, r6["q_bin_edges"], protocol["qmin_ref"]))
                    write_csv(out_dir / "correlated_noise_per_image.csv", rows)
                    write_csv(out_dir / "correlated_noise_dose_check.csv", noise_checks)
                    print(f"[R6.1] {mag // 1000}k, NEQ {dose:g}, PSF {sigma:g} completed", flush=True)
    summary = _summarize_by_frame(rows, ("mag_k", "dose_eq_quanta_px", "psf_sigma", "method", "estimator", "q_bin"),
                                  ("shift_pct", "retention_pct", "retention_q_gated_pct", "p0_q_mean"),
                                  cfg["confidence"])
    write_csv(out_dir / "correlated_noise_summary.csv", summary)
    return dict(n_frames_per_mag=r6["n_frames"], noise_model="Poisson event halves before PSF and read noise",
                hf_band=r6["detector"]["hf_band"], q_gate=protocol["qmin_ref"], tkw=tkw,
                grain_density_reference_px=protocol["synthetic"]["size"], runtime_s=time.monotonic() - start)


def _psnr_variant(job):
    image, clean, method, scale, measure_args, profile = job
    if method == "P1":
        y = gauss(image, scale)
    elif method == "P4":
        import bm3d

        denoised = bm3d.bm3d(anscombe(image), sigma_psd=scale, profile=profile)
        y = np.maximum(inverse_anscombe_unbiased(denoised), 0.0)
    else:
        y = image
    return _measure_variant((y, *measure_args)), float(psnr(y, clean))


def run_psnr(cfg, out_dir, device):
    start = time.monotonic()
    r6 = cfg["r6_correlated_noise"]
    sweep = r6["psnr_unconfounded"]
    protocol = yaml.safe_load((P1 / r6["e3c_config"]).read_text())
    tkw = _net_config(protocol, device)
    mag, dose = sweep["mag"], sweep["dose"]
    d111, clean = _clean_frames(cfg, protocol, mag, r6["n_frames"], cfg["seed"] + 1)
    rng = np.random.default_rng(cfg["seed"] + 2)
    noisy = [poisson(im, dose, rng) for im in clean]
    truth = [dose * im for im in clean]
    rows = []
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        refs = list(pool.map(_reference, [(im, d111, protocol) for im in clean]))
        measurement = [(pks, d111, protocol, False) for pks, _ in refs]
        p0 = [pool.submit(_measure_variant, (im, *args)) for im, args in zip(noisy, measurement)]
        psnr_p0 = [psnr(im, ti) for im, ti in zip(noisy, truth)]
        pending = []
        profile = protocol["p4"]["profile"]
        for method, parameter, grid in (("P1", "sigma", sweep["gauss_sigmas"]),
                                        ("P4", "scale", sweep["bm3d_scales"])):
            for scale in grid:
                for i, (im, ti, args) in enumerate(zip(noisy, truth, measurement)):
                    future = pool.submit(_psnr_variant, (im, ti, method, scale, args, profile))
                    pending.append((method, parameter, scale, -1, i, future))
        for seed in r6["seeds"]:
            predictions = _restore_n2v(noisy, tkw, 100 + seed)
            for blend in sweep["n2v_blends"]:
                for i, (im, ti, y0, args) in enumerate(zip(noisy, truth, predictions, measurement)):
                    y = blend * y0 + (1 - blend) * im
                    future = pool.submit(_psnr_variant, (y, ti, "N2V-self", blend, args, profile))
                    pending.append(("N2V-self", "blend", blend, seed, i, future))
        for meth, param, scale, seed, i, f in pending:
            restored, psnr_value = f.result()
            info = dict(mag_k=mag // 1000, dose_quanta_px=dose, d_true_px=d111,
                        method=meth, parameter=param, value=scale, frame=i, seed=seed,
                        psnr_p0_db=psnr_p0[i], psnr_db=psnr_value, psnr_gain_db=psnr_value - psnr_p0[i])
            rows.extend(_paired_rows(restored, p0[i].result(), refs[i][1], cfg["min_peaks"], info))
    summary = _summarize_by_frame(rows, ("mag_k", "dose_quanta_px", "method", "parameter", "value", "estimator"),
                                  ("shift_pct", "retention_pct", "psnr_gain_db"), cfg["confidence"])
    write_csv(out_dir / "psnr_fixed_per_image.csv", rows)
    write_csv(out_dir / "psnr_fixed_trajectory.csv", summary)
    return dict(n_frames=r6["n_frames"], mag=mag, dose=dose, sweep=sweep, tkw=tkw,
                runtime_s=time.monotonic() - start)


def _prior_peaks(image, period, estimator):
    halfwidth = estimator["band_halfwidth"]
    band = (period * (1 - halfwidth), period * (1 + halfwidth))
    return {
        name: find_peaks(image, opt["tile"], opt["tile"] // 2, band, opt["qmin_ref"])
        for name, opt in estimator.items() if name in ("primary", "secondary")
    }


def _prior_directional_period(image, peaks, n, period_train, period_true, halfwidth):
    r_lo = (1 - halfwidth) / max(period_train, period_true)
    r_hi = (1 + halfwidth) / min(period_train, period_true)
    radii = np.linspace(r_lo, r_hi, int(np.ceil((r_hi - r_lo) * 8 * n)) + 1)
    angles = np.linspace(0, np.pi, 48, endpoint=False)
    pad = 2
    m = pad * n
    control_coords = m * (0.5 + np.array([np.sin(angles), np.cos(angles)])[:, :, None] * radii)
    tile_profiles = []
    for (y0, x0), tile_peaks in groupby(peaks, key=lambda p: (p["y0"], p["x0"])):
        vectors = np.array([(p["ky"], p["kx"]) for p in tile_peaks]).T
        units = vectors / np.linalg.norm(vectors, axis=0)
        coords = m * (0.5 + units[:, :, None] * radii)
        P_tile = padded_power(prep_tile(image[y0:y0 + n, x0:x0 + n]), pad)
        angular = map_coordinates(P_tile, control_coords, order=1, prefilter=False).mean(axis=0)
        average_power = angular.mean()
        if average_power > 0:
            spectrum = spline_filter(P_tile)
            directional = map_coordinates(spectrum, coords, order=3, prefilter=False).mean(axis=0)
            tile_profiles.append(np.array([directional, angular]) / average_power)

    if not tile_profiles:
        return np.nan, np.nan, 0, False
    directional, angular = np.mean(tile_profiles, axis=0)
    profile = directional / np.maximum(angular, 1e-12) - 1.0
    peak = int(np.argmax(profile))
    peak_ratio = float(directional[peak] / angular[peak]) if angular[peak] > 0 else np.nan
    at_edge = peak in (0, len(radii) - 1)
    if at_edge or profile[peak] <= 0:
        return np.nan, peak_ratio, len(tile_profiles), at_edge
    left, center, right = profile[peak - 1:peak + 2]
    curvature = left + right - 2 * center
    offset = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    radius = radii[peak] + offset * (radii[1] - radii[0])
    return float(1 / radius), peak_ratio, len(tile_profiles), False


def _prior_measure(job):
    image, peaks, estimator, scenario = job
    period_train, period_true = scenario["d_train_px"], scenario["d_true_px"]
    n = estimator["secondary"]["tile"]
    band_halfwidth = estimator["band_halfwidth"]
    directional = _prior_directional_period(image, peaks["secondary"], n, period_train, period_true, band_halfwidth)
    matched = {}
    if scenario["scenario"] == "plus5pct":
        matched["Gauss128"] = measure_at_gauss(image, peaks["primary"], estimator["primary"]["tile"])
        matched["DTFT256"] = measure_at(image, peaks["secondary"], n)
    return matched, directional


def _prior_frame_rows(key, measurements, scenario, baseline, min_peaks):
    method, seed, index = key
    matched, directional = measurements
    base_matched, base_directional = baseline
    period_train, period_true = scenario["d_train_px"], scenario["d_true_px"]
    row = dict(**scenario, method=method, seed=seed, test_frame=index)
    rows = []
    for estimator, frequencies in matched.items():
        p0_frequencies = base_matched[estimator]
        finite = valid_frequency(frequencies)
        paired = finite & valid_frequency(p0_frequencies)
        use = finite if method == "Clean" else paired
        d_out = float(np.median(1 / frequencies[use])) if use.sum() >= min_peaks else np.nan
        d_p0 = float(np.median(1 / p0_frequencies[paired])) if paired.sum() >= min_peaks else np.nan
        paired_shift_pct = (100 * float(np.median(p0_frequencies[paired] / frequencies[paired] - 1))
                            if paired.sum() >= min_peaks else np.nan)
        rows.append(dict(**row, estimator=estimator, d_out_px=d_out, d_p0_px=d_p0,
                         n_reference=len(frequencies), n_valid=int(finite.sum()), n_paired=int(paired.sum()),
                         paired_shift_pct=paired_shift_pct))
    d_out, peak_ratio, n_valid, at_edge = directional
    d_p0 = base_directional[0]
    rows.append(dict(**row, estimator="Directional256", d_out_px=d_out, d_p0_px=d_p0,
                     n_tiles=n_valid, directional_peak_ratio=peak_ratio, peak_at_search_edge=at_edge,
                     paired_shift_pct=100 * (d_out / d_p0 - 1)))
    for result in rows:
        result["bias_pct"] = 100 * (result["d_out_px"] / period_true - 1)
        result["kappa"] = 1 - (result["d_out_px"] - period_train) / (period_true - period_train)
        result["kappa_p0_common_support"] = 1 - (result["d_p0_px"] - period_train) / (period_true - period_train)
        result["kappa_change_from_p0"] = result["kappa"] - result["kappa_p0_common_support"]
    return rows


def _prior_summary(rows, confidence):
    fields = ("scenario", "train_mag", "test_mag", "d_train_px", "d_true_px", "dose", "method", "estimator")

    def key(row):
        return tuple(row[f] for f in fields)

    out = []
    for group, records in groupby(sorted(rows, key=key), key=key):
        records = list(records)
        per_image = {
            index: [r for r in records if r["test_frame"] == index]
            for index in sorted({r["test_frame"] for r in records})
        }
        per_seed = {
            seed: [r for r in records if r["seed"] == seed]
            for seed in sorted({r["seed"] for r in records})
        }
        kappa = interval([finite_mean([r["kappa"] for r in s]) for s in per_image.values()], confidence)
        by_seed = [finite_mean([r["kappa"] for r in s]) for s in per_seed.values()]
        finite_seeds = [v for v in by_seed if np.isfinite(v)]
        row = dict(zip(fields, group))
        row.update(n_test_frames=len(per_image), n_valid_frames=kappa["n"],
                   n_seed_trials=len(per_seed) if row["method"] not in ("Clean", "P0") else 0,
                   n_frame_seed_trials=len(records), n_valid_frame_seed_trials=sum(np.isfinite(r["kappa"]) for r in records),
                   kappa_mean=kappa["mean"], kappa_ci_lo=kappa["lo"], kappa_ci_hi=kappa["hi"],
                   kappa_seed_sd=float(np.std(finite_seeds, ddof=1)) if len(finite_seeds) > 1 else np.nan)
        for stat in ("d_out_px", "bias_pct", "kappa_change_from_p0", "paired_shift_pct"):
            row[stat + "_mean"] = finite_mean([finite_mean([r[stat] for r in s]) for s in per_image.values()])
        if row["estimator"] == "Directional256":
            row.update(directional_peak_ratio_mean=finite_mean([r["directional_peak_ratio"] for r in records]),
                       search_edge_peak_count=sum(r["peak_at_search_edge"] for r in records))
        else:
            row["reference_retention"] = (
                sum(r["n_valid"] for r in records) / sum(r["n_reference"] for r in records)
                if sum(r["n_reference"] for r in records) else np.nan
            )
        out.append(row)
    return out


def run_prior_pull(cfg, config_path, out_dir, device):
    from jlmetro.restoration import n2v

    start = time.monotonic()
    out_dir = Path(out_dir)
    S = cfg["r7_net_robustness"]["prior_pull"]
    legacy_config = P1 / "configs/E3.yaml"
    legacy = yaml.safe_load(legacy_config.read_text())
    training = dict(legacy["train"], **S.get("train", {}), device=device)
    estimator = legacy["estimator"]
    cal = json.loads((P1 / S["calibration"]).read_text())
    source_mag, target_mag = max(S["mags"]), min(S["mags"])
    d_train = {mag: cal[str(mag)]["d111"] for mag in S["mags"]}

    def clean_frames(mag, period, n_frames, split):
        c = cal[str(mag)]
        lengths = tuple(length / c["px_nm"] for length in legacy["L_nm"])
        return [polycrystal(S["size"], period, np.random.default_rng([cfg["seed"], mag, split, i]),
                            n_grains=c["grains"], L_range=lengths, contrast=c["contrast"])[0].astype(np.float32)
                for i in range(n_frames)]

    rows = []
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        for mag in S["mags"]:
            period = d_train[mag]
            scenarios = [dict(scenario="plus5pct", train_mag=mag, test_mag=mag,
                              d_train_px=period, d_true_px=period * (1 + S["delta"]))]
            if mag == source_mag and target_mag != source_mag:
                scenarios.append(dict(scenario="cross_mag", train_mag=mag, test_mag=target_mag,
                                      d_train_px=period, d_true_px=d_train[target_mag]))

            train_clean = clean_frames(mag, period, S["n_train"], 0)
            tests = []
            for scenario in scenarios:
                split = 1 if scenario["scenario"] == "plus5pct" else 2
                clean = clean_frames(scenario["test_mag"], scenario["d_true_px"], S["n_test"], split)
                refs = list(pool.map(_prior_peaks, clean, [scenario["d_true_px"]] * len(clean), [estimator] * len(clean)))
                clean_measured = list(pool.map(_prior_measure, [(x, p, estimator, scenario) for x, p in zip(clean, refs)]))
                tests.append((scenario, clean, refs, clean_measured))

            for dose_index, dose in enumerate(S["doses"]):
                start_cell = time.monotonic()
                rng = np.random.default_rng([cfg["seed"], mag, 3, dose_index])
                train_noisy = [poisson(x, dose, rng) for x in train_clean]
                targets = [dose * x for x in train_clean]
                futures, noisy_tests = [], []
                base = {}
                for scenario, clean, refs, clean_measured in tests:
                    cond = dict(**scenario, dose=dose)
                    noisy = [poisson(x, dose, rng) for x in clean]
                    noisy_tests.append((cond, noisy, refs))
                    for i, (x, p, clean_fit) in enumerate(zip(noisy, refs, clean_measured)):
                        f = pool.submit(_prior_measure, (x, p, estimator, scenario))
                        base[(scenario["scenario"], i)] = f
                        futures.extend([(("Clean", -1, i), cond, clean_fit), (("P0", -1, i), cond, f)])

                for seed in S["seeds"]:
                    for method, training_targets in (("N2V-cross", None), ("MSE-cross", targets)):
                        model = n2v.train(train_noisy, training_targets, seed=seed, **training)
                        for cond, noisy, refs in noisy_tests:
                            for i, (x, p) in enumerate(zip(noisy, refs)):
                                y = n2v.predict(model, x, device).astype(np.float32)
                                f = pool.submit(_prior_measure, (y, p, estimator, cond))
                                futures.append(((method, seed, i), cond, f))
                        del model

                for key, cond, result in futures:
                    measured = result if key[0] == "Clean" else result.result()
                    p0 = base[(cond["scenario"], key[2])].result()
                    rows.extend(_prior_frame_rows(key, measured, cond, p0, cfg["min_peaks"]))
                print(f"[R7.4] {mag // 1000}k, {dose:g} q/px complete in {time.monotonic() - start_cell:.1f}s", flush=True)

                write_csv(out_dir / "prior_pull_per_image.csv", rows)
                write_csv(out_dir / "prior_pull_summary.csv", _prior_summary(rows, cfg["confidence"]))

    write_meta(out_dir, config_path, cfg["seed"], dict(
        module="R7.4", runtime_s=round(time.monotonic() - start, 2), device=device,
        train=training, train_config=str(legacy_config), run_config=S,
        n_per_image_rows=len(rows), n_summary_rows=len(_prior_summary(rows, cfg["confidence"])),
        train_rule="Same fixed-period noisy training frames for N2V and MSE; MSE targets are dose-scaled clean frames",
        test_rule="Independent held-out polycrystals; frozen models only at test time; same test noise across methods and seeds",
        period_rule="Median matched spacing on method/P0 common support; or peak of pooled orientation-aligned power normalized by azimuthal angular mean (P_dir/P_ang - 1)",
        unwhitened_note="At 800k->400k N2V-cross and 3 q/px, replacing radially normalized P_dir/P_ang-1 (kappa=-0.0021) with unnormalized power difference P_dir-P_ang yields kappa=+0.6729, showing sensitivity to radial background normalization at minimal dose.",
        directional_rule="Clean DTFT256 peaks give tile centres and directions only; search spans both true and train frequencies; edge maxima censored",
        kappa_rule="1-(d_out_px-d_train_px)/(d_true_px-d_train_px)",
        interval_rule="Average model seeds within each test frame, then Student-t interval across independent test frames",
    ), name="meta_prior_pull.json")


def main():
    parser = argparse.ArgumentParser(description="Evaluate detector noise, PSNR, and out-of-sample period mismatch.")
    parser.add_argument("--part", nargs="+",
                        choices=("detector", "spearman", "correlated", "psnr", "prior"),
                        default=("detector", "spearman", "correlated", "psnr", "prior"))
    args = parser.parse_args()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    out = P1 / cfg["out"]
    out_r6 = out / "correlated_noise"
    out_r6.mkdir(parents=True, exist_ok=True)
    device = cfg["device"]
    if {"correlated", "psnr", "prior"}.intersection(args.part):
        import torch

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA required for learned runs. Check WSL CUDA library and GPU access.")
    r6_parts = ("detector", "spearman", "correlated", "psnr")
    for part in dict.fromkeys(args.part):
        if part == "prior":
            out_prior = out / "net_robustness"
            out_prior.mkdir(parents=True, exist_ok=True)
            run_prior_pull(cfg, CFG_PATH, out_prior, device)
            continue
        print(f"[R6] Starting {part}...", flush=True)
        if part == "detector":
            details = run_detector(cfg, out_r6)
        elif part == "spearman":
            details = run_spearman(out_r6)
        elif part == "correlated":
            details = run_correlated(cfg, out_r6, device)
        else:
            details = run_psnr(cfg, out_r6, device)
        write_meta(out_r6, CFG_PATH, cfg["seed"], dict(part=part, **details), name=f"meta_{part}.json")
        print(f"[R6] Completed {part} in {details['runtime_s']:.1f}s", flush=True)
    if set(args.part).intersection(r6_parts):
        part_metadata = {part: f"meta_{part}.json" for part in r6_parts
                         if (out_r6 / f"meta_{part}.json").exists()}
        write_meta(out_r6, CFG_PATH, cfg["seed"], dict(module="R6", parts=part_metadata))


if __name__ == "__main__":
    main()
