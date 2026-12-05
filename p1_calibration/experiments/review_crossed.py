import os

for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import argparse
import json
import multiprocessing as mp
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from e4_dose_series import load_frames
from jlmetro.estimators import find_peaks, measure_at
from jlmetro.lattice import measure_at_gauss
from jlmetro.runmeta import write_meta
from jlmetro.spectral import dtft_power, freq_grid, half_plane, power, prep_tile
from review_common import (finite_mean, interval, paired_statistics, tolerance_state,
                           valid_frequency, write_csv)

CFG_PATH = P1 / "configs/E_review_round1.yaml"


def measure(img, refs):
    out = {}
    for n, peaks in refs.items():
        out[f"gauss{n}"] = measure_at_gauss(img, peaks, n)
        out[f"dtft{n}"] = measure_at(img, peaks, n)
    return out


def reference(fr, cfg, index, seed):
    C = cfg["crossed"]
    hi = max(C["tiles"])
    band = (fr["d111"] * (1 - C["band_halfwidth"]), fr["d111"] * (1 + C["band_halfwidth"]))
    image = fr["q"].astype(float)
    pk = find_peaks(image, hi, C["reference_step"], band, C["qmin_ref"], 1)
    refs = {n: [dict(p, y0=p["y0"] + (hi - n) // 2, x0=p["x0"] + (hi - n) // 2) for p in pk]
            for n in C["tiles"]}
    good = np.ones(len(pk), bool)
    for n in C["tiles"]:
        _, _, r = freq_grid(n)
        ring = (r > 1 / band[1]) & (r < 1 / band[0]) & half_plane(n)
        for j, p in enumerate(refs[n]):
            w = prep_tile(image[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n])
            bg = float(np.median(power(w)[ring]))
            q = float(dtft_power(w, p["ky"], p["kx"])[0, 0]) / bg if bg > 0 else 0
            p["quality_at_reference"] = q
            good[j] &= q >= C["qmin_ref"]
    full = measure(image, refs)
    good &= valid_frequency(*full.values())
    candidates = np.flatnonzero(good)
    rng = np.random.default_rng(seed + index)
    chosen = np.sort(rng.choice(candidates, min(len(candidates), C["max_peaks_per_image"]), replace=False))
    refs = {n: [pp[j] for j in chosen] for n, pp in refs.items()}
    full = {est: k[chosen] for est, k in full.items()}
    return refs, full, dict(image=index, mag=fr["mag"], seq=fr["seq"], n_candidates=len(pk),
                            n_common_reference=int(good.sum()), n_selected=len(chosen))


def process_image(img, refs, cfg):
    from jlmetro.restoration.linear import gauss
    from jlmetro.restoration.bm3d_vst import bm3d_poisson
    out = {}
    C = cfg["crossed"]
    for method in C["methods"]:
        if method == "P0":
            y = img
        elif method == "P1":
            y = gauss(img, C["p1_sigma"])
        elif method == "P4":
            y = bm3d_poisson(img, C["bm3d_profile"])
        else:
            raise ValueError(method)
        out[method] = measure(np.asarray(y, float), refs)
    return out


def summarize(res, full, frames, cfg):
    units = []
    for (p, rep, im), methods in sorted(res.items()):
        all_ok = valid_frequency(*[k for ests in methods.values() for k in ests.values()])
        for method, ests in methods.items():
            for est, k in ests.items():
                k0, kr = methods["P0"][est], full[im][est]
                for support in ("pairwise", "all_methods_estimators"):
                    ok = valid_frequency(k, k0, kr) if support == "pairwise" else all_ok
                    row = dict(p=p, rep=rep, image=im, mag_k=frames[im]["mag"] // 1000,
                               method=method, estimator=est, support=support, n_reference=len(k),
                               failure_fraction=float(1 - valid_frequency(k).mean()),
                               retained_fraction=float(ok.mean()))
                    row.update(paired_statistics(k, k0, kr, ok, cfg["min_peaks"]))
                    units.append(row)
    image_group = defaultdict(list)
    for r in units:
        image_group[tuple(r[k] for k in ("p", "image", "mag_k", "method", "estimator", "support"))].append(r)
    images = []
    for key, rr in image_group.items():
        row = dict(zip(("p", "image", "mag_k", "method", "estimator", "support"), key))
        for col in ("shift_pct", "failure_fraction", "retained_fraction"):
            row[col] = finite_mean([r[col] for r in rr])
        row["n_valid_repetitions"] = sum(np.isfinite(r["shift_pct"]) for r in rr)
        images.append(row)
    groups = defaultdict(list)
    for r in images:
        for group in (str(r["mag_k"]) + "k", "pooled"):
            groups[(r["p"], group, r["method"], r["estimator"], r["support"])].append(r)
    summaries = []
    for key, rr in groups.items():
        ci = interval([r["shift_pct"] for r in rr], cfg["confidence"])
        summaries.append(dict(p=key[0], group=key[1], method=key[2], estimator=key[3], support=key[4],
                              n_images=ci["n"], n_images_expected=len(rr), shift_mean_pct=ci["mean"],
                              ci95_lo_pct=ci["lo"], ci95_hi_pct=ci["hi"],
                              state=(tolerance_state(ci["lo"], ci["hi"], cfg["threshold_pct"])
                                     if ci["n"] == len(rr) else "insufficient"),
                              failure_fraction=finite_mean([r["failure_fraction"] for r in rr]),
                              retained_fraction=finite_mean([r["retained_fraction"] for r in rr])))
    contrast_images = defaultdict(dict)
    for r in images:
        if r["support"] == "all_methods_estimators":
            contrast_images[(r["p"], r["method"], r["image"], r["mag_k"])][r["estimator"]] = r["shift_pct"]
    contrasts = defaultdict(list)
    for (p, method, im, mk), v in contrast_images.items():
        d128 = v["gauss128"] - v["dtft128"]
        d256 = v["gauss256"] - v["dtft256"]
        cs = dict(gauss_minus_dtft_128=d128, gauss_minus_dtft_256=d256,
                  gauss_128_minus_256=v["gauss128"] - v["gauss256"],
                  dtft_128_minus_256=v["dtft128"] - v["dtft256"], interaction=d128 - d256)
        for group in (f"{mk}k", "pooled"):
            for name, value in cs.items():
                contrasts[(p, method, group, name)].append(value)
    contrast_rows = []
    for key, vv in contrasts.items():
        ci = interval(vv, cfg["confidence"])
        contrast_rows.append(dict(p=key[0], method=key[1], group=key[2], contrast=key[3],
                                  mean_pct=ci["mean"], ci95_lo=ci["lo"], ci95_hi=ci["hi"], n_images=ci["n"]))
    return units, images, summaries, contrast_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summarize-only", action="store_true", help="Reaggregate saved peaks without recomputing BM3D")
    args = ap.parse_args()
    started = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["crossed"]
    e4 = yaml.safe_load((P1 / C["e4_config"]).read_text())
    frames = load_frames(e4)
    if args.smoke:
        C.update(p=C["p"][:1], n_thin=1, max_peaks_per_image=4)
        cfg["min_peaks"] = 2
        cfg["workers"] = 1
    indices = list(range(1 if args.smoke else len(frames)))
    out = P1 / cfg["out"] / ("crossed_smoke" if args.smoke else "crossed")
    out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        full, res = {}, {}
        with np.load(out / "peaks.npz") as saved:
            for name in saved.files:
                bits = name.split("|")
                if bits[0] == "ref":
                    _, im, est = bits
                    full.setdefault(int(im), {})[est] = saved[name]
                else:
                    p, rep, im, method, est = bits
                    res.setdefault((float(p), int(rep), int(im)), {}).setdefault(method, {})[est] = saved[name]
        for name, rows in zip(("units", "images", "summary", "contrasts"), summarize(res, full, frames, cfg)):
            write_csv(out / f"{name}.csv", rows)
        write_meta(out, CFG_PATH, cfg["seed"], dict(operation="reaggregate existing crossed peaks",
                   runtime_s=round(time.time()-started, 2)), name="reanalysis_meta.json")
        return
    refs, full, inventory = {}, {}, []
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        futures = {pool.submit(reference, frames[i], cfg, i, cfg["seed"]): i for i in indices}
        for future in as_completed(futures):
            i = futures[future]
            refs[i], full[i], inv = future.result()
            inventory.append(inv)
    if any(r["n_selected"] < cfg["min_peaks"] for r in inventory):
        raise ValueError(f"Insufficient reference peaks: {inventory}")
    write_csv(out / "frames.csv", sorted(inventory, key=lambda r: r["image"]))
    (out / "reference_peaks.json").write_text(json.dumps(refs, indent=1))
    print("reference peaks:", [len(refs[i][256]) for i in indices], flush=True)
    raw, res = {}, {}
    for i in indices:
        for est, k in full[i].items():
            raw[f"ref|{i}|{est}"] = k
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        for p in C["p"]:
            a = list(e4["p"]).index(p)
            for rep in range(C["n_thin"]):
                rng = np.random.default_rng(e4["seed"] + 100 * a + rep)
                thinned = [rng.binomial(fr["q"], p).astype(np.float32) for fr in frames]
                futures = {pool.submit(process_image, thinned[i], refs[i], cfg): i for i in indices}
                for future in as_completed(futures):
                    i = futures[future]
                    res[(p, rep, i)] = future.result()
                    for method, ests in res[(p, rep, i)].items():
                        for est, k in ests.items():
                            raw[f"{p}|{rep}|{i}|{method}|{est}"] = k
                    print(f"p={p} repeat={rep} image={i} done; elapsed {time.time()-started:.0f}s", flush=True)
                np.savez_compressed(out / "peaks.npz", **raw)
    for name, rows in zip(("units", "images", "summary", "contrasts"), summarize(res, full, frames, cfg)):
        write_csv(out / f"{name}.csv", rows)
    write_meta(out, CFG_PATH, cfg["seed"], dict(runtime_s=round(time.time() - started, 2), smoke=args.smoke,
               design="2 estimators x 2 nested windows, same centres/reflections; 3 classical methods",
               selected_images=indices, inference="exploratory; successful-peak conditioning reported"))


if __name__ == "__main__":
    main()
