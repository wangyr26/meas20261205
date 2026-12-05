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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e4_dose_series import load_frames
from jlmetro.runmeta import write_meta
from review_crossed import measure
from review_common import write_csv

CFG_PATH = P1 / "configs/E_review_round2.yaml"


def realisation(job):
    p, rep, refs, cfg = job
    from jlmetro.restoration import n2v
    C, T = cfg["crossed_learned"], cfg["train"]
    e4 = yaml.safe_load((P1 / C["e4_config"]).read_text())
    frames = load_frames(e4)
    rng = np.random.default_rng(e4["seed"] + 100 * list(e4["p"]).index(p) + rep)
    thinned = [rng.binomial(fr["q"], p).astype(np.float32) for fr in frames]
    idx = sorted(refs)
    thinned = [thinned[i] for i in idx]
    kw = dict(steps=T["steps"], batch=T["batch"], patch=T["patch"], lr=T["lr"], mask_frac=T["mask_frac"],
              channels=T["channels"], device=cfg["device"])
    out = {(idx[0], "P0", -1): measure(np.asarray(thinned[0], float), refs[idx[0]])}
    for seed in C["seeds"]:
        s = 1000 * rep + seed
        model = n2v.train(thinned, seed=100 + s, **kw)
        for i, x in zip(idx, thinned):
            out[(i, "N2V-self", seed)] = measure(np.asarray(n2v.predict(model, x, cfg["device"]), float), refs[i])
        del model
        n2v.torch.cuda.empty_cache()
        hrng = np.random.default_rng(e4["seed"] + 7 + s)
        halves = [(h, x - h) for x in thinned for h in [hrng.binomial(x.astype(np.int64), 0.5).astype(np.float64)]]
        model = n2v.train([h[0] for h in halves] + [h[1] for h in halves],
                          [h[1] for h in halves] + [h[0] for h in halves], seed=200 + s, **kw)
        for i, (h0, h1) in zip(idx, halves):
            y = n2v.predict(model, h0, cfg["device"]) + n2v.predict(model, h1, cfg["device"])
            out[(i, "N2N-self", seed)] = measure(np.asarray(y, float), refs[i])
        del model
        n2v.torch.cuda.empty_cache()
    return p, rep, out


def load_saved(path):
    full, res = {}, {}
    with np.load(path) as saved:
        for name in saved.files:
            bits = name.split("|")
            if bits[0] == "ref":
                full.setdefault(int(bits[1]), {})[bits[2]] = saved[name]
            else:
                p, rep, im, method, seed, est = bits
                res.setdefault((float(p), int(rep), int(im), int(seed)), {}).setdefault(method, {})[est] = saved[name]
    return full, res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--gpu-workers", type=int, default=3)
    parser.add_argument("--merge", action="store_true",
                        help="Per-method 2x2 on P1, BM3D (round 1 peaks) and N2V, N2N (this run), same aggregation")
    args = parser.parse_args()
    started = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["crossed_learned"]
    train_cfg = yaml.safe_load((P1 / C["train_config"]).read_text())
    cfg["train"], cfg["device"] = train_cfg["train"], train_cfg["device"]
    e4 = yaml.safe_load((P1 / C["e4_config"]).read_text())
    frames = load_frames(e4)
    refs = {int(k): {int(n): v for n, v in vv.items()}
            for k, vv in json.loads((P1 / C["reference_peaks"]).read_text()).items()}
    if args.smoke:
        C.update(p=C["p"][:1], n_thin=1, seeds=[0])
        cfg["train"]["steps"] = train_cfg["smoke"]["steps"]
        cfg["min_peaks"] = 2
        refs = {0: refs[0]}
    out = P1 / cfg["out"] / ("crossed_learned_smoke" if args.smoke else "crossed_learned")
    out.mkdir(parents=True, exist_ok=True)
    if args.merge:
        full, res = load_saved(out / "peaks.npz")
        with np.load(P1 / "results/E_review_round1/crossed/peaks.npz") as z:
            for name in z.files:
                bits = name.split("|")
                if bits[0] == "ref":
                    continue
                p, rep, im, method, est = bits
                cell = res.setdefault((float(p), int(rep), int(im), -1), {})
                cell.setdefault(method, {})[est] = z[name]
        merged = P1 / cfg["out"] / "crossed_all"
        for name, rows in zip(("units", "images", "summary", "contrasts"), summarize_learned(res, full, frames, cfg)):
            write_csv(merged / f"{name}.csv", rows)
        write_meta(merged, CFG_PATH, cfg["seed"], dict(operation="merge classical (round 1) and learned 2x2 peaks",
                   support="pairwise; all_estimators = valid for the method, P0 and reference under all four estimators",
                   runtime_s=round(time.time() - started, 2)))
        return
    if args.summarize_only:
        full, res = load_saved(out / "peaks.npz")
    else:
        classical = np.load(P1 / "results/E_review_round1/crossed/peaks.npz")
        ests = ("gauss128", "dtft128", "gauss256", "dtft256")
        full = {i: {est: classical[f"ref|{i}|{est}"] for est in ests} for i in refs}
        raw = {f"ref|{i}|{est}": k for i, e in full.items() for est, k in e.items()}
        res = {}
        jobs = [(p, rep, refs, cfg) for p in C["p"] for rep in range(C["n_thin"])]
        with ProcessPoolExecutor(args.gpu_workers, mp_context=mp.get_context("spawn")) as pool:
            for future in as_completed([pool.submit(realisation, job) for job in jobs]):
                p, rep, measured = future.result()
                (i0, _, _), check = next((k, v) for k, v in measured.items() if k[1] == "P0")
                for est in ests:
                    a, b = check[est], classical[f"{p}|{rep}|{i0}|P0|{est}"]
                    if not np.array_equal(np.isfinite(a), np.isfinite(b)) or np.nanmax(abs(a - b)) > 1e-12:
                        raise AssertionError(f"Thinning not reproduced: p={p} rep={rep} {est}")
                measured = {k: v for k, v in measured.items() if k[1] != "P0"}
                for (i, method, seed), e in measured.items():
                    p0 = {est: classical[f"{p}|{rep}|{i}|P0|{est}"] for est in ests}
                    cell = res.setdefault((p, rep, i, seed), {"P0": p0})
                    cell[method] = e
                    for est in ests:
                        raw[f"{p}|{rep}|{i}|P0|{seed}|{est}"] = p0[est]
                        raw[f"{p}|{rep}|{i}|{method}|{seed}|{est}"] = e[est]
                np.savez_compressed(out / "peaks.npz", **raw)
                print(f"p={p} repeat={rep} done; elapsed {time.time()-started:.0f}s", flush=True)
    for name, rows in zip(("units", "images", "summary", "contrasts"), summarize_learned(res, full, frames, cfg)):
        write_csv(out / f"{name}.csv", rows)
    write_meta(out, CFG_PATH, cfg["seed"], dict(runtime_s=round(time.time() - started, 2), smoke=args.smoke,
               operation="reaggregate saved peaks" if args.summarize_only else "train, restore and measure",
               design="same centres/reflections/thinning as classical 2x2; N2V and N2N retrained, seeds averaged",
               inference="exploratory; successful-peak conditioning reported"))


def summarize_learned(res, full, frames, cfg):
    from review_common import finite_mean, interval, paired_statistics, tolerance_state, valid_frequency
    units = []
    for (p, rep, im, seed), methods in sorted(res.items()):
        for method, ests in methods.items():
            if method == "P0":
                continue
            common = valid_frequency(*[a for est in ests for a in (ests[est], methods["P0"][est], full[im][est])])
            for est, k in ests.items():
                k0, kr = methods["P0"][est], full[im][est]
                for support in ("pairwise", "all_estimators"):
                    ok = valid_frequency(k, k0, kr) if support == "pairwise" else common
                    row = dict(p=p, rep=rep, seed=seed, image=im, mag_k=frames[im]["mag"] // 1000,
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
        reps = sorted({r["rep"] for r in rr})
        row = dict(zip(("p", "image", "mag_k", "method", "estimator", "support"), key))
        for col in ("shift_pct", "failure_fraction", "retained_fraction"):
            row[col] = finite_mean([finite_mean([r[col] for r in rr if r["rep"] == rep]) for rep in reps])
        row["n_valid_repetitions"] = sum(np.isfinite(finite_mean([r["shift_pct"] for r in rr if r["rep"] == rep]))
                                          for rep in reps)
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
        if r["support"] == "all_estimators":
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


if __name__ == "__main__":
    main()
