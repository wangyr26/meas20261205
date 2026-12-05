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
from jlmetro.runmeta import write_meta
from review_common import (finite_mean, interval, paired_statistics, tolerance_state,
                           valid_frequency, write_csv)
from review_crossed import measure

CFG_PATH = P1 / "configs/E_review_round2.yaml"
BASE = (0.073, "zero")
ESTS = ("gauss128", "dtft128", "gauss256", "dtft256")


def thinned_frames(gain, offsets, p, rep):
    from jlmetro.dose import to_quanta
    from jlmetro.io import all_meta, load, select
    e4 = yaml.safe_load((P1 / "configs/E4.yaml").read_text())
    metas = sorted(select(all_meta(), e4["group"], set(e4["mags"])), key=lambda m: (-m["mag"], m["seq"]))
    q = [to_quanta(load(m["path"]), gain, offsets.get(int(m["mag"]), 0.0)) for m in metas]
    rng = np.random.default_rng(e4["seed"] + 100 * list(e4["p"]).index(p) + rep)
    thinned = [rng.binomial(x, p).astype(np.float32) for x in q]
    return thinned, [float(x.mean()) for x in q], [float(t.mean()) for t in thinned]


def learned_job(job):
    gain, oname, offsets, p, rep, refs, cfg = job
    from jlmetro.restoration import n2v
    e4 = yaml.safe_load((P1 / "configs/E4.yaml").read_text())
    thinned, _, _ = thinned_frames(gain, offsets, p, rep)
    idx = sorted(refs)
    thinned = [thinned[i] for i in idx]
    T = cfg["train"]
    kw = dict(steps=T["steps"], batch=T["batch"], patch=T["patch"], lr=T["lr"], mask_frac=T["mask_frac"],
              channels=T["channels"], device=cfg["device"])
    out = {}
    for seed in cfg["seeds"]:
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
    return gain, oname, p, rep, out, None, None


def classical_image_job(job):
    gain, oname, offsets, p, rep, i, refs_i, cfg = job
    from jlmetro.restoration.bm3d_vst import bm3d_poisson
    from jlmetro.restoration.linear import gauss
    thinned, neq_full, neq = thinned_frames(gain, offsets, p, rep)
    x = thinned[i]
    out = {}
    for method, y in (("P0", x), ("P1", gauss(x, cfg["p1_sigma"])), ("P4", bm3d_poisson(x, cfg["bm3d_profile"]))):
        out[(i, method, -1)] = measure(np.asarray(y, float), refs_i)
    return gain, oname, p, rep, out, neq_full[i], neq[i]


def summarize(res, full, mags, cfg):
    units = []
    for (gain, oname, p, rep, im, seed), methods in res.items():
        for method, ests in methods.items():
            if method == "P0":
                continue
            for est in ESTS:
                k, k0, kr = ests[est], methods["P0"][est], full[im][est]
                ok = valid_frequency(k, k0, kr)
                row = dict(gain=gain, offset=oname, p=p, rep=rep, image=im, seed=seed, mag_k=mags[im] // 1000,
                           method=method, estimator=est, retained_fraction=float(ok.mean()))
                row.update(paired_statistics(k, k0, kr, ok, cfg["min_peaks"]))
                units.append(row)
    by_image = defaultdict(list)
    for r in units:
        by_image[(r["gain"], r["offset"], r["p"], r["method"], r["estimator"], r["image"])].append(r)
    images = []
    for key, rr in by_image.items():
        reps = sorted({r["rep"] for r in rr})
        images.append(dict(zip(("gain", "offset", "p", "method", "estimator", "image"), key),
                           shift_pct=finite_mean([finite_mean([r["shift_pct"] for r in rr if r["rep"] == q])
                                                  for q in reps]),
                           retained_fraction=finite_mean([r["retained_fraction"] for r in rr])))
    groups = defaultdict(list)
    for r in images:
        groups[(r["gain"], r["offset"], r["p"], r["method"], r["estimator"])].append(r)
    rows = []
    for key, rr in sorted(groups.items(), key=str):
        ci = interval([r["shift_pct"] for r in rr], cfg["confidence"])
        rows.append(dict(zip(("gain", "offset", "p", "method", "estimator"), key), group="pooled",
                         n_images=ci["n"], n_images_expected=len(rr), shift_mean_pct=ci["mean"],
                         ci95_lo_pct=ci["lo"], ci95_hi_pct=ci["hi"],
                         state=(tolerance_state(ci["lo"], ci["hi"], cfg["threshold_pct"])
                                if ci["n"] == len(rr) else "insufficient"),
                         retained_fraction=finite_mean([r["retained_fraction"] for r in rr])))
    base = {(r["p"], r["method"], r["estimator"]): r for r in rows if (r["gain"], r["offset"]) == BASE}
    for r in rows:
        b = base.get((r["p"], r["method"], r["estimator"]))
        r["baseline_shift_pct"] = b["shift_mean_pct"] if b else np.nan
        r["difference_from_baseline_pct"] = r["shift_mean_pct"] - r["baseline_shift_pct"]
        r["state_changed"] = bool(b) and r["state"] != b["state"]
    return images, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["classical", "learned", "summarize"], required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    started = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    G = cfg["gain_offset"]
    r1 = yaml.safe_load((P1 / "configs/E_review_round1.yaml").read_text())["crossed"]
    cfg.update(p1_sigma=r1["p1_sigma"], bm3d_profile=r1["bm3d_profile"])
    e3c = yaml.safe_load((P1 / G["source_config"]).read_text())
    cfg.update(train=e3c["train"], device=e3c["device"], seeds=cfg["crossed_learned"]["seeds"])
    e0 = json.loads((P1 / G["e0"]).read_text())
    bound = {int(k.replace("k", "")) * 1000: float(v["p0_01"]) for k, v in e0["offset_bound"].items()}
    refs = {int(k): {int(n): v for n, v in vv.items()} for k, vv in
            json.loads((P1 / cfg["crossed_learned"]["reference_peaks"]).read_text()).items()}
    classical = np.load(P1 / "results/E_review_round1/crossed/peaks.npz")
    full = {i: {est: classical[f"ref|{i}|{est}"] for est in ESTS} for i in refs}
    out = P1 / cfg["out"] / ("gain_offset_smoke" if args.smoke else "gain_offset")
    out.mkdir(parents=True, exist_ok=True)
    scenarios = [(g, o) for g in G["gains"] for o in ("zero", "darkest_bound")]
    ps, reps = G["p"], range(3)
    if args.smoke:
        scenarios, ps, reps, refs = [BASE, (0.064, "darkest_bound")], ps[-1:], range(1), {0: refs[0]}
        cfg["seeds"], cfg["train"]["steps"] = [0], e3c["smoke"]["steps"]
    offsets = {"zero": {}, "darkest_bound": bound}
    npz = out / f"peaks_{args.part}.npz"
    if args.part in ("classical", "learned"):
        raw, extra = {}, []
        if args.part == "classical":
            jobs = [(g, o, offsets[o], p, rep, i, refs[i], cfg) for g, o in scenarios for p in ps for rep in reps
                    for i in sorted(refs)]
            fn, workers = classical_image_job, args.workers
        else:
            jobs = [(g, o, offsets[o], p, rep, refs, cfg) for g, o in scenarios if (g, o) != BASE or args.smoke
                    for p in ps for rep in reps]
            fn, workers = learned_job, 3
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
            for n_done, fut in enumerate(as_completed([pool.submit(fn, j) for j in jobs]), 1):
                g, o, p, rep, measured, nf, nq = fut.result()
                for (i, method, seed), e in measured.items():
                    for est, k in e.items():
                        raw[f"{g}|{o}|{p}|{rep}|{i}|{method}|{seed}|{est}"] = k
                    if nf is not None:
                        extra.append(dict(gain=g, offset=o, p=p, rep=rep, image=i, neq_full=nf, neq_thinned=nq))
                if n_done % 12 == 0 or n_done == len(jobs):
                    np.savez_compressed(npz, **raw)
                    print(f"{args.part}: {n_done}/{len(jobs)} jobs; elapsed {time.time()-started:.0f}s", flush=True)
        if extra:
            write_csv(out / "doses.csv", extra)
        if args.part == "classical":
            bad = 0
            for name, k in raw.items():
                g, o, p, rep, i, method, seed, est = name.split("|")
                if (float(g), o) == BASE:
                    ref = classical[f"{p}|{rep}|{i}|{method}|{est}"]
                    bad += not (np.array_equal(np.isfinite(k), np.isfinite(ref)) and np.nanmax(abs(k - ref)) <= 1e-12)
            print(f"baseline reproduction mismatches: {bad}", flush=True)
            if bad:
                raise AssertionError("baseline scenario does not reproduce review_crossed")
        write_meta(out, CFG_PATH, cfg["seed"], dict(part=args.part, smoke=args.smoke,
                   runtime_s=round(time.time() - started, 2)), name=f"meta_{args.part}.json")
        return
    res = defaultdict(dict)
    with np.load(out / "peaks_classical.npz") as z:
        for name in z.files:
            g, o, p, rep, i, method, seed, est = name.split("|")
            res[(float(g), o, float(p), int(rep), int(i), -1)].setdefault(method, {})[est] = z[name]
    with np.load(out / "peaks_learned.npz") as z:
        for name in z.files:
            g, o, p, rep, i, method, seed, est = name.split("|")
            res[(float(g), o, float(p), int(rep), int(i), int(seed))].setdefault(method, {})[est] = z[name]
    with np.load(P1 / cfg["out"] / "crossed_learned/peaks.npz") as z:
        for name in z.files:
            bits = name.split("|")
            if bits[0] == "ref" or bits[3] == "P0":
                continue
            p, rep, i, method, seed, est = bits
            res[(*BASE, float(p), int(rep), int(i), int(seed))].setdefault(method, {})[est] = z[name]
    for key, methods in res.items():
        if key[-1] != -1:
            methods["P0"] = res[(*key[:-1], -1)]["P0"]
    e4 = yaml.safe_load((P1 / "configs/E4.yaml").read_text())
    from jlmetro.io import all_meta, select
    mags = [int(m["mag"]) for m in sorted(select(all_meta(), e4["group"], set(e4["mags"])),
                                          key=lambda m: (-m["mag"], m["seq"]))]
    images, rows = summarize(res, full, mags, cfg)
    write_csv(out / "images.csv", images)
    write_csv(out / "summary.csv", rows)
    write_meta(out, CFG_PATH, cfg["seed"], dict(part="summarize", runtime_s=round(time.time() - started, 2),
               offset_bound={str(k): v for k, v in bound.items()},
               note="offset scenarios are upper bounds from the 0.01th percentile; not estimates"),
               name="meta_summary.json")
    n_changed = sum(r["state_changed"] for r in rows)
    print(f"summary rows {len(rows)}; tolerance-state changes vs baseline: {n_changed}", flush=True)


if __name__ == "__main__":
    main()
