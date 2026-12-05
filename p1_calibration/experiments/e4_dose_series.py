import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import multiprocessing as mp
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.constants import ROOT as REPO
ROOT = P1

warnings.filterwarnings("ignore", category=RuntimeWarning)
CFG_PATH = ROOT / "configs" / "E4.yaml"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def w_ref(args):
    img, d111, cfg = args
    from jlmetro.estimators import find_peaks
    hw = cfg["estimator"]["band_halfwidth"]
    return {k: find_peaks(img, cfg["estimator"][k]["tile"], cfg["estimator"][k]["tile"] // 2,
                          (d111 * (1 - hw), d111 * (1 + hw)), cfg["estimator"][k]["qmin_ref"], 3)
            for k in ("primary", "secondary")}


def w_meas(args):
    img, d111, refs, cfg = args
    from jlmetro.estimators import measure_at
    from jlmetro.lattice import fit_aniso, measure_at_gauss, measure_image
    E = cfg["estimator"]
    k1 = measure_at_gauss(img, refs["primary"], E["primary"]["tile"])
    k2 = measure_at(img, refs["secondary"], E["secondary"]["tile"])
    recs = [p for p in measure_image(img, d111, n=E["primary"]["tile"], qmin=E["primary"]["qmin_ref"],
                                     band_halfwidth=E["band_halfwidth"]) if p["band"] == "111" and np.isfinite(p["d_gauss"])]
    d_full = np.nan
    if len(recs) > 20:
        f = fit_aniso(np.zeros(len(recs), int), [p["phi"] for p in recs], [p["d_gauss"] for p in recs])
        d_full = float(np.exp(f["a"][0]))
    return dict(k_primary=k1, k_secondary=k2, d_full=d_full, n_full=len(recs))


def ci95(x):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


METHODS = ["P0", "P1", "N2V-self", "N2N-self"]


def load_frames(cfg):
    from jlmetro.dose import to_quanta
    from jlmetro.io import all_meta, load, select
    d111_nm = {}
    with open(ROOT / "results" / "E1_A26" / "per_image.csv") as f:
        for r in csv.DictReader(f):
            d111_nm[(r["group"], int(r["seq"]))] = float(r["d111_band_nm"])
    metas = select(all_meta(), cfg["group"], set(cfg["mags"]))
    frames = []
    for m in sorted(metas, key=lambda m: (-m["mag"], m["seq"])):
        q = to_quanta(load(m["path"]), cfg["gain"], 0.0)
        frames.append(dict(mag=int(m["mag"]), seq=int(m["seq"]), q=q,
                           d111=d111_nm[(m["group"], int(m["seq"]))] / m["px_nm"], neq=float(q.mean())))
    return frames


def restore(thinned, cfg, rep):
    from jlmetro.restoration import n2v
    from jlmetro.restoration.linear import gauss
    T = cfg["train"]
    tkw = dict(steps=T["steps"], batch=T["batch"], patch=T["patch"], lr=T["lr"], mask_frac=T["mask_frac"],
               channels=T["channels"], device=cfg["device"])
    out = {("P0", -1): thinned, ("P1", -1): [gauss(x, cfg["p1_sigma"]) for x in thinned]}
    for seed in cfg["methods"]["seeds"]:
        s = 1000 * rep + seed
        m = n2v.train(thinned, seed=100 + s, **tkw)
        out[("N2V-self", seed)] = [n2v.predict(m, x, cfg["device"]).astype(np.float32) for x in thinned]
        srng = np.random.default_rng(cfg["seed"] + 7 + s)
        halves = [(h, x - h) for x in thinned for h in [srng.binomial(x.astype(np.int64), 0.5).astype(np.float64)]]
        m = n2v.train([h[0] for h in halves] + [h[1] for h in halves], [h[1] for h in halves] + [h[0] for h in halves],
                      seed=200 + s, **tkw)
        out[("N2N-self", seed)] = [(n2v.predict(m, h0, cfg["device"]) + n2v.predict(m, h1, cfg["device"])).astype(np.float32)
                                   for h0, h1 in halves]
        del m
        n2v.torch.cuda.empty_cache()
    return out


def run(cfg):
    frames = load_frames(cfg)
    for fr in frames:
        log(f"  {fr['mag'] // 1000}k seq{fr['seq']}: d111 {fr['d111']:.2f} px, full dose {fr['neq']:.0f} quanta/px")
    pool = ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn"))
    refs = list(pool.map(w_ref, [(fr["q"].astype(np.float64), fr["d111"], cfg) for fr in frames]))
    full = list(pool.map(w_meas, [(fr["q"].astype(np.float64), fr["d111"], r, cfg) for fr, r in zip(frames, refs)]))
    log("reference peaks per frame (primary): " + ", ".join(str(len(r["primary"])) for r in refs))
    res, neq = {}, {}
    pending = []
    for a, p in enumerate(cfg["p"]):
        t0 = time.time()
        for rep in range(cfg["n_thin"]):
            rng = np.random.default_rng(cfg["seed"] + 100 * a + rep)
            thinned = [rng.binomial(fr["q"], p).astype(np.float64) for fr in frames]
            neq[(p, rep)] = [float(x.mean()) for x in thinned]
            versions = restore(thinned, cfg, rep)
            futs = [((p, rep, meth, sd, i), pool.submit(w_meas, (im.astype(np.float64), frames[i]["d111"], refs[i], cfg)))
                    for (meth, sd), imgs in versions.items() for i, im in enumerate(imgs)]
            del versions, thinned
            for key, f in pending:
                res[key] = f.result()
            pending = futs
        log(f"  p={p}: restored {cfg['n_thin']} realisations in {time.time() - t0:.0f}s")
    for key, f in pending:
        res[key] = f.result()
    pool.shutdown()
    return frames, full, res, neq


def summarize(frames, full, res, neq, cfg):
    thr = cfg["criterion"]["threshold_pct"]
    seeds = cfg["methods"]["seeds"]
    groups = [(f"{m // 1000}k", [i for i, fr in enumerate(frames) if fr["mag"] == m])
              for m in sorted({fr["mag"] for fr in frames}, reverse=True)] + [("pooled", list(range(len(frames))))]
    rows, raw = [], {}
    for p in cfg["p"]:
        for est in ("primary", "secondary"):
            for gname, idx in groups:
                for meth in METHODS:
                    sds = [-1] if meth in ("P0", "P1") else seeds
                    U = {q: np.full((len(idx), cfg["n_thin"], len(sds)), np.nan)
                         for q in ("dP0", "dP0med", "bfull", "scat", "fail", "chain")}
                    n_ok = 0
                    for a, i in enumerate(idx):
                        kr = full[i][f"k_{est}"]
                        for rep in range(cfg["n_thin"]):
                            k0 = res[(p, rep, "P0", -1, i)][f"k_{est}"]
                            for c, sd in enumerate(sds):
                                r = res[(p, rep, meth, sd, i)]
                                k = r[f"k_{est}"]
                                ok = np.isfinite(kr) & np.isfinite(k) & np.isfinite(k0)
                                fin = np.isfinite(kr)
                                U["fail"][a, rep, c] = 1 - np.isfinite(k[fin]).mean() if fin.any() else np.nan
                                if est == "primary" and np.isfinite(r["d_full"]) and np.isfinite(full[i]["d_full"]):
                                    U["chain"][a, rep, c] = 100 * (r["d_full"] / full[i]["d_full"] - 1)
                                if ok.sum() < 10:
                                    continue
                                b, b0 = kr[ok] / k[ok] - 1, kr[ok] / k0[ok] - 1
                                U["dP0"][a, rep, c] = 100 * np.mean(b - b0)
                                U["dP0med"][a, rep, c] = 100 * np.median(b - b0)
                                U["bfull"][a, rep, c] = 100 * np.median(b)
                                U["scat"][a, rep, c] = 100 * 1.4826 * np.median(np.abs(b - np.median(b)))
                                n_ok += int(ok.sum())
                                if gname != "pooled":
                                    raw[f"p{p}_{est}_{meth}_s{sd}_r{rep}_i{i}"] = k
                    unit = np.nanmean(U["dP0"], axis=2)
                    m_, lo, hi = ci95(unit.ravel())
                    _, lo_i, hi_i = ci95(np.nanmean(unit, axis=1))
                    sd_seed = (float(np.nanmean(np.nanstd(U["dP0"], axis=2, ddof=1))) if len(sds) > 1 else np.nan)
                    neq_g = float(np.mean([neq[(p, rep)][i] for i in idx for rep in range(cfg["n_thin"])]))
                    rows.append(dict(
                        p=p, group=gname, neq=round(neq_g, 3), method=meth, estimator=est,
                        n_units=int(np.isfinite(unit).sum()), n_peaks=n_ok,
                        dP0_mean=m_, dP0_ci_lo=lo, dP0_ci_hi=hi, dP0_ci_img_lo=lo_i, dP0_ci_img_hi=hi_i,
                        dP0_median=float(np.nanmean(U["dP0med"])),
                        seed_sd=sd_seed, b_full_median=float(np.nanmean(U["bfull"])),
                        scatter=float(np.nanmean(U["scat"])), fail_rate=float(np.nanmean(U["fail"])),
                        full_chain_vs_fulldose=float(np.nanmean(U["chain"])) if est == "primary" else np.nan,
                        biased=bool(np.isfinite(lo) and (lo > 0 or hi < 0) and abs(m_) >= thr)))
    return rows, raw


def working_range(rows, cfg):
    out = []
    ps = sorted(cfg["p"], reverse=True)
    for g in dict.fromkeys(r["group"] for r in rows):
        for meth in METHODS[1:]:
            ok_p = None
            for p in ps:
                r = [x for x in rows if x["group"] == g and x["method"] == meth and x["p"] == p
                     and x["estimator"] == "primary"][0]
                if r["biased"]:
                    break
                ok_p = (p, r["neq"])
            out.append(dict(group=g, method=meth, lowest_safe_p=ok_p[0] if ok_p else np.nan,
                            neq_at_lowest_safe_p=ok_p[1] if ok_p else np.nan))
    return out


def plot(rows, cfg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(r["group"] for r in rows))
    fig, ax = plt.subplots(2, len(groups), figsize=(3.2 * len(groups), 6.2), squeeze=False, sharey="row")
    thr = cfg["criterion"]["threshold_pct"]
    for j, g in enumerate(groups):
        for i, est in enumerate(("primary", "secondary")):
            a = ax[i][j]
            for k, meth in enumerate(METHODS[1:]):
                rr = sorted([r for r in rows if r["group"] == g and r["method"] == meth and r["estimator"] == est],
                            key=lambda r: r["neq"])
                x = np.array([r["neq"] for r in rr]) * (1 + 0.06 * (k - 1))
                y = np.array([r["dP0_mean"] for r in rr])
                e = np.array([[yy - r["dP0_ci_lo"], r["dP0_ci_hi"] - yy] for yy, r in zip(y, rr)]).T
                a.errorbar(x, y, yerr=np.nan_to_num(e), marker="o", ms=3, capsize=2, label=meth, color=f"C{k + 1}")
            a.axhspan(-thr, thr, color="0.92", zorder=0)
            a.axhline(0, color="0.5", lw=0.8)
            a.set_xscale("log")
            a.set_title(f"{g}, {'gauss N=128' if est == 'primary' else 'DTFT N=256'}", fontsize=8)
            if j == 0:
                a.set_ylabel("Δd/d vs thinned, unprocessed (%)")
            if i == 1:
                a.set_xlabel("equivalent quanta per pixel")
    ax[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_E4.png", dpi=150)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CFG_PATH))
    if a.smoke:
        sm = cfg["smoke"]
        cfg.update(mags=sm["mags"], p=sm["p"], n_thin=sm["n_thin"])
        cfg["methods"]["seeds"] = sm["seeds"]
        cfg["train"]["steps"] = sm["steps"]
    out = ROOT / "results" / ("E4_smoke" if a.smoke else "E4")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    frames, full, res, neq = run(cfg)
    rows, raw = summarize(frames, full, res, neq, cfg)
    wr = working_range(rows, cfg)
    for name, rr in (("summary.csv", rows), ("working_range.csv", wr)):
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rr for k in r)))
            w.writeheader()
            w.writerows(rr)
    with open(out / "frames.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mag", "seq", "d111_px", "neq_full", "n_ref_primary", "n_ref_secondary",
                                          "d_full_px"])
        w.writeheader()
        for fr, fu in zip(frames, full):
            w.writerow(dict(mag=fr["mag"], seq=fr["seq"], d111_px=fr["d111"], neq_full=fr["neq"],
                            n_ref_primary=int(np.isfinite(fu["k_primary"]).sum()),
                            n_ref_secondary=int(np.isfinite(fu["k_secondary"]).sum()), d_full_px=fu["d_full"]))
    for i, fu in enumerate(full):
        for est in ("primary", "secondary"):
            raw[f"full_{est}_i{i}"] = fu[f"k_{est}"]
    np.savez_compressed(out / "peaks.npz", **raw)
    from jlmetro.runmeta import write_meta
    write_meta(out, CFG_PATH, cfg["seed"], dict(smoke=a.smoke, runtime_s=round(time.time() - t0)))
    plot(rows, cfg, out)
    for r in rows:
        if r["estimator"] == "primary" and r["method"] != "P0":
            log(f"p={r['p']} {r['group']} ({r['neq']:.1f}/px) {r['method']}: {r['dP0_mean']:+.3f}% "
                f"[{r['dP0_ci_lo']:+.3f},{r['dP0_ci_hi']:+.3f}] fail {r['fail_rate']:.2f}" + (" *" if r["biased"] else ""))
    log(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
