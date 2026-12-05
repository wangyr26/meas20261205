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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from jlmetro.constants import ROOT as REPO
ROOT = P1

warnings.filterwarnings("ignore", category=RuntimeWarning)
CFG_PATH = ROOT / "configs" / "E3c.yaml"
CLASSICAL = ["P0", "P1", "P2", "P3", "P4"]
ORDER = CLASSICAL + ["N2V-self", "N2N-self"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def psnr(x, ref):
    mse = float(np.mean((x - ref) ** 2))
    return 10 * np.log10((ref.max() - ref.min()) ** 2 / mse) if mse > 0 else np.inf


def ref_peaks(img, d111, cfg):
    from jlmetro.estimators import find_peaks
    hw = cfg["band_halfwidth"]
    band = (d111 * (1 - hw), d111 * (1 + hw))
    return {"n128": find_peaks(img, 128, 64, band, cfg["qmin_ref"], 3),
            "n256": find_peaks(img, 256, 128, band, cfg["qmin_ref"], 3)}


def measure_all(img, refs, cfg):
    from jlmetro.estimators import measure_at, measure_at_centroid, measure_at_gpa
    from jlmetro.lattice import measure_at_gauss
    out = {}
    for name, E in cfg["estimators"].items():
        pk = refs[E["peaks"]]
        if E["kind"] == "gauss":
            out[name] = measure_at_gauss(img, pk, E["tile"])
        elif E["kind"] == "dtft":
            out[name] = measure_at(img, pk, E["tile"])
        elif E["kind"] == "gpa":
            out[name] = measure_at_gpa(img, pk, E["tile"], E["sigma_rel"])
        elif E["kind"] == "centroid":
            out[name] = measure_at_centroid(img, pk, E["tile"], E["sigma_rel"])
    return out


def restore_classical(x, meth, d111, cfg):
    from jlmetro.restoration.linear import bragg_ring, gauss, wiener
    if meth == "P0":
        return x
    if meth == "P1":
        return gauss(x, cfg["p1_sigma"])
    if meth == "P2":
        return wiener(x, cfg["p2"]["sigma"], cfg["p2"]["alpha"])
    if meth == "P3":
        return bragg_ring(x, d111, cfg["p3"]["halfwidth"], cfg["p3"]["taper_frac"])
    if meth == "P4":
        from jlmetro.restoration.bm3d_vst import bm3d_poisson
        return bm3d_poisson(x, cfg["p4"]["profile"])
    raise ValueError(meth)


def w_ref(args):
    img, d111, cfg = args
    img = np.asarray(img, float)
    refs = ref_peaks(img, d111, cfg)
    return refs, measure_all(img, refs, cfg)


def w_classical(args):
    x, truth, d111, refs, cfg = args
    x = np.asarray(x, float)
    truth = None if truth is None else np.asarray(truth, float)
    out = {}
    for meth in cfg["methods"]["classical"]:
        y = restore_classical(x, meth, d111, cfg)
        out[meth] = (measure_all(y, refs, cfg), psnr(y, truth) if truth is not None else np.nan)
    return out


def w_learned(args):
    y, refs, cfg = args
    return measure_all(np.asarray(y, float), refs, cfg)


def train_kw(cfg):
    T = cfg["train"]
    return dict(steps=T["steps"], batch=T["batch"], patch=T["patch"], lr=T["lr"], mask_frac=T["mask_frac"],
                channels=T["channels"], device=cfg["device"])


def learned_versions(noisy, cfg, seed_base_n2v, seed_base_n2n, rng_seed_fn):
    from jlmetro.restoration import n2v
    tkw = train_kw(cfg)
    out = {}
    for seed in cfg["methods"]["seeds"]:
        m = n2v.train(noisy, seed=seed_base_n2v(seed), **tkw)
        out[("N2V-self", seed)] = [n2v.predict(m, x, cfg["device"]).astype(np.float32) for x in noisy]
        srng = np.random.default_rng(rng_seed_fn(seed))
        halves = [(h, x - h) for x in noisy for h in [srng.binomial(x.astype(np.int64), 0.5).astype(np.float64)]]
        m = n2v.train([h[0] for h in halves] + [h[1] for h in halves], [h[1] for h in halves] + [h[0] for h in halves],
                      seed=seed_base_n2n(seed), **tkw)
        out[("N2N-self", seed)] = [(n2v.predict(m, h0, cfg["device"]) + n2v.predict(m, h1, cfg["device"])).astype(np.float32)
                                   for h0, h1 in halves]
        del m
        n2v.torch.cuda.empty_cache()
    return out


def run_synthetic(cfg, pool):
    from jlmetro.sim.analytic import poisson, polycrystal
    S = cfg["synthetic"]
    cal = {int(k): v for k, v in json.load(open(ROOT / S["calibration"])).items()}
    res, kref, meta = {}, {}, {}
    for a, mg in enumerate(S["mags"]):
        c = cal[int(mg)]
        d0 = c["d111"]
        L = (S["L_nm"][0] / c["px_nm"], S["L_nm"][1] / c["px_nm"])
        rng = np.random.default_rng(S["seed"] + 1000 * a)
        clean = [polycrystal(S["size"], d0, rng, n_grains=c["grains"], L_range=L, contrast=c["contrast"])[0]
                 for _ in range(S["n_test"])]
        refs = list(pool.map(w_ref, [(im, d0, cfg) for im in clean]))
        mk = int(mg) // 1000
        log(f"{mk}k: d111 {d0:.2f} px; reference peaks N=128 / N=256 per image: "
            f"{np.mean([len(r[0]['n128']) for r in refs]):.0f} / {np.mean([len(r[0]['n256']) for r in refs]):.0f}")
        for b, dose in enumerate(S["doses"]):
            t0 = time.time()
            cell = (mk, dose)
            meta[cell] = dict(k_true=1.0 / d0, period_px=d0)
            nrng = np.random.default_rng(S["seed"] + 1000 * a + 10 * b + 1)
            noisy = [poisson(im, dose, nrng) for im in clean]
            truth = [dose * im for im in clean]
            for i in range(len(clean)):
                kref[(cell, i)] = refs[i][1]
            cfut = [pool.submit(w_classical, (x.astype(np.float32), t.astype(np.float32), d0, refs[i][0], cfg))
                    for i, (x, t) in enumerate(zip(noisy, truth))]
            lv = learned_versions(noisy, cfg, lambda s: 100 + s, lambda s: 200 + s,
                                  lambda s: S["seed"] + 7 + s)
            lfut = []
            for (meth, seed), imgs in lv.items():
                for i, y in enumerate(imgs):
                    lfut.append(((cell, meth, seed, i, 0), psnr(y, truth[i]), pool.submit(w_learned, (y, refs[i][0], cfg))))
            del lv
            for i, f in enumerate(cfut):
                for meth, (k, ps) in f.result().items():
                    res[(cell, meth, -1, i, 0)] = (k, ps)
            for key, ps, f in lfut:
                res[key] = (f.result(), ps)
            log(f"  {mk}k dose {dose}: {time.time() - t0:.0f}s")
    return res, kref, meta


def run_real(cfg, pool, smoke):
    from e4_dose_series import load_frames
    E4 = yaml.safe_load(open(ROOT / cfg["real"]["e4_config"]))
    p_all = list(E4["p"])
    if smoke:
        E4.update(mags=cfg["smoke"]["mags"])
    ps = cfg["smoke"]["p"] if smoke else p_all
    n_thin = cfg["smoke"]["n_thin"] if smoke else E4["n_thin"]
    frames = load_frames(E4)
    refs = list(pool.map(w_ref, [(fr["q"].astype(np.float32), fr["d111"], cfg) for fr in frames]))
    log("reference peaks per frame N=128: " + ", ".join(str(len(r[0]["n128"])) for r in refs))
    res, kref, meta = {}, {}, {}
    for p in ps:
        a = p_all.index(p)
        for i in range(len(frames)):
            kref[(p, i)] = refs[i][1]
        for rep in range(n_thin):
            t0 = time.time()
            rng = np.random.default_rng(E4["seed"] + 100 * a + rep)
            thinned = [rng.binomial(fr["q"], p).astype(np.float64) for fr in frames]
            truth = [p * fr["q"].astype(np.float64) for fr in frames]
            meta[(p, rep)] = [float(x.mean()) for x in thinned]
            cfut = [pool.submit(w_classical, (x.astype(np.float32), t.astype(np.float32), frames[i]["d111"], refs[i][0], cfg))
                    for i, (x, t) in enumerate(zip(thinned, truth))]
            lv = learned_versions(thinned, cfg, lambda s, r=rep: 100 + 1000 * r + s, lambda s, r=rep: 200 + 1000 * r + s,
                                  lambda s, r=rep: E4["seed"] + 7 + 1000 * r + s)
            lfut = []
            for (meth, seed), imgs in lv.items():
                for i, y in enumerate(imgs):
                    lfut.append(((p, meth, seed, i, rep), psnr(y, truth[i]), pool.submit(w_learned, (y, refs[i][0], cfg))))
            del lv
            for i, f in enumerate(cfut):
                for meth, (k, pv) in f.result().items():
                    res[(p, meth, -1, i, rep)] = (k, pv)
            for key, pv, f in lfut:
                res[key] = (f.result(), pv)
            log(f"  p={p} rep {rep}: {time.time() - t0:.0f}s")
    meta["frames"] = [dict(mag=fr["mag"], seq=fr["seq"], d111=fr["d111"]) for fr in frames]
    meta["n_thin"] = n_thin
    return res, kref, meta


def ci95(x):
    x = np.asarray([v for v in np.ravel(x) if np.isfinite(v)])
    if len(x) < 2:
        return (float(x.mean()) if len(x) else np.nan), np.nan, np.nan
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def unit_stats(res, kref_u, cell, meth, i, rep, est, seeds, k_true=None):
    vals = {q: [] for q in ("dP0", "dP0med", "btrue", "scat", "fail", "psnr_gain")}
    k0 = res[(cell, "P0", -1, i, rep)][0][est]
    ps0 = res[(cell, "P0", -1, i, rep)][1]
    kr = kref_u[est]
    for sd in seeds:
        k, ps = res[(cell, meth, sd, i, rep)]
        k = k[est]
        ok = np.isfinite(kr) & np.isfinite(k) & np.isfinite(k0)
        fin = np.isfinite(kr)
        vals["fail"].append(1 - np.isfinite(k[fin]).mean() if fin.any() else np.nan)
        vals["psnr_gain"].append(ps - ps0)
        if ok.sum() < 10:
            continue
        b, b0 = kr[ok] / k[ok] - 1, kr[ok] / k0[ok] - 1
        vals["dP0"].append(100 * np.mean(b - b0))
        vals["dP0med"].append(100 * np.median(b - b0))
        vals["scat"].append(100 * 1.4826 * np.median(np.abs(b - np.median(b))))
        if k_true is not None:
            vals["btrue"].append(100 * np.median(k_true / k[ok] - 1))
    return {q: (float(np.mean(v)) if len(v) else np.nan) for q, v in vals.items()}


def summarize(part, res, kref, meta, cfg):
    thr = cfg["criterion"]["threshold_pct"]
    rows = []
    seeds_of = lambda m: [-1] if m in CLASSICAL else cfg["methods"]["seeds"]
    methods = [m for m in ORDER if any(k[1] == m for k in res)]
    if part == "synthetic":
        cells = sorted({k[0] for k in res}, key=lambda c: (-c[0], c[1]))
        n_img = cfg["synthetic"]["n_test"]
        for cell in cells:
            for est in cfg["estimators"]:
                for meth in methods:
                    U = [unit_stats(res, kref[(cell, i)], cell, meth, i, 0, est, seeds_of(meth), meta[cell]["k_true"])
                         for i in range(n_img)]
                    m_, lo, hi = ci95([u["dP0"] for u in U])
                    rows.append(dict(part=part, mag_k=cell[0], group=f"{cell[0]}k", dose=cell[1], neq=cell[1],
                                     method=meth, estimator=est, n_units=len(U), dP0_mean=m_, dP0_ci_lo=lo,
                                     dP0_ci_hi=hi, **{q: float(np.nanmean([u[q] for u in U]))
                                                      for q in ("dP0med", "btrue", "scat", "fail", "psnr_gain")},
                                     biased=bool(np.isfinite(lo) and (lo > 0 or hi < 0) and abs(m_) >= thr)))
    else:
        fr = meta["frames"]
        groups = [(f"{m // 1000}k", [i for i, f in enumerate(fr) if f["mag"] == m])
                  for m in sorted({f["mag"] for f in fr}, reverse=True)] + [("pooled", list(range(len(fr))))]
        for p in sorted({k[0] for k in res}, reverse=True):
            for gname, idx in groups:
                neq = float(np.mean([meta[(p, r)][i] for i in idx for r in range(meta["n_thin"])]))
                for est in cfg["estimators"]:
                    for meth in methods:
                        U = {(i, r): unit_stats(res, kref[(p, i)], p, meth, i, r, est, seeds_of(meth))
                             for i in idx for r in range(meta["n_thin"])}
                        m_, lo, hi = ci95([u["dP0"] for u in U.values()])
                        _, lo_i, hi_i = ci95([np.nanmean([U[(i, r)]["dP0"] for r in range(meta["n_thin"])]) for i in idx])
                        rows.append(dict(part=part, mag_k=np.nan, group=gname, dose=p, neq=round(neq, 3), method=meth,
                                         estimator=est, n_units=len(U), dP0_mean=m_, dP0_ci_lo=lo, dP0_ci_hi=hi,
                                         dP0_ci_img_lo=lo_i, dP0_ci_img_hi=hi_i,
                                         **{q: float(np.nanmean([u[q] for u in U.values()]))
                                            for q in ("dP0med", "scat", "fail", "psnr_gain")},
                                         biased=bool(np.isfinite(lo) and (lo > 0 or hi < 0) and abs(m_) >= thr)))
    return rows


def decide(rows_s, rows_r, cfg):
    out = {}
    g = lambda rows, **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]
    if rows_s:
        c = g(rows_s, method="P2", estimator="gauss128")
        neg = [np.isfinite(r["dP0_ci_hi"]) and r["dP0_ci_hi"] < 0 for r in c]
        out["T1"] = dict(frac_negative=float(np.mean(neg)), n_cells=len(c), passed=bool(np.mean(neg) >= 0.75))
        c = [r for r in g(rows_s, method="P3", estimator="dtft256") if r["dose"] >= 30]
        mx = float(np.nanmax([abs(r["dP0_mean"]) for r in c])) if c else np.nan
        out["T2"] = dict(max_abs_dP0=mx, n_cells=len(c), passed=bool(c) and mx < 0.05)
        c = [r for r in rows_s if r["estimator"] == "gauss128" and r["method"] in ("P4", "N2V-self", "N2N-self")]
        x, y = [r["psnr_gain"] for r in c], [r["dP0_mean"] for r in c]
        rho, pv = stats.spearmanr(x, y) if len(c) > 2 else (np.nan, np.nan)
        within = {}
        for d in sorted({r["dose"] for r in c}):
            cc = [r for r in c if r["dose"] == d]
            within[str(d)] = float(stats.spearmanr([r["psnr_gain"] for r in cc], [r["dP0_mean"] for r in cc])[0]) \
                if len(cc) > 2 else np.nan
        out["T5"] = dict(rho=float(rho), p=float(pv), n_cells=len(c), passed=bool(rho > 0 and pv < 0.05),
                         within_dose_rho=within)
    if rows_r:
        c = g(rows_r, method="P4", estimator="gauss128", group="pooled")
        pos = [np.isfinite(r["dP0_ci_lo"]) and r["dP0_ci_lo"] > 0 for r in c]
        out["T3"] = dict(n_positive=int(sum(pos)), n_p=len(c), passed=bool(len(c) >= 4 and sum(pos) >= 3))
        cmp = {}
        for meth in ("N2V-self", "N2N-self"):
            for p in sorted({r["dose"] for r in rows_r if r["dose"] <= 0.01}):
                a = g(rows_r, method=meth, group="pooled", dose=p, estimator="cent15")
                b = g(rows_r, method=meth, group="pooled", dose=p, estimator="dtft256")
                if a and b:
                    cmp[f"{meth} p={p}"] = dict(cent15=a[0]["dP0_mean"], dtft256=b[0]["dP0_mean"],
                                                 larger=bool(abs(a[0]["dP0_mean"]) > abs(b[0]["dP0_mean"])))
        fr = float(np.mean([v["larger"] for v in cmp.values()])) if cmp else np.nan
        out["T4"] = dict(cells=cmp, frac_larger=fr, passed=bool(cmp) and fr >= 0.75)
    return out


def plot(rows_s, rows_r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ests = ["gauss128", "dtft256", "gpa08", "gpa15", "cent15"]
    meths = ["P1", "P2", "P3", "P4", "N2V-self", "N2N-self"]
    if rows_s:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
        for j, est in enumerate(["gauss128", "dtft256"]):
            for k, m in enumerate(meths):
                rr = [r for r in rows_s if r["estimator"] == est and r["method"] == m]
                ax[j].scatter([r["psnr_gain"] for r in rr], [r["dP0_mean"] for r in rr], s=12, label=m, color=f"C{k}")
            ax[j].axhspan(-0.2, 0.2, color="0.92", zorder=0)
            ax[j].axhline(0, color="0.5", lw=0.7)
            ax[j].set_xlabel("PSNR gain over unprocessed (dB)")
            ax[j].set_title(f"synthetic, {est}", fontsize=9)
        ax[0].set_ylabel("Δd/d vs unprocessed (%)")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "fig_psnr_vs_bias.png", dpi=150)
    for part, rows in (("synthetic", rows_s), ("real", rows_r)):
        if not rows:
            continue
        grp = "pooled" if part == "real" else "400k"
        fig, ax = plt.subplots(1, len(ests), figsize=(3.0 * len(ests), 3.4), sharey=True)
        for j, est in enumerate(ests):
            for k, m in enumerate(meths):
                rr = sorted([r for r in rows if r["estimator"] == est and r["method"] == m and r["group"] == grp],
                            key=lambda r: r["neq"])
                if rr:
                    ax[j].plot([r["neq"] for r in rr], [r["dP0_mean"] for r in rr], marker="o", ms=3, label=m, color=f"C{k}")
            ax[j].axhspan(-0.2, 0.2, color="0.92", zorder=0)
            ax[j].axhline(0, color="0.5", lw=0.7)
            ax[j].set_xscale("log")
            ax[j].set_title(f"{part} {grp}, {est}", fontsize=8)
            ax[j].set_xlabel("quanta per pixel")
        ax[0].set_ylabel("Δd/d vs unprocessed (%)")
        ax[0].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(out / f"fig_methods_{part}.png", dpi=150)


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["synthetic", "real"], required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CFG_PATH))
    if a.smoke:
        sm = cfg["smoke"]
        cfg["synthetic"].update(mags=sm["mags"], doses=sm["doses"], n_test=sm["n_test"], size=sm["size"])
        cfg["methods"]["seeds"] = sm["seeds"]
        cfg["train"]["steps"] = sm["steps"]
    name = {"synthetic": "E3c", "real": "E4c"}[a.part] + ("_smoke" if a.smoke else "")
    out = ROOT / "results" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(cfg["workers"], mp_context=mp.get_context("spawn")) as pool:
        if a.part == "synthetic":
            res, kref, meta = run_synthetic(cfg, pool)
        else:
            res, kref, meta = run_real(cfg, pool, a.smoke)
    rows = summarize(a.part, res, kref, meta, cfg)
    write_csv(out / "summary.csv", rows)
    dec = decide(rows if a.part == "synthetic" else [], rows if a.part == "real" else [], cfg)
    (out / "decision.json").write_text(json.dumps(dec, indent=1, default=float))
    raw = {}
    for key, (k, ps) in res.items():
        for est, v in k.items():
            raw["|".join(map(str, key)) + "|" + est] = v
    for key, k in kref.items():
        for est, v in k.items():
            raw["ref|" + "|".join(map(str, key)) + "|" + est] = v
    np.savez_compressed(out / "peaks.npz", **raw)
    from jlmetro.runmeta import write_meta
    write_meta(out, CFG_PATH, cfg["synthetic"]["seed"], dict(part=a.part, smoke=a.smoke, runtime_s=round(time.time() - t0)))
    plot(rows if a.part == "synthetic" else [], rows if a.part == "real" else [], out)
    for r in rows:
        if r["method"] != "P0" and r["group"] in ("pooled", "400k", "800k"):
            log(f"{r['group']:6s} {r['dose']:<6} {r['method']:8s} {r['estimator']:8s} dP0 {r['dP0_mean']:+.3f}% "
                f"[{r['dP0_ci_lo']:+.3f},{r['dP0_ci_hi']:+.3f}] psnr+{r['psnr_gain']:.1f} fail {r['fail']:.2f}"
                + (" *" if r["biased"] else ""))
    log("decision: " + json.dumps({k: v.get("passed") for k, v in dec.items()}))
    log(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
