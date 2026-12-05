import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.constants import ROOT as REPO
ROOT = P1
from jlmetro.lattice import fit_aniso, measure_image, self_d111
from jlmetro.runmeta import write_meta
from jlmetro.sim.analytic import poisson, polycrystal_ctf

warnings.filterwarnings("ignore", category=RuntimeWarning)
CFG_PATH = ROOT / "configs" / "E2c.yaml"
CFG = yaml.safe_load(open(CFG_PATH))
E1 = yaml.safe_load(open(ROOT / "configs" / "E1_frozen.yaml"))
CAL = {int(k): v for k, v in json.load(open(ROOT / CFG["calibration"])).items()}


def job(a):
    mg, cs, df, i = a
    c = CAL[int(mg)]
    px, d0 = c["px_nm"], c["d111"]
    rng = np.random.default_rng([CFG["seed"], int(mg / 1e3), int(cs * 10), int(df) + 1000, i])
    L = (CFG["L_nm"][0] / px, CFG["L_nm"][1] / px)
    mean = polycrystal_ctf(2048, d0, px, rng, float(df), cs, n_grains=c["grains"], L_range=L, contrast=c["contrast"],
                           df_spread_nm=CFG["df_spread_nm"], **CFG["ctf"])
    img = poisson(mean, c["dose"], rng)
    d_band, ok, _ = self_d111(img, (E1["d_search_nm"][0] / px, E1["d_search_nm"][1] / px), **E1["self_d111"])
    if not (ok and abs(d_band / d0 - 1) < 0.05):
        d_band = d0
    kw = dict(n_fringes=E1["n_fringes"], band_halfwidth=E1["band_halfwidth"], tol_deg=E1["zone_tol_deg"])
    recs = [p for p in measure_image(img, d_band, n=E1["tile"], qmin=E1["qmin"], **kw)
            if p["band"] == "111" and np.isfinite(p["d_gauss"])]
    out = dict(mag_k=int(mg / 1e3), cs_mm=cs, df_nm=df, img=i, self_ok=bool(ok), n_full=len(recs))
    if len(recs) > 20:
        f = fit_aniso(np.zeros(len(recs), int), [p["phi"] for p in recs], [p["d_gauss"] for p in recs], E1["huber_c"])
        out["b_full_pct"] = 100 * (np.exp(f["a"][0]) / d0 - 1)
        hi = [p for p in recs if p["snr"] >= 300]
        if len(hi) > 10:
            out["b_full_q300_pct"] = 100 * (np.median([p["d_gauss"] for p in hi]) / d0 - 1)
        out["snr_median"] = float(np.median([p["snr"] for p in recs]))
    man = sorted([p for p in measure_image(img, d_band, n=E1["manual"]["tile"], qmin=E1["manual"]["qmin"], **kw)
                  if p["band"] == "111" and np.isfinite(p["d_real"])], key=lambda p: -p["snr"])[:E1["manual"]["top_k"]]
    if man:
        out["b_manual_pct"] = 100 * (np.median([p["d_real"] for p in man]) / d0 - 1)
        out["snr_top"] = float(np.median([p["snr"] for p in man]))
    return out


def main():
    out_dir = ROOT / "results" / "E2c"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(mg, cs, df, i) for mg in CFG["mags"] for cs in CFG["cs_mm"] for df in CFG["df_nm"] for i in range(CFG["n_img"])]
    t0 = time.time()
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        rows = list(ex.map(job, jobs, chunksize=1))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    agg = []
    for mg in CFG["mags"]:
        for cs in CFG["cs_mm"]:
            for df in CFG["df_nm"]:
                rr = [r for r in rows if r["mag_k"] == int(mg / 1e3) and r["cs_mm"] == cs and r["df_nm"] == df]
                g = lambda k: float(np.nanmean([r.get(k, np.nan) for r in rr]))
                agg.append(dict(mag_k=int(mg / 1e3), cs_mm=cs, df_nm=df, b_full_pct=g("b_full_pct"),
                                b_full_q300_pct=g("b_full_q300_pct"), b_manual_pct=g("b_manual_pct"),
                                manual_minus_full_pct=g("b_manual_pct") - g("b_full_pct"),
                                snr_median=g("snr_median"), snr_top=g("snr_top"), n_full=g("n_full"),
                                self_ok_frac=float(np.mean([r["self_ok"] for r in rr]))))
    with open(out_dir / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0]))
        w.writeheader()
        w.writerows(agg)
    write_meta(out_dir, CFG_PATH, CFG["seed"], dict(runtime_s=round(time.time() - t0)))
    plot(agg, out_dir)
    for mg in CFG["mags"]:
        for cs in CFG["cs_mm"]:
            a = [x for x in agg if x["mag_k"] == int(mg / 1e3) and x["cs_mm"] == cs]
            w = np.array([x["snr_median"] if np.isfinite(x["snr_median"]) else 0 for x in a])
            bf, bm = np.array([x["b_full_pct"] for x in a]), np.array([x["b_manual_pct"] for x in a])
            ok = np.isfinite(bf) & np.isfinite(bm)
            best = a[int(np.nanargmax(w))]
            print(f"{int(mg / 1e3)}k Cs={cs}: full {np.nanmin(bf):+.2f}..{np.nanmax(bf):+.2f}%, manual {np.nanmin(bm):+.2f}..{np.nanmax(bm):+.2f}%; "
                  f"uniform-Δf mean full {bf[ok].mean():+.3f}% manual {bm[ok].mean():+.3f}%; SNR-weighted full "
                  f"{np.average(bf[ok], weights=w[ok]):+.3f}% manual {np.average(bm[ok], weights=w[ok]):+.3f}%; "
                  f"at the clearest Δf={best['df_nm']}: full {best['b_full_pct']:+.3f}% manual {best['b_manual_pct']:+.3f}%")
    print(f"done in {time.time() - t0:.0f}s")


def plot(agg, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(CFG["mags"]), figsize=(5.2 * len(CFG["mags"]), 4), squeeze=False, sharey=True)
    for j, mg in enumerate(CFG["mags"]):
        a0 = ax[0][j]
        for k, cs in enumerate(CFG["cs_mm"]):
            a = [x for x in agg if x["mag_k"] == int(mg / 1e3) and x["cs_mm"] == cs]
            df = [x["df_nm"] for x in a]
            a0.plot(df, [x["b_full_pct"] for x in a], "-o", ms=3, color=f"C{k}", label=f"C_s={cs} mm full field")
            a0.plot(df, [x["b_manual_pct"] for x in a], "--s", ms=3, color=f"C{k}", alpha=0.7, label=f"C_s={cs} mm manual-style")
        a0.axhline(0, color="0.5", lw=0.8)
        a0.set_xlabel("defocus Δf (nm)")
        a0.set_title(f"{int(mg / 1e3)}k: CTF-induced bias of the Au{{111}} spacing", fontsize=9)
    ax[0][0].set_ylabel("Δd/d vs truth (%)")
    ax[0][0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_E2c.png", dpi=150)


if __name__ == "__main__":
    main()
