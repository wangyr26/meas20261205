import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.constants import ROOT as REPO
ROOT = P1
from jlmetro.io import all_meta, load, select
from jlmetro.lattice import fit_aniso, lattice_peaks, measure_image, self_d111
from jlmetro.runmeta import write_meta
from jlmetro.sim.analytic import poisson, polycrystal

SEED, GAIN = 20261107, 0.073
NS, QS, ESTS = (128, 256, 512), (30.0, 100.0, 300.0), ("dtft", "gauss", "real")
MAGS = (1e6, 800e3, 600e3, 500e3, 400e3)
CERT_MAGS = (800e3, 600e3, 500e3, 400e3)
L_NM, D_SEARCH_NM = (1.5, 2.3), (0.17, 0.30)
CAL_GRID = [(c, g) for c in (0.06, 0.10, 0.15) for g in (60, 120, 200)]
N_SIM = 6
OUT = ROOT / "results" / "E1_select"
FIELDS = ("img", "y0", "x0", "band", "zone", "snr", "phi", "d_dtft", "d_gauss", "d_real")


def sim_image(mag, d111, px_nm, dose, contrast, grains, seed):
    rng = np.random.default_rng(seed)
    L = (L_NM[0] / px_nm, L_NM[1] / px_nm)
    mean, _ = polycrystal(2048, d111, rng, n_grains=grains, L_range=L, contrast=contrast)
    return poisson(mean, dose, rng)


def job(a):
    img = load(a["path"]) if "path" in a else sim_image(**a["sim"])
    if a["kind"] == "cal":
        recs = lattice_peaks(img, a["d111"], n=256, step=128, qmin=30.0)
        r = [p for p in recs if p["band"] == "111"]
        return a["key"], dict(snr=float(np.median([p["snr"] for p in r])) if r else 0.0, per_tile=len(r) / 225)
    out = {}
    dt = dict(band="<U3", zone=bool)
    for n in NS:
        recs = measure_image(img, a["d111"], n=n, qmin=QS[0])
        out[n] = {f: np.array([p.get(f, a["i"]) for p in recs], dtype=dt.get(f, float)) for f in FIELDS}
    return a["key"], out


def run(jobs, workers=14):
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(job, jobs, chunksize=1))


def stack(parts):
    return {f: np.concatenate([p[f] for p in parts]) for f in FIELDS}


def metrics(meas, real, chosen, n_boot=100):
    rng = np.random.default_rng(SEED)
    rows = []
    for mg in MAGS:
        for n in NS:
            sim = stack([meas[("sim", mg, s)][n] for s in range(N_SIM)])
            rl = stack([meas[("real", i)][n] for i, r in real.items() if r["meta"]["mag"] == mg])
            for q in QS:
                for est in ESTS:
                    row = dict(mag_k=int(mg / 1e3), N=n, qmin=q, est=est)
                    s = (sim["band"] == "111") & (sim["snr"] >= q)
                    ds = sim[f"d_{est}"][s]
                    ok = np.isfinite(ds)
                    row["sim_n"] = int(s.sum())
                    row["sim_fail"] = float(1 - ok.mean()) if s.any() else 1.0
                    b = ds[ok] / chosen[mg]["d111"] - 1
                    row["sim_bias_med_pct"] = 100 * float(np.median(b)) if ok.any() else np.nan
                    row["sim_scatter_pct"] = 100 * float(1.4826 * np.median(np.abs(b - np.median(b)))) if ok.any() else np.nan
                    if ok.sum() > 20:
                        f = fit_aniso(sim["img"][s][ok], sim["phi"][s][ok], ds[ok])
                        row["sim_bias_iso_pct"] = 100 * float(np.mean(np.exp(f["a"])) / chosen[mg]["d111"] - 1)
                    r = (rl["band"] == "111") & (rl["snr"] >= q)
                    dr = rl[f"d_{est}"][r]
                    okr = np.isfinite(dr)
                    row["real_n"] = int(r.sum())
                    row["real_fail"] = float(1 - okr.mean()) if r.any() else 1.0
                    if okr.sum() > 20 and len(np.unique(rl["img"][r][okr])) == 3:
                        tid = (rl["y0"][r][okr] * 10000 + rl["x0"][r][okr]).astype(int)
                        f = fit_aniso(rl["img"][r][okr], rl["phi"][r][okr], dr[okr], tile_id=tid, n_boot=n_boot, rng=rng)
                        se = np.std([bb["a"] for bb in f["boot"]], axis=0, ddof=1)
                        row["real_se_img_pct"] = 100 * float(np.median(se))
                        row["real_eps_pct"], row["real_phi0"] = 100 * f["eps"], f["phi0"]
                        row["real_d_iso_px"] = float(np.mean(np.exp(f["a"])))
                    rows.append(row)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metas = select(all_meta(), "A26", set(MAGS))
    real = {}
    for i, m in enumerate(metas):
        img = load(m["path"])
        d, ok, npk = self_d111(img, (D_SEARCH_NM[0] / m["px_nm"], D_SEARCH_NM[1] / m["px_nm"]))
        real[i] = dict(meta=m, d111=d, ok=ok, neq=float(img.mean() / GAIN))
    for i, r in real.items():
        if not r["ok"]:
            same = [x["d111"] for x in real.values() if x["ok"] and x["meta"]["mag"] == r["meta"]["mag"]]
            r["d111"], r["fallback"] = float(np.median(same)), True
        m = r["meta"]
        print(f"A26 {int(m['mag'] / 1e3):5d}k seq{m['seq']}: self d111 {r['d111']:.3f} px = {r['d111'] * m['px_nm']:.4f} nm "
              f"(ring pair: {r['ok']}{', fallback to magnification median' if r.get('fallback') else ''}), "
              f"NEQ {r['neq']:.0f}/px", flush=True)
    per_mag = {}
    for mg in MAGS:
        rr = [r for r in real.values() if r["meta"]["mag"] == mg]
        per_mag[mg] = dict(d111=float(np.median([r["d111"] for r in rr])), px_nm=rr[0]["meta"]["px_nm"],
                           dose=float(np.mean([r["neq"] for r in rr])))
    cal_real = run([dict(kind="cal", key=("real", i), path=r["meta"]["path"], d111=r["d111"]) for i, r in real.items()])
    jobs = []
    for a, mg in enumerate(MAGS):
        pm = per_mag[mg]
        for b, (c, g) in enumerate(CAL_GRID):
            for s in range(2):
                jobs.append(dict(kind="cal", key=("sim", mg, c, g, s), d111=pm["d111"],
                                 sim=dict(mag=mg, d111=pm["d111"], px_nm=pm["px_nm"], dose=pm["dose"], contrast=c,
                                          grains=g, seed=SEED + 1000 * a + 10 * b + s)))
    cal_sim = run(jobs)
    chosen = {}
    for mg in MAGS:
        v = [cal_real[("real", i)] for i, r in real.items() if r["meta"]["mag"] == mg]
        tgt = dict(snr=float(np.median([x["snr"] for x in v])), per_tile=float(np.mean([x["per_tile"] for x in v])))
        best = None
        for c, g in CAL_GRID:
            w = [cal_sim[("sim", mg, c, g, s)] for s in range(2)]
            snr, pt = float(np.mean([x["snr"] for x in w])), float(np.mean([x["per_tile"] for x in w]))
            loss = np.log(max(snr, 1e-3) / tgt["snr"]) ** 2 + np.log(max(pt, 1e-3) / tgt["per_tile"]) ** 2
            if best is None or loss < best["loss"]:
                best = dict(contrast=c, grains=g, sim_snr=snr, sim_per_tile=pt, loss=float(loss))
        chosen[mg] = dict(best, real_snr=tgt["snr"], real_per_tile=tgt["per_tile"], **per_mag[mg])
        print(f"calibration {int(mg / 1e3):5d}k: A26 SNR {tgt['snr']:.0f}, peaks/tile {tgt['per_tile']:.2f} -> "
              f"contrast {best['contrast']}, grains {best['grains']} (sim SNR {best['sim_snr']:.0f}, "
              f"peaks/tile {best['sim_per_tile']:.2f})", flush=True)
    json.dump({str(int(k)): v for k, v in chosen.items()}, open(OUT / "calibration.json", "w"), indent=1)

    mjobs = [dict(kind="meas", key=("real", i), i=i, path=r["meta"]["path"], d111=r["d111"]) for i, r in real.items()]
    for a, mg in enumerate(MAGS):
        ch = chosen[mg]
        for s in range(N_SIM):
            mjobs.append(dict(kind="meas", key=("sim", mg, s), i=s, d111=ch["d111"],
                              sim=dict(mag=mg, d111=ch["d111"], px_nm=ch["px_nm"], dose=ch["dose"],
                                       contrast=ch["contrast"], grains=ch["grains"], seed=SEED + 500000 + 100 * a + s)))
    meas = run(mjobs)
    np.savez_compressed(OUT / "records.npz", **{f"{'_'.join(map(str, k))}__N{n}__{f}": v
                                                 for k, d in meas.items() for n, dd in d.items() for f, v in dd.items()})
    rows = metrics(meas, real, chosen)
    with open(OUT / "metrics.csv", "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    cand = []
    for n in NS:
        for q in QS:
            for est in ESTS:
                rr = [r for r in rows if r["N"] == n and r["qmin"] == q and r["est"] == est and r["mag_k"] * 1e3 in CERT_MAGS]
                adm = all(np.isfinite(r["sim_bias_med_pct"]) and abs(r["sim_bias_med_pct"]) <= 0.03 and r["sim_fail"] <= 0.2
                          and np.isfinite(r.get("real_se_img_pct", np.nan)) for r in rr)
                score = float(np.median([r.get("real_se_img_pct", np.nan) for r in rr]))
                cand.append(dict(N=n, qmin=q, est=est, admissible=bool(adm), score_se_pct=score,
                                 max_abs_sim_bias_pct=float(max(abs(r["sim_bias_med_pct"]) if np.isfinite(r["sim_bias_med_pct"]) else 99 for r in rr)),
                                 max_sim_fail=float(max(r["sim_fail"] for r in rr))))
    adm = sorted([c for c in cand if c["admissible"]], key=lambda c: c["score_se_pct"])
    sel = adm[0] if adm else None
    rule = (
        "At every magnification from 400k to 800k, require absolute simulated median spacing bias "
        "at most 0.03% and a refinement failure rate at most 20%. Among eligible candidates, "
        "minimize the median within-image bootstrap standard error on the 2026 raw frames."
    )
    json.dump(dict(rule=rule, selected=sel,
                   candidates=sorted(cand, key=lambda c: (not c["admissible"], c["score_se_pct"]))),
              open(OUT / "selection.json", "w"), indent=1)
    write_meta(OUT, None, SEED, dict(script="e1_select.py"))
    print("\ncandidates (admissible first, by score):")
    for c in sorted(cand, key=lambda c: (not c["admissible"], c["score_se_pct"])):
        print(f"  {c['est']:5s} N={c['N']:3d} Q>={c['qmin']:5.0f}  admissible={c['admissible']!s:5s} "
              f"SE_img={c['score_se_pct']:.4f}%  max|sim bias|={c['max_abs_sim_bias_pct']:.4f}%  max fail={c['max_sim_fail']:.2f}")
    print("\nSELECTED:", sel)


if __name__ == "__main__":
    main()
