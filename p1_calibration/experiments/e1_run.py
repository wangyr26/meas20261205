import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import gzip
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from certificate_input import certificate_statistics, private_readings
from jlmetro.constants import ROOT as REPO
ROOT = P1
from jlmetro.io import all_meta, load, select
from jlmetro.lattice import fit_aniso, measure_image, self_d111
from jlmetro.runmeta import write_meta

CFG_PATH = ROOT / "configs" / "E1_frozen.yaml"
CFG = yaml.safe_load(open(CFG_PATH))
FIELDS = ("y0", "x0", "band", "zone", "snr", "phi", "d_dtft", "d_gauss", "d_real")


def j_self(m):
    lo, hi = CFG["d_search_nm"]
    return self_d111(load(m["path"]), (lo / m["px_nm"], hi / m["px_nm"]), n=CFG["self_d111"]["n"],
                     qmin=CFG["self_d111"]["qmin"])


def j_meas(arg):
    m, d111 = arg
    img = load(m["path"])
    kw = dict(n_fringes=CFG["n_fringes"], band_halfwidth=CFG["band_halfwidth"], tol_deg=CFG["zone_tol_deg"])
    main = measure_image(img, d111, n=CFG["tile"], qmin=CFG["qmin"], **kw)
    man = measure_image(img, d111, n=CFG["manual"]["tile"], qmin=CFG["manual"]["qmin"], **kw)
    return [{f: p[f] for f in FIELDS} for p in main], [{f: p[f] for f in FIELDS} for p in man if p["band"] == "111"]


def circ_ci(phis, phi0):
    dev = (np.asarray(phis) - phi0 + 90.0) % 180.0 - 90.0
    return [float(phi0 + np.percentile(dev, 2.5)), float(phi0 + np.percentile(dev, 97.5))]


def _select(tiles_i, est, qmin, tertile):
    r = [p for p in tiles_i if p["band"] == "111" and p["snr"] >= qmin and np.isfinite(p[f"d_{est}"])]
    if tertile and r:
        cut = np.quantile([p["snr"] for p in r], 2 / 3)
        r = [p for p in r if p["snr"] >= cut]
    return r


def analyse(set_name, metas, tiles, d111s, est=None, qmin=None, tertile=False):
    est, qmin = est or CFG["estimator"], qmin or CFG["qmin"]
    rng = np.random.default_rng(CFG["seed"])
    per_img, per_mag = [], {}
    for mg in sorted({m["mag"] for m in metas}, reverse=True):
        ii = [i for i, m in enumerate(metas) if m["mag"] == mg]
        px = metas[ii[0]]["px_nm"]
        rec = [(i, p) for i in ii for p in _select(tiles[i], est, qmin, tertile)]
        img = np.array([i for i, _ in rec])
        phi = np.array([p["phi"] for _, p in rec])
        d = np.array([p[f"d_{est}"] * px for _, p in rec])
        tid = np.array([p["y0"] * 10000 + p["x0"] for _, p in rec])
        zone = np.array([p["zone"] for _, p in rec])
        yx = np.array([(p["y0"] + CFG["tile"] / 2, p["x0"] + CFG["tile"] / 2) for _, p in rec])
        f = fit_aniso(img, phi, d, CFG["huber_c"], tile_id=tid, n_boot=CFG["n_boot"], rng=rng)
        se_a = np.std([b["a"] for b in f["boot"]], axis=0, ddof=1)
        d_img = np.exp(f["a"])
        for k, i in enumerate(f["ids"]):
            m = metas[i]
            per_img.append(dict(group=m["group"], pos=m["pos"], seq=m["seq"], mag_k=int(mg / 1e3), frames=m["frames"],
                                exp_ms=m["exp_ms"], drift=m["drift"], double_deconv=m["double_deconv"],
                                d111_band_nm=d111s[i] * px, n_peaks=int((img == i).sum()),
                                n_zone=int(((img == i) & zone).sum()), d_iso_nm=float(d_img[k]),
                                se_tile_boot_nm=float(d_img[k] * se_a[k]),
                                d_raw_median_nm=float(np.median(d[img == i]))))
        s_img = float(np.std(d_img, ddof=1)) if len(d_img) > 1 else np.nan
        d_auto = float(np.mean(d_img))
        u_rep = s_img / np.sqrt(len(d_img))
        u_est = d_auto * CFG["sim_bias_halfwidth_pct"] / 100 / np.sqrt(3)
        eps_b = [b["eps"] for b in f["boot"]]
        r = dict(set=set_name, mag_k=int(mg / 1e3), n_img=len(d_img), n_peaks=len(d), d_auto_nm=d_auto,
                 s_img_nm=s_img, s_img_pct=100 * s_img / d_auto, u_rep_nm=u_rep, u_est_nm=u_est,
                 U_auto_meas_nm=2 * float(np.hypot(u_rep, u_est)),
                 eps_pct=100 * f["eps"], eps_ci95_pct=[100 * float(np.percentile(eps_b, q)) for q in (2.5, 97.5)],
                 phi0_deg=f["phi0"], phi0_ci95_deg=circ_ci([b["phi0"] for b in f["boot"]], f["phi0"]),
                 tile_scale_pct=100 * f["scale"],
                 d_raw_median_nm=float(np.median([x["d_raw_median_nm"] for x in per_img if x["mag_k"] == int(mg / 1e3)])))
        if zone.sum() > 30 and len(np.unique(img[zone])) == len(ii):
            fz = fit_aniso(img[zone], phi[zone], d[zone], CFG["huber_c"])
            r["d_auto_zone_nm"] = float(np.mean(np.exp(fz["a"])))
        res = np.log(d) - (f["a"][np.searchsorted(f["ids"], img)] + f["e1"] * np.cos(2 * np.radians(phi))
                           + f["e2"] * np.sin(2 * np.radians(phi)))
        w = np.abs(res) <= 3 * f["scale"]
        X = np.c_[np.ones(w.sum()), yx[w, 1] / 2048 - 0.5, yx[w, 0] / 2048 - 0.5]
        gx, gy = np.linalg.lstsq(X, res[w], rcond=None)[0][1:]
        r["fov_grad_x_pct"], r["fov_grad_y_pct"] = 100 * float(gx), 100 * float(gy)
        per_mag[mg] = dict(r, _img_ids=list(map(int, f["ids"])), _d_img=d_img.tolist(),
                           _phi=phi, _d=d, _img=img, _f=f)
    return per_img, per_mag


def manual_protocol(metas, tiles, mg, rng):
    M = CFG["manual"]
    ii = [i for i, m in enumerate(metas) if m["mag"] == mg]
    px = metas[ii[0]]["px_nm"]
    cand = {}
    for i in ii:
        r = sorted([p for p in tiles[i] if np.isfinite(p["d_real"])], key=lambda p: -p["snr"])
        cand[i] = np.array([p["d_real"] * px for p in r[:M["top_k"]]])
    ii = [i for i in ii if len(cand[i])]
    if len(ii) < 3:
        return None
    draws = np.array([np.mean([rng.choice(cand[i]) for i in rng.choice(ii, 3, replace=False)])
                      for _ in range(M["n_draws"])])
    best = np.array([np.mean([cand[i][0] for i in c]) for c in itertools.combinations(ii, 3)])
    return dict(manual_mean_nm=float(draws.mean()), manual_p2_5_nm=float(np.percentile(draws, 2.5)),
                manual_p97_5_nm=float(np.percentile(draws, 97.5)), manual_sd_nm=float(draws.std(ddof=1)),
                best_region_min_nm=float(best.min()), best_region_max_nm=float(best.max()), _draws=draws)


def compare_cert(metas, per_mag, manual, certificate):
    C = CFG["certificate"]
    rows = []
    for mg, r in per_mag.items():
        d_cert, s_cert = certificate[int(mg / 1000)]
        U_cert = 2 * s_cert / np.sqrt(3)
        row = dict(mag_k=int(mg / 1e3), d_auto_nm=r["d_auto_nm"], U_auto_meas_nm=r["U_auto_meas_nm"], d_cert_nm=d_cert,
                   U_cert_meas_nm=U_cert, diff_pct=100 * (r["d_auto_nm"] / d_cert - 1),
                   En_d=float((r["d_auto_nm"] - d_cert) / np.hypot(r["U_auto_meas_nm"], U_cert)),
                   K_auto=C["d_ref_nm"] / r["d_auto_nm"], K_cert=C["d_ref_nm"] / d_cert)
        d_img, ids = np.array(r["_d_img"]), r["_img_ids"]
        sub = np.array([np.mean(c) for c in itertools.combinations(d_img, 3)])
        row.update(sub3_min_nm=float(sub.min()), sub3_max_nm=float(sub.max()),
                   cert_below_all_images=bool(d_cert < d_img.min()))
        for g in ("A25", "A25b", "A26"):
            sel = [k for k, i in enumerate(ids) if metas[i]["group"] == g]
            if sel:
                row[f"d_{g}_nm"] = float(np.mean(d_img[sel]))
        keep = [k for k, i in enumerate(ids) if not metas[i]["double_deconv"]]
        if len(keep) < len(ids):
            row["d_auto_excl_double_deconv_nm"] = float(np.mean(d_img[keep]))
        if "d_auto_zone_nm" in r:
            row["diff_zone_pct"] = 100 * (r["d_auto_zone_nm"] / d_cert - 1)
        row["diff_raw_median_pct"] = 100 * (r["d_raw_median_nm"] / d_cert - 1)
        if manual.get(mg):
            mp = manual[mg]
            row.update(manual_p2_5_nm=mp["manual_p2_5_nm"], manual_p97_5_nm=mp["manual_p97_5_nm"],
                       cert_percentile_in_manual=float(100 * (mp["_draws"] < d_cert).mean()),
                       cert_in_best_region_range=bool(mp["best_region_min_nm"] <= d_cert <= mp["best_region_max_nm"]))
        rows.append(row)
    return rows


def plot(set_name, per_mag, variants, manual, cert_rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mags = sorted(per_mag, reverse=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for j, mg in enumerate(mags):
        r = per_mag[mg]
        ax[0].plot([j] * len(r["_d_img"]), r["_d_img"], "o", color="0.6", ms=4, label="per image" if j == 0 else None)
        ax[0].errorbar(j - 0.12, r["d_auto_nm"], yerr=r["U_auto_meas_nm"], fmt="s", color="C0", capsize=3,
                       label="automatic (frozen)" if j == 0 else None)
        if manual.get(mg):
            ax[0].vlines(j + 0.12, manual[mg]["manual_p2_5_nm"], manual[mg]["manual_p97_5_nm"], color="C2", lw=4,
                         alpha=0.6, label="manual-style 95 %" if j == 0 else None)
        v = variants.get(("gauss", 300.0, False), {}).get(mg)
        if v:
            ax[0].plot(j - 0.24, v["d_auto_nm"], "v", color="C4", label="Q≥300 only" if j == 0 else None)
        c = [x for x in cert_rows if x["mag_k"] == int(mg / 1e3)]
        if c:
            ax[0].errorbar(j + 0.24, c[0]["d_cert_nm"], yerr=c[0]["U_cert_meas_nm"], fmt="D", color="C3", capsize=3,
                           label="certificate" if j == 0 else None)
        f, phi, d, img = r["_f"], r["_phi"], r["_d"], r["_img"]
        rel = d / np.exp(f["a"][np.searchsorted(f["ids"], img)])
        edges = np.arange(0, 181, 15)
        cen = 0.5 * (edges[:-1] + edges[1:])
        med = [np.median(rel[(phi >= a) & (phi < b)]) if ((phi >= a) & (phi < b)).sum() > 5 else np.nan
               for a, b in zip(edges[:-1], edges[1:])]
        ax[1].plot(cen, 100 * (np.array(med) - 1), "o", color=f"C{j}", ms=4)
        t = np.linspace(0, 180, 181)
        ax[1].plot(t, 100 * (np.exp(f["e1"] * np.cos(2 * np.radians(t)) + f["e2"] * np.sin(2 * np.radians(t))) - 1),
                   color=f"C{j}", lw=1, label=f"{int(mg / 1e3)}k: ε={100 * f['eps']:.2f}%, φ₀={f['phi0']:.0f}°")
    ax[0].set_xticks(range(len(mags)), [f"{int(m / 1e3)}k" for m in mags])
    ax[0].set_ylabel("Au{111} spacing at nominal magnification (nm)")
    ax[0].set_title(f"{set_name}: frozen E1 protocol", fontsize=9)
    ax[0].legend(fontsize=7)
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_xlabel("fringe-normal angle φ (deg)")
    ax[1].set_ylabel("d / d_iso − 1 (%)  (binned median, fit)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"fig_{set_name}.png", dpi=150)


def write_csv(path, rows):
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (gzip.open(path, "wt", newline="") if str(path).endswith(".gz") else open(path, "w", newline="")) as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="A26 | cert (frozen file) or a set name in --sets")
    ap.add_argument("--sets", default=None, help="revision-2 set file, e.g. configs/E1_sets_v2.yaml")
    a = ap.parse_args()
    sets_path = None
    if a.sets:
        sets_path = ROOT / a.sets
        S = yaml.safe_load(open(sets_path))[a.set]
        allm = all_meta()
        metas = [m for b in S["blocks"] for m in select(allm, b["groups"], set(b["mags"]))]
        metas = sorted({m["seq"]: m for m in metas}.values(), key=lambda m: m["seq"])
        out = ROOT / "results" / f"E1_v2_{a.set}"
    else:
        if a.set not in CFG["sets"]:
            ap.error(f"unknown set {a.set}")
        S = CFG["sets"][a.set]
        metas = select(all_meta(), S["groups"], set(S["mags"]))
        out = ROOT / "results" / f"E1_{a.set}"
    certificate = None
    if a.sets or a.set == "cert":
        mags = sorted({int(m["mag"] / 1000) for m in metas})
        certificate = certificate_statistics(out / "cert_comparison.csv", mags, private_readings(a.set, mags))
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(CFG["workers"]) as ex:
        sd = list(ex.map(j_self, metas))
        d111s = []
        for i, (m, (d, ok, _)) in enumerate(zip(metas, sd)):
            if not ok:
                same = [x[0] for mm, x in zip(metas, sd) if x[1] and mm["mag"] == m["mag"] and mm["group"] == m["group"]]
                d = float(np.median(same))
            d111s.append(d)
        res = list(ex.map(j_meas, zip(metas, d111s)))
    tiles, man_tiles = [r[0] for r in res], [r[1] for r in res]
    per_img, per_mag = analyse(a.set, metas, tiles, d111s)
    for k, (m, (_, ok, npk)) in enumerate(zip(metas, sd)):
        for x in per_img:
            if x["seq"] == m["seq"] and x["group"] == m["group"]:
                x.update(self_d111_ok=ok, self_d111_npeaks=npk)
    variants = {}
    for est, q, tert in CFG["variants"]:
        variants[(est, float(q), bool(tert))] = analyse(a.set, metas, tiles, d111s, est, float(q), bool(tert))[1]
    rng = np.random.default_rng(CFG["seed"] + 1)
    manual = {mg: manual_protocol(metas, man_tiles, mg, rng) for mg in per_mag}
    cert_rows = compare_cert(metas, per_mag, manual, certificate) if certificate else []
    var_rows = []
    for (est, q, tert), pm in variants.items():
        for mg, r in pm.items():
            row = dict(est=est, qmin=q, top_tertile=tert, mag_k=int(mg / 1e3), n_peaks=r["n_peaks"], d_auto_nm=r["d_auto_nm"],
                       shift_vs_primary_pct=100 * (r["d_auto_nm"] / per_mag[mg]["d_auto_nm"] - 1),
                       eps_pct=r["eps_pct"], phi0_deg=r["phi0_deg"])
            c = [x for x in cert_rows if x["mag_k"] == int(mg / 1e3)]
            if c:
                row["diff_vs_cert_pct"] = 100 * (r["d_auto_nm"] / c[0]["d_cert_nm"] - 1)
            var_rows.append(row)
    write_csv(out / "per_image.csv", per_img)
    write_csv(out / "per_mag.csv", list(per_mag.values()))
    write_csv(out / "variants.csv", var_rows)
    write_csv(out / "manual.csv", [dict(mag_k=int(mg / 1e3), **{k: v for k, v in r.items() if not k.startswith("_")})
                                   for mg, r in manual.items() if r])
    if cert_rows:
        write_csv(out / "cert_comparison.csv", cert_rows)
    write_csv(out / "tiles.csv.gz", [dict(group=m["group"], seq=m["seq"], mag_k=int(m["mag"] / 1e3), **p)
                                     for m, t in zip(metas, tiles) for p in t])
    plot(a.set, per_mag, variants, manual, cert_rows, out)
    extra = dict(set=a.set, n_images=len(metas))
    if sets_path:
        import hashlib
        extra.update(sets_file=sets_path.name, sets_sha256=hashlib.sha256(sets_path.read_bytes()).hexdigest(),
                     archive_rows=[m["seq"] for m in metas])
    write_meta(out, CFG_PATH, CFG["seed"], extra)
    for r in per_mag.values():
        print(f"{r['mag_k']:5d}k n_img={r['n_img']} peaks={r['n_peaks']:5d}  d_auto={r['d_auto_nm']:.5f} nm  "
              f"s_img={r['s_img_pct']:.2f}%  U_meas={r['U_auto_meas_nm']:.5f}  ε={r['eps_pct']:.2f}% "
              f"[{r['eps_ci95_pct'][0]:.2f},{r['eps_ci95_pct'][1]:.2f}] φ0={r['phi0_deg']:.0f}°  "
              f"FOV grad x {r['fov_grad_x_pct']:+.2f}% y {r['fov_grad_y_pct']:+.2f}%")
    for r in var_rows:
        print(f"  variant {r['est']:5s} Q>={r['qmin']:5.0f} tertile={r['top_tertile']!s:5s} {r['mag_k']:5d}k: "
              f"{r['shift_vs_primary_pct']:+.3f}% vs primary" + (f", {r['diff_vs_cert_pct']:+.2f}% vs cert" if "diff_vs_cert_pct" in r else ""))
    for r in cert_rows:
        print(f"CERT {r['mag_k']:4d}k: auto {r['d_auto_nm']:.5f} ± {r['U_auto_meas_nm']:.5f}  cert {r['d_cert_nm']:.5f} ± "
              f"{r['U_cert_meas_nm']:.5f}  diff {r['diff_pct']:+.2f}%  E_n(d) {r['En_d']:+.2f}  "
              f"cert below every image: {r['cert_below_all_images']}  "
              f"cert percentile in manual-style draws: {r.get('cert_percentile_in_manual', float('nan')):.1f}")


if __name__ == "__main__":
    main()
