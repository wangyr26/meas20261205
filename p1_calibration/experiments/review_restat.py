import ast
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.runmeta import write_meta
from review_common import (finite_mean, interval, paired_statistics, read_csv,
                           tolerance_state, valid_frequency, write_csv)

CFG_PATH = P1 / "configs/E_review_round1.yaml"


def load_cache(path, part):
    refs, res = {}, {}
    with np.load(path) as z:
        for name in z.files:
            bits = name.split("|")
            if bits[0] == "ref":
                _, cell, image, est = bits
                cell = ast.literal_eval(cell) if part == "synthetic" else float(cell)
                refs[(cell, int(image), est)] = z[name]
            else:
                cell, method, seed, image, rep, est = bits
                cell = ast.literal_eval(cell) if part == "synthetic" else float(cell)
                res[(cell, method, int(seed), int(image), int(rep), est)] = z[name]
    return refs, res


def aggregate(units, originals, frames, confidence, threshold):
    image_groups = defaultdict(list)
    for r in units:
        key = tuple(r[k] for k in ("part", "cell", "method", "estimator", "support", "image"))
        image_groups[key].append(r)
    images = []
    fields = ("shift_pct", "legacy_shift_pct", "median_shift_pct", "failure_fraction", "retained_fraction",
              "cross_peak_reference_scatter_pct", "true_bias_pct", "true_rmse_pct", "p0_true_bias_pct",
              "p0_true_rmse_pct", "true_mse_change_pct2")
    for key, rr in image_groups.items():
        part, cell, method, est, support, im = key
        reps = sorted({r["rep"] for r in rr})
        mags = cell[0] if part == "synthetic" else int(frames[im]["mag"]) // 1000
        row = dict(part=part, cell=cell, mag_k=mags, method=method, estimator=est, support=support, image=im)
        row["position"] = frames[im].get("pos", im) if part == "real" else im
        row["n_seed_realisation_units"] = len(rr)
        row["n_valid_units"] = sum(np.isfinite(r["shift_pct"]) for r in rr)
        for field in fields:
            row[field] = finite_mean([finite_mean([r.get(field, np.nan) for r in rr if r["rep"] == rep])
                                      for rep in reps])
        images.append(row)
    groups = defaultdict(list)
    for r in images:
        p = r["cell"][1] if r["part"] == "synthetic" else r["cell"]
        names = [f"{r['mag_k']}k"] + (["pooled"] if r["part"] == "real" else [])
        for group in names:
            key = (r["part"], p, group, r["method"], r["estimator"], r["support"])
            groups[key].append(r)
    summaries = []
    original_map = {(r["part"], float(r["dose"]), r["group"], r["method"], r["estimator"]): r for r in originals}
    for key, rr in groups.items():
        part, dose, group, method, est, support = key
        ci = interval([r["shift_pct"] for r in rr], confidence)
        old = original_map[(part, dose, group, method, est)]
        row = dict(part=part, dose=dose, neq=float(old["neq"]), group=group, method=method, estimator=est,
                   support=support, n_images=ci["n"], n_images_expected=len(rr), shift_mean_pct=ci["mean"],
                   ci95_lo_pct=ci["lo"], ci95_hi_pct=ci["hi"],
                   state=tolerance_state(ci["lo"], ci["hi"], threshold),
                   nonzero=bool(ci["lo"] > 0 or ci["hi"] < 0),
                   old_rule_image_ci=bool(abs(ci["mean"]) >= threshold and (ci["lo"] > 0 or ci["hi"] < 0)),
                   legacy_mean_pct=finite_mean([r["legacy_shift_pct"] for r in rr]),
                   original_mean_pct=float(old["dP0_mean"]), original_flag=old["biased"])
        flat_old, flat_new = [], []
        for r in rr:
            source_units = image_groups[(part, r["cell"], method, est, support, r["image"])]
            for rep in sorted({u["rep"] for u in source_units}):
                uu = [u for u in source_units if u["rep"] == rep]
                flat_old.append(finite_mean([u["legacy_shift_pct"] for u in uu]))
                flat_new.append(finite_mean([u["shift_pct"] for u in uu]))
        row.update(legacy_flat_mean_pct=finite_mean(flat_old), shift_flat_mean_pct=finite_mean(flat_new))
        for field in fields[2:]:
            row[field] = finite_mean([r[field] for r in rr])
        if part == "synthetic":
            mse_ci = interval([r["true_mse_change_pct2"] for r in rr], confidence)
            row.update(mse_change_ci_lo=mse_ci["lo"], mse_change_ci_hi=mse_ci["hi"])
        else:
            positions = sorted({r["position"] for r in rr})
            pc = interval([finite_mean([r["shift_pct"] for r in rr if r["position"] == p])
                           for p in positions], confidence)
            row.update(position_mean_pct=pc["mean"], position_ci95_lo_pct=pc["lo"],
                       position_ci95_hi_pct=pc["hi"], n_positions=pc["n"],
                       position_state=tolerance_state(pc["lo"], pc["hi"], threshold))
        if ci["n"] < len(rr):
            row["state"] = "insufficient"
        summaries.append(row)
    return images, summaries


def repeatability(refs, res, frames, confidence, min_peaks):
    units = []
    keys = sorted({(cell, method, seed, im, est) for cell, method, seed, im, _, est in res}, key=str)
    for cell, method, seed, im, est in keys:
        reps = sorted({r for c, m, s, i, r, e in res if (c, m, s, i, e) == (cell, method, seed, im, est)})
        if len(reps) < 2:
            continue
        a = np.array([res[(cell, method, seed, im, r, est)] for r in reps])
        b = np.array([res[(cell, "P0", -1, im, r, est)] for r in reps])
        kr = refs[(cell, im, est)]
        ok = valid_frequency(kr) & np.all(valid_frequency(a, b), axis=0)
        if ok.sum() < min_peaks:
            continue
        d, d0 = kr[ok][None, :] / a[:, ok], kr[ok][None, :] / b[:, ok]
        vp = np.var(100 * d, axis=0, ddof=1)
        v0 = np.var(100 * d0, axis=0, ddof=1)
        units.append(dict(dose=cell, method=method, seed=seed, image=im, mag_k=int(frames[im]["mag"]) // 1000,
                          estimator=est, n_repetitions=len(reps), n_peaks=int(ok.sum()),
                          retained_fraction=float(ok.sum() / valid_frequency(kr).sum()),
                          mean_variance_pct2=float(vp.mean()), p0_mean_variance_pct2=float(v0.mean()),
                          variance_change_pct2=float((vp - v0).mean()),
                          rms_sd_ratio=float(np.sqrt(vp.mean() / v0.mean()))))
    groups = defaultdict(list)
    for r in units:
        for group in (f"{r['mag_k']}k", "pooled"):
            groups[(r["dose"], r["method"], r["estimator"], group)].append(r)
    summary = []
    for key, rr in groups.items():
        ims = sorted({r["image"] for r in rr})
        v = [finite_mean([r["variance_change_pct2"] for r in rr if r["image"] == i]) for i in ims]
        ci = interval(v, confidence)
        summary.append(dict(dose=key[0], method=key[1], estimator=key[2], group=key[3], n_images=ci["n"],
                            variance_change_mean_pct2=ci["mean"], ci95_lo=ci["lo"], ci95_hi=ci["hi"],
                            rms_sd_ratio=float(np.sqrt(finite_mean([r["mean_variance_pct2"] for r in rr]) /
                                                      finite_mean([r["p0_mean_variance_pct2"] for r in rr]))),
                            retained_fraction=finite_mean([r["retained_fraction"] for r in rr])))
    return units, summary


def main():
    started = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["restat"]
    source_cfg = yaml.safe_load((P1 / C["source_config"]).read_text())
    cal = json.loads((P1 / source_cfg["synthetic"]["calibration"]).read_text())
    frames = read_csv(P1 / C["frames"])
    positions = {(int(r["mag_k"])*1000, int(r["seq"])): int(r["pos"])
                 for r in read_csv(P1 / C["position_metadata"])}
    for fr in frames:
        fr["pos"] = positions[(int(fr["mag"]), int(fr["seq"]))]
    out = P1 / cfg["out"] / "restat"
    all_units, all_images, all_summaries = [], [], []
    for part in ("real", "synthetic"):
        refs, res = load_cache(P1 / C[part] / "peaks.npz", part)
        old = read_csv(P1 / C[part] / "summary.csv")
        common = {}
        for (cell, method, seed, im, rep, est), k in res.items():
            key = (cell, im, rep, est)
            if key not in common:
                common[key] = valid_frequency(refs[(cell, im, est)]).copy()
            common[key] &= valid_frequency(k)
        units = []
        for (cell, method, seed, im, rep, est), k in res.items():
            kr, k0 = refs[(cell, im, est)], res[(cell, "P0", -1, im, rep, est)]
            fin = valid_frequency(kr)
            kt = 1 / cal[str(cell[0] * 1000)]["d111"] if part == "synthetic" else None
            for support in C["support"]:
                ok = valid_frequency(kr, k, k0) if support == "pairwise" else common[(cell, im, rep, est)]
                row = dict(part=part, cell=cell, image=im, rep=rep, seed=seed, method=method, estimator=est,
                           support=support, n_reference=int(fin.sum()),
                           failure_fraction=float(1 - valid_frequency(k[fin]).mean()),
                           retained_fraction=float(ok.sum() / fin.sum()))
                row.update(paired_statistics(k, k0, kr, ok, cfg["min_peaks"], kt))
                units.append(row)
        images, summaries = aggregate(units, old, frames, cfg["confidence"], cfg["threshold_pct"])
        err = max(abs(r["legacy_flat_mean_pct"] - r["original_mean_pct"]) for r in summaries if r["support"] == "pairwise")
        if err > 1e-9:
            raise AssertionError(f"Legacy metric failed to reproduce ({part}): {err}")
        print(f"{part}: {len(summaries)} rows; legacy maximum difference {err:.3g}", flush=True)
        all_units.extend(units)
        all_images.extend(images)
        all_summaries.extend(summaries)
        if part == "real":
            rep_units, rep_summary = repeatability(refs, res, frames, cfg["confidence"], cfg["min_peaks"])
            write_csv(out / "repeatability_units.csv", rep_units)
            write_csv(out / "repeatability.csv", rep_summary)
    write_csv(out / "units.csv", all_units)
    write_csv(out / "images.csv", all_images)
    write_csv(out / "summary.csv", all_summaries)
    write_meta(out, CFG_PATH, cfg["seed"], dict(runtime_s=round(time.time() - started, 2),
               metric="100*(k_P0/k_P-1)", interval_unit="image; seeds then thinning realisations averaged",
               inference="conditional on the observed source images and shared training pools",
               support="pairwise and intersection of all methods/seeds, separately per estimator",
               position_sensitivity="also cluster magnifications of the same specimen position; only 3 positions",
               status="exploratory review reanalysis; old results unchanged"))


if __name__ == "__main__":
    main()
