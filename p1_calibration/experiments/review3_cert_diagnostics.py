import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jlmetro.io import all_meta, load, select
from jlmetro.lattice import RATIO_200_111, fit_aniso, measure_image, self_d111
from jlmetro.runmeta import write_meta
from review_budget import draw as budget_draw, gum as budget_gum, quantiles, ratio_errors
from review_common import read_csv, write_csv
from certificate_input import certificate_statistics

CFG_PATH = P1 / "configs/E_review_1128.yaml"


def _worker_frame_audit(job):
    meta_row, band_halfwidths, kde_bw_factors = job
    img = load(meta_row["path"])
    px = meta_row["px_nm"]
    d111_256, ok_256, n_sd = self_d111(img, (0.17 / px, 0.30 / px), n=256, qmin=100.0)
    recs128 = measure_image(img, d111_256, n=128, qmin=30.0, band_halfwidth=0.065) if np.isfinite(d111_256) else []
    recs256 = measure_image(img, d111_256, n=256, qmin=30.0, band_halfwidth=0.065) if np.isfinite(d111_256) else []

    bw_d111 = {}
    for bwf in kde_bw_factors:
        d_bw, ok_bw, _ = self_d111(img, (0.17 / px, 0.30 / px), n=256, qmin=100.0, bw=0.008 * bwf)
        bw_d111[bwf] = d_bw

    hw_recs = {}
    for hw in band_halfwidths:
        hw_recs[hw] = [
            (p["phi"], p["d_gauss"] * px)
            for p in measure_image(img, d111_256, n=128, qmin=30.0, band_halfwidth=hw)
            if p["band"] == "111" and np.isfinite(p["d_gauss"])
        ] if np.isfinite(d111_256) else []

    bw_recs = {}
    for bwf, d_bw in bw_d111.items():
        bw_recs[bwf] = [
            (p["phi"], p["d_gauss"] * px)
            for p in measure_image(img, d_bw, n=128, qmin=30.0, band_halfwidth=0.065)
            if p["band"] == "111" and np.isfinite(p["d_gauss"])
        ] if np.isfinite(d_bw) else []

    return dict(
        meta=meta_row,
        vmin=float(img.min()),
        vmax=float(img.max()),
        n_zero=int((img == 0).sum()),
        n_sat65535=int((img == 65535).sum()),
        mean_counts=float(img.mean()),
        d111_px=float(d111_256),
        ok_256=bool(ok_256),
        n_sd=int(n_sd),
        recs128=recs128,
        recs256=recs256,
        hw_recs=hw_recs,
        bw_recs=bw_recs,
    )


def compute_ratio_and_inventory(audits, cert25_keys, cert26_keys):
    inv_rows = []
    ratio_summary = []

    by_set_mag = {}
    for a in audits:
        m = a["meta"]
        key_id = (m["group"], int(m["mag"]), int(m["seq"]))
        if key_id in cert25_keys:
            role = "cert25"
        elif key_id in cert26_keys:
            role = "cert26"
        else:
            role = "extra25"
        a["role"] = role
        by_set_mag.setdefault((role, int(m["mag"] // 1000)), []).append(a)

    for (role, mk), group_audits in sorted(by_set_mag.items(), key=lambda x: (x[0][0], -x[0][1])):
        ratio_vals_128, ratio_vals_256_g, ratio_vals_256_d, zone_ratios_256 = [], [], [], []
        img_ids, phis, ds, tids = [], [], [], []
        for idx, a in enumerate(group_audits):
            px = a["meta"]["px_nm"]
            for p in a["recs128"]:
                if p["band"] == "111" and p["snr"] >= 30.0 and np.isfinite(p["d_gauss"]):
                    img_ids.append(idx)
                    phis.append(p["phi"])
                    ds.append(p["d_gauss"] * px)
                    tids.append(p["y0"] * 10000 + p["x0"])
        f128 = fit_aniso(img_ids, phis, ds, tile_id=tids, n_boot=200, rng=np.random.default_rng(20261107))
        se_boot = np.std([b["a"] for b in f128["boot"]], axis=0, ddof=1)

        for idx, a in enumerate(group_audits):
            m = a["meta"]
            px = m["px_nm"]
            k_pos = int(np.searchsorted(f128["ids"], idx))
            d_iso = float(np.exp(f128["a"][k_pos]))
            se_nm = float(d_iso * se_boot[k_pos])

            p_f = [p for p in a["recs128"] if p["band"] == "111" and p["snr"] >= 30.0 and np.isfinite(p["d_gauss"])]
            angs_f = np.radians([p["phi"] for p in p_f])
            X_az = np.c_[np.ones(len(p_f)), np.cos(2 * angs_f), np.sin(2 * angs_f)] if len(p_f) >= 3 else np.zeros((1, 3))
            well_cond = len(p_f) >= 15 and float(np.linalg.cond(X_az)) < 5.0
            if well_cond:
                f_single = fit_aniso(np.zeros(len(p_f), int), [p["phi"] for p in p_f], [p["d_gauss"] * px for p in p_f])
                res_f = np.array([np.log(p["d_gauss"] * px) for p in p_f]) - (
                    f_single["a"][0]
                    + f_single["e1"] * np.cos(2 * angs_f)
                    + f_single["e2"] * np.sin(2 * angs_f)
                )
                yx_f = np.array([(p["y0"] + 64.0, p["x0"] + 64.0) for p in p_f])
                keep = np.abs(res_f) <= 3 * f_single["scale"]
                X = np.c_[np.ones(keep.sum()), yx_f[keep, 1] / 2048.0 - 0.5, yx_f[keep, 0] / 2048.0 - 0.5]
                gx, gy = np.linalg.lstsq(X, res_f[keep], rcond=None)[0][1:]
                eps_single_pct = round(100 * f_single["eps"], 4)
                phi0_single_deg = round(f_single["phi0"], 1)
                gx_pct, gy_pct = round(100 * float(gx), 4), round(100 * float(gy), 4)
                f_for_corr128 = f_single
            else:
                f_for_corr128 = f128
                eps_single_pct = phi0_single_deg = gx_pct = gy_pct = np.nan

            def _corr(recs, col, fit_obj):
                b111, b200 = [], []
                for p in recs:
                    val = p[col]
                    if p["snr"] >= 30.0 and np.isfinite(val):
                        ang = np.radians(p["phi"])
                        c = val * np.exp(-fit_obj["e1"] * np.cos(2 * ang) - fit_obj["e2"] * np.sin(2 * ang))
                        if p["band"] == "111":
                            b111.append(c)
                        elif p["band"] == "200":
                            b200.append(c)
                if len(b111) >= 5 and len(b200) >= 3:
                    return float(np.median(b200) / np.median(b111)), len(b111), len(b200)
                return np.nan, len(b111), len(b200)

            def _fit256(col):
                peaks = [p for p in a["recs256"] if p["band"] == "111" and p["snr"] >= 30.0
                         and np.isfinite(p[col])]
                angs256 = np.radians([p["phi"] for p in peaks])
                if len(peaks) < 15 or float(np.linalg.cond(np.c_[np.ones(len(peaks)), np.cos(2 * angs256), np.sin(2 * angs256)])) >= 5.0:
                    return f128
                return fit_aniso(np.zeros(len(peaks), int), [p["phi"] for p in peaks],
                                 [p[col] * px for p in peaks])

            f256d = _fit256("d_dtft")
            r128, n111_128, n200_128 = _corr(a["recs128"], "d_gauss", f_for_corr128)
            r256g, n111_256, n200_256 = _corr(a["recs256"], "d_gauss", _fit256("d_gauss"))
            r256d, _, _ = _corr(a["recs256"], "d_dtft", f256d)
            if np.isfinite(r128):
                ratio_vals_128.append(r128)
            if np.isfinite(r256g):
                ratio_vals_256_g.append(r256g)
            if np.isfinite(r256d):
                ratio_vals_256_d.append(r256d)

            by_tile = {}
            for p in a["recs256"]:
                if p["zone"] and np.isfinite(p["d_dtft"]):
                    ang = np.radians(p["phi"])
                    c = p["d_dtft"] * np.exp(-f256d["e1"] * np.cos(2 * ang) - f256d["e2"] * np.sin(2 * ang))
                    by_tile.setdefault((p["y0"], p["x0"]), {}).setdefault(p["band"], []).append(c)
            zone_ratios = [float(np.median(tb["200"]) / np.median(tb["111"]))
                           for tb in by_tile.values() if "111" in tb and "200" in tb]
            zone_ratios_256.extend(zone_ratios)

            inv_rows.append(dict(
                role=role,
                group=m["group"],
                mag_k=mk,
                pos=m["pos"],
                archive_row=m["seq"],
                exp_ms=m["exp_ms"],
                frames=m["frames"],
                deconv=m["deconv"],
                min_val=a["vmin"],
                max_val=a["vmax"],
                n_zero_px=a["n_zero"],
                n_sat65535_px=a["n_sat65535"],
                d_iso_nm=round(d_iso, 6),
                se_tile_boot_pct=round(100 * se_nm / d_iso, 4),
                single_img_eps_pct=eps_single_pct,
                single_img_phi0_deg=phi0_single_deg,
                fov_grad_x_pct=gx_pct,
                fov_grad_y_pct=gy_pct,
                n111_128=n111_128,
                n200_128=n200_128,
                ratio_d200_d111_g128=round(r128, 6) if np.isfinite(r128) else np.nan,
                dev_fcc_g128_pct=round(100 * (r128 / RATIO_200_111 - 1), 4) if np.isfinite(r128) else np.nan,
                n111_256=n111_256,
                n200_256=n200_256,
                ratio_d200_d111_g256=round(r256g, 6) if np.isfinite(r256g) else np.nan,
                dev_fcc_g256_pct=round(100 * (r256g / RATIO_200_111 - 1), 4) if np.isfinite(r256g) else np.nan,
                ratio_d200_d111_d256=round(r256d, 6) if np.isfinite(r256d) else np.nan,
                dev_fcc_d256_pct=round(100 * (r256d / RATIO_200_111 - 1), 4) if np.isfinite(r256d) else np.nan,
                n_zone_tiles_256=len(zone_ratios),
                zone_ratio_d256=float(np.median(zone_ratios)) if zone_ratios else np.nan,
            ))

        ratio_summary.append(dict(
            role=role,
            mag_k=mk,
            n_frames=len(group_audits),
            n_frames_with_200_128=len(ratio_vals_128),
            mean_ratio_g128=float(np.mean(ratio_vals_128)) if ratio_vals_128 else np.nan,
            dev_fcc_g128_pct=float(100 * (np.mean(ratio_vals_128) / RATIO_200_111 - 1)) if ratio_vals_128 else np.nan,
            n_frames_with_200_256=len(ratio_vals_256_d),
            mean_ratio_g256=float(np.mean(ratio_vals_256_g)) if ratio_vals_256_g else np.nan,
            dev_fcc_g256_pct=float(100 * (np.mean(ratio_vals_256_g) / RATIO_200_111 - 1)) if ratio_vals_256_g else np.nan,
            mean_ratio_d256=float(np.mean(ratio_vals_256_d)) if ratio_vals_256_d else np.nan,
            dev_fcc_d256_pct=float(100 * (np.mean(ratio_vals_256_d) / RATIO_200_111 - 1)) if ratio_vals_256_d else np.nan,
            n_zone_tiles_256=len(zone_ratios_256),
            zone_ratio_d256=float(np.median(zone_ratios_256)) if zone_ratios_256 else np.nan,
            zone_dev_fcc_pct=float(100 * (np.median(zone_ratios_256) / RATIO_200_111 - 1)) if zone_ratios_256 else np.nan,
        ))
    return inv_rows, ratio_summary


def cursor_quantization_and_hyperparams(audits, certificate, cfg):
    cursor_rows = []
    hyper_rows = []
    C = cfg["r1_cert_diagnostics"]

    for set_name in ("cert25", "cert26"):
        role = set_name
        sub_audits = [a for a in audits if a["role"] == role]
        mags = sorted({int(a["meta"]["mag"]) for a in sub_audits}, reverse=True)
        for mg in mags:
            mk = int(mg // 1000)
            aa = [a for a in sub_audits if int(a["meta"]["mag"]) == mg]
            px = aa[0]["meta"]["px_nm"]
            d_cert, _ = certificate[set_name][mk]
            def _d_from_pairs(pair_list):
                ii, ph, dd = [], [], []
                for idx, pairs in enumerate(pair_list):
                    for phi, d_nm in pairs:
                        ii.append(idx)
                        ph.append(phi)
                        dd.append(d_nm)
                f = fit_aniso(ii, ph, dd)
                return float(np.mean(np.exp(f["a"]))), np.exp(f["a"])

            d_base, d_imgs_base = _d_from_pairs([a["hw_recs"][0.065] for a in aa])
            ii, ph, dd, tid = [], [], [], []
            for idx, a in enumerate(aa):
                for p in a["recs128"]:
                    if p["band"] == "111" and p["snr"] >= 30.0 and np.isfinite(p["d_gauss"]):
                        ii.append(idx)
                        ph.append(p["phi"])
                        dd.append(p["d_gauss"] * px)
                        tid.append(p["y0"] * 10000 + p["x0"])
            fit_boot200 = fit_aniso(ii, ph, dd, tile_id=tid, n_boot=200, rng=np.random.default_rng(20261107))
            fit_boot2000 = fit_aniso(ii, ph, dd, tile_id=tid, n_boot=C["n_boot_check"], rng=np.random.default_rng(20261107))
            se200 = np.mean(np.std([b["a"] for b in fit_boot200["boot"]], axis=0, ddof=1)) * 100
            se2000 = np.mean(np.std([b["a"] for b in fit_boot2000["boot"]], axis=0, ddof=1)) * 100
            eps200_ci = np.percentile([100 * b["eps"] for b in fit_boot200["boot"]], [2.5, 97.5])
            eps2000_ci = np.percentile([100 * b["eps"] for b in fit_boot2000["boot"]], [2.5, 97.5])

            row_h = dict(
                set=set_name,
                mag_k=mk,
                d_base_nm=d_base,
                se_boot200_mean_pct=float(se200),
                se_boot2000_mean_pct=float(se2000),
                eps_ci200_lo=float(eps200_ci[0]),
                eps_ci200_hi=float(eps200_ci[1]),
                eps_ci2000_lo=float(eps2000_ci[0]),
                eps_ci2000_hi=float(eps2000_ci[1]),
            )
            for hw in C["band_halfwidths"]:
                d_hw, _ = _d_from_pairs([a["hw_recs"][hw] for a in aa])
                row_h[f"shift_hw_{hw:.3f}_pct"] = 100 * (d_hw / d_base - 1)
            for bwf in C["kde_bw_factors"]:
                d_bw, _ = _d_from_pairs([a["bw_recs"][bwf] for a in aa])
                row_h[f"shift_bw_{bwf:.1f}x_pct"] = 100 * (d_bw / d_base - 1)

            by_pos = {}
            for idx, a in enumerate(aa):
                by_pos.setdefault(a["meta"]["pos"], []).append(d_imgs_base[idx])
            pos_means = [np.mean(v) for v in by_pos.values()]
            d_pos_eq = float(np.mean(pos_means))
            u_pos_eq_pct = 100 * float(np.std(pos_means, ddof=1) / np.sqrt(len(pos_means)) / d_pos_eq) if len(pos_means) > 1 else np.nan
            u_img_eq_pct = 100 * float(np.std(d_imgs_base, ddof=1) / np.sqrt(len(d_imgs_base)) / d_base) if len(d_imgs_base) > 1 else np.nan
            se_pool_boot_pct = float(np.sqrt(np.mean(np.std([b["a"] for b in fit_boot2000["boot"]], axis=0, ddof=1) ** 2)) / np.sqrt(len(aa)) * 100)
            row_h.update(
                d_pos_equal_nm=d_pos_eq,
                pos_vs_img_mean_pct=100 * (d_pos_eq / d_base - 1),
                u_rep_img_pct=u_img_eq_pct,
                u_rep_pos_pct=u_pos_eq_pct,
                u_boot_pool_floor_pct=se_pool_boot_pct,
            )
            hyper_rows.append(row_h)

            cand = []
            for a in aa:
                r = sorted(
                    [p for p in a["recs256"] if p["band"] == "111" and p["snr"] >= 30.0 and np.isfinite(p["d_real"])],
                    key=lambda p: -p["snr"],
                )
                if r:
                    cand.append(np.array([p["d_real"] * px for p in r[:5]]))
            if len(cand) >= 3:
                rng = np.random.default_rng(20261107 + mk)
                n_draws = 20000
                picked_D_px = np.zeros((n_draws, 3))
                for d_i in range(n_draws):
                    ims = rng.choice(len(cand), 3, replace=False)
                    for k_i, im_idx in enumerate(ims):
                        picked_D_px[d_i, k_i] = rng.choice(cand[im_idx]) / px
                base_draws = picked_D_px.mean(axis=1) * px
                span_10_px = float(10.0 * d_base / px)
                one_px_pct = 100.0 / span_10_px
                e_sym = rng.uniform(-0.5, 0.5, (n_draws, 3)) - rng.uniform(-0.5, 0.5, (n_draws, 3))
                draws_sym = ((10.0 * picked_D_px + e_sym) / 10.0).mean(axis=1) * px
                draws_trunc1 = (np.floor(10.0 * picked_D_px) / 10.0).mean(axis=1) * px
                draws_inward1 = ((10.0 * picked_D_px - 1.0 + e_sym) / 10.0).mean(axis=1) * px

                cursor_rows.append(dict(
                    set=set_name,
                    mag_k=mk,
                    d_auto_nm=d_base,
                    d_cert_nm=d_cert,
                    diff_auto_vs_cert_pct=100 * (d_base / d_cert - 1),
                    span_10fringes_px=round(span_10_px, 2),
                    one_px_span_pct=round(one_px_pct, 3),
                    rect_u_1px_pct=round(one_px_pct / np.sqrt(3), 3),
                    proxy_mean_nm=float(base_draws.mean()),
                    proxy_p2_5_nm=float(np.percentile(base_draws, 2.5)),
                    proxy_p97_5_nm=float(np.percentile(base_draws, 97.5)),
                    cert_pctile_base=float(100 * (base_draws <= d_cert).mean()),
                    cert_pctile_sym_1px=float(100 * (draws_sym <= d_cert).mean()),
                    proxy_trunc_mean_nm=float(draws_trunc1.mean()),
                    cert_pctile_floor_span=float(100 * (draws_trunc1 <= d_cert).mean()),
                    proxy_inward1px_mean_nm=float(draws_inward1.mean()),
                    proxy_inward1px_p2_5_nm=float(np.percentile(draws_inward1, 2.5)),
                    cert_pctile_inward1px=float(100 * (draws_inward1 <= d_cert).mean()),
                ))
                for width in C["cursor_quantization_px"]:
                    proxy = ((10.0 * picked_D_px + width * e_sym) / 10.0).mean(axis=1) * px
                    cursor_rows[-1][f"cert_pctile_sym_span_{width:g}px"] = float(100 * (proxy <= d_cert).mean())
    return cursor_rows, hyper_rows


def vendor_third_extrapolation():
    from e5_vendor_deconv import apply_radial, h_family
    from jlmetro.estimators import find_peaks
    from jlmetro.lattice import measure_at_gauss
    from scipy.ndimage import gaussian_filter1d

    tr = json.loads((P1 / "results/E5/transfer.json").read_text())

    def _phys_mtf_model(f, c0, c1, c2):
        return (c0 + c1 * f ** 2) / (1.0 + c2 * f ** 2)

    metas26 = select(all_meta(), "A26", {800e3, 600e3, 500e3, 400e3})
    frames26 = {}
    for m in metas26:
        img = load(m["path"])
        d111, _, _ = self_d111(img, (0.17 / m["px_nm"], 0.30 / m["px_nm"]))
        pks = find_peaks(img, 128, 64, (d111 * 0.935, d111 * 1.065), 30.0, 3)
        k0 = measure_at_gauss(img, pks, 128)
        frames26.setdefault(int(m["mag"] // 1000), []).append((img, pks, k0))

    rows = []
    for key, entry in tr.items():
        grp, mk_s = key.split("_")
        mk = int(mk_s.replace("k", ""))
        fc = np.asarray(entry["f"], float)
        R = np.asarray(entry["R"], float)
        sel = np.isfinite(R) & (R > 0) & (fc >= 0.25) & (fc <= 0.45)
        lr = np.where(np.isfinite(R) & (R > 0), np.log(np.maximum(R, 1e-12)), np.nan)
        fam = h_family(R)
        fam["pooled"] = np.asarray(entry["pooled"], float)
        coefficients = {m: np.polyfit(fc[sel] ** 2, lr[sel], order)
                        for m, order in (("ext1", 1), ("ext2", 2))}

        try:
            popt, _ = optimize.curve_fit(_phys_mtf_model, fc[sel], lr[sel], p0=(0.2, -5.0, 2.0),
                                         bounds=([-5.0, -80.0, -3.5], [5.0, 80.0, 50.0]), maxfev=5000)
            e_pade = _phys_mtf_model(fc, *popt)
        except RuntimeError:
            c_lin = np.polyfit(fc[sel] ** 2, lr[sel], 1)
            popt = (c_lin[1], c_lin[0], 0.0)
            e_pade = np.polyval(c_lin, fc ** 2)
        X_exp = np.c_[np.ones(sel.sum()), fc[sel] ** 2, (fc[sel] ** 2) * np.exp(-(fc[sel] ** 2) / 0.06)]
        beta_exp, *_ = np.linalg.lstsq(X_exp, lr[sel], rcond=None)
        coefficients.update(pade_mtf=np.asarray(popt), exp_mtf=beta_exp)
        e_exp = beta_exp[0] + beta_exp[1] * fc ** 2 + beta_exp[2] * (fc ** 2) * np.exp(-(fc ** 2) / 0.06)

        ok = np.isfinite(lr)
        lr_s = np.interp(fc, fc[ok], gaussian_filter1d(np.interp(fc, fc[ok], lr[ok]), 1.0)[ok])
        norm = lr_s[(fc >= 0.25) & (fc <= 0.30)].mean()
        for mname, curve in (("pade_mtf", e_pade), ("exp_mtf", e_exp)):
            h = lr_s.copy()
            lo = fc < 0.25
            h[lo] = curve[lo] - (curve[(fc >= 0.25) & (fc <= 0.30)].mean() - norm)
            fam[mname] = np.exp(0.5 * (h - norm))

        for member, amp in fam.items():
            img_shifts = []
            for img, pks, k0 in frames26[mk]:
                y = apply_radial(img, amp)
                k1 = measure_at_gauss(y, pks, 128)
                v = np.isfinite(k0) & np.isfinite(k1) & (k0 > 0) & (k1 > 0)
                img_shifts.append(float(np.mean(100 * (k0[v] / k1[v] - 1))))
            rows.append(dict(
                group=grp,
                deconv_setting="(1,0.59)" if grp == "A25" else "(1,0.55)",
                mag_k=mk,
                in_cert25=(grp == "A25" and mk in (800, 400)) or (grp == "A25b" and mk in (600, 500)),
                model=member,
                fit_parameters=json.dumps(coefficients[member].tolist()) if member in coefficients else "",
                mean_shift_pct=float(np.mean(img_shifts)),
                min_img_shift_pct=float(np.min(img_shifts)),
                max_img_shift_pct=float(np.max(img_shifts)),
            ))
    return rows


def upgraded_budgets_and_comparisons(cursor_rows, hyper_rows, certificate, cfg):
    C = cfg["r1_cert_diagnostics"]
    e1_cfg = yaml.safe_load((P1 / C["e1_frozen"]).read_text())
    d_ref = float(e1_cfg["certificate"]["d_ref_nm"])
    u_ref_pct = 100.0 * (float(e1_cfg["certificate"]["U_ref_nm"]) / 2.0) / d_ref
    rng = np.random.default_rng(cfg["seed"])
    n_mc = C["n_mc"]

    cursor_map = {(r["set"], int(r["mag_k"])): r for r in cursor_rows}
    hyper_map = {(r["set"], int(r["mag_k"])): r for r in hyper_rows}

    budget_rows, cmp_rows = [], []

    for year, set_name, e1_dir in ((2025, "cert25", "results/E1_v2_cert25"), (2026, "cert26", "results/E1_v2_cert26")):
        pm_map = {int(r["mag_k"]): r for r in read_csv(P1 / e1_dir / "per_mag.csv")}
        pi_rows = read_csv(P1 / e1_dir / "per_image.csv")
        var_rows = read_csv(P1 / e1_dir / "variants.csv")

        for mk in sorted(pm_map, reverse=True):
            pm = pm_map[mk]
            d_cert, s_cert = certificate[set_name][mk]
            subsets = [("all_frames", [float(r["d_iso_nm"]) for r in pi_rows if int(r["mag_k"]) == mk])]
            if year == 2026 and mk == 1000:
                subsets.append((
                    "excl_anomalous_frame",
                    [float(r["d_iso_nm"]) for r in pi_rows if int(r["mag_k"]) == mk and int(r["seq"]) != 20],
                ))

            sel_row = [r for r in var_rows if r["est"] == "gauss" and float(r["qmin"]) == 300.0
                       and r["top_tertile"] == "False" and int(r["mag_k"]) == mk][0]
            a_sel = abs(float(sel_row["shift_vs_primary_pct"]))
            dtft_row = [r for r in var_rows if r["est"] == "dtft" and float(r["qmin"]) == 30.0
                        and r["top_tertile"] == "False" and int(r["mag_k"]) == mk][0]
            a_est_real = max(0.07, abs(float(dtft_row["shift_vs_primary_pct"])))

            eps_pct = float(pm["eps_pct"])
            gx_pct, gy_pct = abs(float(pm["fov_grad_x_pct"])), abs(float(pm["fov_grad_y_pct"]))
            fov_halfwidth = 0.5 * float(np.hypot(gx_pct, gy_pct))
            cur = cursor_map[(set_name, mk)]
            a_cursor = float(cur["one_px_span_pct"])
            a_man_offset = abs(100.0 * (float(cur["proxy_mean_nm"]) / float(pm["d_auto_nm"]) - 1.0))

            for subset_tag, d_imgs in subsets:
                n_img = len(d_imgs)
                d_auto = float(np.mean(d_imgs))
                s_auto = float(np.std(d_imgs, ddof=1))
                u_rep_auto = 100.0 * (s_auto / np.sqrt(n_img)) / d_auto
                u_rep_cert = 100.0 * (s_cert / np.sqrt(3.0)) / d_cert

                U_cert_fixed_k2_exact_pct = 2.0 * np.hypot(u_ref_pct, u_rep_cert)

                vend_hw = C["vendor_halfwidth_conservative_pct"] if year == 2025 else 0.0
                ctf_hw = C["ctf_halfwidth_pct"]

                defs = {
                    "cert_2term": (d_ref / d_cert, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_cert": dict(u=u_rep_cert, nu=2.0, dist="t"),
                    }),
                    "cert_plus": (d_ref / d_cert, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_cert": dict(u=u_rep_cert, nu=2.0, dist="t"),
                        "ctf": dict(u=ctf_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "ctf_protocol": dict(u=0.50 / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor": dict(u=vend_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "temp": dict(u=0.0014 / np.sqrt(3), nu=np.inf, dist="rect"),
                    }),
                    "cert_plusplus": (d_ref / d_cert, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_cert": dict(u=u_rep_cert, nu=2.0, dist="t"),
                        "manual_cursor": dict(u=a_cursor / np.sqrt(3), nu=np.inf, dist="rect"),
                        "manual_region": dict(u=a_man_offset / np.sqrt(3), nu=np.inf, dist="rect"),
                        "aniso_1dir": dict(u=eps_pct / np.sqrt(2), nu=np.inf, dist="arcsine"),
                        "ctf": dict(u=ctf_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "ctf_protocol": dict(u=0.50 / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor": dict(u=vend_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "temp": dict(u=0.0014 / np.sqrt(3), nu=np.inf, dist="rect"),
                    }),
                    "auto_base": (d_ref / d_auto, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_auto": dict(u=u_rep_auto, nu=float(n_img - 1), dist="t"),
                        "est": dict(u=0.038 / np.sqrt(3), nu=np.inf, dist="rect"),
                        "sel": dict(u=a_sel / np.sqrt(3), nu=np.inf, dist="rect"),
                        "ctf": dict(u=ctf_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor": dict(u=vend_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "temp": dict(u=0.0014 / np.sqrt(3), nu=np.inf, dist="rect"),
                    }),
                    "auto_real_est": (d_ref / d_auto, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_auto": dict(u=u_rep_auto, nu=float(n_img - 1), dist="t"),
                        "est": dict(u=a_est_real / np.sqrt(3), nu=np.inf, dist="rect"),
                        "sel": dict(u=a_sel / np.sqrt(3), nu=np.inf, dist="rect"),
                        "ctf": dict(u=ctf_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor": dict(u=vend_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "temp": dict(u=0.0014 / np.sqrt(3), nu=np.inf, dist="rect"),
                    }),
                    "auto_boot_floor": (d_ref / d_auto, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_auto": dict(u=max(u_rep_auto, hyper_map[(set_name, mk)]["u_boot_pool_floor_pct"]),
                                         nu=float(n_img - 1), dist="t"),
                        "est": dict(u=a_est_real / np.sqrt(3), nu=np.inf, dist="rect"),
                        "sel": dict(u=a_sel / np.sqrt(3), nu=np.inf, dist="rect"),
                        "ctf": dict(u=ctf_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor": dict(u=vend_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "temp": dict(u=0.0014 / np.sqrt(3), nu=np.inf, dist="rect"),
                    }),
                    "auto_local_roi": (d_ref / d_auto, {
                        "d_ref": dict(u=u_ref_pct, nu=np.inf, dist="normal"),
                        "rep_auto": dict(u=u_rep_auto, nu=float(n_img - 1), dist="t"),
                        "est": dict(u=a_est_real / np.sqrt(3), nu=np.inf, dist="rect"),
                        "sel": dict(u=a_sel / np.sqrt(3), nu=np.inf, dist="rect"),
                        "fov_grad": dict(u=fov_halfwidth / np.sqrt(3), nu=np.inf, dist="rect"),
                        "aniso_1dir": dict(u=eps_pct / np.sqrt(2), nu=np.inf, dist="arcsine"),
                        "ctf": dict(u=ctf_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor": dict(u=vend_hw / np.sqrt(3), nu=np.inf, dist="rect"),
                        "temp": dict(u=0.0014 / np.sqrt(3), nu=np.inf, dist="rect"),
                    }),
                }

                for bname, (K_val, cs) in defs.items():
                    g = budget_gum(cs)
                    err_st = np.zeros(n_mc)
                    for cname, c in cs.items():
                        err_st += (1 if cname == "d_ref" else -1) * budget_draw(c, n_mc, rng, "student")
                    q_st = quantiles(err_st)
                    budget_rows.append(dict(
                        year=year,
                        mag_k=mk,
                        subset=subset_tag,
                        n_img=n_img,
                        d_auto_nm=round(d_auto, 6),
                        d_cert_nm=round(d_cert, 6),
                        s_cert_nm=round(s_cert, 6),
                        budget=bname,
                        K=round(K_val, 5),
                        u_rel_pct=round(g["u_pct"], 4),
                        nu_eff=round(g["effective_df"], 2) if np.isfinite(g["effective_df"]) else np.inf,
                        k_gum=round(g["coverage_factor"], 4),
                        U_gum_95_pct=round(g["U_pct"], 4),
                        U_cert_fixed_k2_exact_pct=round(U_cert_fixed_k2_exact_pct, 4) if "cert" in bname else np.nan,
                        u_repeatability_pct=round((cs.get("rep_cert") or cs["rep_auto"])["u"], 6),
                        student_log_lo_pct=round(q_st["lo"], 4),
                        student_log_hi_pct=round(q_st["hi"], 4),
                    ))

                delta = float(100.0 * np.log((d_ref / d_auto) / (d_ref / d_cert)))
                for mode_name, extra_cert in (
                    ("cert_plus_base", {}),
                    ("cert_plusplus_symmetric", {
                        "manual_cursor": dict(u=a_cursor / np.sqrt(3), nu=np.inf, dist="rect"),
                        "manual_region": dict(u=a_man_offset / np.sqrt(3), nu=np.inf, dist="rect"),
                        "aniso_1dir": dict(u=eps_pct / np.sqrt(2), nu=np.inf, dist="arcsine"),
                    }),
                ):
                    extras_base = {
                        "est": dict(u=a_est_real / np.sqrt(3), nu=np.inf, dist="rect"),
                        "sel": dict(u=a_sel / np.sqrt(3), nu=np.inf, dist="rect"),
                        "ctf_protocol": dict(u=0.50 / np.sqrt(3), nu=np.inf, dist="rect"),
                        "vendor_difference": dict(u=0.0, nu=np.inf, dist="rect"),
                        **extra_cert,
                    }
                    indep = dict(
                        rep_auto=dict(u=u_rep_auto, nu=float(n_img - 1), dist="t"),
                        rep_cert=dict(u=u_rep_cert, nu=2.0, dist="t"),
                        **extras_base,
                    )
                    g_cmp = budget_gum(indep)
                    err_cmp_st = ratio_errors(u_rep_auto, u_rep_cert, 0, extras_base, n_mc, rng, "student", float(n_img - 1))
                    q_cmp_st = quantiles(err_cmp_st)

                    excl_count, total_scen = 0, 0
                    env_lo, env_hi = np.inf, -np.inf
                    for ctf_w in (0.50, 1.08):
                        for v_mult in ([0, 1, 2] if year == 2025 else [0]):
                            ext_s = dict(extras_base)
                            ext_s["ctf_protocol"] = dict(u=ctf_w / np.sqrt(3), nu=np.inf, dist="rect")
                            ext_s["vendor_difference"] = dict(u=(v_mult * vend_hw) / np.sqrt(3), nu=np.inf, dist="rect")
                            g_s = budget_gum(dict(
                                rep_auto=dict(u=u_rep_auto, nu=float(n_img - 1), dist="t"),
                                rep_cert=dict(u=u_rep_cert, nu=2.0, dist="t"),
                                **ext_s,
                            ))
                            lo_g, hi_g = delta - g_s["U_pct"], delta + g_s["U_pct"]
                            total_scen += 1
                            excl_count += int(not (lo_g <= 0 <= hi_g))
                            env_lo, env_hi = min(env_lo, lo_g), max(env_hi, hi_g)
                            for fam in ("normal", "student"):
                                for rho in ([0.0, 0.5, 1.0] if fam == "normal" else [0.0]):
                                    e_s = ratio_errors(u_rep_auto, u_rep_cert, rho, ext_s, 100000, rng, fam, float(n_img - 1))
                                    qs = quantiles(e_s)
                                    lo_m, hi_m = delta + qs["lo"], delta + qs["hi"]
                                    total_scen += 1
                                    excl_count += int(not (lo_m <= 0 <= hi_m))
                                    env_lo, env_hi = min(env_lo, lo_m), max(env_hi, hi_m)

                    cmp_rows.append(dict(
                        year=year,
                        mag_k=mk,
                        subset=subset_tag,
                        mode=mode_name,
                        delta_lnK_pct=round(delta, 4),
                        u_diff_pct=round(g_cmp["u_pct"], 4),
                        nu_eff=round(g_cmp["effective_df"], 2),
                        k_gum=round(g_cmp["coverage_factor"], 4),
                        gum_lo_pct=round(delta - g_cmp["U_pct"], 4),
                        gum_hi_pct=round(delta + g_cmp["U_pct"], 4),
                        gum_excl_0=bool(abs(delta) > g_cmp["U_pct"]),
                        student_lo_pct=round(delta + q_cmp_st["lo"], 4),
                        student_hi_pct=round(delta + q_cmp_st["hi"], 4),
                        student_excl_0=bool(not (delta + q_cmp_st["lo"] <= 0 <= delta + q_cmp_st["hi"])),
                        scenarios_excl_0=f"{excl_count}/{total_scen}",
                        envelope_lo_pct=round(env_lo, 4),
                        envelope_hi_pct=round(env_hi, 4),
                    ))
    return budget_rows, cmp_rows


def main():
    t0 = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["r1_cert_diagnostics"]
    out_dir = P1 / cfg["out"] / "cert_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    sets_cfg = yaml.safe_load((P1 / cfg["r1_cert_diagnostics"]["e1_sets"]).read_text())
    certificate = {
        name: certificate_statistics(P1 / "results" / f"E1_v2_{name}" / "cert_comparison.csv",
                                     {mag // 1000 for block in dataset["blocks"] for mag in block["mags"]})
        for name, dataset in sets_cfg.items()
    }
    allm = all_meta()
    au_metas = select(allm, ["A25", "A25b", "A26"])
    print(f"[R1] Auditing {len(au_metas)} Au TIFF frames across 2025 and 2026...", flush=True)

    cert25_keys = {
        (m["group"], int(m["mag"]), int(m["seq"]))
        for b in sets_cfg["cert25"]["blocks"]
        for m in select(allm, b["groups"], set(b["mags"]))
    }
    cert26_keys = {
        (m["group"], int(m["mag"]), int(m["seq"]))
        for b in sets_cfg["cert26"]["blocks"]
        for m in select(allm, b["groups"], set(b["mags"]))
    }

    jobs = [(m, C["band_halfwidths"], C["kde_bw_factors"]) for m in au_metas]
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        audits = list(ex.map(_worker_frame_audit, jobs))

    inv_rows, ratio_summary = compute_ratio_and_inventory(audits, cert25_keys, cert26_keys)
    write_csv(out_dir / "per_image_41_inventory.csv", sorted(inv_rows, key=lambda row: row["archive_row"]))
    write_csv(out_dir / "ratio_200_111_summary.csv", ratio_summary)

    cursor_rows, hyper_rows = cursor_quantization_and_hyperparams(audits, certificate, cfg)
    write_csv(out_dir / "cursor_quantization.csv", cursor_rows)
    write_csv(out_dir / "hyperparameter_sensitivity.csv", hyper_rows)

    vendor_rows = vendor_third_extrapolation()
    write_csv(out_dir / "vendor_extrapolations.csv", vendor_rows)

    budget_rows, cmp_rows = upgraded_budgets_and_comparisons(cursor_rows, hyper_rows, certificate, cfg)
    write_csv(out_dir / "budgets_upgraded.csv", budget_rows)
    write_csv(out_dir / "comparisons_upgraded.csv", cmp_rows)

    cert_vend = [r for r in vendor_rows if r["in_cert25"]]
    write_meta(out_dir, CFG_PATH, cfg["seed"], dict(
        module="R1_cert_diagnostics",
        n_frames_audited=len(inv_rows),
        max_cert25_vendor_abs_shift_pct=max(abs(r["mean_shift_pct"]) for r in cert_vend if r["model"] != "measured"),
        max_cert25_unextrapolated_abs_shift_pct=max(abs(r["mean_shift_pct"]) for r in cert_vend if r["model"] == "measured"),
        runtime_s=round(time.time() - t0, 2),
    ))
    print(f"[R1] Completed in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
