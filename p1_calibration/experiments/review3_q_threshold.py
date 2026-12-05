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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jlmetro.estimators import find_peaks, refine_dtft
from jlmetro.io import all_meta, load, select
from jlmetro.lattice import (
    _line_angle,
    fit_aniso,
    level_power_radial,
    padded_power,
    refine_gauss_fft,
    refine_gauss_plane_fft,
    self_d111,
    whiten_frame_radial,
)
from jlmetro.runmeta import write_meta
from jlmetro.sim.analytic import poisson, polycrystal, polycrystal_ctf
from jlmetro.spectral import prep_tile
from review_common import write_csv

CFG_PATH = P1 / "configs/E_review_1128.yaml"


def _measure_frame_multi(img, d111_px, px_nm, qmin_lowest=15.0):
    hw = 0.065
    band = (d111_px * (1.0 - hw), d111_px * (1.0 + hw))
    pks128 = find_peaks(img, 128, 64, band, qmin_lowest, 3)
    pks256 = find_peaks(img, 256, 128, band, qmin_lowest, 3)
    img_wh = whiten_frame_radial(img)

    out128 = []
    key = None
    P = Plev = Pw_f = None
    for p in pks128:
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            t = np.asarray(img[p["y0"]:p["y0"] + 128, p["x0"]:p["x0"] + 128], float)
            P = padded_power(prep_tile(t))
            Plev = level_power_radial(P, pad=2)
            tw = np.asarray(img_wh[p["y0"]:p["y0"] + 128, p["x0"]:p["x0"] + 128], float)
            Pw_f = padded_power(prep_tile(tw))
        g0 = refine_gauss_fft(P, p["ky"], p["kx"])
        gl = refine_gauss_fft(Plev, p["ky"], p["kx"])
        gp = refine_gauss_plane_fft(P, p["ky"], p["kx"], half=5)
        gw = refine_gauss_fft(Pw_f, p["ky"], p["kx"])
        out128.append(dict(
            y0=p["y0"],
            x0=p["x0"],
            snr=p["snr"],
            phi=_line_angle(p),
            d_dtft128=px_nm / np.hypot(p["ky"], p["kx"]),
            d_gauss128=px_nm / np.hypot(*g0) if g0 else np.nan,
            d_bgsub128=px_nm / np.hypot(*gl) if gl else np.nan,
            d_plane128=px_nm / np.hypot(*gp) if gp else np.nan,
            d_whframe128=px_nm / np.hypot(*gw) if gw else np.nan,
        ))

    out256 = []
    key = None
    P = tw = None
    for p in pks256:
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            t = np.asarray(img[p["y0"]:p["y0"] + 256, p["x0"]:p["x0"] + 256], float)
            P = padded_power(prep_tile(t))
            tw = prep_tile(img_wh[p["y0"]:p["y0"] + 256, p["x0"]:p["x0"] + 256])
        g0 = refine_gauss_fft(P, p["ky"], p["kx"])
        dw = refine_dtft(tw, p["ky"], p["kx"])
        out256.append(dict(
            y0=p["y0"],
            x0=p["x0"],
            snr=p["snr"],
            phi=_line_angle(p),
            d_dtft256=px_nm / np.hypot(p["ky"], p["kx"]),
            d_whframe_dtft256=px_nm / np.hypot(*dw) if dw else np.nan,
            d_gauss256=px_nm / np.hypot(*g0) if g0 else np.nan,
        ))
    return out128, out256


def _worker_real(meta_row):
    img = load(meta_row["path"])
    px = meta_row["px_nm"]
    d111, ok, _ = self_d111(img, (0.17 / px, 0.30 / px), n=256, qmin=100.0)
    r128, r256 = _measure_frame_multi(img, d111, px, qmin_lowest=15.0)
    return dict(meta=meta_row, ok=ok, d111=d111, r128=r128, r256=r256)


def _worker_syn(job):
    kind, mk, idx, cal_entry, seed, dose = job
    rng = np.random.default_rng(seed)
    d0 = cal_entry["d111"]
    px = cal_entry["px_nm"]
    L_range = (1.5 / px, 2.3 / px)
    if kind == "syn_no_ctf":
        clean, _ = polycrystal(2048, d0, rng, n_grains=cal_entry["grains"], L_range=L_range, contrast=cal_entry["contrast"])
    else:
        df_nm = float(rng.choice([-90.0, -60.0, -30.0, 30.0, 60.0, 90.0]))
        clean = polycrystal_ctf(2048, d0, px, rng, df_nm=df_nm, cs_mm=1.0,
                                n_grains=cal_entry["grains"], L_range=L_range, contrast=0.14, df_spread_nm=20.0)
    noisy = poisson(clean, dose, rng)
    r128, r256 = _measure_frame_multi(noisy, d0, px, qmin_lowest=15.0)
    return dict(kind=kind, mag_k=mk, idx=idx, d_true_nm=d0 * px, r128=r128, r256=r256)


def fit_spatial_aniso(img_id, phi_deg, d_nm, y0, x0, tile_size=128, huber_c=1.345, n_iter=30):
    ii = np.asarray(img_id, int)
    phi = np.radians(np.asarray(phi_deg, float))
    y = np.log(np.asarray(d_nm, float))
    yt = (np.asarray(y0, float) + tile_size / 2.0) / 2048.0 - 0.5
    xt = (np.asarray(x0, float) + tile_size / 2.0) / 2048.0 - 0.5
    rt2 = xt ** 2 + yt ** 2

    ids = np.unique(ii)
    col = np.searchsorted(ids, ii)
    X = np.zeros((len(y), len(ids) + 5))
    X[np.arange(len(y)), col] = 1.0
    X[:, -5] = np.cos(2 * phi)
    X[:, -4] = np.sin(2 * phi)
    X[:, -3] = xt
    X[:, -2] = yt
    X[:, -1] = rt2

    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None

    w = np.ones(len(y))
    for _ in range(n_iter):
        sw = np.sqrt(w)
        beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        r = y - X @ beta
        s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-9)
        w = np.minimum(1.0, huber_c * s / np.maximum(np.abs(r), 1e-12))
    return dict(ids=ids, a=beta[:-5], gx=float(beta[-3]), gy=float(beta[-2]), gr=float(beta[-1]))


def evaluate_group(set_label, mk, frames_data, q_grid):
    curve_rows = []
    ii30, ph30, d30, y30, x30 = [], [], [], [], []
    for idx, f in enumerate(frames_data):
        for p in f["r128"]:
            if p["snr"] >= 30.0 and np.isfinite(p["d_gauss128"]):
                ii30.append(idx)
                ph30.append(p["phi"])
                d30.append(p["d_gauss128"])
                y30.append(p["y0"])
                x30.append(p["x0"])
    sp_base = fit_spatial_aniso(ii30, ph30, d30, y30, x30, tile_size=128)

    est_specs = [
        ("gauss128", "r128", "d_gauss128", 128, False),
        ("gauss128_spatial_fixed", "r128", "d_gauss128", 128, "fixed"),
        ("gauss128_spatial_joint", "r128", "d_gauss128", 128, "joint"),
        ("bgsub128", "r128", "d_bgsub128", 128, False),
        ("plane128", "r128", "d_plane128", 128, False),
        ("whframe128", "r128", "d_whframe128", 128, False),
        ("dtft128", "r128", "d_dtft128", 128, False),
        ("dtft256", "r256", "d_dtft256", 256, False),
        ("whframe_dtft256", "r256", "d_whframe_dtft256", 256, False),
        ("gauss256", "r256", "d_gauss256", 256, False),
    ]

    ref30 = {}
    temp = []
    for est_name, r_key, col, tsize, sp_mode in est_specs:
        for qmin in q_grid:
            ii, ph, dd, yy, xx = [], [], [], [], []
            for idx, f in enumerate(frames_data):
                for p in f[r_key]:
                    val = p[col]
                    if p["snr"] >= qmin and np.isfinite(val):
                        if sp_mode == "fixed" and sp_base is not None:
                            yt = (p["y0"] + tsize / 2.0) / 2048.0 - 0.5
                            xt = (p["x0"] + tsize / 2.0) / 2048.0 - 0.5
                            rt2 = xt ** 2 + yt ** 2
                            val = val * np.exp(-(sp_base["gx"] * xt + sp_base["gy"] * yt + sp_base["gr"] * rt2))
                        ii.append(idx)
                        ph.append(p["phi"])
                        dd.append(val)
                        yy.append(p["y0"])
                        xx.append(p["x0"])
            n_peaks = len(dd)
            n_imgs_present = len(set(ii))
            spatial = sp_base if sp_mode == "fixed" else None
            if n_peaks < 10 or n_imgs_present < len(frames_data) or (sp_mode == "fixed" and sp_base is None):
                d_mean = np.nan
            elif sp_mode == "joint":
                spatial = fit_spatial_aniso(ii, ph, dd, yy, xx, tile_size=tsize)
                d_mean = float(np.mean(np.exp(spatial["a"]))) if spatial is not None else np.nan
            else:
                fa = fit_aniso(ii, ph, dd)
                d_mean = float(np.mean(np.exp(fa["a"])))
            if qmin == 30:
                ref30[est_name] = d_mean
            temp.append((est_name, qmin, n_peaks, n_imgs_present, d_mean, spatial))

    for est_name, qmin, n_peaks, n_imgs_present, d_mean, spatial in temp:
        d30_val = ref30.get(est_name, np.nan)
        shift_vs_q30 = 100.0 * (d_mean / d30_val - 1.0) if (np.isfinite(d_mean) and np.isfinite(d30_val)) else np.nan
        curve_rows.append(dict(
            dataset=set_label,
            mag_k=mk,
            variant=est_name,
            qmin=qmin,
            n_peaks=n_peaks,
            n_imgs_valid=n_imgs_present,
            d_mean_nm=round(d_mean, 6) if np.isfinite(d_mean) else np.nan,
            shift_vs_q30_pct=round(shift_vs_q30, 4) if np.isfinite(shift_vs_q30) else np.nan,
            gx_pct=round(100 * spatial["gx"], 4) if spatial else np.nan,
            gy_pct=round(100 * spatial["gy"], 4) if spatial else np.nan,
            gr_pct=round(100 * spatial["gr"], 4) if spatial else np.nan,
        ))
    return curve_rows


def main():
    t0 = time.time()
    cfg = yaml.safe_load(CFG_PATH.read_text())
    C = cfg["r2_q_threshold"]
    out_dir = P1 / cfg["out"] / "q_threshold"
    out_dir.mkdir(parents=True, exist_ok=True)

    sets_cfg = yaml.safe_load((P1 / "configs/E1_sets_v2.yaml").read_text())
    allm = all_meta()
    cert25_metas = sorted(
        {m["path"]: m for b in sets_cfg["cert25"]["blocks"] for m in select(allm, b["groups"], set(b["mags"]))}.values(),
        key=lambda m: m["path"],
    )
    cert26_metas = sorted(
        {m["path"]: m for b in sets_cfg["cert26"]["blocks"] for m in select(allm, b["groups"], set(b["mags"]))}.values(),
        key=lambda m: m["path"],
    )

    print(f"[R2] Measuring Q-curves on {len(cert25_metas)} cert25 + {len(cert26_metas)} cert26 frames...", flush=True)
    with ProcessPoolExecutor(cfg["workers"]) as ex:
        res25 = list(ex.map(_worker_real, cert25_metas))
        res26 = list(ex.map(_worker_real, cert26_metas))

        cal = {int(k): v for k, v in json.loads((P1 / C["calibration"]).read_text()).items()}
        syn_jobs = []
        for kind in ("syn_no_ctf", "syn_ctf"):
            for m_idx, mg in enumerate([800000, 600000, 500000, 400000]):
                for i in range(C["n_syn_per_mag"]):
                    seed = cfg["seed"] + (0 if kind == "syn_no_ctf" else 5000) + 100 * m_idx + i
                    syn_jobs.append((kind, mg // 1000, i, cal[mg], seed, C["syn_dose"]))
        print(f"[R2] Running {len(syn_jobs)} synthetic frames (non-CTF vs CTF-modulated)...", flush=True)
        res_syn = list(ex.map(_worker_syn, syn_jobs))

    all_curves = []
    for label, res_list in (("cert25", res25), ("cert26", res26)):
        by_mk = {}
        for r in res_list:
            by_mk.setdefault(int(r["meta"]["mag"] // 1000), []).append(r)
        for mk, flist in sorted(by_mk.items(), reverse=True):
            all_curves.extend(evaluate_group(label, mk, flist, C["q_grid"]))

    for kind in ("syn_no_ctf", "syn_ctf"):
        by_mk = {}
        for r in [x for x in res_syn if x["kind"] == kind]:
            by_mk.setdefault(r["mag_k"], []).append(r)
        for mk, flist in sorted(by_mk.items(), reverse=True):
            all_curves.extend(evaluate_group(kind, mk, flist, C["q_grid"]))

    write_csv(out_dir / "q_threshold_curves.csv", all_curves)

    adj_rows = []
    for q_hi in (150, 300):
        sub = [r for r in all_curves if r["qmin"] == q_hi]
        by_dm = {}
        for r in sub:
            by_dm.setdefault((r["dataset"], r["mag_k"]), {})[r["variant"]] = r["shift_vs_q30_pct"]
        for (ds, mk), vmap in sorted(by_dm.items(), key=lambda x: (x[0][0], -x[0][1])):
            adj_rows.append(dict(
                dataset=ds,
                mag_k=mk,
                q_compare=q_hi,
                gauss128_pct=vmap.get("gauss128", np.nan),
                spatial_fixed_pct=vmap.get("gauss128_spatial_fixed", np.nan),
                spatial_joint_pct=vmap.get("gauss128_spatial_joint", np.nan),
                bgsub128_pct=vmap.get("bgsub128", np.nan),
                plane128_pct=vmap.get("plane128", np.nan),
                whframe128_pct=vmap.get("whframe128", np.nan),
                dtft128_pct=vmap.get("dtft128", np.nan),
                dtft256_pct=vmap.get("dtft256", np.nan),
                whframe_dtft256_pct=vmap.get("whframe_dtft256", np.nan),
                gauss256_pct=vmap.get("gauss256", np.nan),
            ))
    write_csv(out_dir / "q_threshold_adjudication.csv", adj_rows)
    write_meta(out_dir, CFG_PATH, cfg["seed"], dict(
        module="R2_q_threshold",
        n_curve_rows=len(all_curves),
        runtime_s=round(time.time() - t0, 2),
    ))
    print(f"[R2] Completed in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
