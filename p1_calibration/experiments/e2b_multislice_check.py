import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import csv
import multiprocessing as mp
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

warnings.filterwarnings("ignore")
CFG_PATH = ROOT / "configs" / "E2b.yaml"
PX400 = 0.36075


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def particle(spec, a_A, box_A):
    from ase.lattice.cubic import FaceCenteredCubic
    D = 10 * spec["D"]
    t = 10 * spec.get("t", spec["D"])
    rep_xy = a_A * np.sqrt(2), a_A
    size = (int(D / rep_xy[0]) + 3, int(D / rep_xy[1]) + 3, int(t / (a_A * np.sqrt(2))) + 3)
    at = FaceCenteredCubic(directions=[[1, -1, 0], [0, 0, 1], [-1, -1, 0]], symbol="Au", size=size,
                           latticeconstant=a_A)
    p = at.positions
    c = p.mean(0)
    if spec["kind"] == "sphere":
        keep = np.linalg.norm(p - c, axis=1) < D / 2
    else:
        keep = (np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) < D / 2) & (np.abs(p[:, 2] - c[2]) < t / 2)
    at = at[keep]
    at.positions -= at.positions.min(0)
    thick = float(at.positions[:, 2].max()) + 2.0
    at.set_cell([box_A, box_A, thick])
    at.center(axis=(0, 1))
    at.center(axis=2, vacuum=1.0)
    at.set_cell([box_A, box_A, at.cell.lengths()[2]])
    return at


def chi_env(k2, df_A, cs_A, lam, fs_A, alpha):
    k = np.sqrt(k2)
    chi = np.pi * lam * df_A * k2 + 0.5 * np.pi * cs_A * lam ** 3 * k2 ** 2
    et = np.exp(-0.5 * (np.pi * lam * fs_A) ** 2 * k2 ** 2)
    es = np.exp(-(np.pi * alpha) ** 2 * (df_A * lam * k + cs_A * lam ** 3 * k ** 3) ** 2)
    return np.exp(-1j * chi) * et * es


def fcrop(F, m):
    n = F.shape[0]
    s = np.fft.fftshift(F)
    c = n // 2
    out = s[c - m // 2:c - m // 2 + m, c - m // 2:c - m // 2 + m]
    return np.fft.ifftshift(out) * (m * m) / (n * n)


def measure(img, k_init, tiles, ests):
    from jlmetro.estimators import refine_dtft
    from jlmetro.lattice import padded_power, refine_gauss_fft
    from jlmetro.spectral import prep_tile
    n = img.shape[0]
    out = {}
    for N in tiles:
        c = n // 2
        w = prep_tile(img[c - N // 2:c + N // 2, c - N // 2:c + N // 2])
        P = padded_power(w) if "gauss" in ests else None
        for est in ests:
            bs = []
            for ky, kx in k_init:
                r = refine_dtft(w, ky, kx) if est == "dtft" else refine_gauss_fft(P, ky, kx)
                bs.append(np.hypot(ky, kx) / np.hypot(*r) - 1 if r is not None else np.nan)
            out[(N, est)] = bs
    return out


def w_particle(spec, cfg):
    import abtem
    from abtem.core.energy import energy2sigma, energy2wavelength
    from scipy import fft as sfft
    abtem.config.set({"device": "cpu", "local_diagnostics.progress_bar": False})
    a_A = 10 * cfg["a_nm"]
    m400 = cfg["box_px_400k"]
    box = m400 * PX400
    nf = m400 * cfg["fine_factor"]
    t0 = time.time()
    at = particle(spec, a_A, box)
    pot = abtem.Potential(at, gpts=(nf, nf), slice_thickness=cfg["slice_A"], projection="infinite",
                          parametrization="lobato")
    psi = abtem.PlaneWave(energy=cfg["energy_eV"]).multislice(pot).compute().array.astype(np.complex128)
    vp = pot.project().compute().array.astype(np.float64)
    lam, sig = energy2wavelength(cfg["energy_eV"]), energy2sigma(cfg["energy_eV"])
    th = cfg["fft_threads"]
    Psi = sfft.fft2(psi, workers=th)
    Wp = sfft.fft2(1j * sig * vp, workers=th)
    f = np.fft.fftfreq(nf, d=box / nf)
    k2 = f[:, None] ** 2 + f[None, :] ** 2
    d = cfg["df_nm"]
    dfs = np.arange(d["start"], d["stop"] + 1e-9, d["step"])
    g = [(np.sqrt(2) / a_A, 1 / a_A), (np.sqrt(2) / a_A, -1 / a_A)]
    samp = {"400k": m400, "800k": 2 * m400}
    rows = []
    for cs in cfg["cs_mm"]:
        for df in dfs:
            H = chi_env(k2, 10 * df, cs * 1e7, lam, 10 * cfg["focal_spread_nm"], 1e-3 * cfg["alpha_mrad"])
            I_ms = np.abs(sfft.ifft2(Psi * H, workers=th)) ** 2
            I_wp = 1 + 2 * sfft.ifft2(Wp * H, workers=th).real
            for model, I in (("MS", I_ms), ("WPOA", I_wp)):
                FI = sfft.fft2(I, workers=th)
                for sname, m in samp.items():
                    img = sfft.ifft2(fcrop(FI, m), workers=th).real
                    px = box / m
                    kin = [(gy * px, gx * px) for gy, gx in g]
                    res = measure(img, kin, cfg["windows"][sname], cfg["estimators"])
                    contrast = float(img[m // 2 - m // 8:m // 2 + m // 8, m // 2 - m // 8:m // 2 + m // 8].std() / img.mean())
                    for (N, est), bs in res.items():
                        rows.append(dict(particle=f"{spec['kind']} D{spec['D']}" + (f" t{spec['t']}" if "t" in spec else ""),
                                         n_atoms=len(at), cs_mm=cs, df_nm=float(df), model=model, sampling=sname,
                                         tile=N, est=est, b1=100 * bs[0], b2=100 * bs[1],
                                         b_mean=100 * np.nanmean(bs) if np.isfinite(bs).any() else np.nan,
                                         contrast=contrast))
    return rows, f"{spec} {len(at)} atoms, {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(CFG_PATH))
    if a.smoke:
        cfg.update(cfg["smoke"])
    out = ROOT / "results" / ("E2b_smoke" if a.smoke else "E2b")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(min(cfg["workers"], len(cfg["particles"])), mp_context=mp.get_context("spawn")) as ex:
        for r, msg in ex.map(w_particle, cfg["particles"], [cfg] * len(cfg["particles"])):
            rows += r
            log("  " + msg)
    with open(out / "per_condition.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = summarize(rows)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    from jlmetro.runmeta import write_meta
    write_meta(out, CFG_PATH, cfg["seed"], dict(smoke=a.smoke, runtime_s=round(time.time() - t0)))
    for s in summ:
        if s["est"] == "dtft":
            log(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items()))
    plot(rows, out)
    log(f"done in {time.time() - t0:.0f}s -> {out}")


def summarize(rows):
    out = []
    keys = dict.fromkeys((r["particle"], r["cs_mm"], r["sampling"], r["tile"], r["est"]) for r in rows)
    for key in keys:
        rr = [r for r in rows if (r["particle"], r["cs_mm"], r["sampling"], r["tile"], r["est"]) == key]
        ms = {r["df_nm"]: r["b_mean"] for r in rr if r["model"] == "MS"}
        wp = {r["df_nm"]: r["b_mean"] for r in rr if r["model"] == "WPOA"}
        dfs = sorted(ms)
        a, b = np.array([ms[x] for x in dfs]), np.array([wp[x] for x in dfs])
        diff = a - b
        ok = np.isfinite(diff)
        out.append(dict(particle=key[0], cs_mm=key[1], sampling=key[2], tile=key[3], est=key[4],
                        n_df=int(ok.sum()),
                        MS_min=float(np.nanmin(a)), MS_max=float(np.nanmax(a)), MS_mean=float(np.nanmean(a)),
                        WPOA_min=float(np.nanmin(b)), WPOA_max=float(np.nanmax(b)), WPOA_mean=float(np.nanmean(b)),
                        diff_mean=float(np.nanmean(diff)), diff_absmax=float(np.nanmax(np.abs(diff))),
                        diff_rms=float(np.sqrt(np.nanmean(diff ** 2))),
                        corr=float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 else np.nan))
    return out


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = list(dict.fromkeys(r["particle"] for r in rows))
    css = sorted({r["cs_mm"] for r in rows})
    fig, ax = plt.subplots(len(css), len(parts), figsize=(3.0 * len(parts), 2.6 * len(css)), squeeze=False,
                           sharex=True, sharey=True)
    for i, cs in enumerate(css):
        for j, p in enumerate(parts):
            a = ax[i][j]
            for model, ls in (("MS", "-"), ("WPOA", "--")):
                rr = sorted([r for r in rows if r["particle"] == p and r["cs_mm"] == cs and r["model"] == model
                             and r["sampling"] == "400k" and r["tile"] == 128 and r["est"] == "dtft"],
                            key=lambda r: r["df_nm"])
                a.plot([r["df_nm"] for r in rr], [r["b_mean"] for r in rr], ls, marker=".", label=model)
            a.axhline(0, color="0.5", lw=0.7)
            a.set_title(f"{p}, Cs {cs} mm", fontsize=8)
            if j == 0:
                a.set_ylabel("{111} Δd/d (%)")
            if i == len(css) - 1:
                a.set_xlabel("defocus (nm)")
    ax[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_E2b.png", dpi=150)


if __name__ == "__main__":
    main()
