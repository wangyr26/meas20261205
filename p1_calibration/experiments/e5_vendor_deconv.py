import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import gaussian_filter, gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.constants import ROOT as REPO
ROOT = P1
from jlmetro.estimators import find_peaks
from jlmetro.io import all_meta, load, select
from jlmetro.lattice import measure_at_gauss, self_d111
from jlmetro.runmeta import write_meta
from jlmetro.spectral import freq_grid, nps_tile

E1 = yaml.safe_load(open(ROOT / "configs" / "E1_frozen.yaml"))
MAGS = (800e3, 600e3, 500e3, 400e3)
N, FRAC = 128, 0.3
REFL = (1.0, np.sqrt(3) / 2, np.sqrt(3 / 8), np.sqrt(3 / 11), 0.5)
FB = np.linspace(0, 0.5, 65)
FC = 0.5 * (FB[:-1] + FB[1:])
OUT = ROOT / "results" / "E5"
_, _, RG = freq_grid(N)


def flat_radial(img, d111):
    sm = gaussian_filter(img, 4)
    c = []
    for y in range(0, img.shape[0] - N + 1, N):
        for x in range(0, img.shape[1] - N + 1, N):
            s = sm[y:y + N, x:x + N]
            c.append((s.std() / max(s.mean(), 1e-9), y, x))
    c.sort()
    keep = np.ones_like(RG, bool)
    for r in REFL:
        k = 1.0 / (d111 * r)
        keep &= ~((RG > 0.94 * k) & (RG < 1.06 * k))
    idx = np.digitize(RG, FB) - 1
    prof = []
    for _, y, x in c[:max(3, int(len(c) * FRAC))]:
        t = img[y:y + N, x:x + N]
        P = nps_tile(t) / max(t.mean(), 1e-9) ** 2
        prof.append([P[(idx == i) & keep].mean() if ((idx == i) & keep).any() else np.nan for i in range(len(FC))])
    return np.nanmedian(prof, axis=0)


def j_radial(m):
    img = load(m["path"])
    d, ok, _ = self_d111(img, (0.17 / m["px_nm"], 0.30 / m["px_nm"]))
    return dict(group=m["group"], mag=m["mag"], seq=m["seq"], d111=d, prof=flat_radial(img, d))


def pooled_lnH2(sets, rad, g, excl=0.12):
    cols = []
    for (gg, mg), s in sets.items():
        if gg != g:
            continue
        d = np.median([r["d111"] for r in rad if r["group"] == "A26" and r["mag"] == mg])
        lr = np.log(s["R"])
        for r in REFL:
            k = 1.0 / (d * r)
            lr = np.where((FC > (1 - excl) * k) & (FC < (1 + excl) * k), np.nan, lr)
        cols.append(lr - np.nanmean(lr[(FC >= 0.25) & (FC <= 0.30)]))
    med = np.nanmedian(np.array(cols), axis=0)
    ok = np.isfinite(med)
    med = np.interp(FC, FC[ok], med[ok])
    return gaussian_filter1d(med, 1.0)


def h_family(R):
    lr = np.log(R)
    ok = np.isfinite(lr)
    lr_s = np.interp(FC, FC[ok], gaussian_filter1d(np.interp(FC, FC[ok], lr[ok]), 1.0)[ok])
    norm = lr_s[(FC >= 0.25) & (FC <= 0.30)].mean()
    fam = {"measured": np.exp(0.5 * (lr_s - norm))}
    sel = ok & (FC >= 0.25) & (FC <= 0.45)
    for name, order in (("ext1", 1), ("ext2", 2)):
        c = np.polyfit(FC[sel] ** 2, lr[sel], order)
        e = np.polyval(c, FC ** 2)
        lo = FC < 0.25
        h = lr_s.copy()
        h[lo] = e[lo] - (e[(FC >= 0.25) & (FC <= 0.30)].mean() - lr_s[(FC >= 0.25) & (FC <= 0.30)].mean())
        fam[name] = np.exp(0.5 * (h - norm))
    return fam


def apply_radial(img, amp):
    n = img.shape[0]
    f = np.fft.fftfreq(n)
    r = np.hypot(*np.meshgrid(f, f, indexing="ij"))
    H = np.interp(r, FC, amp, left=amp[0], right=amp[-1])
    return np.fft.ifft2(np.fft.fft2(img) * H).real


def j_shift(a):
    m, d111, amps = a
    img = load(m["path"])
    hw = E1["band_halfwidth"]
    pk = find_peaks(img, E1["tile"], E1["tile"] // 2, (d111 * (1 - hw), d111 * (1 + hw)), E1["qmin"], 3)
    k0 = measure_at_gauss(img, pk, E1["tile"])
    out = {}
    for name, amp in amps.items():
        for power in (1, 2):
            k = measure_at_gauss(apply_radial(img, amp ** power), pk, E1["tile"])
            ok = np.isfinite(k) & np.isfinite(k0)
            out[(name, power)] = (100 * float(np.mean(k0[ok] / k[ok] - 1)), int(ok.sum()))
    return m["seq"], out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metas = select(all_meta(), ["A25", "A25b", "A26"], set(MAGS))
    with ProcessPoolExecutor(12) as ex:
        rad = list(ex.map(j_radial, metas))
        sets = {}
        for mg in MAGS:
            p26 = np.nanmedian([r["prof"] for r in rad if r["group"] == "A26" and r["mag"] == mg], axis=0)
            for g in ("A25", "A25b"):
                pr = [r["prof"] for r in rad if r["group"] == g and r["mag"] == mg]
                if pr:
                    sets[(g, mg)] = dict(R=np.nanmedian(pr, axis=0) / p26, n=len(pr))
        jobs, keys = [], []
        for g in ("A25", "A25b"):
            pooled = pooled_lnH2(sets, rad, g)
            for (gg, mg), s in sets.items():
                if gg == g:
                    s["pooled"] = pooled
        for (g, mg), s in sets.items():
            s["fam"] = h_family(s["R"])
            s["fam"]["pooled"] = np.exp(0.5 * s["pooled"])
            for r, m in zip(rad, metas):
                if m["group"] == "A26" and m["mag"] == mg:
                    jobs.append((m, r["d111"], s["fam"]))
                    keys.append((g, mg))
        shifts = list(ex.map(j_shift, jobs))
    rows = []
    for (g, mg), (seq, out) in zip(keys, shifts):
        for (name, pw), (b, n) in out.items():
            rows.append(dict(batch=g, mag_k=int(mg / 1e3), a26_seq=seq, member=name, applied_times=pw, dd_pct=b, n_peaks=n))
    summ = []
    for (g, mg), s in sets.items():
        k111 = 1.0 / np.median([r["d111"] for r in rad if r["group"] == "A26" and r["mag"] == mg])
        for pw in (1, 2):
            v = {name: np.mean([r["dd_pct"] for r in rows if r["batch"] == g and r["mag_k"] == int(mg / 1e3)
                                and r["member"] == name and r["applied_times"] == pw]) for name in s["fam"]}
            amp = {name: float(np.interp(k111, FC, a)) for name, a in s["fam"].items()}
            summ.append(dict(batch=g, mag_k=int(mg / 1e3), n_2025_images=s["n"], k111_cyc_px=k111, applied_times=pw,
                             **{f"dd_{k}_pct": x for k, x in v.items()}, dd_min_pct=min(v.values()), dd_max_pct=max(v.values()),
                             **{f"H_{k}_at_k111": x for k, x in amp.items()}))
    for name, rr in (("shifts.csv", rows), ("summary.csv", summ)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    json.dump({f"{g}_{int(mg / 1e3)}k": dict(f=FC.tolist(), R=s["R"].tolist(),
                                              **{k: v.tolist() for k, v in s["fam"].items()}) for (g, mg), s in sets.items()},
              open(OUT / "transfer.json", "w"))
    write_meta(OUT, None, 0, dict(script="e5_vendor_deconv.py"))
    plot(sets, summ)
    for s in summ:
        print(f"{s['batch']:5s} {s['mag_k']:3d}k x{s['applied_times']} (k111 {s['k111_cyc_px']:.3f} cyc/px, {s['n_2025_images']} imgs): "
              f"Δd/d pooled {s['dd_pooled_pct']:+.3f}%  (measured {s['dd_measured_pct']:+.3f}%  ext1 {s['dd_ext1_pct']:+.3f}%  "
              f"ext2 {s['dd_ext2_pct']:+.3f}%)  -> range [{s['dd_min_pct']:+.3f}, {s['dd_max_pct']:+.3f}]%")


def plot(sets, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    for j, ((g, mg), s) in enumerate(sets.items()):
        ax[0].plot(FC, s["R"] / np.nanmean(s["R"][(FC >= 0.25) & (FC <= 0.30)]), color=f"C{j}", lw=0.8, alpha=0.5)
        for name, ls in (("pooled", "-"), ("measured", (0, (1, 1))), ("ext1", "--"), ("ext2", ":")):
            ax[0].plot(FC, s["fam"][name] ** 2, linestyle=ls, color=f"C{j}", lw=1.6 if name == "pooled" else 0.9,
                       label=f"{g} {int(mg / 1e3)}k" if name == "pooled" else None)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("spatial frequency (cyc/px)")
    ax[0].set_ylabel("|H|² (2025 deconvolved / 2026 raw NPS)")
    ax[0].legend(fontsize=7)
    for j, s in enumerate([x for x in summ if x["applied_times"] == 1]):
        ax[1].errorbar(s["k111_cyc_px"], 0.5 * (s["dd_min_pct"] + s["dd_max_pct"]),
                       yerr=0.5 * (s["dd_max_pct"] - s["dd_min_pct"]), fmt="o", capsize=3, color=f"C{j}",
                       label=f"{s['batch']} {s['mag_k']}k")
    ax[1].axhline(0, color="0.5", lw=0.8)
    ax[1].set_xlabel("Au{111} frequency (cyc/px)")
    ax[1].set_ylabel("Δd/d from the deconvolution (%)")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_E5.png", dpi=150)


if __name__ == "__main__":
    main()
