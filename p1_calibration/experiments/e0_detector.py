import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import P1, SRC
sys.path.insert(0, str(SRC))
from jlmetro.constants import ROOT as REPO
ROOT = P1
from jlmetro.dose import fit_ptc, thin, to_quanta
from jlmetro.io import all_meta, load, select
from jlmetro.spectral import freq_grid, nps_tile, radial_profile

N, FRAC, SEED = 128, 0.3, 20261106
OUT = ROOT / "results" / "E0"
OUT.mkdir(parents=True, exist_ok=True)
_, _, R = freq_grid(N)
BANDS = {"hf": (0.42, 0.50), "mid": (0.30, 0.42), "low": (0.15, 0.25)}
MASK = {k: (R >= a) & (R < b) for k, (a, b) in BANDS.items()}


def flat_tiles(img):
    sm = gaussian_filter(img, 4)
    c = []
    for y in range(0, img.shape[0] - N + 1, N):
        for x in range(0, img.shape[1] - N + 1, N):
            s = sm[y:y + N, x:x + N]
            c.append((s.std() / max(s.mean(), 1e-9), y, x))
    c.sort()
    return [(y, x) for _, y, x in c[:max(3, int(len(c) * FRAC))]]


tiles, imgs = [], []
for i, m in enumerate(select(all_meta(), ["A26", "M26"])):
    a = load(m["path"])
    prof = []
    for y, x in flat_tiles(a):
        t = a[y:y + N, x:x + N]
        P = nps_tile(t)
        tiles.append(dict(img=i, group=m["group"], mag=m["mag"], mean=t.mean(),
                          **{k: P[v].mean() for k, v in MASK.items()}))
        prof.append(radial_profile(P)[1])
    imgs.append(dict(i=i, group=m["group"], mag=m["mag"], seq=m["seq"], path=m["path"],
                     p001=float(np.percentile(a, 0.01)), vmin=float(a.min()), mean=float(a.mean()),
                     nps=np.median(prof, axis=0)))
mean = np.array([t["mean"] for t in tiles])
var = np.array([t["hf"] for t in tiles])
img_of = np.array([t["img"] for t in tiles])
print(f"{len(tiles)} flat tiles from {len(imgs)} images; mean {mean.min():.0f}-{mean.max():.0f} counts")

res = {"n_tiles": len(tiles), "n_images": len(imgs), "band_hf_cyc_px": BANDS["hf"]}
rng = np.random.default_rng(SEED)
grp = np.array([t["group"] for t in tiles])
mag = np.array([t["mag"] for t in tiles])
SUBSETS = {"all": np.ones(len(tiles), bool), "A26": grp == "A26", "A26+M26>=100k": (grp == "A26") | (mag >= 100e3)}
for sub, msk in SUBSETS.items():
    for name, quad in [("linear", False), ("quadratic", True)]:
        f = fit_ptc(mean[msk], var[msk], quad)
        boot = []
        ids = np.unique(img_of[msk])
        for _ in range(500):
            pick = rng.choice(ids, len(ids))
            sel = np.concatenate([np.flatnonzero((img_of == j) & msk) for j in pick])
            boot.append(fit_ptc(mean[sel], var[sel], quad))
        for key in ("g", "c", "k"):
            v = np.array([b[key] for b in boot])
            f[key + "_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        f["mean_range"] = [float(mean[msk].min()), float(mean[msk].max())]
        res[f"{sub}_{name}"] = f
        print(f"PTC {sub:14s} {name:9s}: g={f['g']:.4f} [{f['g_ci95'][0]:.4f},{f['g_ci95'][1]:.4f}]  "
              f"c={f['c']:.2f} [{f['c_ci95'][0]:.2f},{f['c_ci95'][1]:.2f}]  PRNU² k={f['k']:.1e}  "
              f"R²={f['r2']:.4f}  rel.rms={100 * f['rel_rms']:.1f}%  (n={msk.sum()}, mean {f['mean_range'][0]:.0f}-{f['mean_range'][1]:.0f})")
res["linear"] = res["A26_linear"]

print("per group/magnification (var/mean in the hf band, and mid/hf, low/hf NPS ratios):")
res["per_set"] = {}
for key in sorted({(t["group"], t["mag"]) for t in tiles}, key=lambda z: (z[0], -z[1])):
    sel = np.array([(t["group"], t["mag"]) == key for t in tiles])
    mid_hf = np.median([t["mid"] / t["hf"] for t, s in zip(tiles, sel) if s])
    low_hf = np.median([t["low"] / t["hf"] for t, s in zip(tiles, sel) if s])
    r = dict(n=int(sel.sum()), mean=float(mean[sel].mean()), var_over_mean=float(np.median(var[sel] / mean[sel])),
             mid_over_hf=float(mid_hf), low_over_hf=float(low_hf))
    res["per_set"][f"{key[0]}_{int(key[1] / 1e3)}k"] = r
    print(f"  {key[0]} {int(key[1] / 1e3):5d}k n={r['n']:3d} mean={r['mean']:7.1f} var/mean={r['var_over_mean']:.4f} "
          f"mid/hf={mid_hf:.2f} low/hf={low_hf:.2f}")

print("offset bound (an offset cannot exceed the darkest pixels):")
res["offset_bound"] = {}
for mg in sorted({im["mag"] for im in imgs if im["group"] == "A26"}, reverse=True):
    ii = [im for im in imgs if im["group"] == "A26" and im["mag"] == mg]
    b = min(im["p001"] for im in ii)
    mu = np.mean([im["mean"] for im in ii])
    g = res["linear"]["g"]
    res["offset_bound"][f"{int(mg / 1e3)}k"] = dict(p0_01=b, mean=mu, neq_if_o0=mu / g, neq_if_o_max=(mu - b) / g)
    print(f"  A26 {int(mg / 1e3):5d}k: 0.01th pct {b:.0f}, mean {mu:.0f} -> NEQ/px {mu / g:.0f} (o=0) .. {(mu - b) / g:.0f} (o={b:.0f})")

print("thinning check (2026 A26 800k, o=0): var/mean of the hf band in quanta units should be ≈1 for every p")
res["thinning_check"] = {}
m800 = [im for im in imgs if im["group"] == "A26" and im["mag"] == 800e3]
for p in [1.0, 0.1, 0.01]:
    vm = []
    for im in m800:
        q = to_quanta(load(im["path"]), res["linear"]["g"]).astype(float)
        q = q if p == 1 else thin(q.astype(np.int64), p, rng).astype(float)
        for y, x in flat_tiles(q)[:20]:
            t = q[y:y + N, x:x + N]
            vm.append(nps_tile(t)[MASK["hf"]].mean() / t.mean())
    res["thinning_check"][str(p)] = float(np.median(vm))
    print(f"  p={p:<5}: median var/mean = {np.median(vm):.3f}")
f_c = radial_profile(nps_tile(np.zeros((N, N))))[0]
res["nps_shape"] = {}
for key in sorted({(im["group"], im["mag"]) for im in imgs}, key=lambda z: (z[0], -z[1])):
    prof = np.median([im["nps"] for im in imgs if (im["group"], im["mag"]) == key], axis=0)
    hf = prof[(f_c >= 0.42)].mean()
    res["nps_shape"][f"{key[0]}_{int(key[1] / 1e3)}k"] = (prof / hf).tolist()
res["nps_f"] = f_c.tolist()
json.dump(res, open(OUT / "ptc_nps.json", "w"), indent=1, default=float)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for grp, mk in [("A26", "o"), ("M26", "s")]:
    s = np.array([t["group"] == grp for t in tiles])
    ax[0].loglog(mean[s], var[s], mk, ms=2, alpha=0.4, label=grp)
xx = np.logspace(np.log10(mean.min()), np.log10(mean.max()), 100)
for name, ls in [("linear", "-"), ("quadratic", "--")]:
    f = res[name]
    ax[0].loglog(xx, f["g"] * xx + f["c"] + f["k"] * xx ** 2, "k" + ls, lw=1,
                 label=f"{name}: g={f['g']:.4f}, R²={f['r2']:.3f}")
ax[0].set_xlabel("tile mean (counts)")
ax[0].set_ylabel("noise variance, 0.42–0.50 cyc/px (counts²)")
ax[0].legend(fontsize=7)
for k, v in res["nps_shape"].items():
    ax[1].plot(f_c, v, label=k, lw=1)
ax[1].axhline(1, color="0.5", lw=0.8)
ax[1].set_ylim(0, 3)
ax[1].set_xlabel("spatial frequency (cyc/px)")
ax[1].set_ylabel("NPS / NPS(0.42–0.50)")
ax[1].legend(fontsize=6, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "fig_ptc_nps.png", dpi=150)
print(f"-> {OUT}")
