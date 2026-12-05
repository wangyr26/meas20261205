import numpy as np
from scipy.ndimage import gaussian_filter

from ..estimators import refine_dtft
from .analytic import ANG_111_111, D200_OVER_D111
from ..spectral import dtft_power, freq_grid, half_plane, power, prep_tile


def grain_tile(n, d_px, rng, L_px, contrast, amorphous=0.08, n_neighbours=3):
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    c = (n - 1) / 2
    img = np.zeros((n, n))
    k111, k200 = 1.0 / d_px, 1.0 / (d_px * D200_OVER_D111)
    for g in range(1 + n_neighbours):
        cy, cx = (c, c) if g == 0 else rng.uniform(0, n, 2)
        L = L_px if g == 0 else rng.uniform(0.5, 1.5) * L_px
        th = rng.uniform(0, 180)
        env = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * L ** 2))
        for k, ang, a in ((k111, th, 1.0), (k111, th + ANG_111_111, 1.0),
                          (k200, th + ANG_111_111 / 2 + 90.0, rng.uniform(0.5, 1.0))):
            ky, kx = k * np.sin(np.radians(ang)), k * np.cos(np.radians(ang))
            img += contrast * env * a * np.cos(2 * np.pi * (ky * (yy - c) + kx * (xx - c)) + rng.uniform(0, 2 * np.pi))
    if amorphous > 0:
        a = gaussian_filter(rng.normal(size=(n, n)), 1.5)
        img += amorphous * a / a.std()
    return np.clip(1.0 + img, 0.05, None)


_RING_CACHE = {}


def _band(n, d_lo, d_hi):
    key = (n, d_lo, d_hi)
    if key not in _RING_CACHE:
        fy, fx, r = freq_grid(n)
        _RING_CACHE[key] = ((r >= 1.0 / d_hi) & (r <= 1.0 / d_lo) & half_plane(n), fy, fx, r)
    return _RING_CACHE[key]


def coarse_peak(w, d_lo, d_hi):
    n = w.shape[0]
    band, fy, fx, r = _band(n, d_lo, d_hi)
    P = power(w)
    i = np.flatnonzero(band.ravel())[np.argmax(P.ravel()[band.ravel()])]
    ky, kx = fy.ravel()[i], fx.ravel()[i]
    ring = np.abs(r - np.hypot(ky, kx)) < 1.5 / n
    return (float(ky), float(kx)), float(P.ravel()[i] / np.median(P[ring]))


def sample(rng, cfg, with_dtft=True):
    n = cfg["tile"]
    d_lo, d_hi = cfg["d_px"]
    d = rng.uniform(d_lo, d_hi)
    L = rng.uniform(*cfg["L_px"])
    contrast = rng.uniform(*cfg["contrast"])
    dose = float(np.exp(rng.uniform(np.log(cfg["dose"][0]), np.log(cfg["dose"][1]))))
    clean = grain_tile(n, d, rng, L, contrast, amorphous=cfg["amorphous"], n_neighbours=cfg["neighbours"])
    noisy = rng.poisson(dose * clean).astype(np.float32)
    wn = prep_tile(noisy.astype(np.float64))
    k0, q = coarse_peak(wn, d_lo, d_hi)
    est = refine_dtft(wn, *k0) if with_dtft else None
    d_dtft = 1.0 / np.hypot(*est) if est is not None else np.nan
    return dict(tile=noisy, ky0=k0[0], kx0=k0[1], d_true=d, dose=dose, L=L, contrast=contrast, q=q, d_dtft=d_dtft)


def check_band(d_px):
    lo, hi = d_px
    return hi * D200_OVER_D111 < lo


__all__ = ["grain_tile", "coarse_peak", "sample", "check_band", "dtft_power"]
