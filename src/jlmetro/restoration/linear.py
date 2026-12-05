import numpy as np
from scipy.ndimage import gaussian_filter


def gauss(img, sigma):
    return gaussian_filter(img, sigma, mode="reflect")


def _apply_radial(img, H_of_k, pad=64):
    x = np.pad(np.asarray(img, float), pad, mode="reflect")
    fy = np.fft.fftfreq(x.shape[0])[:, None]
    fx = np.fft.rfftfreq(x.shape[1])[None, :]
    H = H_of_k(np.hypot(fy, fx))
    y = np.fft.irfft2(np.fft.rfft2(x) * H, s=x.shape)
    return y[pad:-pad, pad:-pad]


def wiener_gauss_H(k, sigma, alpha):
    G = np.exp(-2 * np.pi ** 2 * sigma ** 2 * k ** 2)
    return G / (G ** 2 + alpha) * (1 + alpha)


def wiener(img, sigma, alpha):
    return _apply_radial(img, lambda k: wiener_gauss_H(k, sigma, alpha))


def ring_mask_H(k, k_lo, k_hi, taper, keep_dc_k=0.0):
    H = np.zeros_like(k)
    H[(k >= k_lo) & (k <= k_hi)] = 1.0
    lo = (k > k_lo - taper) & (k < k_lo)
    H[lo] = 0.5 - 0.5 * np.cos(np.pi * (k[lo] - (k_lo - taper)) / taper)
    hi = (k > k_hi) & (k < k_hi + taper)
    H[hi] = 0.5 + 0.5 * np.cos(np.pi * (k[hi] - k_hi) / taper)
    if keep_dc_k > 0:
        H = np.maximum(H, (k < keep_dc_k).astype(float))
    return H


def bragg_ring(img, d111_px, halfwidth=0.25, taper_frac=0.10):
    k111 = 1.0 / d111_px
    k200 = k111 / 0.8660254
    lo, hi = k111 * (1 - halfwidth), k200 * (1 + halfwidth)
    tap = taper_frac * k111
    return _apply_radial(img, lambda k: ring_mask_H(k, lo, hi, tap, keep_dc_k=0.5 * tap))
