import numpy as np

_HANN = {}


def hann2(n):
    if n not in _HANN:
        w = np.hanning(n)
        _HANN[n] = np.outer(w, w)
    return _HANN[n]


def freq_grid(n):
    f = np.fft.fftshift(np.fft.fftfreq(n))
    fy, fx = np.meshgrid(f, f, indexing="ij")
    return fy, fx, np.hypot(fx, fy)


def prep_tile(t):
    return (t - t.mean()) * hann2(t.shape[0])


def power(w):
    return np.abs(np.fft.fftshift(np.fft.fft2(w))) ** 2


def dtft_power(w, ky, kx):
    ky, kx = np.atleast_1d(ky), np.atleast_1d(kx)
    ey = np.exp(-2j * np.pi * np.outer(ky, np.arange(w.shape[0])))
    ex = np.exp(-2j * np.pi * np.outer(np.arange(w.shape[1]), kx))
    return np.abs(ey @ w @ ex) ** 2


def tile_origins(shape, n, step):
    H, W = shape
    return [(y0, x0) for y0 in range(0, H - n + 1, step) for x0 in range(0, W - n + 1, step)]


def nps_tile(t):
    return power(prep_tile(t)) / (hann2(t.shape[0]) ** 2).sum()


def radial_profile(P, n_bins=25):
    _, _, r = freq_grid(P.shape[0])
    edges = np.linspace(0, 0.5, n_bins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < n_bins)
    s = np.bincount(idx[ok], P.ravel()[ok], n_bins)
    c = np.bincount(idx[ok], minlength=n_bins)
    return 0.5 * (edges[:-1] + edges[1:]), s / np.maximum(c, 1)


def half_plane(n):
    fy, fx, _ = freq_grid(n)
    return (fy > 0) | ((fy == 0) & (fx > 0))
