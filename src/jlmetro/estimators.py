import numpy as np

from .spectral import dtft_power, freq_grid, half_plane, power, prep_tile, tile_origins

_G = np.arange(-2, 3)
_U, _V = np.meshgrid(_G, _G, indexing="ij")
_A = np.c_[np.ones(25), _U.ravel(), _V.ravel(), _U.ravel() ** 2, _V.ravel() ** 2, (_U * _V).ravel()]
_A_PINV = np.linalg.pinv(_A)


def refine_dtft(w, ky0, kx0, max_shift_bins=1.5, tol=2e-7, max_iter=80):
    n = w.shape[0]
    h = 0.5 / n
    ky, kx = float(ky0), float(kx0)
    for _ in range(max_iter):
        P = dtft_power(w, ky + _G * h, kx + _G * h)
        if not np.all(P > 0):
            return None
        c = _A_PINV @ np.log(P).ravel()
        H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
        if np.linalg.eigvalsh(H).max() < 0:
            u, v = np.linalg.solve(H, -c[1:3])
        else:
            i = int(np.argmax(P))
            u, v = _U.ravel()[i], _V.ravel()[i]
        u, v = float(np.clip(u, -2, 2)), float(np.clip(v, -2, 2))
        ky += u * h
        kx += v * h
        if np.hypot(ky - ky0, kx - kx0) > max_shift_bins / n:
            return None
        if max(abs(u), abs(v)) < 0.5:
            if h < tol:
                return ky, kx
            h /= 4.0
    return None


def peak_width2(w, ky, kx, h_bins=0.25):
    n = w.shape[0]
    h = h_bins / n
    P = dtft_power(w, ky + _G * h, kx + _G * h)
    if not np.all(P > 0):
        return np.nan
    c = _A_PINV @ np.log(P).ravel()
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]]) / h ** 2
    k = np.hypot(ky, kx)
    u = np.array([ky, kx]) / k
    hrr = u @ H @ u
    return float(-2.0 / hrr) if hrr < 0 else np.nan


def refine_quad_v0(logP, iy, ix):
    sub = logP[iy - 2:iy + 3, ix - 2:ix + 3]
    if sub.shape != (5, 5):
        return None
    w = np.exp(-(_U ** 2 + _V ** 2) / 2.0).ravel()
    c, *_ = np.linalg.lstsq(_A * w[:, None], sub.ravel() * w, rcond=None)
    H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
    if np.any(np.linalg.eigvalsh(H) >= 0):
        return None
    dy, dx = np.linalg.solve(H, -c[1:3])
    if abs(dx) > 1 or abs(dy) > 1:
        return None
    return dy, dx


def find_peaks(img, n, step, period_px, min_snr=100.0, max_per_tile=3, suppress_bins=3):
    _, _, r = freq_grid(n)
    lo, hi = period_px
    ring = (r > 1.0 / hi) & (r < 1.0 / lo) & half_plane(n)
    out = []
    for y0, x0 in tile_origins(img.shape, n, step):
        w = prep_tile(img[y0:y0 + n, x0:x0 + n])
        P = power(w)
        bg = np.median(P[ring])
        Pm = np.where(ring, P, 0.0)
        for _ in range(max_per_tile):
            iy, ix = np.unravel_index(int(np.argmax(Pm)), P.shape)
            snr = P[iy, ix] / bg if bg > 0 else 0.0
            if snr < min_snr:
                break
            s = suppress_bins
            Pm[max(0, iy - s):iy + s + 1, max(0, ix - s):ix + s + 1] = 0.0
            if P[iy, ix] < P[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2].max():
                continue
            res = refine_dtft(w, (iy - n // 2) / n, (ix - n // 2) / n)
            if res is not None and lo < 1.0 / np.hypot(*res) < hi:
                out.append(dict(y0=y0, x0=x0, ky=res[0], kx=res[1], snr=float(snr)))
    return out


def measure_at(img, peaks, n, max_shift_bins=1.5):
    k = np.full(len(peaks), np.nan)
    key, w = None, None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            w = prep_tile(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n])
        res = refine_dtft(w, p["ky"], p["kx"], max_shift_bins)
        if res is not None:
            k[i] = np.hypot(*res)
    return k


def peaks_k(peaks):
    return np.array([np.hypot(p["ky"], p["kx"]) for p in peaks])


def _fixed_point(fun, g0, n_iter=10, tol=1e-8):
    g = np.asarray(g0, float)
    out = fun(g)
    if out is None:
        return None
    r = np.asarray(out) - g
    lam = 1.0
    for _ in range(n_iter):
        if np.hypot(*r) < tol:
            return g
        g_new = g + lam * r
        out = fun(g_new)
        if out is None:
            return None
        r_new = np.asarray(out) - g_new
        dg = g_new - g
        one_minus_f = float(np.dot(r - r_new, dg) / max(np.dot(dg, dg), 1e-30))
        lam = 1.0 / one_minus_f if 0.05 < one_minus_f < 5 else 1.0
        g, r = g_new, r_new
    return g + lam * r


def _centroid_once(P, g, sigma_k):
    m = P.shape[0]
    h = int(np.ceil(4 * sigma_k * m)) + 1
    cy, cx = int(round(g[0] * m)) + m // 2, int(round(g[1] * m)) + m // 2
    if cy - h < 0 or cx - h < 0 or cy + h + 1 > m or cx + h + 1 > m:
        return None
    sub = P[cy - h:cy + h + 1, cx - h:cx + h + 1]
    gy = (np.arange(cy - h, cy + h + 1) - m // 2) / m
    gx = (np.arange(cx - h, cx + h + 1) - m // 2) / m
    W = np.exp(-((gy[:, None] - g[0]) ** 2 + (gx[None, :] - g[1]) ** 2) / sigma_k ** 2) * sub
    s = W.sum()
    if not s > 0:
        return None
    return float((W.sum(1) * gy).sum() / s), float((W.sum(0) * gx).sum() / s)


def refine_centroid(P, ky0, kx0, sigma_k):
    r = _fixed_point(lambda g: _centroid_once(P, g, sigma_k), (ky0, kx0))
    if r is None or np.hypot(r[0] - ky0, r[1] - kx0) > 2 * sigma_k:
        return None
    return float(r[0]), float(r[1])


def measure_at_centroid(img, peaks, n, sigma_rel, pad=4):
    from .lattice import padded_power
    k = np.full(len(peaks), np.nan)
    key, P = None, None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            P = padded_power(prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float)), pad)
        r = refine_centroid(P, p["ky"], p["kx"], sigma_rel * np.hypot(p["ky"], p["kx"]))
        if r is not None:
            k[i] = np.hypot(*r)
    return k


def _gpa_once(W, f, n, g, sigma_k, amp_frac, inner):
    M = np.exp(-((f[:, None] - g[0]) ** 2 + (f[None, :] - g[1]) ** 2) / (2 * sigma_k ** 2))
    z = np.fft.ifft2(W * M)
    a0, a1 = int(n * (1 - inner) / 2), int(n * (1 + inner) / 2)
    zc = z[a0:a1, a0:a1]
    sel = np.abs(zc) >= amp_frac * np.abs(zc).max()
    sx, sy = sel[:, 1:] & sel[:, :-1], sel[1:, :] & sel[:-1, :]
    if sx.sum() < 20 or sy.sum() < 20:
        return None
    gx = np.angle(zc[:, 1:] * np.conj(zc[:, :-1]))[sx].mean() / (2 * np.pi)
    gy = np.angle(zc[1:, :] * np.conj(zc[:-1, :]))[sy].mean() / (2 * np.pi)
    return float(gy), float(gx)


def gpa_phase_k(w, ky, kx, sigma_k, amp_frac=0.5, inner=0.5):
    n = w.shape[0]
    f = np.fft.fftfreq(n)
    W = np.fft.fft2(w)
    r = _fixed_point(lambda g: _gpa_once(W, f, n, g, sigma_k, amp_frac, inner), (ky, kx))
    if r is None or np.hypot(r[0] - ky, r[1] - kx) > 2 * sigma_k:
        return None
    return float(r[0]), float(r[1])


def measure_at_gpa(img, peaks, n, sigma_rel, amp_frac=0.5):
    k = np.full(len(peaks), np.nan)
    key, w = None, None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            w = prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float))
        r = gpa_phase_k(w, p["ky"], p["kx"], sigma_rel * np.hypot(p["ky"], p["kx"]), amp_frac)
        if r is not None:
            k[i] = np.hypot(*r)
    return k
