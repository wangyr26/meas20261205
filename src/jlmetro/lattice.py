import warnings

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks as find_peaks_1d

from .estimators import find_peaks, peaks_k
from .spectral import prep_tile

ANG_111_111 = 70.53
ANG_111_200 = 54.74
RATIO_200_111 = np.sqrt(3) / 2


def self_d111(img, d_range_px, n=256, qmin=100.0, min_peaks=30, bw=0.008):
    for q in (qmin, qmin / 3):
        pk = find_peaks(img, n, n // 2, d_range_px, q, 4)
        if len(pk) >= min_peaks:
            break
    if len(pk) < 10:
        return np.nan, False, len(pk)
    x = np.log(1.0 / peaks_k(pk))
    grid = np.linspace(np.log(d_range_px[0]), np.log(d_range_px[1]), 800)
    dens = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2).sum(1)
    lr = np.log(RATIO_200_111)
    best = None
    for i in sorted(find_peaks_1d(dens)[0], key=lambda j: -dens[j]):
        up = np.abs(grid - (grid[i] - lr)) <= 0.015
        if up.any() and dens[up].max() >= 0.3 * dens[i]:
            continue
        win = np.abs(grid - (grid[i] + lr)) <= 0.015
        if win.any() and dens[win].max() >= 0.03 * dens[i]:
            best = grid[i]
            break
    ok = best is not None
    c = best if ok else grid[int(np.argmax(dens))]
    for _ in range(5):
        c = np.median(x[np.abs(x - c) <= 0.063])
    return float(np.exp(c)), ok, len(pk)


def _line_angle(p):
    return np.degrees(np.arctan2(p["ky"], p["kx"])) % 180.0


def _line_dist(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def lattice_peaks(img, d111_px, n=256, step=128, qmin=30.0, band_halfwidth=0.065, tol_deg=3.0):
    hw = band_halfwidth
    d2 = RATIO_200_111 * d111_px
    recs = [dict(p, band="111") for p in find_peaks(img, n, step, (d111_px * (1 - hw), d111_px * (1 + hw)), qmin, 3)]
    recs += [dict(p, band="200") for p in find_peaks(img, n, step, (d2 * (1 - hw), d2 * (1 + hw)), qmin, 2)]
    tiles = {}
    for p in recs:
        p["zone"] = False
        tiles.setdefault((p["y0"], p["x0"]), []).append(p)
    for ps in tiles.values():
        a = [p for p in ps if p["band"] == "111"]
        b = [p for p in ps if p["band"] == "200"]
        for i in range(len(a)):
            for j in range(i + 1, len(a)):
                if abs(_line_dist(_line_angle(a[i]), _line_angle(a[j])) - ANG_111_111) > tol_deg:
                    continue
                for c in b:
                    if all(abs(_line_dist(_line_angle(c), _line_angle(x)) - ANG_111_200) <= tol_deg for x in (a[i], a[j])):
                        a[i]["zone"] = a[j]["zone"] = c["zone"] = True
    return recs


def _gauss2(X, A, y0, x0, sy, sx, B):
    y, x = X
    return A * np.exp(-0.5 * (((y - y0) / sy) ** 2 + ((x - x0) / sx) ** 2)) + B


def padded_power(w, pad=2):
    m = w.shape[0] * pad
    return np.abs(np.fft.fftshift(np.fft.fft2(w, s=(m, m)))) ** 2


def refine_gauss_fft(P, ky0, kx0, pad=2, half=3):
    m = P.shape[0]
    cy, cx = int(round(ky0 * m)) + m // 2, int(round(kx0 * m)) + m // 2
    sub = P[cy - pad:cy + pad + 1, cx - pad:cx + pad + 1]
    if sub.shape != (2 * pad + 1, 2 * pad + 1):
        return None
    dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    cy, cx = cy - pad + dy, cx - pad + dx
    patch = P[cy - half:cy + half + 1, cx - half:cx + half + 1]
    if patch.shape != (2 * half + 1, 2 * half + 1):
        return None
    patch = patch / patch.max()
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            p, _ = curve_fit(_gauss2, (yy.ravel(), xx.ravel()), patch.ravel(),
                             p0=(patch.max() - patch.min(), 0, 0, pad, pad, patch.min()), maxfev=2000)
    except (RuntimeError, ValueError):
        return None
    if abs(p[1]) > half or abs(p[2]) > half:
        return None
    return (cy + p[1] - m // 2) / m, (cx + p[2] - m // 2) / m


def period_realspace(t, ky, kx, n_fringes=10, strip_periods=2.0, step_px=0.25):
    n = t.shape[0]
    k = np.hypot(ky, kx)
    D = 1.0 / k
    uy, ux = ky / k, kx / k
    half_len = (n_fringes / 2 + 1) * D
    if half_len > 0.45 * n:
        return np.nan
    s = np.arange(-half_len, half_len + step_px / 2, step_px)
    q = np.arange(-strip_periods * D / 2, strip_periods * D / 2 + 0.5, 1.0)
    S, Q = np.meshgrid(s, q, indexing="ij")
    c = (n - 1) / 2
    coords = np.array([c + S * uy - Q * ux, c + S * ux + Q * uy])
    coef = spline_filter(np.asarray(t, float) - t.mean(), order=3)
    prof = map_coordinates(coef, coords, order=3, prefilter=False).mean(axis=1)
    prof = prof - np.polyval(np.polyfit(s, prof, 1), s)
    ph = np.arctan2(np.sum(prof * np.sin(2 * np.pi * s / D)), np.sum(prof * np.cos(2 * np.pi * s / D)))
    s0 = ph * D / (2 * np.pi)
    w_search, w_fit = int(round(D / 4 / step_px)), D / 6
    pos = []
    for j in range(-(n_fringes // 2), n_fringes - n_fringes // 2 + 1):
        i = int(round((s0 + j * D - s[0]) / step_px))
        lo, hi = i - w_search, i + w_search + 1
        if lo < 0 or hi > len(s):
            continue
        ii = lo + int(np.argmax(prof[lo:hi]))
        sel = np.abs(s - s[ii]) <= w_fit
        if sel.sum() < 5:
            continue
        a2, a1, _ = np.polyfit(s[sel] - s[ii], prof[sel], 2)
        if a2 >= 0:
            continue
        off = -a1 / (2 * a2)
        if abs(off) <= w_fit:
            pos.append((j, s[ii] + off))
    if len(pos) < 0.7 * (n_fringes + 1):
        return np.nan
    j, p = np.array(pos).T
    slope, icpt = np.polyfit(j, p, 1)
    if np.sqrt(np.mean((p - slope * j - icpt) ** 2)) > D / 8:
        return np.nan
    return float(slope)


def estimate(img, recs, n, n_fringes=10):
    key = None
    for p in recs:
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            t = np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float)
            Pp = padded_power(prep_tile(t))
        p["d_dtft"] = 1.0 / np.hypot(p["ky"], p["kx"])
        g = refine_gauss_fft(Pp, p["ky"], p["kx"])
        p["d_gauss"] = 1.0 / np.hypot(*g) if g is not None else np.nan
        p["d_real"] = period_realspace(t, p["ky"], p["kx"], n_fringes)
        p["phi"] = _line_angle(p)
    return recs


def measure_at_gauss(img, peaks, n):
    k = np.full(len(peaks), np.nan)
    key, P = None, None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            P = padded_power(prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float)))
        g = refine_gauss_fft(P, p["ky"], p["kx"])
        if g is not None:
            k[i] = np.hypot(*g)
    return k


def _gauss2_plane(X, A, y0, x0, sy, sx, B0, By, Bx):
    y, x = X
    return A * np.exp(-0.5 * (((y - y0) / sy) ** 2 + ((x - x0) / sx) ** 2)) + B0 + By * y + Bx * x


def _gauss2_radial(X, A, y0, x0, sy, sx, B0, Br):
    y, x, rproj = X
    return A * np.exp(-0.5 * (((y - y0) / sy) ** 2 + ((x - x0) / sx) ** 2)) + B0 + Br * rproj


def refine_gauss_plane_fft(P, ky0, kx0, pad=2, half=5, radial_only=False):
    m = P.shape[0]
    cy, cx = int(round(ky0 * m)) + m // 2, int(round(kx0 * m)) + m // 2
    sub = P[cy - pad:cy + pad + 1, cx - pad:cx + pad + 1]
    if sub.shape != (2 * pad + 1, 2 * pad + 1):
        return None
    dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
    cy, cx = cy - pad + dy, cx - pad + dx
    patch = P[cy - half:cy + half + 1, cx - half:cx + half + 1]
    if patch.shape != (2 * half + 1, 2 * half + 1):
        return None
    pmax = float(patch.max())
    if not pmax > 0:
        return None
    patch = patch / pmax
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype(float)
    border = (np.abs(yy) >= max(half - 1, 1)) | (np.abs(xx) >= max(half - 1, 1))
    yb, xb, zb = yy[border], xx[border], patch[border]
    c_pl, *_ = np.linalg.lstsq(np.c_[np.ones_like(yb), yb, xb], zb, rcond=None)
    b0 = float(np.clip(c_pl[0], 0.0, 0.95))
    a0 = max(1.0 - b0, 0.05)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            if radial_only:
                kn = max(np.hypot(ky0, kx0), 1e-12)
                uy, ux = ky0 / kn, kx0 / kn
                rproj = (yy * uy + xx * ux).ravel()
                br0 = float(c_pl[1] * uy + c_pl[2] * ux)
                p, _ = curve_fit(
                    _gauss2_radial,
                    (yy.ravel(), xx.ravel(), rproj),
                    patch.ravel(),
                    p0=(a0, 0.0, 0.0, float(pad), float(pad), b0, br0),
                    bounds=([0.0, -half, -half, 0.45, 0.45, -1.0, -1.0],
                            [5.0, half, half, 2.5 * half, 2.5 * half, 2.0, 1.0]),
                    maxfev=3000,
                )
            else:
                p, _ = curve_fit(
                    _gauss2_plane,
                    (yy.ravel(), xx.ravel()),
                    patch.ravel(),
                    p0=(a0, 0.0, 0.0, float(pad), float(pad), b0, float(c_pl[1]), float(c_pl[2])),
                    bounds=([0.0, -half, -half, 0.45, 0.45, -1.0, -1.0, -1.0],
                            [5.0, half, half, 2.5 * half, 2.5 * half, 2.0, 1.0, 1.0]),
                    maxfev=3000,
                )
    except (RuntimeError, ValueError):
        return None
    if abs(p[1]) >= half * 0.95 or abs(p[2]) >= half * 0.95:
        return None
    return (cy + p[1] - m // 2) / m, (cx + p[2] - m // 2) / m


def radial_background_2d(P, pad=2):
    from scipy.signal import savgol_filter
    m = P.shape[0]
    yy, xx = np.ogrid[0:m, 0:m]
    r = np.hypot(yy - m // 2, xx - m // 2)
    step = float(max(pad, 1))
    n_shells = int(np.ceil(r.max() / step)) + 1
    shell = np.clip((r / step).astype(int), 0, n_shells - 1)
    flat_P = P.ravel()
    flat_s = shell.ravel()
    order = np.argsort(flat_s, kind="mergesort")
    ss = flat_s[order]
    sp = flat_P[order]
    cuts = np.flatnonzero(np.diff(ss)) + 1
    med = np.full(n_shells, np.nan)
    for s_idx, a, b in zip(ss[np.r_[0, cuts]], np.r_[0, cuts], np.r_[cuts, len(ss)]):
        if b - a >= 12:
            v = sp[a:b]
            m0 = np.median(v)
            v2 = v[v <= 4.0 * m0]
            med[s_idx] = np.median(v2) / 0.6325 if len(v2) >= 8 else m0 / np.log(2.0)
    ok = np.isfinite(med) & (med > 0)
    if ok.sum() < 5:
        return np.zeros_like(P)
    centers = (np.arange(n_shells) + 0.5) * step
    top_end = min(n_shells, 30)
    idx_max = int(np.nanargmax(med[2:top_end])) + 2 if np.any(ok[2:top_end]) else 2
    ref_max = float(med[idx_max]) if np.isfinite(med[idx_max]) else float(np.nanmax(med[ok]))
    if idx_max > 3 and np.any(ok[2:idx_max] & (med[2:idx_max] < 0.05 * ref_max)):
        pass_ok = ok & (med >= 0.25 * ref_max)
        log_bg = np.interp(centers, centers[ok], np.log(med[ok]))
        if pass_ok.sum() >= 3:
            idx_p = np.flatnonzero(pass_ok)
            a, b = int(idx_p[0]), int(idx_p[-1]) + 1
            sub = np.interp(centers[a:b], centers[pass_ok], np.log(med[pass_ok]))
            win_p = min(7, len(sub) if len(sub) % 2 == 1 else len(sub) - 1)
            if win_p >= 5:
                sub = savgol_filter(sub, win_p, 2, mode="interp")
            log_bg[a:b] = sub
        return np.exp(np.interp(r, centers, log_bg))
    log_bg = np.interp(centers, centers[ok], np.log(med[ok]))
    win = min(11, len(log_bg) if len(log_bg) % 2 == 1 else len(log_bg) - 1)
    if win >= 5:
        log_bg = savgol_filter(log_bg, win, 2, mode="interp")
    return np.exp(np.interp(r, centers, log_bg))


def level_power_radial(P, pad=2):
    bg = radial_background_2d(P, pad=pad)
    plev = P - bg
    return plev - plev.min() + 1e-12 * max(float(P.max()), 1.0)


def whiten_frame_radial(img, n_shells=64):
    from scipy.signal import savgol_filter
    x = np.asarray(img, float) - float(np.mean(img))
    H, W = x.shape
    F = np.fft.fftshift(np.fft.fft2(x))
    P = np.abs(F) ** 2
    yy, xx = np.ogrid[0:H, 0:W]
    r = np.hypot((yy - H // 2) / H, (xx - W // 2) / W)
    edges = np.linspace(0.0, float(r.max()) + 1e-9, n_shells + 1)
    shell = np.clip(np.digitize(r.ravel(), edges) - 1, 0, n_shells - 1)
    order = np.argsort(shell, kind="mergesort")
    ss, sp = shell[order], P.ravel()[order]
    cuts = np.flatnonzero(np.diff(ss)) + 1
    med = np.full(n_shells, np.nan)
    for s_idx, a, b in zip(ss[np.r_[0, cuts]], np.r_[0, cuts], np.r_[cuts, len(ss)]):
        if b - a >= 20:
            v = sp[a:b]
            m0 = np.median(v)
            v2 = v[v <= 4.0 * m0]
            med[s_idx] = np.median(v2) if len(v2) >= 10 else m0
    ok = np.isfinite(med) & (med > 0)
    if ok.sum() < 7:
        return np.asarray(img, float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    log_amp = 0.5 * np.interp(centers, centers[ok], np.log(med[ok]))
    win = min(9, len(log_amp) if len(log_amp) % 2 == 1 else len(log_amp) - 1)
    if win >= 5:
        log_amp = savgol_filter(log_amp, win, 2, mode="interp")
    env = np.exp(np.interp(r, centers, log_amp))
    floor = 1e-3 * float(np.max(env))
    Fw = F / np.maximum(env, floor)
    Fw[H // 2, W // 2] = 0.0
    return np.fft.ifft2(np.fft.ifftshift(Fw)).real + float(np.mean(img))


def measure_at_gauss_plane(img, peaks, n, half=5, radial_only=False):
    k = np.full(len(peaks), np.nan)
    key, P = None, None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            P = padded_power(prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float)))
        g = refine_gauss_plane_fft(P, p["ky"], p["kx"], half=half, radial_only=radial_only)
        if g is not None:
            k[i] = np.hypot(*g)
    return k


def measure_at_bgsub_gauss(img, peaks, n):
    k = np.full(len(peaks), np.nan)
    key, Plev = None, None
    for i, p in enumerate(peaks):
        if (p["y0"], p["x0"]) != key:
            key = (p["y0"], p["x0"])
            P = padded_power(prep_tile(np.asarray(img[p["y0"]:p["y0"] + n, p["x0"]:p["x0"] + n], float)))
            Plev = level_power_radial(P, pad=2)
        g = refine_gauss_fft(Plev, p["ky"], p["kx"])
        if g is not None:
            k[i] = np.hypot(*g)
    return k


def measure_image(img, d111_px, n=256, qmin=30.0, n_fringes=10, band_halfwidth=0.065, tol_deg=3.0):
    recs = lattice_peaks(img, d111_px, n=n, step=n // 2, qmin=qmin, band_halfwidth=band_halfwidth, tol_deg=tol_deg)
    return estimate(img, recs, n, n_fringes)


def fit_aniso(img_id, phi_deg, d, huber_c=1.345, n_iter=30, tile_id=None, n_boot=0, rng=None):
    img_id, phi, y = np.asarray(img_id), np.radians(np.asarray(phi_deg, float)), np.log(np.asarray(d, float))

    def _fit(ii, ph, yy):
        ids = np.unique(ii)
        col = np.searchsorted(ids, ii)
        X = np.zeros((len(yy), len(ids) + 2))
        X[np.arange(len(yy)), col] = 1.0
        X[:, -2], X[:, -1] = np.cos(2 * ph), np.sin(2 * ph)
        w = np.ones(len(yy))
        for _ in range(n_iter):
            sw = np.sqrt(w)
            beta = np.linalg.lstsq(X * sw[:, None], yy * sw, rcond=None)[0]
            r = yy - X @ beta
            s = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-9)
            w = np.minimum(1.0, huber_c * s / np.maximum(np.abs(r), 1e-12))
        e1, e2 = beta[-2:]
        return dict(ids=ids, a=beta[:-2], e1=e1, e2=e2, eps=float(np.hypot(e1, e2)),
                    phi0=float(0.5 * np.degrees(np.arctan2(e2, e1)) % 180.0), scale=float(s))

    out = _fit(img_id, phi, y)
    if n_boot and tile_id is not None:
        rng = rng or np.random.default_rng(0)
        tile_id = np.asarray(tile_id)
        groups = {i: [np.flatnonzero((img_id == i) & (tile_id == t)) for t in np.unique(tile_id[img_id == i])]
                  for i in out["ids"]}
        boots = []
        for _ in range(n_boot):
            sel = np.concatenate([g[k] for i, g in groups.items() for k in rng.integers(0, len(g), len(g))])
            boots.append(_fit(img_id[sel], phi[sel], y[sel]))
        out["boot"] = boots
    return out
