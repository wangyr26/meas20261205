import numpy as np
from scipy.ndimage import gaussian_filter, zoom

ANG_111_111 = np.degrees(2 * np.arctan(1 / np.sqrt(2)))
D200_OVER_D111 = np.sqrt(3) / 2


def sinusoid_tile(n, period_px, angle_deg, mean=1.0, contrast=0.2, phase=0.0):
    k = 1.0 / period_px
    ky, kx = k * np.sin(np.radians(angle_deg)), k * np.cos(np.radians(angle_deg))
    yy, xx = np.mgrid[0:n, 0:n]
    return mean * (1 + contrast * np.cos(2 * np.pi * (ky * yy + kx * xx) + phase)), (ky, kx)


def polycrystal(n, d111_px, rng, n_grains=120, L_range=(60.0, 100.0), contrast=0.15,
                ratio200=(0.5, 1.0), amorphous=0.08, amorphous_sigma=1.5, slow=0.10, aniso=None):
    img = np.zeros((n, n))
    grains = []
    k111 = 1.0 / d111_px
    k200 = 1.0 / (d111_px * D200_OVER_D111)
    for _ in range(n_grains):
        cy, cx = rng.uniform(0, n, 2)
        L = rng.uniform(*L_range)
        th = rng.uniform(0, 180)
        refl = [(k111, th, 1.0), (k111, th + ANG_111_111, 1.0),
                (k200, th + ANG_111_111 / 2 + 90.0, rng.uniform(*ratio200))]
        r = int(4 * L)
        y0, y1 = max(0, int(cy) - r), min(n, int(cy) + r + 1)
        x0, x1 = max(0, int(cx) - r), min(n, int(cx) + r + 1)
        if y1 <= y0 or x1 <= x0:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1]
        env = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * L ** 2))
        field = np.zeros_like(env)
        for k, ang, a in refl:
            if aniso is not None:
                k = k / (1 + aniso[0] * np.cos(2 * np.radians(ang - aniso[1])))
            ky, kx = k * np.sin(np.radians(ang)), k * np.cos(np.radians(ang))
            field += a * np.cos(2 * np.pi * (ky * yy + kx * xx) + rng.uniform(0, 2 * np.pi))
        img[y0:y1, x0:x1] += contrast * env * field
        grains.append(dict(cy=cy, cx=cx, L=L, theta=th))
    if amorphous > 0:
        a = gaussian_filter(rng.normal(size=(n, n)), amorphous_sigma)
        img += amorphous * a / a.std()
    if slow > 0:
        m = n // 128 + 4
        s = zoom(gaussian_filter(rng.normal(size=(m, m)), 1.0), n / (m - 3), order=3)[:n, :n]
        img += slow * (s - s.mean()) / s.std()
    return np.clip(1.0 + img, 0.05, None), grains


def poisson(mean_img, dose, rng):
    return rng.poisson(dose * mean_img).astype(np.float64)


def ctf(k_nm, df_nm, cs_mm, lam_nm=0.0025079, focal_spread_nm=4.0, alpha_mrad=0.2):
    cs = cs_mm * 1e6
    chi = np.pi * lam_nm * df_nm * k_nm ** 2 + 0.5 * np.pi * cs * lam_nm ** 3 * k_nm ** 4
    et = np.exp(-0.5 * (np.pi * lam_nm * focal_spread_nm) ** 2 * k_nm ** 4)
    grad = df_nm * lam_nm * k_nm + cs * lam_nm ** 3 * k_nm ** 3
    es = np.exp(-(np.pi * alpha_mrad * 1e-3) ** 2 * grad ** 2)
    return np.sin(chi) * et * es


def polycrystal_ctf(n, d111_px, px_nm, rng, df_nm, cs_mm, n_grains=60, L_range=(80.0, 128.0), contrast=0.10,
                    df_spread_nm=10.0, ratio200=(0.5, 1.0), amorphous=0.08, slow=0.10, **ctf_kw):
    img = np.zeros((n, n))
    k111, k200 = 1.0 / d111_px, 1.0 / (d111_px * D200_OVER_D111)
    for _ in range(n_grains):
        cy, cx = rng.uniform(0, n, 2)
        L = rng.uniform(*L_range)
        th = rng.uniform(0, 180)
        refl = [(k111, th, 1.0), (k111, th + ANG_111_111, 1.0),
                (k200, th + ANG_111_111 / 2 + 90.0, rng.uniform(*ratio200))]
        b = int(2 ** np.ceil(np.log2(8 * L)))
        y0, x0 = int(cy) - b // 2, int(cx) - b // 2
        yy, xx = np.mgrid[y0:y0 + b, x0:x0 + b]
        env = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * L ** 2))
        V = np.zeros((b, b))
        for k, ang, a in refl:
            ky, kx = k * np.sin(np.radians(ang)), k * np.cos(np.radians(ang))
            V += a * np.cos(2 * np.pi * (ky * yy + kx * xx) + rng.uniform(0, 2 * np.pi))
        f = np.fft.fftfreq(b)
        kk = np.hypot(*np.meshgrid(f, f, indexing="ij")) / px_nm
        T = ctf(kk, df_nm + rng.uniform(-df_spread_nm, df_spread_nm), cs_mm, **ctf_kw)
        g = np.fft.ifft2(np.fft.fft2(contrast * env * V) * T).real
        sy, sx = slice(max(0, y0), min(n, y0 + b)), slice(max(0, x0), min(n, x0 + b))
        img[sy, sx] += g[sy.start - y0:sy.stop - y0, sx.start - x0:sx.stop - x0]
    if amorphous > 0:
        a = rng.normal(size=(n, n))
        f = np.fft.fftfreq(n)
        kk = np.hypot(*np.meshgrid(f, f, indexing="ij")) / px_nm
        a = np.fft.ifft2(np.fft.fft2(a) * ctf(kk, df_nm, cs_mm, **ctf_kw)).real
        img += amorphous * a / a.std()
    if slow > 0:
        m = n // 128 + 4
        s = zoom(gaussian_filter(rng.normal(size=(m, m)), 1.0), n / (m - 3), order=3)[:n, :n]
        img += slow * (s - s.mean()) / s.std()
    return np.clip(1.0 + img, 0.05, None)
