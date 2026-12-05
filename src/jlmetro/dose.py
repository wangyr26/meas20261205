import numpy as np


def to_quanta(img, gain, offset=0.0):
    return np.clip(np.rint((np.asarray(img, dtype=np.float64) - offset) / gain), 0, None).astype(np.int64)


def fit_ptc(mean, var, quadratic=False):
    mean, var = np.asarray(mean, float), np.asarray(var, float)
    cols = [mean, np.ones_like(mean)] + ([mean ** 2] if quadratic else [])
    A = np.c_[tuple(cols)]
    w = 1.0 / var
    coef, *_ = np.linalg.lstsq(A * w[:, None], var * w, rcond=None)
    pred = A @ coef
    r2 = 1 - ((var - pred) ** 2).sum() / ((var - var.mean()) ** 2).sum()
    return dict(g=float(coef[0]), c=float(coef[1]), k=float(coef[2]) if quadratic else 0.0,
                r2=float(r2), rel_rms=float(np.sqrt(np.mean((var / pred - 1) ** 2))))


def thin(n, p, rng):
    return rng.binomial(n, p)
