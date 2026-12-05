import numpy as np


def anscombe(x):
    return 2.0 * np.sqrt(np.maximum(x, 0.0) + 3.0 / 8.0)


def inverse_anscombe_unbiased(y):
    y = np.maximum(y, 1e-6)
    return (0.25 * y ** 2 + 0.25 * np.sqrt(1.5) / y - 1.375 / y ** 2 + 0.625 * np.sqrt(1.5) / y ** 3 - 0.125)


def bm3d_poisson(counts, profile="np"):
    import bm3d
    a = anscombe(np.asarray(counts, float))
    d = bm3d.bm3d(a, sigma_psd=1.0, profile=profile)
    return np.maximum(inverse_anscombe_unbiased(d), 0.0)
