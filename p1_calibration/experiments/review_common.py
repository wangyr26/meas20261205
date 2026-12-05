import csv
from pathlib import Path

import numpy as np
from scipy import stats


def read_csv(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def interval(values, confidence=0.95):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    mean = float(x.mean()) if len(x) else np.nan
    if len(x) < 2:
        return dict(mean=mean, lo=np.nan, hi=np.nan, n=len(x))
    half = stats.t.ppf((1 + confidence) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return dict(mean=mean, lo=float(mean - half), hi=float(mean + half), n=len(x))


def tolerance_state(lo, hi, threshold):
    if not np.isfinite(lo) or not np.isfinite(hi):
        return "insufficient"
    if lo > threshold or hi < -threshold:
        return "exceeds"
    if lo >= -threshold and hi <= threshold:
        return "within"
    return "indeterminate"


def finite_mean(values):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def valid_frequency(*arrays):
    return np.logical_and.reduce([np.isfinite(a) & (a > 0) for a in arrays])


def paired_shift(k, k0):
    return 100 * (np.asarray(k0) / np.asarray(k) - 1)


def paired_statistics(k, k0, kr, mask, min_peaks=10, k_true=None):
    out = dict(n_valid=int(mask.sum()), shift_pct=np.nan, legacy_shift_pct=np.nan,
               median_shift_pct=np.nan, cross_peak_reference_scatter_pct=np.nan)
    if mask.sum() < min_peaks:
        return out
    v = paired_shift(k[mask], k0[mask])
    br = 100 * (kr[mask] / k[mask] - 1)
    out.update(shift_pct=float(v.mean()), median_shift_pct=float(np.median(v)),
               legacy_shift_pct=float(np.mean(100 * (kr[mask] / k[mask] - kr[mask] / k0[mask]))),
               cross_peak_reference_scatter_pct=float(1.4826 * np.median(np.abs(br - np.median(br)))))
    if k_true is not None:
        b = 100 * (k_true / k[mask] - 1)
        b0 = 100 * (k_true / k0[mask] - 1)
        out.update(true_bias_pct=float(b.mean()), true_rmse_pct=float(np.sqrt(np.mean(b ** 2))),
                   p0_true_bias_pct=float(b0.mean()), p0_true_rmse_pct=float(np.sqrt(np.mean(b0 ** 2))),
                   true_mse_change_pct2=float(np.mean(b ** 2 - b0 ** 2)))
    return out
