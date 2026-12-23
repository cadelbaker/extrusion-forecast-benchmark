import numpy as np
import pandas as pd
from scipy.stats import norm

LEVELS = (0.5, 0.8, 0.9, 0.95)
# Quantile grid for the quantile baselines: contains every level needed for the intervals above.
DEFAULT_TAUS = np.array([0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
                         0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975])


# ---- point metrics -------------------------------------------------------
def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2)))


def mae(y, pred):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(pred, float))))


# ---- Normal predictions --------------------------------------------------
def crps_normal(y, mu, sigma):
    """Closed-form CRPS of N(mu, sigma^2) at y (per row)."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    sigma = np.maximum(sigma, 1e-12)
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def nll_normal(y, mu, sigma):
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    sigma = np.maximum(sigma, 1e-12)
    return 0.5 * np.log(2 * np.pi * sigma ** 2) + (y - mu) ** 2 / (2 * sigma ** 2)


def normal_interval(mu, sigma, level):
    z = norm.ppf(0.5 + level / 2)
    mu, sigma = np.asarray(mu, float), np.asarray(sigma, float)
    return mu - z * sigma, mu + z * sigma


def pit_normal(y, mu, sigma):
    return norm.cdf((np.asarray(y, float) - np.asarray(mu, float)) / np.maximum(np.asarray(sigma, float), 1e-12))


# ---- quantile predictions ------------------------------------------------
def _trapezoid_weights(taus):
    taus = np.asarray(taus, float)
    d = np.diff(taus)
    w = np.zeros(len(taus))
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def crps_quantiles(y, q, taus):
    """Approximate CRPS (per row) from a quantile grid: 2 x integral of the pinball loss over tau.
    The two tails outside [taus[0], taus[-1]] are ignored (a small underestimate)."""
    y = np.asarray(y, float)[:, None]
    q = np.sort(np.asarray(q, float), axis=1)          # sort so quantiles never cross
    taus = np.asarray(taus, float)
    d = y - q
    pin = np.maximum(taus[None, :] * d, (taus[None, :] - 1) * d)
    return 2 * (pin * _trapezoid_weights(taus)[None, :]).sum(axis=1)


def quantile_interval(q, taus, level):
    taus = np.asarray(taus, float)
    q = np.sort(np.asarray(q, float), axis=1)
    lo_t, hi_t = 0.5 - level / 2, 0.5 + level / 2
    i_lo, i_hi = int(np.argmin(np.abs(taus - lo_t))), int(np.argmin(np.abs(taus - hi_t)))
    if abs(taus[i_lo] - lo_t) > 1e-9 or abs(taus[i_hi] - hi_t) > 1e-9:
        raise ValueError(f"quantile grid must contain {lo_t:.4f} and {hi_t:.4f}")
    return q[:, i_lo], q[:, i_hi]


def pit_quantiles(y, q, taus):
    """Approximate PIT by linear interpolation of the predicted quantile function."""
    y = np.asarray(y, float)
    q = np.sort(np.asarray(q, float), axis=1)
    taus = np.asarray(taus, float)
    L = len(taus)
    i = (q <= y[:, None]).sum(axis=1)
    lo_i, hi_i = np.clip(i - 1, 0, L - 1), np.clip(i, 0, L - 1)
    q_lo = np.take_along_axis(q, lo_i[:, None], 1)[:, 0]
    q_hi = np.take_along_axis(q, hi_i[:, None], 1)[:, 0]
    span = q_hi - q_lo
    w = np.where(span > 0, (y - q_lo) / np.where(span > 0, span, 1.0), 0.5)
    pit = taus[lo_i] + w * (taus[hi_i] - taus[lo_i])
    pit = np.where(i == 0, taus[0] / 2, pit)
    pit = np.where(i == L, (1 + taus[-1]) / 2, pit)
    return pit


def pit_histogram(pit, bins=10):
    """Density per bin; a calibrated model gives about 1.0 in every bin."""
    counts, _ = np.histogram(pit, bins=bins, range=(0, 1))
    return counts / len(pit) * bins


# ---- interval metrics ----------------------------------------------------
def interval_score(y, lo, hi, level):
    """Winkler / interval score (per row): width plus a penalty of 2/alpha per unit outside."""
    alpha = 1 - level
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


# ---- summary tables ------------------------------------------------------
def summarize(y, point, crps, intervals, nll=None, regimes=None):
    y, point, crps = (np.asarray(a, float) for a in (y, point, crps))
    groups = {"all": np.ones(len(y), bool)}
    if regimes is not None:
        reg = np.asarray(regimes)
        for r in pd.unique(reg):
            groups[str(r)] = reg == r
    ivs = {lv: (np.asarray(lo, float), np.asarray(hi, float)) for lv, (lo, hi) in intervals.items()}
    rows = []
    for name, m in groups.items():
        row = {"group": name, "n": int(m.sum()), "rmse": rmse(y[m], point[m]),
               "mae": mae(y[m], point[m]), "crps": float(crps[m].mean())}
        if nll is not None:
            row["nll"] = float(np.asarray(nll, float)[m].mean())
        for lv, (lo, hi) in ivs.items():
            tag = int(round(lv * 100))
            row[f"cov{tag}"] = float(((y[m] >= lo[m]) & (y[m] <= hi[m])).mean())
            row[f"width{tag}"] = float((hi[m] - lo[m]).mean())
            row[f"winkler{tag}"] = float(interval_score(y[m], lo[m], hi[m], lv).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate_normal(y, mu, sigma, regimes=None, levels=LEVELS):
    intervals = {lv: normal_interval(mu, sigma, lv) for lv in levels}
    return summarize(y, mu, crps_normal(y, mu, sigma), intervals, nll_normal(y, mu, sigma), regimes)


def evaluate_quantiles(y, q, taus=DEFAULT_TAUS, regimes=None, levels=LEVELS):
    q = np.sort(np.asarray(q, float), axis=1)
    taus = np.asarray(taus, float)
    intervals = {lv: quantile_interval(q, taus, lv) for lv in levels}
    point = q[:, int(np.argmin(np.abs(taus - 0.5)))]
    return summarize(y, point, crps_quantiles(y, q, taus), intervals, None, regimes)


def evaluate_point(y, pred, regimes=None):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    groups = {"all": np.ones(len(y), bool)}
    if regimes is not None:
        reg = np.asarray(regimes)
        for r in pd.unique(reg):
            groups[str(r)] = reg == r
    return pd.DataFrame([{"group": k, "n": int(m.sum()), "rmse": rmse(y[m], pred[m]),
                          "mae": mae(y[m], pred[m])} for k, m in groups.items()])


# ---- uncertainty of the scores ------------------------------------------
def block_bootstrap_ci(scores, block=200, n_boot=1000, alpha=0.05, seed=42):
    """Block-bootstrap CI for the mean of per-row scores kept in time order.
    For RMSE pass the squared errors and take the square root of the three numbers."""
    s = np.asarray(scores, float)
    n = len(s)
    block = max(1, min(int(block), n))
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    cs = np.concatenate([[0.0], np.cumsum(s)])
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    means = (cs[starts + block] - cs[starts]).sum(axis=1) / (nb * block)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(s.mean()), float(lo), float(hi)