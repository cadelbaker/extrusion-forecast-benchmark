"""Shared harness for the journal study (stage 1 onward). New code only: nothing here
writes to the frozen artifacts\\dt10 folder or to the frozen output tables.

One place for: fold loading, the scoring groups, every metric, the paired block bootstrap,
the Diebold-Mariano test, the run-config snapshot and the test-touch log.

Conventions (same as the frozen pipeline unless stated):
  - quantile grid: metrics.DEFAULT_TAUS (21 levels, 0.025 to 0.975, not uniform)
  - CRPS: metrics.crps_quantiles = 2 x trapezoid integral of the pinball loss over the grid;
    the tails below 0.025 and above 0.975 are NOT included (reported as "crps_grid")
  - scored rows: rows whose thickness at time t (y_now) is observed
  - coverage counts y on a bound as covered (closed interval). Thickness is recorded in 0.1 um
    steps and is exactly 0 when the line is off, so many rows sit exactly on a bound; the
    "ties" columns give that share. Coverage minus ties is the coverage of the open interval.
  - bootstrap: fixed non-overlapping blocks of 200 consecutive rows (time order), blocks drawn
    with replacement, ratio estimator for subgroups, PERCENTILE interval, 1,000 resamples, seed 42
"""
import json
import platform
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from metrics import DEFAULT_TAUS, crps_quantiles, interval_score, pit_quantiles

SEED = 42
TAUS = np.asarray(DEFAULT_TAUS, float)
LEVELS = (0.5, 0.8, 0.9, 0.95)
REGIMES = ["steady", "recipe_change", "startup", "off"]
SETPOINT_COL = "ST110_VAREx_0_SDickeSoll"
ART2 = Path("artifacts_v2")                 # new artifacts only
OUT = Path("outputs")
BLOCK, N_BOOT, BOOT_SEED = 200, 1000, 42
TEST_LOG = OUT / "test_log.csv"
FOLD_PARTS = ("fit", "cal", "eval")
FINAL_FOLD = 0                              # fold 0 = the frozen 80/10/10 split; its eval part is the TEST set


# ---------------------------------------------------------------- run bookkeeping
def stage_dir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_run_config(out_dir, script, extra=None):
    """Write the settings and library versions used by one script (rerunnable record).
    One file per script, run_config_<script>.json, so scripts that share a folder do not overwrite each other."""
    libs = {}
    for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "ngboost",
              "catboost", "joblib", "matplotlib", "torch"):
        try:
            libs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    rec = {"script": script, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "python": sys.version.split()[0], "platform": platform.platform(), "seed": SEED,
           "taus": [float(t) for t in TAUS], "levels": list(LEVELS),
           "bootstrap": {"block_rows": BLOCK, "n_boot": N_BOOT, "seed": BOOT_SEED,
                         "blocks": "fixed, non-overlapping, time order", "interval": "percentile"},
           "libraries": libs, "extra": extra or {}}
    Path(out_dir, f"run_config_{Path(script).stem}.json").write_text(json.dumps(rec, indent=2, default=str))


def log_test_touch(model, script, selected_on, post_hoc=False, note=""):
    """Append one line each time a NEW model is scored on the test set (fold 0, eval part)."""
    OUT.mkdir(exist_ok=True)
    row = pd.DataFrame([{"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "model": model, "script": script, "selected_on": selected_on,
                         "post_hoc": bool(post_hoc), "note": note}])
    row.to_csv(TEST_LOG, mode="a", header=not TEST_LOG.exists(), index=False)


# ---------------------------------------------------------------- folds
def n_folds():
    return json.loads((ART2 / "folds" / "index.json").read_text())["n_folds"]


def load_fold(k, parts=FOLD_PARTS, need_X=True, final=False):
    """Fold k as {part: {"X": DataFrame or None, "y": array, "meta": DataFrame}}.

    fit  = rows a model may train on (carve early-stopping rows from the END of fit, never from cal)
    cal  = later block for selection, conformal calibration, recalibration, stacking weights
    eval = last block, scored only
    Fold 0 reproduces the frozen split (fit = train, cal = validation, eval = TEST).
    The eval part of fold 0 is refused unless final=True, and each use must be logged
    with log_test_touch().
    """
    if k == FINAL_FOLD and "eval" in parts and not final:
        raise RuntimeError("fold 0 eval is the TEST set: pass final=True and call log_test_touch()")
    f = joblib.load(ART2 / "folds" / f"fold{k}.joblib")
    base = joblib.load(ART2 / "base.joblib")
    out = {}
    for p in parts:
        idx = f["idx"][p]
        meta = base["meta"].iloc[idx].reset_index(drop=True)
        for c in ("regime_now", "regime_target", "mins_in_regime"):
            meta[c] = f[c][idx]
        X = None
        if need_X:
            X = (base["X"].iloc[idx][f["features"]].fillna(f["median"])
                 .astype("float32").reset_index(drop=True))
        meta["setpoint"] = (base["X"][SETPOINT_COL].iloc[idx].fillna(f["median"][SETPOINT_COL])
                            .to_numpy(float))
        out[p] = {"X": X, "y": meta["y_target"].to_numpy(float), "meta": meta}
    out["info"] = {kk: f[kk] for kk in ("fold", "startup_minutes", "recipe_change_minutes", "bounds")}
    return out


def es_split(n, frac=0.1, gap_rows=20):
    """Indices for early stopping inside a fit block: (train_idx, es_idx).
    es = last `frac` of the rows; `gap_rows` rows (about 43 min) are dropped in between."""
    n_es = int(n * frac)
    return np.arange(0, n - n_es - gap_rows), np.arange(n - n_es, n)


# ---------------------------------------------------------------- groups
def scored_mask(meta):
    return ~np.isnan(meta["y_now"].to_numpy(float))


def groups(meta, y, min_n=1):
    """Named row masks. 'now:*' is known when the forecast is made; 'target:*' and 'trans:*' are not."""
    ok = scored_mask(meta)
    rn, rt = meta["regime_now"].to_numpy(), meta["regime_target"].to_numpy()
    g = {"all": ok, "running": ok & (y > 0), "changing": ok & (rn != rt), "unchanged": ok & (rn == rt)}
    for r in REGIMES:
        g[f"now:{r}"] = ok & (rn == r)
    for r in REGIMES:
        g[f"target:{r}"] = ok & (rt == r)
    for a in REGIMES:
        for b in REGIMES:
            if a != b:
                g[f"trans:{a}->{b}"] = ok & (rn == a) & (rt == b)
    return {k: m for k, m in g.items() if int(m.sum()) >= min_n}


# ---------------------------------------------------------------- per-row scores and tables
def clean_q(Q):
    """Sort each row (no crossing) and clip at 0 (thickness cannot be negative)."""
    return np.maximum(np.sort(np.asarray(Q, float), axis=1), 0.0)


def tau_index(t):
    i = int(np.argmin(np.abs(TAUS - t)))
    if abs(TAUS[i] - t) > 1e-9:
        raise ValueError(f"level {t} is not on the quantile grid")
    return i


def interval(Q, level):
    return Q[:, tau_index(0.5 - level / 2)], Q[:, tau_index(0.5 + level / 2)]


def pinball(y, Q):
    d = np.asarray(y, float)[:, None] - Q
    return np.maximum(TAUS[None, :] * d, (TAUS[None, :] - 1) * d)


def row_scores(y, Q):
    """Per-row scores for every row (NaN where y is NaN). Q must already be clean_q()."""
    y = np.asarray(y, float)
    s = {"crps_grid": crps_quantiles(y, Q, TAUS),
         "abs_err": np.abs(y - Q[:, tau_index(0.5)]),
         "sq_err": (y - Q[:, tau_index(0.5)]) ** 2}
    for lv in LEVELS:
        lo, hi = interval(Q, lv)
        tag = int(round(lv * 100))
        s[f"cov{tag}"] = ((y >= lo) & (y <= hi)).astype(float)
        s[f"ties{tag}"] = ((y == lo) | (y == hi)).astype(float)      # y exactly on a bound (0.1 um data)
        s[f"width{tag}"] = hi - lo
        s[f"winkler{tag}"] = interval_score(y, lo, hi, lv)
    return s


def score_table(y, Q, meta, model, fold, part, min_n=1):
    """One row per group with every headline metric."""
    Q = clean_q(Q)
    s = row_scores(y, Q)
    rows = []
    for name, m in groups(meta, y, min_n).items():
        r = {"model": model, "fold": fold, "part": part, "group": name, "n": int(m.sum()),
             "crps_grid": s["crps_grid"][m].mean(), "mae": s["abs_err"][m].mean(),
             "rmse": float(np.sqrt(s["sq_err"][m].mean()))}
        for lv in LEVELS:
            tag = int(round(lv * 100))
            for k in ("cov", "width", "winkler", "ties"):
                r[f"{k}{tag}"] = s[f"{k}{tag}"][m].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def reliability_table(y, Q, meta, model, fold, part, group_names=("all", "running") + tuple(f"now:{r}" for r in REGIMES)):
    """Per quantile level: observed share of y <= q_tau, and the mean pinball loss."""
    Q = clean_q(Q)
    y = np.asarray(y, float)
    pb = pinball(y, Q)
    g = groups(meta, y)
    rows = []
    for name in group_names:
        if name not in g:
            continue
        m = g[name]
        obs = (y[m][:, None] <= Q[m]).mean(axis=0)
        pm = pb[m].mean(axis=0)
        for j, t in enumerate(TAUS):
            rows.append({"model": model, "fold": fold, "part": part, "group": name, "n": int(m.sum()),
                         "tau": float(t), "observed": float(obs[j]), "pinball": float(pm[j])})
    return pd.DataFrame(rows)


def pit_table(y, Q, meta, model, fold, part, bins=10, group_names=("all", "running") + tuple(f"now:{r}" for r in REGIMES)):
    """PIT histogram as density per bin (1.0 in every bin = calibrated). PIT is interpolated on the grid."""
    Q = clean_q(Q)
    y = np.asarray(y, float)
    g = groups(meta, y)
    rows = []
    for name in group_names:
        if name not in g:
            continue
        m = g[name]
        pit = pit_quantiles(y[m], Q[m], TAUS)
        cnt, edges = np.histogram(pit, bins=bins, range=(0, 1))
        for b in range(bins):
            rows.append({"model": model, "fold": fold, "part": part, "group": name, "n": int(m.sum()),
                         "bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]),
                         "density": float(cnt[b] / max(m.sum(), 1) * bins)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- uncertainty of scores
def _boot_counts(n_rows, block=BLOCK, n_boot=N_BOOT, seed=BOOT_SEED):
    nb = int(np.ceil(n_rows / block))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nb, size=(n_boot, nb))
    counts = np.zeros((n_boot, nb))
    np.add.at(counts, (np.repeat(np.arange(n_boot), nb), draws.ravel()), 1.0)
    return counts, np.arange(n_rows) // block, nb


def boot_ci(score, mask, block=BLOCK, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.05):
    """Mean of `score` over `mask` with a percentile block-bootstrap interval.
    `score` has one value per row of the block IN TIME ORDER (all rows, masked or not).
    For a paired comparison pass score = score_a - score_b."""
    score = np.where(mask, np.nan_to_num(np.asarray(score, float)), 0.0)
    counts, blk, nb = _boot_counts(len(score), block, n_boot, seed)
    s = np.bincount(blk, weights=score, minlength=nb)
    k = np.bincount(blk, weights=mask.astype(float), minlength=nb)
    den = counts @ k
    est = (counts @ s)[den > 0] / den[den > 0]
    lo, hi = np.percentile(est, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(s.sum() / max(k.sum(), 1)), float(lo), float(hi)


def paired_table(y, Qa, Qb, meta, name_a, name_b, fold, part, metric="crps_grid", group_names=None):
    """Paired difference a - b (negative = a better) per group, with bootstrap CI and DM p-value."""
    sa, sb = row_scores(y, clean_q(Qa))[metric], row_scores(y, clean_q(Qb))[metric]
    d = sa - sb
    g = groups(meta, y)
    rows = []
    for name in (group_names or list(g)):
        if name not in g:
            continue
        m = g[name]
        mean, lo, hi = boot_ci(d, m)
        rows.append({"a": name_a, "b": name_b, "fold": fold, "part": part, "group": name, "metric": metric,
                     "n": int(m.sum()), "a_mean": float(np.nanmean(sa[m])), "b_mean": float(np.nanmean(sb[m])),
                     "diff": mean, "ci_lo": lo, "ci_hi": hi,
                     "dm_p": dm_test(d[m])[1]})
    return pd.DataFrame(rows)


def dm_test(d, lag=None):
    """Diebold-Mariano test of mean(d) = 0 with a Newey-West (Bartlett) long-run variance.
    lag defaults to floor(n^(1/3)) but at least 5 (the horizon is about 5 sampling steps).
    Returns (statistic, two-sided normal p-value). For subgroups the rows are not contiguous,
    so the p-value there is a rough guide only; rely on the block bootstrap."""
    from scipy.stats import norm
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 30 or np.allclose(d, d[0]):
        return np.nan, np.nan
    lag = max(5, int(np.floor(n ** (1 / 3)))) if lag is None else lag
    e = d - d.mean()
    lrv = float(e @ e) / n
    for L in range(1, lag + 1):
        lrv += 2 * (1 - L / (lag + 1)) * float(e[L:] @ e[:-L]) / n
    if lrv <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(lrv / n)
    return float(stat), float(2 * (1 - norm.cdf(abs(stat))))


def holm(pvals):
    """Holm step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    idx = np.where(~np.isnan(p))[0]
    order = idx[np.argsort(p[idx])]
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(order) - rank) * p[i])
        out[i] = min(1.0, run)
    return out
