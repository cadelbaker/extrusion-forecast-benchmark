"""Out-of-tolerance alerting on the test split (post-hoc, no refitting).

Tolerance: LSL/USL = setpoint * (1 -/+ r). Primary r = 0.10, sensitivity 0.05 and 0.20.
r was fixed from the setpoint alone (no test data used) before any alert metric was computed.
P_oos = F(LSL) + 1 - F(USL), with F the piecewise-linear CDF through the 21 predicted
quantiles and exponential tails beyond the outermost quantiles. Every model goes through
the same quantile-to-probability path, so the comparison is like for like.
Metrics: Brier score, average precision (AUPRC), false alarms per operating hour at
recall 0.80, with 95% block-bootstrap intervals (block 200) and event counts.

Run: .venv\Scripts\python.exe src\alert_eval.py
Output: outputs/alert_test.csv
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm

RATIOS = [0.10, 0.05, 0.20]
RECALL = 0.80
BLOCK = 200
NBOOT = 500


def cdf_at(Q, taus, x):
    """Per-row CDF at x from sorted quantiles Q (n, K), exponential tails."""
    n, K = Q.shape
    idx = (Q < x[:, None]).sum(1)
    F = np.empty(n)
    ln2 = np.log(taus[1] / taus[0])
    lo = idx == 0
    s = np.maximum((Q[:, 1] - Q[:, 0]) / ln2, 1e-9)
    F[lo] = taus[0] * np.exp(np.minimum(x[lo] - Q[lo, 0], 0) / s[lo])
    hi = idx == K
    s2 = np.maximum((Q[:, -1] - Q[:, -2]) / np.log((1 - taus[-2]) / (1 - taus[-1])), 1e-9)
    F[hi] = 1 - (1 - taus[-1]) * np.exp(-(x[hi] - Q[hi, -1]) / s2[hi])
    mid = ~(lo | hi)
    r = np.where(mid)[0]
    j = idx[mid]
    q0, q1 = Q[r, j - 1], Q[r, j]
    t0, t1 = taus[j - 1], taus[j]
    w = np.where(q1 > q0, (x[mid] - q0) / np.where(q1 > q0, q1 - q0, 1), 1.0)
    F[mid] = t0 + w * (t1 - t0)
    return F


def p_oos(Q, taus, lsl, usl):
    return np.clip(cdf_at(Q, taus, lsl) + 1 - cdf_at(Q, taus, usl), 0, 1)


def avg_precision(score, event):
    o = np.argsort(-score, kind="stable")
    e = event[o].astype(float)
    tp = np.cumsum(e)
    prec = tp / np.arange(1, len(e) + 1)
    return float((prec * e).sum() / max(e.sum(), 1))


def alarms_at_recall(score, event, recall=RECALL):
    pos = np.sort(score[event])[::-1]
    if len(pos) == 0:
        return np.nan, np.nan, np.nan
    k = int(np.ceil(recall * len(pos)))
    thr = pos[k - 1]
    flag = score >= thr
    tp = int((flag & event).sum())
    fp = int((flag & ~event).sum())
    return fp, tp / max(tp + fp, 1), thr


def block_boot(fn, n_rows, rng):
    """Block bootstrap over consecutive blocks of the evaluated rows."""
    nb = int(np.ceil(n_rows / BLOCK))
    starts = np.arange(nb) * BLOCK
    out = []
    for _ in range(NBOOT):
        pick = rng.integers(0, nb, nb)
        idx = np.concatenate([np.arange(s, min(s + BLOCK, n_rows)) for s in starts[pick]])
        out.append(fn(idx))
    return np.percentile(out, [2.5, 97.5])


def main():
    from baselines import SETPOINT_COL, _dirs, load_split
    from ingest import load_config
    from metrics import DEFAULT_TAUS
    from postprocess import clip_nonneg
    from test_baselines import load_xgb, predict
    from test_eval import check_manifest

    cfg = load_config("config.yaml")
    dt, art = _dirs(cfg)
    check_manifest()
    va, te = load_split(cfg, "val"), load_split(cfg, "test")
    taus = np.asarray(DEFAULT_TAUS, float)
    X = te["X"]
    y = te["y"].to_numpy(float)
    ynow = te["meta"]["y_now"].to_numpy(float)
    ok = ~np.isnan(ynow)
    sp = X[SETPOINT_COL].to_numpy(float)

    d = joblib.load(art / "preds" / "test_q.joblib")
    assert (d["ok"] == ok).all(), "row mismatch with test_q.joblib"
    reg_now = np.asarray(d["regime_now"])
    base = joblib.load(art / "preds" / "baselines_val.joblib")
    sig_p = float(base["sigma_persistence"])
    yv = va["y"].to_numpy(float)
    okv = ~np.isnan(va["meta"]["y_now"].to_numpy(float))
    pv = base["val"]["XGBoost A, residual to setpoint"]
    sig_x = float(np.std(yv[okv] - pv[okv]))
    ps = predict(load_xgb(art, "a_setpoint"), X) + sp
    z = norm.ppf(taus)[None, :]
    models = {
        "NGBoost": d["models"]["NGBoost (frozen, 5 seeds)"],
        "LightGBM quantile": d["models"]["LightGBM quantile"],
        "Persistence + empirical quantiles": d["models"]["Persistence + empirical quantiles"],
        "XGBoost A + constant sigma": clip_nonneg(ps[:, None] + sig_x * z),
        "Persistence + constant sigma": clip_nonneg(ynow[:, None] + sig_p * z),
    }
    models = {k: np.sort(v, axis=1) for k, v in models.items()}

    t = pd.read_csv("outputs/replay_test.csv", usecols=["time"], parse_dates=["time"])["time"]
    step_min = float(t.diff().dt.total_seconds().median() / 60)

    rng = np.random.default_rng(42)
    rows = []
    subsets = {"running (regime_now != off)": ok & (reg_now != "off"), "all rows": ok}
    for r in RATIOS:
        lsl, usl = sp * (1 - r), sp * (1 + r)
        event_all = (y < lsl) | (y > usl)
        for sname, m in subsets.items():
            idx = np.where(m)[0]
            ev = event_all[idx]
            hours = len(idx) * step_min / 60
            print(f"\nr = {r:.2f}  {sname}: {len(idx)} rows, {int(ev.sum())} events "
                  f"({100 * ev.mean():.1f}%), {hours:.1f} operating hours")
            for name, Q in models.items():
                s = p_oos(Q[idx], taus, lsl[idx], usl[idx])
                bri = (s - ev) ** 2
                ap = avg_precision(s, ev)
                fp, prec, thr = alarms_at_recall(s, ev)
                b_lo, b_hi = block_boot(lambda i: bri[i].mean(), len(idx), rng)
                a_lo, a_hi = block_boot(lambda i: avg_precision(s[i], ev[i]), len(idx), rng)
                rows.append(dict(r=r, subset=sname, model=name, n=len(idx),
                                 events=int(ev.sum()), hours=round(hours, 1),
                                 brier=bri.mean(), brier_lo=b_lo, brier_hi=b_hi,
                                 auprc=ap, auprc_lo=a_lo, auprc_hi=a_hi,
                                 false_alarms=fp, fa_per_hour=fp / hours,
                                 precision_at_recall=prec))
                print(f"  {name:36s} Brier {bri.mean():.4f} ({b_lo:.4f}-{b_hi:.4f})  "
                      f"AUPRC {ap:.3f} ({a_lo:.3f}-{a_hi:.3f})  "
                      f"FA/h @recall {RECALL:.2f}: {fp / hours:.2f}  precision {prec:.3f}")
    pd.DataFrame(rows).to_csv("outputs/alert_test.csv", index=False)
    print("\nwrote outputs/alert_test.csv")


if __name__ == "__main__":
    main()