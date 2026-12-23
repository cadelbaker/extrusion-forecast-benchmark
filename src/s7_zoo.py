"""Stage 7: model zoo. Other probabilistic learners on the same folds, rows, features and target as stage 4.

Models (all ungated, "all+state" features, target = thickness minus setpoint, untuned library-standard settings):
  qrf       quantile regression forest (quantile-forest, Meinshausen 2006); no early stopping needed
  xgb_mq    XGBoost, one multi-quantile model (reg:quantileerror over the 21 levels)
  cat_mq    CatBoost MultiQuantile (one model, 21 levels)
  cat_unc   CatBoost RMSEWithUncertainty (Gaussian mean and variance). Same library as cat_mq with a
            likelihood loss instead of pinball, so cat_mq vs cat_unc is the loss swap with the library held fixed.
Every model trains on the same rows as stage 4 (fit block minus its last 10%, 20-row gap); boosted models
early-stop on that last 10%. Nothing here reads the eval block for any choice, and fold 0 is refused.
Settings are fixed in SETTINGS below and were not changed after seeing any result.

Run (resumable: finished models are skipped):
  .venv\\Scripts\\python.exe src\\s7_zoo.py --quick       smoke test on fold 5, a few minutes
  .venv\\Scripts\\python.exe src\\s7_zoo.py               all models, folds 1-5
Options: --folds 3 5   --models qrf cat_mq   --force
Writes artifacts_v2\\stage7\\fold{k}\\<model>.joblib (cal_q and eval_q, same layout as stage 4)
and outputs\\stage7\\fit_log.csv. Next: src\\s7_analyze.py
"""
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s4_factorial import STATE, state_features

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

MODELS = ("qrf", "xgb_mq", "cat_mq", "cat_unc")
FEATURES = "all+state"
CAP = 1000
LR = 0.1      # boosted zoo models: 0.1 with a 1,000-round cap (CatBoost MultiQuantile costs about 4 s per round on 2 cores)
SETTINGS = {
    "qrf": {"n_estimators": 200, "min_samples_leaf": 20, "max_features": 0.33, "max_samples": 0.5},
    "xgb_mq": {"learning_rate": LR, "max_depth": 6, "min_child_weight": 20, "subsample": 0.8,
               "colsample_bytree": 0.5, "n_estimators": CAP, "early_stopping_rounds": 50},
    "cat_mq": {"learning_rate": LR, "depth": 6, "iterations": CAP, "od_wait": 50},
    "cat_unc": {"learning_rate": LR, "depth": 6, "iterations": CAP, "od_wait": 50},
}


def fit_qrf(A, r, tr, es, P, s, quick):
    from quantile_forest import RandomForestQuantileRegressor
    m = RandomForestQuantileRegressor(n_estimators=30 if quick else s["n_estimators"], min_samples_leaf=s["min_samples_leaf"],
                                      max_features=s["max_features"], max_samples=s["max_samples"], bootstrap=True,
                                      n_jobs=-1, random_state=V.SEED)
    m.fit(A[tr], r[tr])
    out = {p: np.asarray(m.predict(B, quantiles=[float(t) for t in V.TAUS]), float) for p, B in P.items()}
    return out, {"trees": m.n_estimators}


def fit_xgb(A, r, tr, es, P, s, quick):
    import xgboost as xgb
    kw = {k: v for k, v in s.items() if k not in ("n_estimators", "early_stopping_rounds")}
    m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.asarray(V.TAUS, float), tree_method="hist",
                         n_estimators=60 if quick else s["n_estimators"], early_stopping_rounds=s["early_stopping_rounds"],
                         n_jobs=-1, random_state=V.SEED, **kw)
    m.fit(A[tr], r[tr], eval_set=[(A[es], r[es])], verbose=False)
    it = int(m.best_iteration) + 1
    out = {p: np.asarray(m.predict(B, iteration_range=(0, it)), float).reshape(len(B), -1) for p, B in P.items()}
    return out, {"iterations": it}


def _cat(loss, s, quick):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(loss_function=loss, iterations=60 if quick else s["iterations"], learning_rate=s["learning_rate"],
                             depth=s["depth"], od_type="Iter", od_wait=s["od_wait"], use_best_model=True,
                             random_seed=V.SEED, thread_count=-1, allow_writing_files=False, verbose=False)


def fit_cat_mq(A, r, tr, es, P, s, quick):
    m = _cat("MultiQuantile:alpha=" + ",".join(f"{t:g}" for t in V.TAUS), s, quick)
    m.fit(A[tr], r[tr], eval_set=(A[es], r[es]))
    out = {p: np.asarray(m.predict(B), float).reshape(len(B), -1) for p, B in P.items()}
    return out, {"iterations": int(m.get_best_iteration()) + 1}


def fit_cat_unc(A, r, tr, es, P, s, quick):
    from scipy.stats import norm
    m = _cat("RMSEWithUncertainty", s, quick)
    m.fit(A[tr], r[tr], eval_set=(A[es], r[es]))
    z = norm.ppf(V.TAUS)
    out = {}
    for p, B in P.items():
        mv = np.asarray(m.predict(B, prediction_type="RMSEWithUncertainty"), float)   # columns: mean, variance
        out[p] = mv[:, [0]] + np.sqrt(np.maximum(mv[:, [1]], 0.0)) * z[None, :]
    return out, {"iterations": int(m.get_best_iteration()) + 1}


FIT = {"qrf": fit_qrf, "xgb_mq": fit_xgb, "cat_mq": fit_cat_mq, "cat_unc": fit_cat_unc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 5 only, 15,000 rows, few trees")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 is the frozen split (test set). The zoo runs on folds 1-5 only.")
    folds = [5] if args.quick else args.folds
    tag = "stage7_quick" if args.quick else "stage7"
    root, out = V.ART2 / tag, V.stage_dir(tag)
    V.save_run_config(out, "s7_zoo.py", {"models": args.models, "folds": folds, "features": FEATURES, "gate": "none",
                                         "settings": SETTINGS, "quick": args.quick,
                                         "early_stopping": "last 10% of the fit rows, 20-row gap (boosted models)"})
    log_path = out / "fit_log.csv"
    todo = [(k, m) for k in folds for m in args.models if args.force or not (root / f"fold{k}" / f"{m}.joblib").exists()]
    print(f"{len(todo)} model fits to run", flush=True)
    for k in folds:
        mine = [m for kk, m in todo if kk == k]
        if not mine:
            continue
        (root / f"fold{k}").mkdir(parents=True, exist_ok=True)
        f = V.load_fold(k)
        st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
        X = {p: pd.concat([f[p]["X"], st[p]], axis=1) for p in V.FOLD_PARTS}
        sp = {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS}
        r_fit = f["fit"]["y"] - sp["fit"]
        tr, es = V.es_split(len(r_fit))
        cols = list(f["fit"]["X"].columns) + STATE
        A = {p: X[p][cols].to_numpy(np.float32) for p in V.FOLD_PARTS}
        if args.quick:
            tr = tr[np.linspace(0, len(tr) - 1, min(15000, len(tr))).astype(int)]
        okc = V.scored_mask(f["cal"]["meta"])
        for m in mine:
            t0 = time.time()
            q, info = FIT[m](A["fit"], r_fit, tr, es, {"cal": A["cal"], "eval": A["eval"]}, SETTINGS[m], args.quick)
            Q = {p: V.clean_q(q[p] + sp[p][:, None]) for p in ("cal", "eval")}
            sec = time.time() - t0
            joblib.dump({"model": m, "fold": k, "cal_q": Q["cal"].astype("float32"), "eval_q": Q["eval"].astype("float32"),
                         "info": info, "settings": SETTINGS[m], "train_rows": int(len(tr)), "es_rows": int(len(es))},
                        root / f"fold{k}" / f"{m}.joblib", compress=3)
            crps_cal = float(V.crps_quantiles(f["cal"]["y"][okc], Q["cal"][okc], V.TAUS).mean())
            row = {"fold": k, "model": m, "seconds": round(sec, 1), "cal_crps": round(crps_cal, 4),
                   "n_features": len(cols), "train_rows": int(len(tr)), "info": json.dumps(info)}
            pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
            print(f"fold {k} {m:8s} {sec / 60:6.1f} min  cal CRPS {crps_cal:.3f}  {info}", flush=True)
    print("done. Next: .venv\\Scripts\\python.exe src\\s7_analyze.py" + (" --quick" if args.quick else ""))


if __name__ == "__main__":
    main()
