"""Stage 4: controlled factorial that separates what was confounded in NGBoost vs LightGBM.

Design (24 cells per fold): learner (lgb = LightGBM pinball, 21 models; ngb = NGBoost Laplace likelihood)
  x gate (none; steady / not steady by regime_now, as in the frozen NGBoost)
  x features (top100 by XGBoost gain; all; all+state = all + thickness now and its recent change,
              minutes in the current regime, regime_now indicators)
  x tuning (default = the frozen settings; tuned = same random-search budget, same selection rule)
Every cell of a fold uses the same rows, the same early-stopping rows (last 10% of the fit block),
the same feature lists and the same seed. Selection uses the cal block only; the eval block is
scored later by src\\s4_analyze.py. Loss and library stay aliased inside "learner"; the same-library
loss swap (CatBoost MultiQuantile vs RMSEWithUncertainty) is in the model-zoo stage.

Run (resumable: finished cells are skipped; fold 0 / the test set is refused here):
  .venv\\Scripts\\python.exe src\\s4_factorial.py --quick                      smoke test, about 5 minutes
  .venv\\Scripts\\python.exe src\\s4_factorial.py --tune default               all default cells, folds 1-5
  .venv\\Scripts\\python.exe src\\s4_factorial.py --tune tuned --learner lgb   tuned LightGBM cells
  .venv\\Scripts\\python.exe src\\s4_factorial.py --tune tuned --learner ngb   tuned NGBoost cells (slowest)
Options: --folds 3 5   --trials 12   --features top100 all+state   --tune-rows 20000   --force
Tuned LightGBM cells may grow up to 2,000 trees (the frozen cap of 600 was reached by some default models).
Writes artifacts_v2\\stage4\\fold{k}\\*.joblib (predictions) and outputs\\stage4\\fit_log.csv.
"""
import argparse
import itertools
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

LEARNERS, GATES, FEATS, TUNES = ("lgb", "ngb"), (0, 1), ("top100", "all", "all+state"), ("default", "tuned")
PROXY = [V.tau_index(t) for t in (0.025, 0.25, 0.5, 0.75, 0.975)]     # levels used to compare tuning trials
TUNE_ROWS = 40000                                                     # fit rows per tuning trial (evenly spaced); --tune-rows
CAP = {"default": 600, "tuned": 2000}                                 # LightGBM tree cap: frozen value / high enough not to bind
DEFAULT = {"lgb": {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "colsample_bytree": 0.5, "reg_lambda": 0.0},
           "ngb": {"learning_rate": 0.04, "depth": 3, "leaf": 100, "col_sample": 0.8, "minibatch_frac": 0.8}}
SPACE = {"lgb": {"learning_rate": [0.03, 0.05, 0.1], "num_leaves": [15, 31, 63], "min_child_samples": [20, 50, 200],
                 "colsample_bytree": [0.3, 0.5, 0.8], "reg_lambda": [0.0, 5.0, 20.0]},
         "ngb": {"learning_rate": [0.02, 0.04, 0.08], "depth": [2, 3, 4, 5], "leaf": [50, 100, 200],
                 "col_sample": [0.5, 0.8, 1.0], "minibatch_frac": [0.5, 0.8, 1.0]}}
STATE = ["st_y_now", "st_y_minus_sp", "st_dy1", "st_dy5", "st_log_mins", "st_recipe", "st_startup", "st_off"]


def cell_name(learner, gate, feat, tune):
    return f"{learner}__gate{gate}__{feat}__{tune}"


def state_features(k, parts):
    """Causal state inputs for each part: thickness now, its change over 1 and 5 samples, regime timing."""
    base = joblib.load(V.ART2 / "base.joblib")["meta"]
    y = base["y_now"]
    g = y.groupby(base["segment"])
    dy1 = (y - g.shift(1)).fillna(0.0).to_numpy(float)
    dy5 = (y - g.shift(5)).fillna(0.0).to_numpy(float)
    idx = joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")["idx"]
    out = {}
    for p, d in parts.items():
        m = d["meta"]
        sp = m["setpoint"].to_numpy(float)
        yn = np.where(np.isnan(m["y_now"]), sp, m["y_now"]).astype(float)
        r = m["regime_now"].to_numpy()
        out[p] = pd.DataFrame({"st_y_now": yn, "st_y_minus_sp": yn - sp, "st_dy1": dy1[idx[p]], "st_dy5": dy5[idx[p]],
                               "st_log_mins": np.log1p(np.nan_to_num(m["mins_in_regime"].to_numpy(float))),
                               "st_recipe": (r == "recipe_change") * 1.0, "st_startup": (r == "startup") * 1.0,
                               "st_off": (r == "off") * 1.0}).astype("float32")
    return out


def rank_features(X, r, tr, es, path):
    """Gain ranking from one XGBoost point model fitted on the fit block only (cached per fold)."""
    if path.exists():
        return json.loads(path.read_text())
    import xgboost as xgb
    m = xgb.XGBRegressor(n_estimators=2000, early_stopping_rounds=50, tree_method="hist", n_jobs=-1, random_state=V.SEED,
                         max_depth=4, learning_rate=0.1, subsample=0.9, colsample_bytree=0.5, min_child_weight=20)
    m.fit(X.iloc[tr], r[tr], eval_set=[(X.iloc[es], r[es])], verbose=False)
    sc = m.get_booster().get_score(importance_type="gain")
    ranked = sorted(sc, key=sc.get, reverse=True) + [c for c in X.columns if c not in sc]
    path.write_text(json.dumps(ranked))
    return ranked


def fit_lgb(A, r, tr, es, P, params, levels, quick, cap=600):
    import lightgbm as lgb
    out = {p: np.full((len(B), len(V.TAUS)), np.nan) for p, B in P.items()}
    iters = []
    for j in levels:
        m = lgb.LGBMRegressor(objective="quantile", alpha=float(V.TAUS[j]), n_estimators=60 if quick else cap,
                              subsample=0.8, subsample_freq=1, random_state=V.SEED, n_jobs=-1, verbose=-1, **params)
        m.fit(A[tr], r[tr], eval_set=[(A[es], r[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
        iters.append(int(m.best_iteration_ or m.n_estimators))
        for p, B in P.items():
            out[p][:, j] = m.predict(B, num_iteration=m.best_iteration_)
    return out, iters


def fit_ngb(A, r, tr, es, P, params, levels, quick, cap=None):
    from ngboost import NGBRegressor, distns
    from sklearn.tree import DecisionTreeRegressor
    s = float(np.std(r[tr]))
    s = s if s > 1e-6 else 1.0
    base = DecisionTreeRegressor(max_depth=params["depth"], min_samples_leaf=params["leaf"])
    m = NGBRegressor(Dist=distns.Laplace, Base=base, n_estimators=40 if quick else 1000, learning_rate=params["learning_rate"],
                     natural_gradient=True, verbose=False, minibatch_frac=params["minibatch_frac"],
                     col_sample=params["col_sample"], random_state=V.SEED)
    m.fit(A[tr].astype(float), r[tr] / s, X_val=A[es].astype(float), Y_val=r[es] / s, early_stopping_rounds=30)
    bi = getattr(m, "best_val_loss_itr", None)
    mi = None if bi is None else bi + 1
    out = {}
    for p, B in P.items():
        d = m.pred_dist(B.astype(float), max_iter=mi)
        Q = np.full((len(B), len(V.TAUS)), np.nan)
        for j in levels:
            Q[:, j] = d.dist.ppf(V.TAUS[j]) * s
        out[p] = Q
    return out, [len(m.base_models) if mi is None else mi]


FIT = {"lgb": fit_lgb, "ngb": fit_ngb}


def proxy_loss(y_res, Q):
    """Mean pinball loss over the proxy levels (the single selection rule for both learners)."""
    t = V.TAUS[PROXY]
    d = y_res[:, None] - Q[:, PROXY]
    return float(np.maximum(t * d, (t - 1) * d).mean())


def run_cell(learner, gate, feat, tune, D, n_trials, quick, rng_seed, tune_rows=TUNE_ROWS):
    """Fit one cell on a fold. Returns predictions for cal and eval (residual + setpoint) and a log row."""
    cols = D["cols"][feat]
    X = {p: D["X"][p][cols].to_numpy(np.float32) for p in ("fit", "cal", "eval")}
    r = {p: D["y"][p] - D["sp"][p] for p in ("fit", "cal", "eval")}
    steady = {p: D["regime"][p] == "steady" for p in ("fit", "cal", "eval")}
    groups = [("steady", True), ("not_steady", False)] if gate else [("all", None)]
    Q = {p: np.full((len(r[p]), len(V.TAUS)), np.nan) for p in ("cal", "eval")}
    info = {}
    for gname, flag in groups:
        m = {p: (np.ones(len(r[p]), bool) if flag is None else steady[p] == flag) for p in ("fit", "cal", "eval")}
        rows = np.flatnonzero(m["fit"])
        if quick:
            rows = rows[np.linspace(0, len(rows) - 1, min(15000, len(rows))).astype(int)]
        tr_i, es_i = V.es_split(len(rows))
        tr, es = rows[tr_i], rows[es_i]
        params, trials = dict(DEFAULT[learner]), []
        if tune == "tuned":
            rng = np.random.default_rng(rng_seed)            # same trial list for every cell of a learner
            cand = [dict(DEFAULT[learner])] + [{k: v[int(rng.integers(len(v)))] for k, v in SPACE[learner].items()}
                                               for _ in range(n_trials)]
            sub = tr[np.linspace(0, len(tr) - 1, min(tune_rows, len(tr))).astype(int)]
            okc = m["cal"] & D["ok"]["cal"]
            best = np.inf
            for c in cand:
                q, _ = FIT[learner](X["fit"], r["fit"], sub, es, {"cal": X["cal"][okc]}, c, PROXY, quick, CAP[tune])
                loss = proxy_loss(r["cal"][okc], q["cal"])
                trials.append({**c, "cal_proxy_pinball": loss})
                if loss < best:
                    best, params = loss, c
        P = {p: X[p][m[p]] for p in ("cal", "eval")}
        q, iters = FIT[learner](X["fit"], r["fit"], tr, es, P, params, range(len(V.TAUS)), quick, CAP[tune])
        for p in ("cal", "eval"):
            Q[p][m[p]] = q[p] + D["sp"][p][m[p]][:, None]
        info[gname] = {"params": params, "iters": iters, "train_rows": int(len(tr)), "es_rows": int(len(es)), "trials": trials}
    return {p: V.clean_q(Q[p]) for p in Q}, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--learner", choices=LEARNERS + ("both",), default="both")
    ap.add_argument("--tune", choices=TUNES + ("both",), default="both")
    ap.add_argument("--trials", type=int, default=12, help="random-search trials per gate model, on top of the default setting")
    ap.add_argument("--features", nargs="+", choices=FEATS, default=list(FEATS), help="feature levels to fit")
    ap.add_argument("--tune-rows", type=int, default=TUNE_ROWS, help="fit rows used by each tuning trial")
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 5 only, 15,000 rows, few trees, 2 trials")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 is the frozen split (test set). The factorial runs on folds 1-5 only.")
    folds = [5] if args.quick else args.folds
    n_trials = 2 if args.quick else args.trials
    learners = LEARNERS if args.learner == "both" else (args.learner,)
    tunes = TUNES if args.tune == "both" else (args.tune,)
    root = V.ART2 / ("stage4_quick" if args.quick else "stage4")
    out = V.stage_dir("stage4_quick" if args.quick else "stage4")
    V.save_run_config(out, "s4_factorial.py", {"default": DEFAULT, "space": SPACE, "trials": n_trials, "tune_rows": args.tune_rows, "lgb_tree_cap": CAP, "folds": folds, "features": args.features,
                                               "learners": learners, "tunes": tunes,
                                               "proxy_levels": [float(V.TAUS[j]) for j in PROXY], "quick": args.quick,
                                               "early_stopping": "last 10% of the fit rows of each gate, 20-row gap"})
    log_path = out / "fit_log.csv"
    cells = [c for c in itertools.product(learners, GATES, tuple(args.features), tunes)]
    todo = [(k, c) for k in folds for c in cells if args.force or not (root / f"fold{k}" / f"{cell_name(*c)}.joblib").exists()]
    print(f"{len(todo)} cell fits to run ({len(folds) * len(cells) - len(todo)} already done)", flush=True)
    t_start, done = time.time(), 0
    for k in folds:
        mine = [c for kk, c in todo if kk == k]
        if not mine:
            continue
        (root / f"fold{k}").mkdir(parents=True, exist_ok=True)
        f = V.load_fold(k)
        st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
        D = {"X": {p: pd.concat([f[p]["X"], st[p]], axis=1) for p in V.FOLD_PARTS},
             "y": {p: f[p]["y"] for p in V.FOLD_PARTS},
             "sp": {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS},
             "regime": {p: f[p]["meta"]["regime_now"].to_numpy() for p in V.FOLD_PARTS},
             "ok": {p: V.scored_mask(f[p]["meta"]) for p in V.FOLD_PARTS}}
        base_cols = list(f["fit"]["X"].columns)
        tr_i, es_i = V.es_split(len(D["y"]["fit"]))
        ranked = rank_features(f["fit"]["X"], D["y"]["fit"] - D["sp"]["fit"], tr_i, es_i, root / f"fold{k}" / "feature_rank.json")
        D["cols"] = {"top100": ranked[:100], "all": base_cols, "all+state": base_cols + STATE}
        for c in mine:
            t0 = time.time()
            Q, info = run_cell(*c, D, n_trials, args.quick, V.SEED + 1000 * LEARNERS.index(c[0]), args.tune_rows)
            sec = time.time() - t0
            joblib.dump({"cell": c, "fold": k, "cal_q": Q["cal"].astype("float32"), "eval_q": Q["eval"].astype("float32"), "info": info},
                        root / f"fold{k}" / f"{cell_name(*c)}.joblib", compress=3)
            okc = D["ok"]["cal"]
            crps_cal = float(V.crps_quantiles(D["y"]["cal"][okc], Q["cal"][okc], V.TAUS).mean())
            row = {"fold": k, "learner": c[0], "gate": c[1], "features": c[2], "tuning": c[3], "seconds": round(sec, 1),
                   "cal_crps": round(crps_cal, 4), "n_features": len(D["cols"][c[2]]),
                   "iters": json.dumps({g: (int(np.median(v["iters"])), int(np.max(v["iters"]))) for g, v in info.items()}),
                   "params": json.dumps({g: v["params"] for g, v in info.items()})}
            pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
            done += 1
            eta = (time.time() - t_start) / done * (len(todo) - done) / 3600
            print(f"fold {k} {cell_name(*c):38s} {sec / 60:6.1f} min  cal CRPS {crps_cal:.3f}  "
                  f"[{done}/{len(todo)}, about {eta:.1f} h left at this pace]", flush=True)
    print("done. Next: .venv\\Scripts\\python.exe src\\s4_analyze.py" + (" --quick" if args.quick else ""))


if __name__ == "__main__":
    main()
