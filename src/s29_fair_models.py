"""Stage 29: is the model comparison fair? Tunes the QRF, XGBoost and CatBoost, and repeats the QRF with other seeds.

Run:  .venv\\Scripts\\python.exe src\\s29_fair_models.py --quick     smoke test on fold 5, a few minutes, separate folder
      .venv\\Scripts\\python.exe src\\s29_fair_models.py             everything, folds 1-5; overnight; finished fits are skipped on a restart
      .venv\\Scripts\\python.exe src\\s29_fair_models.py --report    only rebuild the tables from the finished fits
POST HOC robustness check, folds 1-5 only (fold 0, the test month, is refused). The pre-specified forecast does not change whatever comes out.

Design, written before anything was scored
  Same rows, inputs (all + state), target (thickness minus setpoint) and early-stopping rows as s7_zoo.py.
  Tuning: random search with the budget used for LightGBM and NGBoost in s4_factorial.py: the s7 setting plus 12 drawn settings, each fitted on
    40,000 evenly spaced fit rows and compared by mean pinball loss at 5 levels (0.025, 0.25, 0.5, 0.75, 0.975) on the calibration block.
    The best setting is refitted on all fit rows at 21 levels. The evaluation block is never used for a choice.
  Seeds: the QRF at its s7 setting with seeds 43 to 46 (42 is the stored one).
  Report: CRPS alone and inside the floor mixture (weights per change-probability bin from the calibration block, as in the paper), by fold;
    differences from the floor and from the pre-specified QRF mixture with the 200-row block bootstrap.
Writes artifacts_v2\\stage29\\fold{k}\\*.joblib and outputs\\stage29\\*.csv
"""
import argparse
import json
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s4_factorial import PROXY, STATE, state_features
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s7_zoo import SETTINGS
from s9_ensemble import p_change

warnings.filterwarnings("ignore")
TRIALS, TUNE_ROWS, RNG, SEEDS = 12, 40000, 2029, (43, 44, 45, 46)
SPACE = {"qrf": {"min_samples_leaf": [5, 10, 20, 50, 100], "max_features": [0.1, 0.2, 0.33, 0.5], "max_samples": [0.3, 0.5, 0.8]},
         "xgb_mq": {"learning_rate": [0.03, 0.05, 0.1], "max_depth": [4, 6, 8], "min_child_weight": [5, 20, 100], "subsample": [0.6, 0.8, 1.0],
                    "colsample_bytree": [0.3, 0.5, 0.8], "reg_lambda": [1.0, 5.0, 20.0]},
         "cat_mq": {"learning_rate": [0.03, 0.05, 0.1], "depth": [4, 6, 8], "l2_leaf_reg": [1.0, 3.0, 10.0], "rsm": [0.3, 0.5, 1.0]}}
CAP = {"xgb_mq": 1500, "cat_mq": 1000}


def fit(model, A, r, tr, es, P, s, levels, seed=V.SEED, quick=False):
    t = [float(V.TAUS[j]) for j in levels]
    if model == "qrf":
        from quantile_forest import RandomForestQuantileRegressor
        m = RandomForestQuantileRegressor(n_estimators=20 if quick else (100 if len(levels) < 21 else 200), bootstrap=True, n_jobs=-1, random_state=seed, **s)
        m.fit(A[tr], r[tr])
        return {p: np.asarray(m.predict(B, quantiles=t), float) for p, B in P.items()}, m.n_estimators
    cap = 40 if quick else CAP[model]
    if model == "xgb_mq":
        import xgboost as xgb
        m = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=np.asarray(t), tree_method="hist", n_estimators=cap, early_stopping_rounds=50, n_jobs=-1, random_state=seed, **s)
        m.fit(A[tr], r[tr], eval_set=[(A[es], r[es])], verbose=False)
        it = int(m.best_iteration) + 1
        return {p: np.asarray(m.predict(B, iteration_range=(0, it)), float).reshape(len(B), -1) for p, B in P.items()}, it
    from catboost import CatBoostRegressor
    m = CatBoostRegressor(loss_function="MultiQuantile:alpha=" + ",".join(f"{x:g}" for x in t), iterations=cap, od_type="Iter", od_wait=50, use_best_model=True,
                          random_seed=seed, thread_count=-1, allow_writing_files=False, verbose=False, **s)
    m.fit(A[tr], r[tr], eval_set=(A[es], r[es]))
    return {p: np.asarray(m.predict(B), float).reshape(len(B), -1) for p, B in P.items()}, int(m.get_best_iteration()) + 1


def default(model):
    return {k: v for k, v in SETTINGS[model].items() if k not in ("n_estimators", "early_stopping_rounds", "iterations", "od_wait")}


def jobs(folds):
    """Most informative first: the tuned models, then the QRF seeds. The order does not affect any result."""
    return [(k, m, None) for m in ("qrf", "xgb_mq", "cat_mq") for k in folds] + [(k, "qrf", s) for s in SEEDS for k in folds]


def name(model, seed):
    return f"{model}_tuned" if seed is None else f"{model}_seed{seed}"


def run(folds, root, out, quick):
    todo = [j for j in jobs(folds) if not (root / f"fold{j[0]}" / f"{name(*j[1:])}.joblib").exists()]
    print(f"{len(todo)} fits to run", flush=True)
    D, t_all = None, time.time()
    for n, (k, model, seed) in enumerate(todo, 1):
        if D is None or D["k"] != k:
            f = V.load_fold(k)
            st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
            cols = list(f["fit"]["X"].columns) + STATE
            sp = {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS}
            D = {"k": k, "A": {p: pd.concat([f[p]["X"], st[p]], axis=1)[cols].to_numpy(np.float32) for p in V.FOLD_PARTS}, "sp": sp,
                 "r": {p: f[p]["y"] - sp[p] for p in V.FOLD_PARTS}, "ok": V.scored_mask(f["cal"]["meta"])}
        A, r, ok = D["A"], D["r"], D["ok"]
        tr, es = V.es_split(len(r["fit"]))
        if quick:
            tr = tr[np.linspace(0, len(tr) - 1, 6000).astype(int)]
        t0, s, trials = time.time(), default(model), []
        if seed is None:
            rng = np.random.default_rng(RNG)
            cand = [dict(s)] + [{a: v[int(rng.integers(len(v)))] for a, v in SPACE[model].items()} for _ in range(2 if quick else TRIALS)]
            sub = tr[np.linspace(0, len(tr) - 1, min(TUNE_ROWS, len(tr))).astype(int)]
            t = V.TAUS[PROXY]
            for c in cand:
                q, it = fit(model, A["fit"], r["fit"], sub, es, {"cal": A["cal"][ok]}, c, PROXY, quick=quick)
                d = r["cal"][ok][:, None] - np.sort(q["cal"], axis=1)
                trials.append({**c, "cal_pinball": float(np.maximum(t * d, (t - 1) * d).mean()), "rounds": it})
                print(f"    trial {len(trials):2d}/{len(cand)}  {trials[-1]['cal_pinball']:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
            s = cand[int(np.argmin([x["cal_pinball"] for x in trials]))]
        q, it = fit(model, A["fit"], r["fit"], tr, es, {"cal": A["cal"], "eval": A["eval"]}, s, range(len(V.TAUS)), V.SEED if seed is None else seed, quick)
        Q = {p: V.clean_q(q[p] + D["sp"][p][:, None]).astype("float32") for p in q}
        (root / f"fold{k}").mkdir(parents=True, exist_ok=True)
        fp = root / f"fold{k}" / f"{name(model, seed)}.joblib"
        joblib.dump({"cal_q": Q["cal"], "eval_q": Q["eval"], "settings": s, "rounds": it, "trials": trials}, fp.with_suffix(".tmp"), compress=3)
        fp.with_suffix(".tmp").replace(fp)
        row = {"fold": k, "model": name(model, seed), "minutes": round((time.time() - t0) / 60, 1), "settings": json.dumps(s), "rounds": it}
        pd.DataFrame([row]).to_csv(out / "fit_log.csv", mode="a", header=not (out / "fit_log.csv").exists(), index=False)
        print(f"[{n}/{len(todo)}] fold {k} {row['model']:14s} {row['minutes']} min, total {(time.time() - t_all) / 3600:.1f} h, {time.strftime('%H:%M')}", flush=True)


def report(folds, root, out):
    names = [n for n in dict.fromkeys(name(m, s) for _, m, s in jobs(folds)) if any((root / f"fold{k}" / f"{n}.joblib").exists() for k in folds)]
    if not names:
        return print("nothing finished yet")
    B = {}
    for k in folds:
        f = V.load_fold(k, need_X=False)
        mc, me, yc = f["cal"]["meta"], f["eval"]["meta"], f["cal"]["y"]
        P = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        gc, ge = p_bin(p_change(P["proba_cal"]["full"], mc)), p_bin(p_change(P["proba"]["full"], me))
        Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
        S = {"floor": Fe}
        src = {"qrf (paper)": V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib", **{n: root / f"fold{k}" / f"{n}.joblib" for n in names}}
        for n, p in src.items():
            if p.exists():
                q = joblib.load(p)
                Mc, Me = V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])
                w = choose_weights(mixture, Fc, Mc, yc, V.scored_mask(mc), gc)
                S["alone|" + n], S["mix|" + n] = Me, V.clean_q(mixture(Fe, Me, np.array([w.get(x, 0.0) for x in ge])))
        B[k] = ({n: np.nan_to_num(V.row_scores(f["eval"]["y"], q)["crps_grid"]) for n, q in S.items()}, V.groups(me, f["eval"]["y"]))
    R, F = [], []
    for n in dict.fromkeys(x for k in folds for x in B[k][0]):
        ks = [k for k in folds if n in B[k][0]]
        F.append({"forecast": n, "folds": len(ks), "mean_minus_floor": np.mean([(B[k][0][n] - B[k][0]["floor"])[B[k][1]["all"]].mean() for k in ks]), "mean": np.mean([B[k][0][n][B[k][1]["all"]].mean() for k in ks]), **{f"fold{k}": B[k][0][n][B[k][1]["all"]].mean() for k in ks}})
        for g in ("all", "running", "changing", "unchanged"):
            m = np.concatenate([B[k][1][g] for k in ks])
            for ref in ("floor", "mix|qrf (paper)"):
                if n != ref:
                    e, lo, hi = V.boot_ci(np.concatenate([B[k][0][n] - B[k][0][ref] for k in ks]), m)
                    R.append({"forecast": n, "minus": ref, "group": g, "folds": len(ks), "diff": e, "lo": lo, "hi": hi})
    F, R = pd.DataFrame(F), pd.DataFrame(R)
    F.to_csv(out / "by_fold.csv", index=False)
    R.to_csv(out / "paired.csv", index=False)
    pd.set_option("display.width", 200)
    print(F.round(3).to_string(index=False))
    print(R[R.group == "all"].round(3).to_string(index=False))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a.add_argument("--quick", action="store_true")
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    if V.FINAL_FOLD in a.folds:
        raise SystemExit("fold 0 holds the test month; this stage runs on folds 1-5 only.")
    folds, tag = ([5], "stage29_quick") if a.quick else (a.folds, "stage29")
    root, out = V.ART2 / tag, V.stage_dir(tag)
    if not a.report:
        if sys.platform == "win32":                       # keep Windows awake while this runs; ends with the program, no setting is changed
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        V.save_run_config(out, "s29_fair_models.py", {"space": SPACE, "trials": TRIALS, "tune_rows": TUNE_ROWS, "seeds": SEEDS, "cap": CAP, "folds": folds, "post_hoc": True})
        run(folds, root, out, a.quick)
    report(folds, root, out)
    print("done", time.strftime("%H:%M"))


if __name__ == "__main__":
    main()
