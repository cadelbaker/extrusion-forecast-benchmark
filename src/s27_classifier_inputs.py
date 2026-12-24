"""Stage 27 (review item R5): which inputs drive the change classifier, by type of change?

Run:  .venv\\Scripts\\python.exe src\\s27_classifier_inputs.py     Needs stages 1, 5. Refits the stage-5 "full" classifier on folds 1-5
      (it was not saved), with the same rows, settings and seed, and records how closely the stored probabilities are reproduced.
POST HOC, folds 1-5 only. Design, written before running
  SHAP values (LightGBM pred_contrib, log-odds scale) on evaluation rows, at most 4,000 evenly spaced rows per fold and question:
    stop           regime now steady; output "off"
    recipe change  regime now steady; output "recipe change"
    start          regime now off; output "off" (a lower value means a start is more likely)
  Reported per question: mean absolute SHAP by input group (groups of s5_anticipate.group_of) as a share of the total, the top 10 inputs,
  and the number of folds in which each is in the top 10. These are associations within the model, not causes.
Writes outputs\\stage27\\*.csv
"""
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

import v2_common as V
from s5_anticipate import CLASSES, KEEP_UNCHANGED, derived, group_of, state_frame

warnings.filterwarnings("ignore", category=UserWarning)
Q = {"stop": ("steady", "off"), "recipe change": ("steady", "recipe_change"), "start": ("off", "off")}


def main():
    out, base = V.stage_dir("stage27"), joblib.load(V.ART2 / "base.joblib")
    dv, st = derived(base)
    G, I, C = [], [], []
    for k in range(1, V.n_folds()):
        f, idx = V.load_fold(k), joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")["idx"]
        X = {p: pd.concat([f[p]["X"], state_frame(f[p]["meta"], st.iloc[idx[p]]), dv.iloc[idx[p]].reset_index(drop=True)], axis=1) for p in ("fit", "eval")}
        m = f["fit"]["meta"]
        lab, now = m["regime_target"].to_numpy(), m["regime_now"].to_numpy()
        rows = np.flatnonzero(V.scored_mask(m) & np.isin(lab, CLASSES))
        y = np.array([CLASSES.index(v) if v in CLASSES else -1 for v in lab])
        a, b = V.es_split(len(rows))
        tr, es = rows[a], rows[b]
        ch = lab[tr] != now[tr]
        un = np.flatnonzero(~ch)
        sel = np.sort(np.r_[np.flatnonzero(ch), un[np.linspace(0, len(un) - 1, int(len(un) * KEEP_UNCHANGED)).astype(int)]])
        w, tr = np.where(ch[sel], 1.0, 1 / KEEP_UNCHANGED), tr[sel]
        clf = lgb.LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.1, num_leaves=31, min_child_samples=50, colsample_bytree=0.5, subsample=0.8, subsample_freq=1, random_state=V.SEED, n_jobs=-1, verbose=-1)
        clf.fit(X["fit"].iloc[tr], y[tr], sample_weight=w, eval_set=[(X["fit"].iloc[es], y[es])], callbacks=[lgb.early_stopping(30, verbose=False)])
        old = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")["proba"]["full"]
        new = np.zeros_like(old, dtype=float)
        new[:, clf.classes_] = clf.predict_proba(X["eval"], num_iteration=clf.best_iteration_)
        C.append({"fold": k, "rounds": clf.best_iteration_, "max_abs_diff": np.abs(new - old).max(), "mean_abs_diff": np.abs(new - old).mean()})
        print(C[-1], flush=True)
        me, cols = f["eval"]["meta"], np.array(X["eval"].columns)
        for q, (r, c) in Q.items():
            i = np.flatnonzero(V.scored_mask(me) & (me["regime_now"].to_numpy() == r))
            i = i[np.linspace(0, len(i) - 1, min(4000, len(i))).astype(int)]
            S = clf.booster_.predict(X["eval"].iloc[i], num_iteration=clf.best_iteration_, pred_contrib=True)
            j = list(clf.classes_).index(CLASSES.index(c)) * (len(cols) + 1)
            s = pd.Series(np.abs(S[:, j:j + len(cols)]).mean(axis=0), index=cols)
            s /= s.sum()
            G += [{"fold": k, "change": q, "group": g, "share": v} for g, v in s.groupby([group_of(c) for c in cols]).sum().items()]
            I += [{"fold": k, "change": q, "input": n, "group": group_of(n), "share": v, "top10": r_ < 10} for r_, (n, v) in enumerate(s.sort_values(ascending=False).items())]
    pd.DataFrame(C).to_csv(out / "refit_check.csv", index=False)
    G, I = pd.DataFrame(G), pd.DataFrame(I)
    G = G.groupby(["change", "group"]).share.agg(["mean", "min", "max"]).reset_index().sort_values(["change", "mean"], ascending=[True, False])
    G.to_csv(out / "groups.csv", index=False)
    I = I.groupby(["change", "input", "group"]).agg(share=("share", "mean"), folds_top10=("top10", "sum")).reset_index().sort_values(["change", "share"], ascending=[True, False])
    I = I.groupby("change").head(15)
    I.to_csv(out / "top_inputs.csv", index=False)
    V.save_run_config(out, "s27_classifier_inputs.py", {"post_hoc": True})
    pd.set_option("display.width", 200)
    print(G.round(3).to_string()); print(I.groupby("change").head(10).round(3).to_string())


if __name__ == "__main__":
    main()
