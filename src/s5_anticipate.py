"""Stage 5a: can anything known at time t anticipate the regime at the target time (10 to 12 min later)?

Run:  .venv\\Scripts\\python.exe src\\s5_anticipate.py                 (folds 1-5, resumable)
      .venv\\Scripts\\python.exe src\\s5_anticipate.py --folds 5       (one fold)
Needs stage 1. Writes artifacts_v2\\stage5\\fold{k}_proba.joblib and outputs\\stage5\\*.csv. No test data.

A LightGBM multiclass model predicts regime_target (steady / recipe_change / startup / off) from inputs at t.
It is fitted on each fold's fit block (early stopping on its last 10%) and scored on the eval block.
Input sets, to see where any signal comes from:
  state        regime_now, minutes in it, thickness now, thickness minus setpoint, change over 1 and 5 samples
  full         state + every sensor and setpoint + derived changes (see derived())
  no_winder    full without the winder stations ST113 / ST114 (roll length, remaining time, counters)
  no_derived   full without the derived changes
References that need no model:
  stays        the regime at the target equals regime_now
  table        P(target | regime_now, minutes-in-regime bin) counted on the fit block
Everything here is available at forecast time. An operator's knowledge of a scheduled recipe change or
planned stop is NOT in the data; outputs\\stage5\\schedule_upper_bound.csv only counts how many changing
rows such knowledge could cover if every recipe change and every stop were announced (an upper bound).
"""
import argparse
import re
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import TIME_EDGES, time_bin

warnings.filterwarnings("ignore", category=UserWarning)

CLASSES = V.REGIMES
SETS = ("state", "full", "no_winder", "no_derived")
KEEP_UNCHANGED = 0.3           # share of unchanged fit rows kept (weighted back), to cut the fit time
PROC = r"Ist_n|Abzug_1_Ist|druck|IstDurchsatz|Auslastung"
STATE = ["st_y_now", "st_y_minus_sp", "st_dy1", "st_dy5", "st_log_mins", "st_recipe", "st_startup", "st_off"]


def derived(base):
    """Causal change features for every supervised row (within segment): setpoint moves and process trends."""
    X, seg = base["X"], base["meta"]["segment"]
    g = X.groupby(seg)
    soll = [c for c in X.columns if "Soll" in c]
    d1 = (X[soll] - g[soll].shift(1)).fillna(0.0)
    d5 = (X[soll] - g[soll].shift(5)).fillna(0.0)
    out = {"dv_soll_changed_1": (d1 != 0).sum(axis=1), "dv_soll_changed_5": (d5 != 0).sum(axis=1),
           "dv_spthick_d1": d1[V.SETPOINT_COL], "dv_spthick_d5": d5[V.SETPOINT_COL]}
    for c in [c for c in X.columns if re.search(PROC, c)]:
        out[f"dv_d5__{c}"] = (X[c] - g[c].shift(5)).fillna(0.0)
    y = base["meta"]["y_now"]
    gy = y.groupby(seg)
    st = {"st_dy1": (y - gy.shift(1)).fillna(0.0), "st_dy5": (y - gy.shift(5)).fillna(0.0)}
    return pd.DataFrame(out).astype("float32"), pd.DataFrame(st).astype("float32")


def state_frame(meta, st_rows):
    sp = meta["setpoint"].to_numpy(float)
    yn = np.where(np.isnan(meta["y_now"]), sp, meta["y_now"]).astype(float)
    r = meta["regime_now"].to_numpy()
    return pd.DataFrame({"st_y_now": yn, "st_y_minus_sp": yn - sp, "st_dy1": st_rows["st_dy1"].to_numpy(),
                         "st_dy5": st_rows["st_dy5"].to_numpy(),
                         "st_log_mins": np.log1p(np.nan_to_num(meta["mins_in_regime"].to_numpy(float))),
                         "st_recipe": (r == "recipe_change") * 1.0, "st_startup": (r == "startup") * 1.0,
                         "st_off": (r == "off") * 1.0}).astype("float32")


def group_of(col):
    if col.startswith("st_"):
        return "state at t (regime, thickness, time in regime)"
    if col.startswith("dv_"):
        return "derived changes (setpoint moves, process trends)"
    if col.startswith(("ST113", "ST114")):
        return "winder stations ST113/ST114"
    if "SDickeProz" in col:
        return "layer thickness share (SDickeProz)"
    if "Soll" in col:
        return "setpoints"
    return "other process sensors"


def onehot(labels):
    return np.column_stack([(labels == c) * 1.0 for c in CLASSES])


def fit_fold(k, root):
    import lightgbm as lgb
    f = V.load_fold(k)
    base = joblib.load(V.ART2 / "base.joblib")
    idx = joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")["idx"]
    dv, st = derived(base)
    del base
    X, lab, ok = {}, {}, {}
    for p in V.FOLD_PARTS:
        m = f[p]["meta"]
        X[p] = pd.concat([f[p]["X"], state_frame(m, st.iloc[idx[p]]), dv.iloc[idx[p]].reset_index(drop=True)], axis=1)
        lab[p] = m["regime_target"].to_numpy()
        ok[p] = V.scored_mask(m) & np.isin(lab[p], CLASSES)
    cols_all = list(X["fit"].columns)
    cols = {"state": STATE, "full": cols_all,
            "no_winder": [c for c in cols_all if not c.startswith(("ST113", "ST114"))],
            "no_derived": [c for c in cols_all if not c.startswith("dv_")]}
    code = {c: i for i, c in enumerate(CLASSES)}
    yfit = np.array([code.get(v, -1) for v in lab["fit"]])
    rnow = f["fit"]["meta"]["regime_now"].to_numpy()
    rows = np.flatnonzero(ok["fit"])
    tr_i, es_i = V.es_split(len(rows))
    tr, es = rows[tr_i], rows[es_i]
    changing = lab["fit"][tr] != rnow[tr]
    unch = np.flatnonzero(~changing)
    keep_u = unch[np.linspace(0, len(unch) - 1, int(len(unch) * KEEP_UNCHANGED)).astype(int)]
    sel = np.sort(np.r_[np.flatnonzero(changing), keep_u])
    w = np.where(changing[sel], 1.0, 1.0 / KEEP_UNCHANGED)
    tr = tr[sel]

    out = {"proba": {}, "proba_cal": {}, "gain": {}, "iters": {}}
    for name in SETS:
        m = lgb.LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.1, num_leaves=31,
                               min_child_samples=50, colsample_bytree=0.5, subsample=0.8, subsample_freq=1,
                               random_state=V.SEED, n_jobs=-1, verbose=-1)
        A = X["fit"][cols[name]]
        m.fit(A.iloc[tr], yfit[tr], sample_weight=w, eval_set=[(A.iloc[es], yfit[es])],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        P = np.zeros((len(lab["eval"]), len(CLASSES)))
        P[:, m.classes_] = m.predict_proba(X["eval"][cols[name]], num_iteration=m.best_iteration_)
        out["proba"][name] = P.astype("float32")
        Pc = np.zeros((len(lab["cal"]), len(CLASSES)))          # cal block: later than the fit rows, used by s5b_blend.py
        Pc[:, m.classes_] = m.predict_proba(X["cal"][cols[name]], num_iteration=m.best_iteration_)
        out["proba_cal"][name] = Pc.astype("float32")
        out["iters"][name] = int(m.best_iteration_ or 0)
        g = pd.Series(m.booster_.feature_importance(importance_type="gain"), index=cols[name])
        out["gain"][name] = g
        print(f"  fold {k} {name:11s} {len(cols[name]):4d} inputs, {out['iters'][name]:3d} rounds", flush=True)

    # model-free references
    fm, em = f["fit"]["meta"], f["eval"]["meta"]
    cf = np.char.add(fm["regime_now"].to_numpy().astype(str), time_bin(fm["mins_in_regime"].to_numpy(float)).astype(str))
    ce = np.char.add(em["regime_now"].to_numpy().astype(str), time_bin(em["mins_in_regime"].to_numpy(float)).astype(str))
    oh = onehot(lab["fit"])
    glob = oh[ok["fit"]].mean(axis=0)
    tab = {c: (oh[ok["fit"] & (cf == c)].sum(axis=0) + glob) / ((ok["fit"] & (cf == c)).sum() + 1) for c in np.unique(cf)}
    out["proba"]["table"] = np.array([tab.get(c, glob) for c in ce]).astype("float32")
    stay = onehot(em["regime_now"].to_numpy())
    out["proba"]["stays"] = (0.999 * stay + 0.001 / len(CLASSES)).astype("float32")   # floor so the log loss is finite
    joblib.dump(out, root / f"fold{k}_proba.joblib", compress=3)


def avg_precision(score, event):
    o = np.argsort(-score, kind="stable")
    e = event[o].astype(float)
    return float((np.cumsum(e) / np.arange(1, len(e) + 1) * e).sum() / max(e.sum(), 1))


def auroc(score, event):
    from scipy.stats import rankdata
    r = rankdata(score)
    n1, n0 = event.sum(), (~event).sum()
    return float((r[event].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def at_recall(score, event, recall):
    pos = np.sort(score[event])[::-1]
    thr = pos[int(np.ceil(recall * len(pos))) - 1]
    flag = score >= thr
    return float((flag & event).sum() / max(flag.sum(), 1)), float((flag & ~event).sum() / max((~event).sum(), 1))


def report(folds, root, out):
    rows, trans, gains, loss, pieces, sched = [], [], [], {}, [], []
    for k in folds:
        f = V.load_fold(k, parts=("eval",), need_X=False)
        m = f["eval"]["meta"]
        rn, rt = m["regime_now"].to_numpy(), m["regime_target"].to_numpy()
        ok = V.scored_mask(m) & np.isin(rt, CLASSES)
        ch = rn != rt
        Y = onehot(rt)
        d = joblib.load(root / f"fold{k}_proba.joblib")
        pieces.append({"ok": ok, "ch": ch & ok, "un": ~ch & ok})
        for name, P in d["proba"].items():
            P = np.clip(np.asarray(P, float), 1e-6, 1.0)
            P = P / P.sum(axis=1, keepdims=True)
            ll = -np.log((P * Y).sum(axis=1))
            loss.setdefault(name, []).append(np.where(ok, ll, 0.0))
            p_stay = (P * onehot(rn)).sum(axis=1)
            s = 1.0 - p_stay                                        # probability that the regime changes
            ev = ch[ok]
            pr50, fa50 = at_recall(s[ok], ev, 0.5)
            pr80, fa80 = at_recall(s[ok], ev, 0.8)
            pred = np.array(CLASSES)[P.argmax(axis=1)]
            rows.append({"fold": k, "model": name, "n": int(ok.sum()), "changing_rows": int(ev.sum()),
                         "log_loss": ll[ok].mean(), "log_loss_changing": ll[ok & ch].mean(), "log_loss_unchanged": ll[ok & ~ch].mean(),
                         "brier": ((P - Y) ** 2).sum(axis=1)[ok].mean(), "accuracy": (pred == rt)[ok].mean(),
                         "change_auprc": avg_precision(s[ok], ev), "change_auroc": auroc(s[ok], ev),
                         "change_base_rate": ev.mean(), "precision_at_recall50": pr50, "false_alarm_rate_at_recall50": fa50,
                         "precision_at_recall80": pr80, "false_alarm_rate_at_recall80": fa80})
            for a in CLASSES:
                for b in CLASSES:
                    mm = ok & (rn == a) & (rt == b)
                    if a != b and mm.sum() >= 20:
                        j = CLASSES.index(b)
                        trans.append({"fold": k, "model": name, "transition": f"{a}->{b}", "rows": int(mm.sum()),
                                      "mean_prob_of_true_target": P[mm, j].mean(), "share_predicted_correctly": (pred[mm] == b).mean(),
                                      "share_prob_change_over_0.5": (s[mm] > 0.5).mean()})
        for name, g in d["gain"].items():
            if name != "state":
                gg = g.groupby([group_of(c) for c in g.index]).sum() / g.sum()
                for grp, v in gg.items():
                    gains.append({"fold": k, "model": name, "group": grp, "gain_share": v})
                top = (g / g.sum()).sort_values(ascending=False).head(25)
                for c, v in top.items():
                    gains.append({"fold": k, "model": name, "group": "TOP INPUT: " + c, "gain_share": v})
        # what announced schedules could cover, if every recipe change and every stop were announced
        okc = ok & ch
        sched.append({"fold": k, "changing_rows": int(okc.sum()),
                      "to_recipe_change": int((okc & (rt == "recipe_change")).sum()),
                      "to_off": int((okc & (rt == "off")).sum()),
                      "to_startup": int((okc & (rt == "startup")).sum()),
                      "to_steady (settling, no announcement needed)": int((okc & (rt == "steady")).sum())})
    R = pd.DataFrame(rows)
    R.to_csv(out / "classifier_scores.csv", index=False)
    T = pd.DataFrame(trans)
    T.to_csv(out / "transition_recall.csv", index=False)
    G = pd.DataFrame(gains)
    G.to_csv(out / "gain_shares.csv", index=False)
    pd.DataFrame(sched).to_csv(out / "schedule_upper_bound.csv", index=False)

    J = {n: np.concatenate(v) for n, v in loss.items()}
    M = {g: np.concatenate([p[g] for p in pieces]) for g in ("ok", "ch", "un")}
    pairs = [("full", "stays"), ("full", "table"), ("state", "table"), ("full", "state"), ("full", "no_winder"), ("full", "no_derived")]
    pr = []
    for a, b in pairs:
        for g, lab in (("ok", "all"), ("ch", "changing"), ("un", "unchanged")):
            dmean, lo, hi = V.boot_ci(J[a] - J[b], M[g])
            pr.append({"a": a, "b": b, "group": lab, "n": int(M[g].sum()), "log_loss_a_minus_b": dmean, "ci_lo": lo, "ci_hi": hi})
    Pp = pd.DataFrame(pr)
    Pp.to_csv(out / "paired_log_loss.csv", index=False)
    V.save_run_config(out, "s5_anticipate.py", {"folds": folds, "keep_unchanged": KEEP_UNCHANGED, "time_edges": TIME_EDGES,
                                                "process_pattern": PROC, "sets": SETS})
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\nMean over folds {folds} (eval blocks):")
    print(R.groupby("model")[["log_loss", "log_loss_changing", "log_loss_unchanged", "accuracy", "change_auprc", "change_auroc",
                              "change_base_rate", "precision_at_recall50", "precision_at_recall80",
                              "false_alarm_rate_at_recall80"]].mean().sort_values("log_loss").to_string())
    print("\nPaired log-loss differences, folds joined (negative = first is better), 95% block bootstrap:")
    print(Pp.to_string(index=False))
    t = T[T.model.isin(["full", "table"])].groupby(["transition", "model"]).agg(rows=("rows", "sum"),
                                                                               prob_true=("mean_prob_of_true_target", "mean"),
                                                                               predicted=("share_predicted_correctly", "mean")).unstack("model")
    print("\nBy transition: mean probability given to the true target regime, and share predicted correctly:")
    print(t.to_string())
    g = G[(G.model == "full") & ~G.group.str.startswith("TOP")].groupby("group").gain_share.mean().sort_values(ascending=False)
    print("\nShare of the full model's split gain by input group (mean over folds):")
    print(g.to_string())
    top = G[(G.model == "full") & G.group.str.startswith("TOP")].groupby("group").gain_share.agg(["mean", "count"]).sort_values("mean", ascending=False).head(12)
    print("\nTop inputs of the full model (mean gain share, folds in which it is in the top 25):")
    print(top.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 holds the test set; this stage runs on folds 1-5 only.")
    root = V.ART2 / "stage5"
    root.mkdir(parents=True, exist_ok=True)
    out = V.stage_dir("stage5")
    for k in args.folds:
        fp = root / f"fold{k}_proba.joblib"
        if args.force or not fp.exists() or "proba_cal" not in joblib.load(fp):
            fit_fold(k, root)
    have = [k for k in range(1, V.n_folds()) if (root / f"fold{k}_proba.joblib").exists()]
    report(have, root, out)


if __name__ == "__main__":
    main()
