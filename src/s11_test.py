"""Stage 11: the single test-set evaluation of the frozen finalists.

Run:  .venv\\Scripts\\python.exe src\\s11_test.py                 the real run (fold 0; once)
      .venv\\Scripts\\python.exe src\\s11_test.py --dry-run 5     the same code on rolling fold 5 (no test data; for checking)
Options: --quick (dry run only: 15,000 fit rows, few trees)
Needs: outputs\\stage10\\finalists.json COMMITTED to git (checked here), stages 1-7 code.
Writes artifacts_v2\\stage11\\*.joblib (base-model predictions on validation and test), outputs\\stage11\\test_*.csv,
and one line per finalist in outputs\\test_log.csv.

Procedure on the final split (fold 0: fit = train, cal = validation, eval = TEST), identical to the rolling folds:
  1. every base model a finalist needs is fitted on the fit block with stage-4 / stage-7 settings and seed 42
     (early stopping on the last 10% of fit), and predicts validation and test;
  2. the stage-5 change classifier ("full" inputs) is fitted on the fit block and predicts validation and test;
  3. the stage-2 hybrid floor is built (center per cell chosen on validation);
  4. s9_ensemble.recipes() builds the forecasts; every weight, member and correction is chosen on validation;
  5. only the finalists are scored on the test set, and each is logged with log_test_touch().
Then: leaderboard (all metrics, by group), reliability and PIT tables, H1/H2 paired tests from finalists.json
(DM with Newey-West, Holm over H1 + H2, 95% block-bootstrap intervals). The frozen class-paper predictions in
artifacts\\dt10\\preds\\test_q.joblib, scored before this study, are listed for context only (no new touch, no tests).
"""
import argparse
import json
import subprocess
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s4_factorial import STATE, rank_features, run_cell, state_features
from s4b_switch import hybrid
from s5_anticipate import CLASSES, KEEP_UNCHANGED, derived, state_frame
from s7_zoo import FIT as ZOO_FIT, SETTINGS as ZOO_SETTINGS
from s9_ensemble import BASE, GROUPS, p_change, recipes

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

S4_CELLS = {"lgb_g0": ("lgb", 0, "all+state", "default"), "lgb_g1": ("lgb", 1, "all+state", "default"),
            "ngb_g1": ("ngb", 1, "top100", "default")}


def needed_models(finalists):
    need = set()
    for f in finalists:
        if "vinc" in f:
            need |= set(BASE)
        elif "|" in f:
            need.add(f.split("|", 1)[1])
    return sorted(need)


def check_frozen(path):
    """The finalist file must be committed and unchanged since the commit."""
    rel = str(path).replace("\\", "/")
    when = subprocess.run(["git", "log", "-1", "--format=%cI %h", "--", rel], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel]).returncode != 0
    if not when or dirty:
        raise SystemExit(f"{rel} is not committed (or changed since its commit). Commit the freeze before the test run.")
    return when


def classifier(k, f, final):
    """Stage-5 'full' change classifier refitted on fold k (same inputs, settings, row thinning and weights)."""
    import lightgbm as lgb
    base = joblib.load(V.ART2 / "base.joblib")
    idx = joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")["idx"]
    dv, st = derived(base)
    del base
    X, lab, ok = {}, {}, {}
    for p in V.FOLD_PARTS:
        m = f[p]["meta"]
        X[p] = pd.concat([f[p]["X"].reset_index(drop=True), state_frame(m, st.iloc[idx[p]]),
                          dv.iloc[idx[p]].reset_index(drop=True)], axis=1)
        lab[p] = m["regime_target"].to_numpy()
        ok[p] = V.scored_mask(m) & np.isin(lab[p], CLASSES)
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
    cols = list(X["fit"].columns)
    m = lgb.LGBMClassifier(objective="multiclass", n_estimators=400, learning_rate=0.1, num_leaves=31, min_child_samples=50,
                           colsample_bytree=0.5, subsample=0.8, subsample_freq=1, random_state=V.SEED, n_jobs=-1, verbose=-1)
    m.fit(X["fit"][cols].iloc[tr], yfit[tr], sample_weight=w, eval_set=[(X["fit"][cols].iloc[es], yfit[es])],
          callbacks=[lgb.early_stopping(30, verbose=False)])
    out = {}
    for p in ("cal", "eval"):
        P = np.zeros((len(lab[p]), len(CLASSES)))
        P[:, m.classes_] = m.predict_proba(X[p][cols], num_iteration=m.best_iteration_)
        out[p] = P
    return out, int(m.best_iteration_ or 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=None, metavar="FOLD", help="run on rolling fold FOLD instead of the test set")
    ap.add_argument("--quick", action="store_true", help="dry run only: small fits")
    args = ap.parse_args()
    dry = args.dry_run is not None
    if args.quick and not dry:
        raise SystemExit("--quick is only for --dry-run")
    k = args.dry_run if dry else V.FINAL_FOLD
    if dry and k == V.FINAL_FOLD:
        raise SystemExit("--dry-run needs a rolling fold (1-5)")
    tag = "stage11_dry" if dry else "stage11"
    root, out = V.ART2 / tag, V.stage_dir(tag)
    root.mkdir(parents=True, exist_ok=True)
    fz = V.OUT / ("stage10_quick" if args.quick else "stage10") / "finalists.json"
    if not fz.exists():
        fz = V.OUT / "stage10" / "finalists.json"
    frozen = json.loads(fz.read_text())
    finalists = list(frozen["finalists"])
    commit_info = "dry run" if dry else check_frozen(fz)
    if not dry:
        done = pd.read_csv(V.TEST_LOG) if V.TEST_LOG.exists() else pd.DataFrame(columns=["model", "script"])
        if (done["script"] == "s11_test.py").any():
            raise SystemExit("s11_test.py has already scored the test set (see outputs\\test_log.csv). It runs once.")
    need = needed_models(finalists)
    print(f"{'DRY RUN on fold ' + str(k) if dry else 'TEST RUN (fold 0)'}; finalists: {finalists}; base models: {need}", flush=True)

    f = V.load_fold(k, final=not dry)
    st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
    X = {p: pd.concat([f[p]["X"], st[p]], axis=1) for p in V.FOLD_PARTS}
    sp = {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS}
    y = {p: f[p]["y"] for p in V.FOLD_PARTS}
    r_fit = y["fit"] - sp["fit"]
    tr_all, es = V.es_split(len(r_fit))
    tr_q = tr_all[np.linspace(0, len(tr_all) - 1, min(15000, len(tr_all))).astype(int)] if args.quick else tr_all
    base_cols = list(f["fit"]["X"].columns)
    ranked = rank_features(f["fit"]["X"], r_fit, tr_all, es, root / "feature_rank.json")
    D = {"X": X, "y": y, "sp": sp, "regime": {p: f[p]["meta"]["regime_now"].to_numpy() for p in V.FOLD_PARTS},
         "ok": {p: V.scored_mask(f[p]["meta"]) for p in V.FOLD_PARTS},
         "cols": {"top100": ranked[:100], "all": base_cols, "all+state": base_cols + STATE}}
    A = {p: X[p][base_cols + STATE].to_numpy(np.float32) for p in V.FOLD_PARTS}
    fitlog = []
    B = {}
    for m in need:
        path = root / f"{m}.joblib"
        if not path.exists():
            t0 = time.time()
            if m in S4_CELLS:
                Q, info = run_cell(*S4_CELLS[m], D, 0, args.quick, V.SEED)
            else:
                q, info = ZOO_FIT[m](A["fit"], r_fit, tr_q, es, {"cal": A["cal"], "eval": A["eval"]}, ZOO_SETTINGS[m], args.quick)
                Q = {p: V.clean_q(q[p] + sp[p][:, None]) for p in ("cal", "eval")}
            joblib.dump({"model": m, "fold": k, "cal_q": Q["cal"].astype("float32"), "eval_q": Q["eval"].astype("float32"),
                         "info": info}, path, compress=3)
            fitlog.append({"model": m, "minutes": round((time.time() - t0) / 60, 1)})
            print(f"  fitted {m} in {(time.time() - t0) / 60:.1f} min", flush=True)
        d = joblib.load(path)
        B[m] = (np.asarray(d["cal_q"], float), np.asarray(d["eval_q"], float))
    cpath = root / "change_proba.joblib"
    if not cpath.exists():
        P, it = classifier(k, f, not dry)
        joblib.dump({"cal": P["cal"].astype("float32"), "eval": P["eval"].astype("float32"), "iters": it}, cpath, compress=3)
    P = joblib.load(cpath)
    yc, ye, mc, me = y["cal"], y["eval"], f["cal"]["meta"], f["eval"]["meta"]
    Q, info = recipes(B, V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval")), yc, mc, me,
                      p_change(P["cal"], mc), p_change(P["eval"], me))
    missing = [x for x in finalists if x not in Q]
    if missing:
        raise SystemExit(f"finalists not produced by recipes(): {missing}")

    # ---------------- the test touch: finalists only
    for name in finalists:
        if not dry:
            V.log_test_touch(name, "s11_test.py", selected_on=f"rolling folds 1-5; frozen in {fz} ({commit_info})",
                             note=", ".join(frozen["finalists"][name]))
    joblib.dump({"finalists": {n: Q[n].astype("float32") for n in finalists}, "primary": frozen["primary"],
                 "roles": frozen["finalists"], "y": ye, "meta": me, "info": info}, root / "final_forecasts.joblib", compress=3)
    S, REL, PIT = [], [], []
    for n in finalists:
        S.append(V.score_table(ye, Q[n], me, n, k, "eval"))
        REL.append(V.reliability_table(ye, Q[n], me, n, k, "eval"))
        PIT.append(V.pit_table(ye, Q[n], me, n, k, "eval"))
    frozen_path = V.Path("artifacts") / "dt10" / "preds" / "test_q.joblib"
    if not dry and frozen_path.exists():
        old = joblib.load(frozen_path)
        for n, Qo in old["models"].items():
            S.append(V.score_table(ye, Qo, me, f"frozen (class paper): {n}", k, "eval"))
    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "test_scores.csv", index=False)
    pd.concat(REL).to_csv(out / "test_reliability.csv", index=False)
    pd.concat(PIT).to_csv(out / "test_pit.csv", index=False)

    prim = frozen["primary"]
    pairs = [("H1", *frozen["hypotheses"]["H1"])] + [("H2", a, b) for a, b in frozen["hypotheses"]["H2"]]
    rows = []
    for h, a, b in pairs:
        t = V.paired_table(ye, Q[a], Q[b], me, a, b, k, "eval", group_names=["all"])
        t.insert(0, "hypothesis", h)
        rows.append(t)
    H = pd.concat(rows, ignore_index=True)
    H["holm_p"] = V.holm(H["dm_p"].to_numpy())
    H.to_csv(out / "test_hypotheses.csv", index=False)
    G = pd.concat([V.paired_table(ye, Q[n], Q["floor"], me, n, "floor", k, "eval",
                                  group_names=[g for g in V.groups(me, ye) if g in GROUPS or g.startswith("trans:")])
                   for n in finalists if n != "floor"], ignore_index=True)
    G.to_csv(out / "test_groups_vs_floor.csv", index=False)
    lb = S[S.group == "all"].sort_values("crps_grid")
    lb.to_csv(out / "test_leaderboard.csv", index=False)
    V.save_run_config(out, "s11_test.py", {"fold": k, "dry_run": dry, "finalists_file": str(fz), "finalists_commit": commit_info,
                                           "base_models": need, "fit_minutes": fitlog, "top3_on_validation": info["top3"],
                                           "validation_crps": info["cal_crps"], "classifier_rounds": int(P["iters"])})
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\n{'Dry-run fold ' + str(k) if dry else 'TEST'} leaderboard (all scored rows):")
    print(lb[["model", "n", "crps_grid", "mae", "cov50", "cov80", "cov95", "width95", "winkler95"]].to_string(index=False))
    print(f"\nPre-registered tests (primary = {prim}; diff = a - b, negative = a better):")
    print(H[["hypothesis", "a", "b", "diff", "ci_lo", "ci_hi", "dm_p", "holm_p"]].to_string(index=False))
    g = G[G.group.isin(["running", "changing", "unchanged"])]
    print("\nBy group, each finalist minus the floor (descriptive):")
    print(g[["a", "group", "n", "a_mean", "b_mean", "diff", "ci_lo", "ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
