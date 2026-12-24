"""Stage 21: score the transition-table mixture ONCE on the test month. POST HOC, approved by the author on 2026-12-23.

Run:  .venv\\Scripts\\python.exe src\\s21_test_table.py --check     reproduces known results; scores nothing new
      .venv\\Scripts\\python.exe src\\s21_test_table.py --score     scores the forecast; refuses to run a second time

Plan, written before the score was seen
  Forecast: mix|clf_regime of s15_classifier_floor.py, unchanged (same functions, bins, weight grid, minimum counts). It was designed after
    the stage-11 test run and is the best forecast on folds 1-5 (mean CRPS 2.103).
  Data: fold 0. Tables from the training block; centers and mixture weights from the validation block; change probabilities are the ones
    stage 11 saved for its own classifier (change_proba.joblib). Nothing is refitted or adjusted.
  Comparisons: minus the floor and minus the QRF mixture (mix|qrf), on all scored rows, with the 95% block-bootstrap interval and the
    Diebold-Mariano p-value. Two comparisons, no Holm family with H1/H2, which stay as pre-specified. Row groups are descriptive.
  Reporting: the result goes in the paper whatever it is, labeled as added after the test run. No variant will be scored afterward.
Writes outputs\\stage21\\*.csv and one line in outputs\\test_log.csv.
"""
import argparse
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s15_classifier_floor import center_rule, clf_regime
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change

NAME = "mix|clf_regime"


def build(f, Pc, Pe):
    mc, me, yc = f["cal"]["meta"], f["eval"]["meta"], f["cal"]["y"]
    gc, ge = p_bin(p_change(Pc, mc)), p_bin(p_change(Pe, me))
    Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
    rule = center_rule(f)
    Rc, Re = clf_regime(f["fit"], f["cal"], Pc, rule), clf_regime(f["fit"], f["eval"], Pe, rule)

    def mix(Xc, Xe):
        w = choose_weights(mixture, Fc, Xc, yc, V.scored_mask(mc), gc)
        return V.clean_q(mixture(Fe, Xe, np.array([w.get(x, 0.0) for x in ge]))), w
    return Fe, mix, Rc, Re


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    a.add_argument("--score", action="store_true")
    a = a.parse_args()
    out = V.stage_dir("stage21")
    if a.check:
        f = V.load_fold(5, need_X=False)
        d = joblib.load(V.ART2 / "stage5" / "fold5_proba.joblib")
        _, mix, Rc, Re = build(f, d["proba_cal"]["full"], d["proba"]["full"])
        Q, _ = mix(Rc, Re)
        s = V.row_scores(f["eval"]["y"], Q)["crps_grid"][V.scored_mask(f["eval"]["meta"])].mean()
        print(f"fold 5, this script: {s:.4f}; stage 15: {pd.read_csv(V.OUT / 'stage15' / 'by_fold.csv', index_col=0).loc[NAME, 'fold5']:.4f}")
    f = V.load_fold(0, need_X=False, final=True)
    P = joblib.load(V.ART2 / "stage11" / "change_proba.joblib")
    T = joblib.load(V.ART2 / "stage11" / "final_forecasts.joblib")
    y, me = f["eval"]["y"], f["eval"]["meta"]
    Fe, mix, Rc, Re = build(f, P["cal"], P["eval"])
    if a.check:
        q = joblib.load(V.ART2 / "stage11" / "qrf.joblib")
        Q, _ = mix(V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"]))
        for n, x in (("floor", Fe), ("mix|qrf", Q)):
            print(f"stored {n} reproduced: largest difference {np.nanmax(np.abs(x - T['finalists'][n])):.5f} um; rows {len(y)} = {len(T['y'])}")
        print("targets identical:", np.array_equal(np.nan_to_num(y, nan=-1), np.nan_to_num(T["y"], nan=-1)))
        return
    if not a.score:
        raise SystemExit("choose --check or --score")
    if V.TEST_LOG.exists() and "s21_test_table.py" in V.TEST_LOG.read_text():
        raise SystemExit("s21_test_table.py has already scored the test month. It runs once.")
    Q, w = mix(Rc, Re)
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    V.log_test_touch(NAME, "s21_test_table.py", "folds 1-5 (stage 15), after the stage-11 test run", True, f"best on the folds; designed after testing; script sha256 {sha}")
    joblib.dump({"q": Q.astype("float32"), "weights": w}, V.ART2 / "stage11" / "table_mixture.joblib", compress=3)
    A = {"floor": V.clean_q(T["finalists"]["floor"]), "mix|qrf": V.clean_q(T["finalists"]["mix|qrf"])}
    S = V.score_table(y, Q, me, NAME, 0, "eval")
    S.to_csv(out / "scores.csv", index=False)
    pd.DataFrame([w]).to_csv(out / "weights.csv", index=False)
    G = [g for g in V.groups(me, y) if g in ("all", "running", "changing", "unchanged")]
    R = pd.concat([V.paired_table(y, Q, A[b], me, NAME, b, 0, "eval", group_names=G) for b in A], ignore_index=True)
    R.to_csv(out / "paired.csv", index=False)
    pd.set_option("display.width", 220)
    print(S[S.group.isin(G + ["now:steady", "now:startup", "now:recipe_change", "now:off"])][["group", "n", "crps_grid", "mae", "rmse", "cov50", "cov80", "cov95", "width95", "winkler95"]].round(3).to_string(index=False))
    print(R[["b", "group", "n", "a_mean", "b_mean", "diff", "ci_lo", "ci_hi", "dm_p"]].round(5).to_string(index=False))
    print({k: round(float(v), 1) for k, v in w.items()})


if __name__ == "__main__":
    main()
