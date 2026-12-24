"""Stage 23 (review item R1): does the transition-table mixture need the learned change classifier?

Run:  .venv\\Scripts\\python.exe src\\s23_ablation.py     Needs stages 1, 5, 7. A few minutes; nothing is fitted.
POST HOC: designed after the stage-11 test run and after s15 and s21. Folds 1-5 only; the test set is not read.

Design, written before anything was scored
  The recommended recipe of s15 uses the classifier's four regime probabilities twice: to POOL the past outcomes of each move, and to
  pick the bin that sets the MIXTURE WEIGHT with the floor. Each use is replaced in turn by past transition rates.
    existing  pool classifier, weight classifier   (= mix|clf_regime of s15; must reproduce its by_fold.csv)
    V1        pool past rates, weight past rates   (no learned model anywhere)
    V2        pool past rates, weight classifier
    V3        pool classifier, weight past rates
  Past rates: P(regime at the target | regime now, minutes-in-regime bin), counted on the fit block with the same smoothing as the
  "table" reference in s5_anticipate.py. The eval rates must equal the stored ones; the calibration rates come from the same counts.
  Unchanged: outcome distributions, eight probability bins, weight grid, 100-row minimum, weights chosen on the calibration block.
  Intervals: 200-row block bootstrap over the five evaluation blocks joined.
  Gain kept = (floor - variant) / (floor - existing), on mean CRPS over all scored rows of the joined blocks.
  Reading, fixed in advance: classifier matters if V1 minus existing has an interval above zero and V1 keeps under half of the gain;
  about the same if that interval includes zero or V1 keeps at least 90%; anything else is in between and both shares are reported.
  Secondary: rows starting from each regime, and the same comparisons against the QRF mixture.
Writes outputs\\stage23\\*.csv
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s15_classifier_floor import center_rule, clf_regime
from s2_floors import time_bin
from s4b_switch import hybrid
from s5_anticipate import CLASSES, onehot
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change

GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]
E, NAMES = "existing", ("existing", "V1", "V2", "V3")


def past_rates(fit, parts):
    m = fit["meta"]
    key = lambda q: np.char.add(q["regime_now"].to_numpy().astype(str), time_bin(q["mins_in_regime"].to_numpy(float)).astype(str))
    lab = m["regime_target"].to_numpy()
    ok, cf, oh = V.scored_mask(m) & np.isin(lab, CLASSES), key(m), onehot(lab)
    glob = oh[ok].mean(axis=0)
    tab = {c: (oh[ok & (cf == c)].sum(axis=0) + glob) / ((ok & (cf == c)).sum() + 1) for c in np.unique(cf)}
    return [np.array([tab.get(c, glob) for c in key(p["meta"])]).astype("float32") for p in parts]


def main():
    out = V.stage_dir("stage23")
    old = pd.read_csv(V.OUT / "stage15" / "by_fold.csv", index_col=0)
    J, M, WT, F = {}, {}, [], []
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        d = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        Tc, Te = past_rates(f["fit"], (f["cal"], f["eval"]))
        assert np.abs(Te - d["proba"]["table"]).max() < 1e-6, "past rates differ from the stored ones"
        P = {"clf": (d["proba_cal"]["full"], d["proba"]["full"]), "past": (Tc, Te)}
        Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
        rule = center_rule(f)
        R = {n: (clf_regime(f["fit"], f["cal"], p[0], rule), clf_regime(f["fit"], f["eval"], p[1], rule)) for n, p in P.items()}
        G = {n: (p_bin(p_change(p[0], mc)), p_bin(p_change(p[1], me))) for n, p in P.items()}
        q = joblib.load(V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib")
        R["qrf"] = V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])

        def mix(name, pool, wt):
            w = choose_weights(mixture, Fc, R[pool][0], yc, V.scored_mask(mc), G[wt][0])
            WT.append({"fold": k, "forecast": name, **w})
            return V.clean_q(mixture(Fe, R[pool][1], np.array([w.get(x, 0.0) for x in G[wt][1]])))
        Q = {"floor": Fe, E: mix(E, "clf", "clf"), "V1": mix("V1", "past", "past"), "V2": mix("V2", "past", "clf"), "V3": mix("V3", "clf", "past"), "mix|qrf": mix("mix|qrf", "qrf", "clf")}
        ok = V.scored_mask(me)
        for n, x in Q.items():
            J.setdefault(n, []).append(np.nan_to_num(V.row_scores(ye, x)["crps_grid"]))
        assert abs(J[E][-1][ok].mean() - old.loc["mix|clf_regime", f"fold{k}"]) < 1e-6, "existing version not reproduced"
        for g, m in V.groups(me, ye).items():
            if g in GROUPS:
                M.setdefault(g, []).append(m)
        F.append({"fold": k, **{n: J[n][-1][ok].mean() for n in Q}})
    F = pd.DataFrame(F).set_index("fold").T
    F.columns = [f"fold{c}" for c in F.columns]
    F.insert(0, "mean_crps", F.mean(axis=1))
    F.to_csv(out / "by_fold.csv", index_label="forecast")
    pd.DataFrame(WT).to_csv(out / "weights.csv", index=False)
    J, M = {n: np.concatenate(v) for n, v in J.items()}, {g: np.concatenate(v) for g, v in M.items()}
    R = []
    for g, m in M.items():
        gain = (J["floor"] - J[E])[m].mean()
        for n in NAMES:
            for ref in ("floor", E, "mix|qrf"):
                if n != ref:
                    dd, lo, hi = V.boot_ci(J[n] - J[ref], m)
                    R.append({"group": g, "n": int(m.sum()), "forecast": n, "minus": ref, "crps": J[n][m].mean(), "diff": dd, "lo": lo, "hi": hi,
                              "gain_kept": (J["floor"] - J[n])[m].mean() / gain if ref == "floor" else np.nan})
    R = pd.DataFrame(R)
    R.to_csv(out / "paired.csv", index=False)
    V.save_run_config(out, "s23_ablation.py", {"post_hoc": True})
    pd.set_option("display.width", 220)
    print(F.round(4).to_string())
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
