"""Stage 23b: does the QRF mixture need the classifier to set its weight?

Run:  .venv\\Scripts\\python.exe src\\s23b_qrf_weights.py     Needs stages 1, 5, 7 and s23. A minute; nothing is fitted.
POST HOC, folds 1-5 only. ADDED AFTER the results of s23_ablation.py were seen, because the QRF mixture leads the paper.
Design, written before these variants were scored: the pre-specified QRF mixture with its weight set by
    classifier   bins of the classifier's change probability (= mix|qrf, must match s23)
    past rates   bins of the change probability from past transition rates (regime now, minutes in regime)
    one weight   a single weight for all rows of the fold
Same weight grid, calibration block and 100-row minimum. Differences with 200-row block-bootstrap intervals.
Writes outputs\\stage23\\qrf_weights.csv, qrf_weights_by_fold.csv
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s23_ablation import GROUPS, past_rates
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change


def main():
    out, J, M, F = V.stage_dir("stage23"), {}, {}, []
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        d, q = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib"), joblib.load(V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib")
        Tc, Te = past_rates(f["fit"], (f["cal"], f["eval"]))
        Fc, Fe, Mc, Me = (V.clean_q(x) for x in (hybrid(f, "cal"), hybrid(f, "eval"), q["cal_q"], q["eval_q"]))
        one = np.full(len(yc), "all", dtype=object), np.full(len(ye), "all", dtype=object)
        G = {"classifier": (p_bin(p_change(d["proba_cal"]["full"], mc)), p_bin(p_change(d["proba"]["full"], me))), "past rates": (p_bin(p_change(Tc, mc)), p_bin(p_change(Te, me))), "one weight": one}
        Q = {"floor": Fe, "QRF alone": Me}
        for n, (gc, ge) in G.items():
            w = choose_weights(mixture, Fc, Mc, yc, V.scored_mask(mc), gc)
            Q[n] = V.clean_q(mixture(Fe, Me, np.array([w.get(x, 0.0) for x in ge])))
        for n, x in Q.items():
            J.setdefault(n, []).append(np.nan_to_num(V.row_scores(ye, x)["crps_grid"]))
        for g, m in V.groups(me, ye).items():
            if g in GROUPS:
                M.setdefault(g, []).append(m)
        F.append({"fold": k, **{n: J[n][-1][V.scored_mask(me)].mean() for n in Q}})
    F = pd.DataFrame(F).set_index("fold").T
    F.insert(0, "mean", F.mean(axis=1))
    F.to_csv(out / "qrf_weights_by_fold.csv", index_label="weight_from")
    J, M, R = {n: np.concatenate(v) for n, v in J.items()}, {g: np.concatenate(v) for g, v in M.items()}, []
    for g, m in M.items():
        for n in ("classifier", "past rates", "one weight"):
            for ref in ("floor", "classifier"):
                if n != ref:
                    e, lo, hi = V.boot_ci(J[n] - J[ref], m)
                    R.append({"group": g, "n": int(m.sum()), "weight_from": n, "minus": ref, "crps": J[n][m].mean(), "diff": e, "lo": lo, "hi": hi, "gain_kept": (J["floor"] - J[n])[m].mean() / (J["floor"] - J["classifier"])[m].mean() if ref == "floor" else np.nan})
    R = pd.DataFrame(R)
    R.to_csv(out / "qrf_weights.csv", index=False)
    print(F.round(4).to_string()); print(R.round(3).to_string())


if __name__ == "__main__":
    main()
