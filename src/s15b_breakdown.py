"""Stage 15b: where the mixtures' gain sits, by predicted-change-probability bin and by type of transition.

Run:  .venv\\Scripts\\python.exe src\\s15b_breakdown.py      Needs stages 1, 5, 7. Seconds; nothing is fitted.
POST HOC, folds 1-5 only; the test set is not read.
Writes outputs\\stage15\\by_probability_bin.csv, by_transition.csv, changing_rows.csv.
Names: qrf / table = the two forecasts alone (table = clf_regime in s15); mix_qrf = the primary; mix_table = mix|clf_regime.
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change
from s15_classifier_floor import center_rule, clf_regime

M = ["floor", "qrf", "table", "mix_qrf", "mix_table"]


def main():
    out, D = V.stage_dir("stage15"), []
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        mc, me, yc, ye = f["cal"]["meta"], f["eval"]["meta"], f["cal"]["y"], f["eval"]["y"]
        d = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        Pc, Pe = d["proba_cal"]["full"], d["proba"]["full"]
        gc, ge = p_bin(p_change(Pc, mc)), p_bin(p_change(Pe, me))
        Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
        q = joblib.load(V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib")
        rule = center_rule(f)
        B = {"qrf": (V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])),
             "table": (clf_regime(f["fit"], f["cal"], Pc, rule), clf_regime(f["fit"], f["eval"], Pe, rule))}
        ok = V.scored_mask(me)
        now, tgt = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
        c = {"fold": k, "bin": ge, "transition": [f"{a} > {b}" for a, b in zip(now, tgt)], "changing": now != tgt}
        Q = {"floor": Fe}
        for n, (Xc, Xe) in B.items():
            w = choose_weights(mixture, Fc, Xc, yc, V.scored_mask(mc), gc)
            wt = np.array([w.get(x, 0.0) for x in ge])
            Q[n], Q[f"mix_{n}"], c[f"w_{n}"] = Xe, V.clean_q(mixture(Fe, Xe, wt)), wt
        for n in M:
            c[n] = V.row_scores(ye, Q[n])["crps_grid"]
            c[f"cov95_{n}"] = (ye >= Q[n][:, 0]) & (ye <= Q[n][:, -1])
            c[f"width95_{n}"] = Q[n][:, -1] - Q[n][:, 0]
        D.append(pd.DataFrame(c)[ok])
    D = pd.concat(D, ignore_index=True)
    g = D.groupby("bin")
    t = g[M + ["w_qrf", "w_table"]].mean()
    t.insert(0, "rows", g.size())
    t.insert(1, "share_changed", g["changing"].mean())
    for n in ("mix_qrf", "mix_table"):
        t[f"share_of_gain_{n}"] = (D["floor"] - D[n]).groupby(D["bin"]).sum() / (D["floor"] - D[n]).sum()
    t.to_csv(out / "by_probability_bin.csv")
    C = D[D.changing]
    u = C.groupby("transition")[M].mean()
    u.insert(0, "rows", C.groupby("transition").size())
    u.sort_values("rows", ascending=False).to_csv(out / "by_transition.csv")
    r = pd.DataFrame({"crps": C[M].mean(), "cov95": [C[f"cov95_{n}"].mean() for n in M], "width95": [C[f"width95_{n}"].mean() for n in M]})
    r.to_csv(out / "changing_rows.csv")
    print(t.round(3).to_string(), u.round(2).to_string(), r.round(3).to_string(), sep="\n\n")
    print("floor error on changing rows:", round(C["floor"].sum() / D["floor"].sum(), 3))
    lab = C.groupby("transition")["floor"].mean()
    print("changing rows in label-only transitions (mean floor CRPS < 1):", C["transition"].isin(lab[lab < 1].index).sum(), "of", len(C))


if __name__ == "__main__":
    main()
