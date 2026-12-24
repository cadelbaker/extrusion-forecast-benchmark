"""Stage 17: does the change classifier flag the moments when thickness is hard to forecast?

Run:  .venv\\Scripts\\python.exe src\\s17_reliability_flag.py     Needs stages 1, 5. Seconds; nothing is fitted.
POST HOC, folds 1-5 only; the test set is not read. Writes outputs\\stage17\\flag.csv, flag_by_kind.csv.
Unreliable row (fixed before scoring): the thickness at the target time is more than 10% of the setpoint away from the floor's median.
Flags compared, each ranking rows by a score known at the forecast time:
  classifier   predicted probability of a regime change (stage-5 "full")
  table        same probability from past transition rates by regime now and minutes in regime (no learned model)
  floor_width  width of the floor's own 95% interval relative to the setpoint (no learned model)
For the top 2, 5, 10 and 20% of rows by each score (per fold): share of unreliable rows caught, precision, share of the floor's CRPS.
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from alert_eval import avg_precision
from s4b_switch import hybrid
from s9_ensemble import p_change


def auc(s, e):
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = e.sum(), (~e).sum()
    return (r[e].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    out, D = V.stage_dir("stage17"), []
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        me, y = f["eval"]["meta"], f["eval"]["y"]
        P = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")["proba"]
        F, sp = V.clean_q(hybrid(f, "eval")), me["setpoint"].to_numpy(float)
        ok = V.scored_mask(me) & (sp > 0)
        now, tgt = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
        d = pd.DataFrame({"fold": k, "classifier": p_change(P["full"], me), "table": p_change(P["table"], me), "floor_width": (F[:, -1] - F[:, 0]) / np.maximum(sp, 1),
                          "bad": np.abs(y - F[:, V.tau_index(0.5)]) > 0.10 * sp, "crps": V.row_scores(y, F)["crps_grid"],
                          "now": now, "kind": [f"{a} > {b}" for a, b in zip(now, tgt)]})[ok]
        for s in ("classifier", "table", "floor_width"):
            d["r_" + s] = d[s].rank(ascending=False, method="first") / len(d)
        D.append(d)
    D = pd.concat(D, ignore_index=True)
    R = []
    for sub, m in (("all rows", np.ones(len(D), bool)), ("steady now", (D.now == "steady").to_numpy())):
        X = D[m].copy()
        for s in ("classifier", "table", "floor_width"):
            rk = X.groupby("fold")[s].rank(ascending=False, method="first") / X.groupby("fold")[s].transform("size")
            r = {"rows": sub, "n": len(X), "bad_share": X.bad.mean(), "score": s, "auc": np.mean([auc(g[s].to_numpy(), g.bad.to_numpy()) for _, g in X.groupby("fold")]),
                 "auprc": np.mean([avg_precision(g[s].to_numpy(), g.bad.to_numpy()) for _, g in X.groupby("fold")])}
            for q in (.02, .05, .10, .20):
                a = (rk <= q).to_numpy()
                r[f"caught_top{q:.0%}"], r[f"precision_top{q:.0%}"], r[f"crps_share_top{q:.0%}"] = X.bad[a].sum() / X.bad.sum(), X.bad[a].mean(), X.crps[a].sum() / X.crps.sum()
            R.append(r)
    pd.DataFrame(R).to_csv(out / "flag.csv", index=False)
    b = D[D.bad]
    K = b.groupby("kind").apply(lambda g: pd.Series({"bad_rows": len(g), "caught_classifier_top10": (g.r_classifier <= .10).mean(), "caught_table_top10": (g.r_table <= .10).mean()}), include_groups=False)
    K.sort_values("bad_rows", ascending=False).to_csv(out / "flag_by_kind.csv")
    print(pd.DataFrame(R).round(3).T.to_string())
    print(K.sort_values("bad_rows", ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()
