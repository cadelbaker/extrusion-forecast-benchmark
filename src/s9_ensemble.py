"""Stage 9: ensembles, and one leaderboard of every candidate forecast on the rolling-origin folds.

Run:  .venv\\Scripts\\python.exe src\\s9_ensemble.py             (after stages 4-7; no fitting, a few minutes)
      .venv\\Scripts\\python.exe src\\s9_ensemble.py --quick     (pipeline check on fold 5; ignore the numbers)
Writes outputs\\stage9\\candidates.csv (one row per forecast: mean and per-fold eval CRPS), candidate_scores.csv,
candidate_paired.csv and ensemble_members.csv. Does not read the test set.

Base models (all predictions already exist; folds 1-5):
  lgb_g0   stage 4  lgb__gate0__all+state__default      lgb_g1   stage 4  lgb__gate1__all+state__default
  ngb_g1   stage 4  ngb__gate1__top100__default (the NGBoost design of the class paper)
  qrf, xgb_mq, cat_mq, cat_unc   stage 7
Forecasts built from them by recipes() below; every weight, member and correction is chosen on the fold's CAL block:
  floor                stage-2 hybrid floor
  model|<m>            the base model alone
  cqr|<m>              regime-wise split CQR (stage 3)
  mix|<m>              mixture with the floor, one weight per change-probability bin (stage 5, mix|p)
  vinc_all             quantile averaging (Vincentization) of all base models, equal weights
  vinc_top3            quantile averaging of the 3 base models with the lowest cal CRPS
  mix|vinc_all, mix|vinc_top3   the two ensembles inside the floor mixture
recipes() is also used by stage 11 on the final split, so the test forecasts follow exactly this procedure.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s3_conformal import cqr
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin, W_GRID

BASE = {"lgb_g0": ("stage4", "lgb__gate0__all+state__default"), "lgb_g1": ("stage4", "lgb__gate1__all+state__default"),
        "ngb_g1": ("stage4", "ngb__gate1__top100__default"), "qrf": ("stage7", "qrf"), "xgb_mq": ("stage7", "xgb_mq"),
        "cat_mq": ("stage7", "cat_mq"), "cat_unc": ("stage7", "cat_unc")}
REF = "mix|lgb_g0"
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def p_change(P, meta):
    stay = np.column_stack([(meta["regime_now"].to_numpy() == c) for c in V.REGIMES])
    return 1.0 - (np.asarray(P, float) * stay).sum(axis=1)


def recipes(B, Fc, Fe, yc, mc, me, pc, pe):
    """All candidate forecasts for one fold. B = {model: (cal_q, eval_q)}; F = floor; p = change probability.
    Returns ({forecast: eval quantiles}, info). Only cal-block outcomes are used for any choice."""
    okc = V.scored_mask(mc)
    rc = mc["regime_now"].to_numpy().astype(object)[okc]
    re_ = me["regime_now"].to_numpy().astype(object)
    gc, ge = p_bin(pc), p_bin(pe)
    B = {m: (V.clean_q(c), V.clean_q(e)) for m, (c, e) in B.items()}
    cal_crps = {m: float(V.crps_quantiles(yc[okc], c[okc], V.TAUS).mean()) for m, (c, e) in B.items()}
    top3 = sorted(cal_crps, key=cal_crps.get)[:3]
    E = {"vinc_all": tuple(np.mean([B[m][i] for m in B], axis=0) for i in (0, 1)),
         "vinc_top3": tuple(np.mean([B[m][i] for m in top3], axis=0) for i in (0, 1))}
    out, info = {"floor": Fe}, {"top3": top3, "cal_crps": cal_crps, "weights": {}}

    def mix(name, Mc, Me):
        wt = choose_weights(mixture, Fc, Mc, yc, okc, gc, W_GRID)
        info["weights"][name] = wt
        return mixture(Fe, Me, np.array([wt.get(x, 0.0) for x in ge]))
    for m, (Mc, Me) in B.items():
        out[f"model|{m}"] = Me
        out[f"cqr|{m}"] = cqr(Mc[okc], yc[okc], Me, rc, re_)
        out[f"mix|{m}"] = mix(m, Mc, Me)
    for e, (Mc, Me) in E.items():
        out[e] = Me
        out[f"mix|{e}"] = mix(e, V.clean_q(Mc), V.clean_q(Me))
    return {k: V.clean_q(v) for k, v in out.items()}, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    folds = [5] if args.quick else args.folds
    if V.FINAL_FOLD in folds:
        raise SystemExit("fold 0 holds the test set; stage 9 runs on folds 1-5 only.")
    out = V.stage_dir("stage9_quick" if args.quick else "stage9")
    s7 = "stage7_quick" if args.quick else "stage7"

    def path(m, k):
        st, name = BASE[m]
        return V.ART2 / (s7 if st == "stage7" else st) / f"fold{k}" / f"{name}.joblib"
    models = [m for m in BASE if all(path(m, k).exists() for k in folds)]
    for m in set(BASE) - set(models):
        print(f"skipped {m}: predictions missing on some fold")

    S, J, M, I = [], {}, {}, []
    for k in folds:
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        d5 = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        B = {}
        for m in models:
            d = joblib.load(path(m, k))
            B[m] = (np.asarray(d["cal_q"], float), np.asarray(d["eval_q"], float))
        Q, info = recipes(B, V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval")), yc, mc, me,
                          p_change(d5["proba_cal"]["full"], mc), p_change(d5["proba"]["full"], me))
        I.append({"fold": k, "top3": " + ".join(info["top3"]), **{f"cal_crps|{m}": v for m, v in info["cal_crps"].items()}})
        for name, mask in V.groups(me, ye).items():
            if name in GROUPS or name.startswith("trans:"):
                M.setdefault(name, {})[k] = mask
        for tag, Qe in Q.items():
            S.append(V.score_table(ye, Qe, me, tag, k, "eval"))
            J.setdefault(tag, {})[k] = np.nan_to_num(V.row_scores(ye, Qe)["crps_grid"])
        print(f"fold {k}: {len(Q)} forecasts scored; top-3 on cal: {info['top3']}", flush=True)

    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "candidate_scores.csv", index=False)
    pd.DataFrame(I).to_csv(out / "ensemble_members.csv", index=False)
    a = S[S.group == "all"].pivot(index="model", columns="fold", values="crps_grid")
    fl = a.loc["floor"]
    cand = pd.DataFrame({"forecast": a.index, "mean_crps": a.mean(axis=1).to_numpy(),
                         "folds_better_than_floor": (a.lt(fl, axis=1)).sum(axis=1).to_numpy()})
    for k in folds:
        cand[f"fold{k}"] = a[k].to_numpy()
    cand["family"] = [("floor" if t == "floor" else "ensemble" if "vinc" in t else t.split("|")[0]) for t in cand.forecast]
    cand = cand.sort_values("mean_crps")
    cand.to_csv(out / "candidates.csv", index=False)

    ref = REF if REF in J else "floor"
    Jj = {t: np.concatenate([d[k] for k in folds]) for t, d in J.items()}
    Mj = {g: np.concatenate([d.get(k, np.zeros(len(J["floor"][k]), bool)) for k in folds]) for g, d in M.items()}
    rows = []
    for tag in Jj:
        for g, m in Mj.items():
            if m.sum() < 100:
                continue
            fa = V.boot_ci(Jj[tag] - Jj["floor"], m)
            fr = V.boot_ci(Jj[tag] - Jj[ref], m)
            rows.append({"forecast": tag, "group": g, "n": int(m.sum()), "crps": Jj[tag][m].mean(),
                         "minus_floor": fa[0], "f_lo": fa[1], "f_hi": fa[2], "minus_ref": fr[0], "r_lo": fr[1], "r_hi": fr[2]})
    P = pd.DataFrame(rows)
    P.to_csv(out / "candidate_paired.csv", index=False)
    V.save_run_config(out, "s9_ensemble.py", {"folds": folds, "base_models": {m: BASE[m] for m in models}, "reference": ref,
                                              "w_grid": list(W_GRID), "ensembles": ["vinc_all", "vinc_top3 (top 3 by cal CRPS)"]})
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("\nCandidates by mean eval CRPS over the folds (lower is better):")
    print(cand.to_string(index=False))
    t = P[P.group == "all"].sort_values("crps")
    print(f"\nFolds joined, all rows; minus_ref is against {ref}:")
    print(t[["forecast", "crps", "minus_floor", "f_lo", "f_hi", "minus_ref", "r_lo", "r_hi"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
