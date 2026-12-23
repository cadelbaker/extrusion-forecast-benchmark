"""Stage 7 analysis: score the zoo models next to the stage-4 LightGBM reference, alone, with regime-wise CQR,
and inside the stage-5 change-aware mixture with the hybrid floor (mix|p). Folds 1-5, eval blocks only.

Run:  .venv\\Scripts\\python.exe src\\s7_analyze.py            (after src\\s7_zoo.py)
      .venv\\Scripts\\python.exe src\\s7_analyze.py --quick    (pipeline check only; ignore the numbers)
Needs: stage-7 predictions, the stage-4 reference cell, and stage-5 change probabilities on the same folds.
No fitting; a few minutes. Does not read the test set.

Forecasts per base model (every choice made on the fold's CAL block):
  model            the base quantiles
  cqr|regime       split CQR on each symmetric quantile pair, one correction per regime_now (stage-3 recipe)
  mix|p            mixture with the hybrid floor, one weight per bin of the change probability (stage-5 recipe)
Writes outputs\\stage7\\zoo_scores.csv (per fold and group), zoo_by_fold.csv, zoo_paired.csv (folds joined,
differences with block-bootstrap 95% intervals and a DM p-value on the joined rows; negative = better).
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s3_conformal import cqr
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin, W_GRID
from s7_zoo import MODELS

REF = "lgb__gate0__all+state__default"
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def p_change(P, meta):
    stay = np.column_stack([(meta["regime_now"].to_numpy() == c) for c in V.REGIMES])
    return 1.0 - (np.asarray(P, float) * stay).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--ref", default=REF, help="stage-4 cell used as the LightGBM reference")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    folds = [5] if args.quick else args.folds
    if V.FINAL_FOLD in folds:
        raise SystemExit("fold 0 holds the test set; this stage runs on folds 1-5 only.")
    s7 = V.ART2 / ("stage7_quick" if args.quick else "stage7")
    out = V.stage_dir("stage7_quick" if args.quick else "stage7")
    src = {m: s7 / "fold{k}" / f"{m}.joblib" for m in args.models}
    src["lgb_ref"] = V.ART2 / "stage4" / "fold{k}" / f"{args.ref}.joblib"
    names = [m for m, p in src.items() if all(V.Path(str(p).format(k=k)).exists() for k in folds)]
    for m in set(src) - set(names):
        print(f"skipped {m}: predictions missing on some fold")
    if "lgb_ref" not in names:
        raise SystemExit(f"stage-4 reference {args.ref} missing on some fold")

    S, J, M = [], {}, {}
    for k in folds:
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        okc = V.scored_mask(mc)
        Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
        d5 = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        gc, ge = p_bin(p_change(d5["proba_cal"]["full"], mc)), p_bin(p_change(d5["proba"]["full"], me))
        rc = mc["regime_now"].to_numpy().astype(object)[okc]
        re_ = me["regime_now"].to_numpy().astype(object)
        for name, mask in V.groups(me, ye).items():
            if name in GROUPS or name.startswith("trans:"):
                M.setdefault(name, {})[k] = mask

        def keep(tag, Q):
            Q = V.clean_q(Q)
            S.append(V.score_table(ye, Q, me, tag, k, "eval"))
            J.setdefault(tag, {})[k] = np.nan_to_num(V.row_scores(ye, Q)["crps_grid"])
        keep("floor", Fe)
        for m in names:
            d = joblib.load(str(src[m]).format(k=k))
            Mc, Me = V.clean_q(np.asarray(d["cal_q"], float)), V.clean_q(np.asarray(d["eval_q"], float))
            keep(f"model|{m}", Me)
            keep(f"cqr|regime|{m}", cqr(Mc[okc], yc[okc], Me, rc, re_))
            wt = choose_weights(mixture, Fc, Mc, yc, okc, gc, W_GRID)
            keep(f"mix|p|{m}", mixture(Fe, Me, np.array([wt.get(x, 0.0) for x in ge])))
        print(f"fold {k} scored", flush=True)

    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "zoo_scores.csv", index=False)
    by_fold = S[S.group == "all"].pivot(index="model", columns="fold", values="crps_grid")
    by_fold["mean"] = by_fold.mean(axis=1)
    by_fold.sort_values("mean").to_csv(out / "zoo_by_fold.csv")

    Jj = {t: np.concatenate([d[k] for k in folds]) for t, d in J.items()}
    Mj = {g: np.concatenate([d.get(k, np.zeros(len(J["floor"][k]), bool)) for k in folds]) for g, d in M.items()}
    ref = "mix|p|lgb_ref"
    rows = []
    for tag in Jj:
        for g, m in Mj.items():
            if m.sum() < 100:
                continue
            a = V.boot_ci(Jj[tag] - Jj["floor"], m)
            b = V.boot_ci(Jj[tag] - Jj[ref], m)
            rows.append({"forecast": tag, "group": g, "n": int(m.sum()), "crps": Jj[tag][m].mean(),
                         "minus_floor": a[0], "f_lo": a[1], "f_hi": a[2],
                         "minus_ref": b[0], "r_lo": b[1], "r_hi": b[2],
                         "dm_p_vs_ref": V.dm_test((Jj[tag] - Jj[ref])[m])[1] if tag != ref else np.nan})
    P = pd.DataFrame(rows)
    for g in P.group.unique():                                   # Holm over the forecasts compared with the reference
        sel = (P.group == g) & P.dm_p_vs_ref.notna()
        P.loc[sel, "holm_p_vs_ref"] = V.holm(P.loc[sel, "dm_p_vs_ref"].to_numpy())
    P.to_csv(out / "zoo_paired.csv", index=False)
    V.save_run_config(out, "s7_analyze.py", {"folds": folds, "models": names, "ref": args.ref,
                                             "forecasts": ["model", "cqr|regime", "mix|p"], "reference_forecast": ref})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("\nCRPS by fold (eval blocks, all scored rows):")
    print(by_fold.sort_values("mean").to_string())
    for g in ("all", "running", "changing", "unchanged"):
        t = P[P.group == g].sort_values("crps")
        print(f"\nGroup {g} (n = {t.n.iloc[0]}), folds joined; minus_ref is against {ref}:")
        print(t[["forecast", "crps", "minus_floor", "f_lo", "f_hi", "minus_ref", "r_lo", "r_hi", "holm_p_vs_ref"]].to_string(index=False))
    a = S[S.group.isin(["all", "changing", "unchanged"])]
    print("\nCoverage and interval score (mean over folds):")
    print(a.groupby(["group", "model"])[["cov50", "cov80", "cov95", "ties95", "width95", "winkler95"]].mean().to_string())


if __name__ == "__main__":
    main()
