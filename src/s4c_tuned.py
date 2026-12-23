"""Stage 4c: what tuning changes, measured on the eval blocks of the folds that have tuned cells.

Run:  .venv\\Scripts\\python.exe src\\s4c_tuned.py                (default: folds 3 5; about a minute, no fitting)
Needs: stage-4 cells (default and tuned) on those folds, and src\\s5_anticipate.py run (change probabilities).
Writes outputs\\stage4\\tuned_*.csv. Does not read the test set.

All differences are paired on the same eval rows, folds joined in time order, percentile block bootstrap.
  tuned_cell_paired.csv     tuned minus default for each cell (learner x gate x feature set), by group
  tuned_cell_by_fold.csv    the same difference per fold, all rows (no interval)
  tuned_feature_paired.csv  feature-set differences (all+state minus top100; all minus top100, default only),
                            for each learner x gate x tuning cell and averaged over cells
  tuned_switch_paired.csv   switch(floor, tuned cell) minus switch(floor, default cell)
  tuned_mix_paired.csv      mixture(floor, tuned cell) minus mixture(floor, default cell), weights per state
                            cell and per change-probability bin; also each mixture minus the floor
The switch and mixture rules are the stage-4b and stage-5b rules, unchanged (choices made on the cal block).
"""
import argparse
import itertools

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as state_cells
from s4b_switch import MIN_CELL, hybrid
from s5b_blend import W_GRID, choose_weights, mixture, p_bin

LEARNERS, GATES, FEATS = ("lgb", "ngb"), (0, 1), ("top100", "all+state")
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def name(learner, gate, feat, tune):
    return f"{learner}__gate{gate}__{feat}__{tune}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[3, 5])
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 holds the test set; this stage runs on rolling-origin folds only.")
    s4, s5, out = V.ART2 / "stage4", V.ART2 / "stage5", V.stage_dir("stage4")
    cells = [name(l, g, ft, t) for l, g, ft, t in itertools.product(LEARNERS, GATES, FEATS, ("default", "tuned"))]
    cells += [name(l, g, "all", "default") for l, g in itertools.product(LEARNERS, GATES)]
    for k in args.folds:
        miss = [c for c in cells if not (s4 / f"fold{k}" / f"{c}.joblib").exists()]
        if miss:
            raise SystemExit(f"fold {k}: missing stage-4 cells {miss}")

    J, M, by_fold = {}, {g: [] for g in GROUPS}, []
    for k in args.folds:
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        okc, oke = V.scored_mask(mc), V.scored_mask(me)
        Fc, Fe = hybrid(f, "cal"), hybrid(f, "eval")
        cc, ce = state_cells(mc, True), state_cells(me, True)
        d5 = joblib.load(s5 / f"fold{k}_proba.joblib")

        def p_change(P, meta):
            stay = np.column_stack([(meta["regime_now"].to_numpy() == c) for c in V.REGIMES])
            return 1.0 - (np.asarray(P, float) * stay).sum(axis=1)
        grp = {"cell": (cc, ce), "p": (p_bin(p_change(d5["proba_cal"]["full"], mc)), p_bin(p_change(d5["proba"]["full"], me)))}
        g = V.groups(me, ye)
        for gname in GROUPS:
            M[gname].append(g.get(gname, np.zeros(len(ye), bool)))

        def keep(tag, Q):
            s = np.nan_to_num(V.row_scores(ye, V.clean_q(Q))["crps_grid"])
            J.setdefault(tag, []).append(s)
            return s
        sF = V.row_scores(yc, Fc)["crps_grid"]
        keep("floor", Fe)
        for c in cells:
            d = joblib.load(s4 / f"fold{k}" / f"{c}.joblib")
            Qc, Qe = V.clean_q(np.asarray(d["cal_q"], float)), V.clean_q(np.asarray(d["eval_q"], float))
            sm = keep(("model", c), Qe)
            by_fold.append({"fold": k, "cell": c, "crps_all": sm[oke].mean()})
            if c.endswith("__all__default"):
                continue
            sM = V.row_scores(yc, Qc)["crps_grid"]
            use = {s: bool((okc & (cc == s)).sum() >= MIN_CELL and sM[okc & (cc == s)].mean() < sF[okc & (cc == s)].mean())
                   for s in pd.unique(cc[okc])}
            pick = np.array([use.get(s, False) for s in ce])
            keep(("switch", c), np.where(pick[:, None], Qe, Fe))
            for gname in ("cell", "p"):
                gc, ge = grp[gname]
                wt = choose_weights(mixture, Fc, Qc, yc, okc, gc, W_GRID)
                keep((f"mix|{gname}", c), mixture(Fe, Qe, np.array([wt.get(x, 0.0) for x in ge])))
        print(f"fold {k} done", flush=True)
    J = {t: np.concatenate(v) for t, v in J.items()}
    M = {t: np.concatenate(v) for t, v in M.items()}

    def paired(a, b, extra):
        rows = []
        for gname in GROUPS:
            m = M[gname]
            d = V.boot_ci(a - b, m)
            rows.append({**extra, "group": gname, "n": int(m.sum()), "a": a[m].mean(), "b": b[m].mean(),
                         "diff": d[0], "lo": d[1], "hi": d[2]})
        return rows

    # 1. tuned minus default, cell by cell
    rows = []
    for l, g, ft in itertools.product(LEARNERS, GATES, FEATS):
        rows += paired(J[("model", name(l, g, ft, "tuned"))], J[("model", name(l, g, ft, "default"))],
                       {"cell": f"{l}__gate{g}__{ft}", "a_is": "tuned", "b_is": "default"})
    for l in LEARNERS:
        a = np.mean([J[("model", name(l, g, ft, "tuned"))] for g, ft in itertools.product(GATES, FEATS)], axis=0)
        b = np.mean([J[("model", name(l, g, ft, "default"))] for g, ft in itertools.product(GATES, FEATS)], axis=0)
        rows += paired(a, b, {"cell": f"{l}: mean of 4 cells", "a_is": "tuned", "b_is": "default"})
    T = pd.DataFrame(rows)
    T.to_csv(out / "tuned_cell_paired.csv", index=False)
    bf = pd.DataFrame(by_fold)
    bf["base"], bf["tuning"] = bf.cell.str.rsplit("__", n=1).str[0], bf.cell.str.rsplit("__", n=1).str[1]
    bf = bf.pivot_table(index=["base", "fold"], columns="tuning", values="crps_all").reset_index()
    bf["tuned_minus_default"] = bf["tuned"] - bf["default"]
    bf.to_csv(out / "tuned_cell_by_fold.csv", index=False)

    # 2. feature sets
    rows = []
    for t in ("default", "tuned"):
        for l, g in itertools.product(LEARNERS, GATES):
            rows += paired(J[("model", name(l, g, "all+state", t))], J[("model", name(l, g, "top100", t))],
                           {"cell": f"{l}__gate{g}", "tuning": t, "a_is": "all+state", "b_is": "top100"})
        for l in LEARNERS + ("both",):
            ls = LEARNERS if l == "both" else (l,)
            a = np.mean([J[("model", name(x, g, "all+state", t))] for x, g in itertools.product(ls, GATES)], axis=0)
            b = np.mean([J[("model", name(x, g, "top100", t))] for x, g in itertools.product(ls, GATES)], axis=0)
            rows += paired(a, b, {"cell": f"{l}: mean over gate" + (" and learner" if l == "both" else ""), "tuning": t,
                                  "a_is": "all+state", "b_is": "top100"})
    for l in LEARNERS + ("both",):
        ls = LEARNERS if l == "both" else (l,)
        a = np.mean([J[("model", name(x, g, "all", "default"))] for x, g in itertools.product(ls, GATES)], axis=0)
        b = np.mean([J[("model", name(x, g, "top100", "default"))] for x, g in itertools.product(ls, GATES)], axis=0)
        rows += paired(a, b, {"cell": f"{l}: mean over gate" + (" and learner" if l == "both" else ""), "tuning": "default",
                              "a_is": "all", "b_is": "top100"})
    Ft = pd.DataFrame(rows)
    Ft.to_csv(out / "tuned_feature_paired.csv", index=False)

    # 3 and 4. switch and mixtures: tuned partner minus default partner, and each minus the floor
    srows, mrows = [], []
    for l, g, ft in itertools.product(LEARNERS, GATES, FEATS):
        base = f"{l}__gate{g}__{ft}"
        srows += paired(J[("switch", f"{base}__tuned")], J[("switch", f"{base}__default")],
                        {"cell": base, "a_is": "switch with tuned", "b_is": "switch with default"})
        for kind in ("mix|cell", "mix|p"):
            mrows += paired(J[(kind, f"{base}__tuned")], J[(kind, f"{base}__default")],
                            {"cell": base, "forecast": kind, "a_is": "tuned", "b_is": "default"})
            for t in ("default", "tuned"):
                mrows += paired(J[(kind, f"{base}__{t}")], J["floor"], {"cell": base, "forecast": kind, "a_is": t, "b_is": "floor"})
                mrows += paired(J[(kind, f"{base}__{t}")], J[("switch", f"{base}__{t}")],
                                {"cell": base, "forecast": kind, "a_is": t, "b_is": f"switch with {t}"})
    Sw, Mx = pd.DataFrame(srows), pd.DataFrame(mrows)
    Sw.to_csv(out / "tuned_switch_paired.csv", index=False)
    Mx.to_csv(out / "tuned_mix_paired.csv", index=False)
    V.save_run_config(out, "s4c_tuned.py", {"folds": args.folds, "cells": cells, "min_cell": MIN_CELL, "w_grid": list(W_GRID)})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    show = ["all", "running", "changing", "unchanged"]

    def wide(df, idx):
        df = df[df.group.isin(show)].copy()
        df["txt"] = df.apply(lambda r: f"{r['diff']:+.3f} ({r.lo:+.3f} to {r.hi:+.3f})", axis=1)
        return df.pivot_table(index=idx, columns="group", values="txt", aggfunc="first", sort=False)[show]
    print(f"\nfolds {args.folds}, {int(M['all'].sum())} eval rows; CRPS differences a minus b (negative = a better), 95% interval")
    print(f"floor: {J['floor'][M['all']].mean():.3f}")
    print("\n1. tuned minus default, per cell")
    print(wide(T, ["cell"]).to_string())
    print("\n   per fold, all rows")
    print(bf.to_string(index=False))
    print("\n2. feature sets")
    print(wide(Ft, ["tuning", "a_is", "b_is", "cell"]).to_string())
    print("\n3. switch with the tuned cell minus switch with the default cell")
    print(wide(Sw, ["cell"]).to_string())
    print("\n4. mixtures")
    print(wide(Mx, ["forecast", "cell", "a_is", "b_is"]).to_string())


if __name__ == "__main__":
    main()
