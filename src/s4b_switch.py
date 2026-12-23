"""Stage 4b: does a learned model add anything once the no-model floor is used where it is stronger?

Run:  .venv\\Scripts\\python.exe src\\s4b_switch.py            (after src\\s4_factorial.py; seconds, no fitting)
      .venv\\Scripts\\python.exe src\\s4b_switch.py --quick    (reads the smoke-test cells)
Reads the saved cal and eval predictions of every factorial cell. Writes outputs\\stage4\\switch_*.csv.

For each model, a "switch" forecast is built: in every state cell known at forecast time
(regime_now x minutes in that regime), use whichever of {hybrid floor, model} had the lower CRPS on
the fold's CAL block; cells with fewer than 100 cal rows use the floor. The eval block is only scored.
Reported per model, folds joined in time order, percentile block bootstrap:
  model, floor and switch scores; switch minus floor; switch minus model.
"switch-any" does the same with every model at once: per state cell, the floor or whichever model had the
lowest cal CRPS. It needs no choice of partner, so it is the version that can be reported without picking
a partner after seeing eval scores.
"""
import argparse
import itertools

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as state_cells, floors
from s4_factorial import FEATS, GATES, LEARNERS, TUNES, cell_name

MIN_CELL = 100
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def hybrid(f, part):
    """Stage-2 hybrid floor for one part of a fold (center per cell chosen on the fit rows for cal, on cal for eval)."""
    sel = f["fit"] if part == "cal" else f["cal"]
    Ps, Pp = floors(f["fit"], sel), floors(f["fit"], f[part])
    cs, cp = state_cells(sel["meta"], True), state_cells(f[part]["meta"], True)
    a = V.row_scores(sel["y"], V.clean_q(Ps["persist|regime+time"]))["crps_grid"]
    b = V.row_scores(sel["y"], V.clean_q(Ps["setpoint|regime+time"]))["crps_grid"]
    ok = V.scored_mask(sel["meta"])
    use = {c: bool((ok & (cs == c)).sum() >= 50 and b[ok & (cs == c)].mean() < a[ok & (cs == c)].mean()) for c in pd.unique(cs[ok])}
    pick = np.array([use.get(c, False) for c in cp])
    return V.clean_q(np.where(pick[:, None], Pp["setpoint|regime+time"], Pp["persist|regime+time"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="folds to use (default: all with cells)")
    ap.add_argument("--suffix", default="", help="added to the output file names, e.g. _tuned")
    args = ap.parse_args()
    sfx = args.suffix
    tag = "stage4_quick" if args.quick else "stage4"
    root, out = V.ART2 / tag, V.stage_dir(tag)
    design = list(itertools.product(LEARNERS, GATES, FEATS, TUNES))
    folds = [k for k in (args.folds or range(1, V.n_folds())) if (root / f"fold{k}").exists()]
    have = {k: [c for c in design if (root / f"fold{k}" / f"{cell_name(*c)}.joblib").exists()] for k in folds}
    folds = [k for k in folds if have[k]]
    common = sorted(set.intersection(*[set(have[k]) for k in folds])) if folds else []
    if not common:
        raise SystemExit(f"no factorial cells found under {root}")

    S, choice, any_choice, J, M = [], [], [], {}, {g: [] for g in GROUPS}
    for k in folds:
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        Fc, Fe = hybrid(f, "cal"), hybrid(f, "eval")
        cc, ce = state_cells(mc, True), state_cells(me, True)
        okc = V.scored_mask(mc)
        sF = V.row_scores(yc, Fc)["crps_grid"]
        g = V.groups(me, ye)
        for name in GROUPS:
            M[name].append(g.get(name, np.zeros(len(ye), bool)))
        J.setdefault("floor", []).append(np.nan_to_num(V.row_scores(ye, Fe)["crps_grid"]))
        S.append(V.score_table(ye, Fe, me, "hybrid floor (no model)", k, "eval"))
        best_cal = {s: (sF[okc & (cc == s)].mean(), None) for s in pd.unique(cc[okc])}     # per state cell: (cal CRPS, model)
        Qany = Fe.copy()
        for c in common:
            d = joblib.load(root / f"fold{k}" / f"{cell_name(*c)}.joblib")
            Qc, Qe = V.clean_q(np.asarray(d["cal_q"], float)), V.clean_q(np.asarray(d["eval_q"], float))
            sM = V.row_scores(yc, Qc)["crps_grid"]
            for s in best_cal:
                m = okc & (cc == s)
                if m.sum() >= MIN_CELL and sM[m].mean() < best_cal[s][0]:
                    best_cal[s] = (sM[m].mean(), c)
                    Qany[ce == s] = Qe[ce == s]
            use_model = {}
            for s in pd.unique(cc[okc]):
                m = okc & (cc == s)
                use_model[s] = bool(m.sum() >= MIN_CELL and sM[m].mean() < sF[m].mean())
                choice.append({"fold": k, "model": cell_name(*c), "state_cell": s, "cal_rows": int(m.sum()),
                               "cal_crps_floor": sF[m].mean(), "cal_crps_model": sM[m].mean(),
                               "uses": "model" if use_model[s] else "floor"})
            pick = np.array([use_model.get(s, False) for s in ce])
            Qs = np.where(pick[:, None], Qe, Fe)
            J.setdefault(("model", c), []).append(np.nan_to_num(V.row_scores(ye, Qe)["crps_grid"]))
            J.setdefault(("switch", c), []).append(np.nan_to_num(V.row_scores(ye, Qs)["crps_grid"]))
            t = V.score_table(ye, Qs, me, "switch: floor or " + cell_name(*c), k, "eval")
            t["share_rows_using_model"] = float(pick[V.scored_mask(me)].mean())
            S.append(t)
            S.append(V.score_table(ye, Qe, me, cell_name(*c), k, "eval"))
        J.setdefault("any", []).append(np.nan_to_num(V.row_scores(ye, Qany)["crps_grid"]))
        S.append(V.score_table(ye, Qany, me, "switch-any: floor or the best model per state cell", k, "eval"))
        for s, (v, c) in best_cal.items():
            any_choice.append({"fold": k, "state_cell": s, "cal_crps_best": v, "uses": "floor" if c is None else cell_name(*c)})
    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / f"switch_scores{sfx}.csv", index=False)
    pd.DataFrame(choice).to_csv(out / f"switch_choice{sfx}.csv", index=False)

    J = {k: np.concatenate(v) for k, v in J.items()}
    M = {k: np.concatenate(v) for k, v in M.items()}
    rows = []
    for c in common:
        for gname in GROUPS:
            m = M[gname]
            a = V.boot_ci(J[("switch", c)] - J["floor"], m)
            b = V.boot_ci(J[("switch", c)] - J[("model", c)], m)
            rows.append({"model": cell_name(*c), "group": gname, "n": int(m.sum()),
                         "crps_floor": J["floor"][m].mean(), "crps_model": J[("model", c)][m].mean(),
                         "crps_switch": J[("switch", c)][m].mean(),
                         "switch_minus_floor": a[0], "sf_lo": a[1], "sf_hi": a[2],
                         "switch_minus_model": b[0], "sm_lo": b[1], "sm_hi": b[2]})
    P = pd.DataFrame(rows)
    P.to_csv(out / f"switch_paired{sfx}.csv", index=False)
    pd.DataFrame(any_choice).to_csv(out / f"switch_any_choice{sfx}.csv", index=False)
    best_pair = P[P.group == "all"].sort_values("crps_switch").model.iloc[0]
    bp = tuple(c for c in common if cell_name(*c) == best_pair)[0]
    arows = []
    for gname in GROUPS:
        m = M[gname]
        a = V.boot_ci(J["any"] - J["floor"], m)
        b = V.boot_ci(J["any"] - J[("switch", bp)], m)
        arows.append({"group": gname, "n": int(m.sum()), "crps_floor": J["floor"][m].mean(), "crps_switch_any": J["any"][m].mean(),
                      "any_minus_floor": a[0], "af_lo": a[1], "af_hi": a[2],
                      "any_minus_best_single_switch": b[0], "ab_lo": b[1], "ab_hi": b[2], "best_single_switch": best_pair})
    A = pd.DataFrame(arows)
    A.to_csv(out / f"switch_any_paired{sfx}.csv", index=False)
    V.save_run_config(out, f"s4b_switch{sfx}.py", {"folds": folds, "cells": len(common), "min_cell": MIN_CELL})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"folds {folds}; {len(common)} models. CRPS, folds joined; negative difference = switch is better")
    for gname in ("all", "running", "changing", "unchanged"):
        print(f"\ngroup: {gname}")
        print(P[P.group == gname].sort_values("crps_switch")[["model", "crps_floor", "crps_model", "crps_switch",
                                                             "switch_minus_floor", "sf_lo", "sf_hi", "switch_minus_model", "sm_lo", "sm_hi"]].to_string(index=False))
    print("\nswitch-any (per state cell: the floor or whichever model scored best on the cal block):")
    print(A[A.group.isin(["all", "running", "changing", "unchanged"])].drop(columns="best_single_switch").to_string(index=False))
    ac = pd.DataFrame(any_choice)
    print("\nwhat switch-any uses, number of (fold, state cell) pairs:")
    print(ac.uses.value_counts().to_string())
    u = S[S.model.str.startswith("switch: ") & (S.group == "all")].groupby("model").share_rows_using_model.mean()
    print("\nshare of eval rows where the switch uses the model:")
    print(u.to_string())


if __name__ == "__main__":
    main()
