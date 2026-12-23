"""Stage 4 analysis: leaderboard of the factorial cells, main effects and two-way interactions.

Run:  .venv\\Scripts\\python.exe src\\s4_analyze.py            (after src\\s4_factorial.py)
      .venv\\Scripts\\python.exe src\\s4_analyze.py --quick    (reads the smoke-test cells)
Reads artifacts_v2\\stage4\\fold{k}\\*.joblib, scores the EVAL block of each fold, writes outputs\\stage4\\*.csv.
Only folds in which every requested cell exists enter the effect tables (balanced design).
To analyze a sub-design, for example the tuned cells that exist on two folds only:
  .venv\\Scripts\\python.exe src\\s4_analyze.py --folds 3 5 --features top100 all+state --suffix _tuned

Effects are paired, per row: the CRPS of the cells at one level minus the CRPS of the matching
cells at the other level, averaged over all other factors. The folds are joined in time order and
the interval is the percentile block bootstrap (blocks of 200 rows, 1,000 resamples).
Negative = the first level named is better.
"""
import argparse
import itertools

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as floor_cells, floors
from s4_factorial import FEATS, GATES, LEARNERS, TUNES, cell_name

GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]
FACTORS = {"learner": LEARNERS, "gate": GATES, "features": FEATS, "tuning": TUNES}
CONTRASTS = [("learner", "ngb", "lgb"), ("gate", 1, 0), ("features", "top100", "all"),
             ("features", "all+state", "all"), ("tuning", "tuned", "default")]


def hybrid_floor(f):
    """The stage-2 hybrid floor for one fold (center chosen per cell on the cal block)."""
    Pc, Pe = floors(f["fit"], f["cal"]), floors(f["fit"], f["eval"])
    cc, ce = floor_cells(f["cal"]["meta"], True), floor_cells(f["eval"]["meta"], True)
    sp = V.row_scores(f["cal"]["y"], V.clean_q(Pc["persist|regime+time"]))["crps_grid"]
    ss = V.row_scores(f["cal"]["y"], V.clean_q(Pc["setpoint|regime+time"]))["crps_grid"]
    ok = V.scored_mask(f["cal"]["meta"])
    use = {c: bool((ok & (cc == c)).sum() >= 50 and ss[ok & (cc == c)].mean() < sp[ok & (cc == c)].mean())
           for c in pd.unique(cc[ok])}
    pick = np.array([use.get(c, False) for c in ce])
    return np.where(pick[:, None], Pe["setpoint|regime+time"], Pe["persist|regime+time"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=None, help="folds to use (default: all with cells)")
    ap.add_argument("--features", nargs="+", choices=FEATS, default=None, help="feature levels in the design")
    ap.add_argument("--tune", nargs="+", choices=TUNES, default=None, help="tuning levels in the design")
    ap.add_argument("--suffix", default="", help="added to the output file names, e.g. _tuned")
    args = ap.parse_args()
    tag = "stage4_quick" if args.quick else "stage4"
    root, out = V.ART2 / tag, V.stage_dir(tag)
    if args.features:
        FACTORS["features"] = tuple(args.features)
    if args.tune:
        FACTORS["tuning"] = tuple(args.tune)
    all_cells = list(itertools.product(*FACTORS.values()))
    sfx = args.suffix

    have = {}
    for k in (args.folds or range(1, V.n_folds())):
        have[k] = [c for c in all_cells if (root / f"fold{k}" / f"{cell_name(*c)}.joblib").exists()]
    folds = [k for k, v in have.items() if v]
    if not folds:
        raise SystemExit(f"no cells found under {root}")

    scores, crps, pieces = [], {}, {}
    for k in folds:
        f = V.load_fold(k, need_X=False)
        y, meta = f["eval"]["y"], f["eval"]["meta"]
        g = V.groups(meta, y)
        pieces[k] = {"n": len(y), "groups": g}
        Qf = hybrid_floor(f)
        scores.append(V.score_table(y, Qf, meta, "hybrid floor (no model)", k, "eval"))
        crps[("floor", k)] = V.row_scores(y, V.clean_q(Qf))["crps_grid"]
        for c in have[k]:
            Q = np.asarray(joblib.load(root / f"fold{k}" / f"{cell_name(*c)}.joblib")["eval_q"], float)
            t = V.score_table(y, Q, meta, cell_name(*c), k, "eval")
            for name, val in zip(FACTORS, c):
                t[name] = val
            scores.append(t)
            crps[(c, k)] = V.row_scores(y, V.clean_q(Q))["crps_grid"]
    S = pd.concat(scores, ignore_index=True)
    S.to_csv(out / f"cell_scores{sfx}.csv", index=False)

    # ---- leaderboard: mean over folds, and each cell against the floor
    L = (S[S.group.isin(GROUPS)].groupby(["model", "group"])
         .agg(folds=("fold", "nunique"), crps=("crps_grid", "mean"), crps_min=("crps_grid", "min"), crps_max=("crps_grid", "max"),
              cov50=("cov50", "mean"), cov95=("cov95", "mean"), ties95=("ties95", "mean"), width95=("width95", "mean"),
              winkler95=("winkler95", "mean"), mae=("mae", "mean")).reset_index())
    L.to_csv(out / f"leaderboard{sfx}.csv", index=False)

    full = [k for k in folds if len(have[k]) == len(all_cells)]
    bal_cells = all_cells if full else sorted(set.intersection(*[set(have[k]) for k in folds]))
    use_folds = full or folds
    order = np.cumsum([0] + [pieces[k]["n"] for k in use_folds])

    def joined(key):
        return np.concatenate([np.nan_to_num(crps[(key, k)]) for k in use_folds])

    def jmask(gname):
        return np.concatenate([pieces[k]["groups"].get(gname, np.zeros(pieces[k]["n"], bool)) for k in use_folds])

    J = {c: joined(c) for c in bal_cells}
    Jf = joined("floor")
    M = {g: jmask(g) for g in GROUPS}

    rows = []
    for c in bal_cells:
        for g in GROUPS:
            d, lo, hi = V.boot_ci(J[c] - Jf, M[g])
            rows.append({"cell": cell_name(*c), **dict(zip(FACTORS, c)), "group": g, "n": int(M[g].sum()),
                         "cell_minus_floor": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(out / f"cells_vs_floor{sfx}.csv", index=False)

    def level_mean(fixed):
        """Mean per-row CRPS over the balanced cells that match the fixed factor levels."""
        names = list(FACTORS)
        sel = [c for c in bal_cells if all(c[names.index(n)] == v for n, v in fixed.items())]
        return (np.mean([J[c] for c in sel], axis=0), len(sel)) if sel else (None, 0)

    eff = []
    for fac, a, b in CONTRASTS:
        for within in [None] + [(o, lv) for o in FACTORS if o != fac for lv in FACTORS[o]]:
            fa, fb = {fac: a}, {fac: b}
            if within:
                fa[within[0]] = within[1]
                fb[within[0]] = within[1]
            (xa, na), (xb, nb) = level_mean(fa), level_mean(fb)
            if xa is None or xb is None or na != nb:
                continue
            for g in GROUPS:
                d, lo, hi = V.boot_ci(xa - xb, M[g])
                eff.append({"effect": f"{fac}: {a} minus {b}", "within": "" if within is None else f"{within[0]} = {within[1]}",
                            "kind": "main" if within is None else "simple", "group": g, "n": int(M[g].sum()),
                            "cells_per_level": na, "diff": d, "ci_lo": lo, "ci_hi": hi,
                            "dm_p": V.dm_test((xa - xb)[M[g]])[1] if within is None else np.nan})
    E = pd.DataFrame(eff)
    E["dm_p_holm"] = np.nan
    mm = (E.kind == "main") & (E.group == "all")
    E.loc[mm, "dm_p_holm"] = V.holm(E.loc[mm, "dm_p"].to_numpy())
    E.to_csv(out / f"effects{sfx}.csv", index=False)

    inter = []
    for (f1, a1, b1), (f2, a2, b2) in itertools.combinations(CONTRASTS, 2):
        if f1 == f2:
            continue
        parts = [level_mean({f1: u, f2: v})[0] for u, v in ((a1, a2), (b1, a2), (a1, b2), (b1, b2))]
        if any(p is None for p in parts):
            continue
        dd = (parts[0] - parts[1]) - (parts[2] - parts[3])
        for g in GROUPS:
            d, lo, hi = V.boot_ci(dd, M[g])
            inter.append({"interaction": f"({f1}: {a1} minus {b1}) at {f2} = {a2}, minus the same at {f2} = {b2}",
                          "group": g, "n": int(M[g].sum()), "diff_of_diffs": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(inter).to_csv(out / f"interactions{sfx}.csv", index=False)
    V.save_run_config(out, f"s4_analyze{sfx}.py", {"design": {k: list(v) for k, v in FACTORS.items()}, "folds_used": use_folds, "cells_balanced": len(bal_cells), "cells_design": len(all_cells),
                                             "fold_row_offsets": [int(v) for v in order]})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"folds used for effects: {use_folds}; balanced cells: {len(bal_cells)} of {len(all_cells)}")
    a = L[L.group == "all"].sort_values("crps")
    r = L[L.group == "running"].set_index("model").crps
    c = L[L.group == "changing"].set_index("model").crps
    a = a.assign(crps_running=a.model.map(r), crps_changing=a.model.map(c))
    print("\nLeaderboard (mean over folds, eval blocks):")
    print(a[["model", "folds", "crps", "crps_min", "crps_max", "crps_running", "crps_changing", "cov50", "cov95", "width95", "winkler95"]].to_string(index=False))
    print("\nMain effects on CRPS (negative = first level better), all rows / running / changing:")
    m = E[(E.kind == "main") & E.group.isin(["all", "running", "changing", "unchanged"])]
    print(m[["effect", "group", "diff", "ci_lo", "ci_hi"]].to_string(index=False))
    if inter:
        i = pd.DataFrame(inter)
        print("\nTwo-way interactions, all rows:")
        print(i[i.group == "all"][["interaction", "diff_of_diffs", "ci_lo", "ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
