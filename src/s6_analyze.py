"""Stage 6, analysis: how much of each result is fit noise, and one forecast chosen without eval scores.

Run:  .venv\\Scripts\\python.exe src\\s6_analyze.py            (after src\\s6_seeds.py; a few minutes, no fitting)
      .venv\\Scripts\\python.exe src\\s6_analyze.py --quick    (reads the smoke-test fits)
Needs the stage-5 change probabilities (src\\s5_anticipate.py). Writes outputs\\stage6\\seed_*.csv. No test data.

For every cell and seed, on each fold: the model alone, the switch (stage 4b), and the mixtures with the
hybrid floor (stage 5b; weights per state cell and per change-probability bin, chosen on the cal block).
The floor and the change probabilities have no seed (the classifier keeps seed 42).
  seed_scores.csv     every forecast x cell x seed, folds joined: CRPS and difference to the floor with interval
  seed_by_fold.csv    the same per fold, all rows
  seed_summary.csv    per forecast x cell: mean, sd, min, max over seeds; seeds that beat the floor;
                      "seed-mean" = row scores averaged over seeds (what one random seed gives on average), minus floor;
                      "ensemble" = the model's quantiles averaged over seeds, then the same switch / mixture, minus floor;
                      ensemble minus seed-mean
  seed_pairs.csv      cell against cell on seed-mean row scores, per forecast kind
  seed_coverage.csv   coverage and width, mean over folds and seeds
  seed_selected.csv   the forecast chosen WITHOUT eval scores, per fold and seed, and seed_selected_paired.csv its scores.
Selection rule (fixed here, before any stage-6 result): candidates are the floor and, for each cell, the switch
and the two mixtures. Weights are chosen on the first half of the cal block; the candidate with the lowest CRPS
on the second half (20-row gap) is selected; its weights are then re-chosen on all of cal and eval is scored.
"""
import argparse
import itertools

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as state_cells
from s4b_switch import hybrid
from s5b_blend import W_GRID, average, choose_weights, mixture, p_bin

GAP = 20
SHOW = ["all", "running", "changing", "unchanged"]
GROUPS = SHOW + [f"now:{r}" for r in V.REGIMES]
KINDS = {"switch": (average, "cell", np.array([0.0, 1.0])), "mix|cell": (mixture, "cell", W_GRID), "mix|p": (mixture, "p", W_GRID)}


def p_change(P, meta):
    stay = np.column_stack([(meta["regime_now"].to_numpy() == c) for c in V.REGIMES])
    return 1.0 - (np.asarray(P, float) * stay).sum(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    args = ap.parse_args()
    tag = "stage6_quick" if args.quick else "stage6"
    root, out, s5 = V.ART2 / tag, V.stage_dir(tag), V.ART2 / "stage5"
    folds = [k for k in (args.folds or range(1, V.n_folds())) if (root / f"fold{k}").exists()]
    if V.FINAL_FOLD in folds:
        raise SystemExit("fold 0 holds the test set; stage 6 runs on folds 1-5 only.")
    have = [{tuple(p.stem.rsplit("__seed", 1)) for p in (root / f"fold{k}").glob("*__seed*.joblib")} for k in folds]
    common = set.intersection(*have) if have else set()
    cells = sorted({c for c, _ in common})
    seeds = sorted({int(s) for _, s in common})
    full = [c for c in cells if all((c, str(s)) in common for s in seeds)]
    if not full or len(seeds) < 2:
        raise SystemExit(f"need at least one cell with 2 or more seeds on every fold under {root}")
    if set(full) != set(cells):
        print("skipped (not every seed on every fold):", sorted(set(cells) - set(full)))
    cells = full
    print(f"folds {folds}; cells {cells}; seeds {seeds}", flush=True)

    J, M, bf, cov, sel = {}, {g: [] for g in GROUPS}, [], [], []
    for k in folds:
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        okc, oke = V.scored_mask(mc), V.scored_mask(me)
        Fc, Fe = hybrid(f, "cal"), hybrid(f, "eval")
        d5 = joblib.load(s5 / f"fold{k}_proba.joblib")
        if "proba_cal" not in d5:
            raise SystemExit("run the current src\\s5_anticipate.py first (it saves cal-block probabilities)")
        grp = {"cell": (state_cells(mc, True), state_cells(me, True)),
               "p": (p_bin(p_change(d5["proba_cal"]["full"], mc)), p_bin(p_change(d5["proba"]["full"], me)))}
        g = V.groups(me, ye)
        for gname in GROUPS:
            M[gname].append(g.get(gname, np.zeros(len(ye), bool)))
        sc = np.flatnonzero(okc)
        half = sc[len(sc) // 2]
        A, B = np.zeros(len(yc), bool), np.zeros(len(yc), bool)
        A[: half - GAP], B[half:] = True, True
        sF = V.crps_quantiles(yc, Fc, V.TAUS)

        def keep(key, Q):
            Q = V.clean_q(Q)
            s = V.row_scores(ye, Q)
            J.setdefault(key, []).append(np.nan_to_num(s["crps_grid"]))
            bf.append({"forecast": key[0], "cell": key[1], "seed": key[2], "fold": k, "crps_all": s["crps_grid"][oke].mean()})
            for gname in ("all", "changing", "unchanged"):
                m = g[gname]
                cov.append({"forecast": key[0], "cell": key[1], "seed": key[2], "fold": k, "group": gname,
                            **{c: s[c][m].mean() for c in ("cov50", "cov80", "cov95", "ties95", "width95", "winkler95")}})
        keep(("floor", "-", "-"), Fe)

        def build(Qc, Qe, key_cell, key_seed, cand):
            keep(("model", key_cell, key_seed), Qe)
            for kind, (fn, gname, grid) in KINDS.items():
                gc, ge = grp[gname]
                wt = choose_weights(fn, Fc, Qc, yc, okc, gc, grid)
                Qk = fn(Fe, Qe, np.array([wt.get(x, 0.0) for x in ge]))
                keep((kind, key_cell, key_seed), Qk)
                wa = choose_weights(fn, Fc[A], Qc[A], yc[A], okc[A], gc[A], grid)       # selection: weights on the first half ...
                QB = V.clean_q(fn(Fc[B], Qc[B], np.array([wa.get(x, 0.0) for x in gc[B]])))
                cand[(kind, key_cell)] = (float(V.crps_quantiles(yc[B], QB, V.TAUS)[okc[B]].mean()), Qk)   # ... scored on the second

        for s in seeds + ["ensemble"]:
            cand = {("floor", "-"): (float(sF[B & okc].mean()), Fe)}
            for c in cells:
                if s == "ensemble":
                    ds = [joblib.load(root / f"fold{k}" / f"{c}__seed{x}.joblib") for x in seeds]
                    Qc = V.clean_q(np.mean([np.asarray(d["cal_q"], float) for d in ds], axis=0))
                    Qe = V.clean_q(np.mean([np.asarray(d["eval_q"], float) for d in ds], axis=0))
                else:
                    d = joblib.load(root / f"fold{k}" / f"{c}__seed{s}.joblib")
                    Qc, Qe = V.clean_q(np.asarray(d["cal_q"], float)), V.clean_q(np.asarray(d["eval_q"], float))
                build(Qc, Qe, c, s, cand)
            best = min(cand, key=lambda t: cand[t][0])
            keep(("selected", "-", s), cand[best][1])
            sel.append({"fold": k, "seed": s, "selected_forecast": best[0], "selected_cell": best[1],
                        "cal_second_half_crps": cand[best][0], "cal_second_half_crps_floor": cand[("floor", "-")][0],
                        "runner_up": sorted(cand, key=lambda t: cand[t][0])[1][0] + " " + sorted(cand, key=lambda t: cand[t][0])[1][1]})
        print(f"fold {k} done", flush=True)

    J = {t: np.concatenate(v) for t, v in J.items()}
    M = {t: np.concatenate(v) for t, v in M.items()}
    floor = J[("floor", "-", "-")]
    pd.DataFrame(bf).to_csv(out / "seed_by_fold.csv", index=False)
    pd.DataFrame(sel).to_csv(out / "seed_selected.csv", index=False)
    C = pd.DataFrame(cov)
    C["seed_kind"] = np.where(C.seed.astype(str) == "ensemble", "ensemble", np.where(C.seed.astype(str) == "-", "-", "single seeds"))
    C.groupby(["forecast", "cell", "seed_kind", "group"], sort=False)[["cov50", "cov80", "cov95", "ties95", "width95", "winkler95"]] \
        .mean().reset_index().to_csv(out / "seed_coverage.csv", index=False)

    def diff(a, b, gname):
        d = V.boot_ci(a - b, M[gname])
        return {"diff": d[0], "lo": d[1], "hi": d[2]}

    rows, summ = [], []
    combos = [(kind, c) for kind in ["model"] + list(KINDS) for c in cells] + [("selected", "-")]
    for kind, c in combos:
        for gname in GROUPS:
            m = M[gname]
            per = []
            for s in seeds:
                a = J[(kind, c, s)]
                per.append(a[m].mean())
                rows.append({"forecast": kind, "cell": c, "seed": s, "group": gname, "n": int(m.sum()), "crps": a[m].mean(),
                             "crps_floor": floor[m].mean(), **{f"minus_floor_{k2}": v for k2, v in diff(a, floor, gname).items()}})
            mean_rows = np.mean([J[(kind, c, s)] for s in seeds], axis=0)
            ens = J[(kind, c, "ensemble")]
            dm, de, dd = diff(mean_rows, floor, gname), diff(ens, floor, gname), diff(ens, mean_rows, gname)
            summ.append({"forecast": kind, "cell": c, "group": gname, "n": int(m.sum()), "seeds": len(seeds), "crps_floor": floor[m].mean(),
                         "seed_mean": float(np.mean(per)), "seed_sd": float(np.std(per, ddof=1)), "seed_min": float(np.min(per)),
                         "seed_max": float(np.max(per)), "seeds_better_than_floor": int(np.sum(np.array(per) < floor[m].mean())),
                         "seed_mean_minus_floor": dm["diff"], "smf_lo": dm["lo"], "smf_hi": dm["hi"],
                         "ensemble": ens[m].mean(), "ensemble_minus_floor": de["diff"], "emf_lo": de["lo"], "emf_hi": de["hi"],
                         "ensemble_minus_seed_mean": dd["diff"], "ems_lo": dd["lo"], "ems_hi": dd["hi"]})
    pd.DataFrame(rows).to_csv(out / "seed_scores.csv", index=False)
    S = pd.DataFrame(summ)
    S.to_csv(out / "seed_summary.csv", index=False)

    prow = []
    for kind in ["model"] + list(KINDS):
        for a, b in itertools.combinations(cells, 2):
            ma, mb = (np.mean([J[(kind, x, s)] for s in seeds], axis=0) for x in (a, b))
            for gname in GROUPS:
                prow.append({"forecast": kind, "a": a, "b": b, "group": gname, "a_mean": ma[M[gname]].mean(), "b_mean": mb[M[gname]].mean(),
                             **diff(ma, mb, gname)})
    for c in cells:                       # mixture kinds against each other and against the switch, same cell
        for ka, kb in (("mix|p", "mix|cell"), ("mix|p", "switch"), ("mix|cell", "switch")):
            ma, mb = (np.mean([J[(x, c, s)] for s in seeds], axis=0) for x in (ka, kb))
            for gname in GROUPS:
                prow.append({"forecast": f"{ka} minus {kb}", "a": c, "b": c, "group": gname, "a_mean": ma[M[gname]].mean(),
                             "b_mean": mb[M[gname]].mean(), **diff(ma, mb, gname)})
    P = pd.DataFrame(prow)
    P.to_csv(out / "seed_pairs.csv", index=False)
    V.save_run_config(out, "s6_analyze.py", {"folds": folds, "cells": cells, "seeds": seeds, "w_grid": list(W_GRID), "gap_rows": GAP,
                                            "selection": "weights on first half of cal, candidate scored on second half, then weights on all cal",
                                            "change_probability": "stage-5 full classifier, seed 42 (not varied)"})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print(f"\n{int(M['all'].sum())} eval rows; floor {floor[M['all']].mean():.3f}. CRPS; differences are minus the floor (negative = better)")
    for gname in SHOW:
        t = S[S.group == gname]
        print(f"\ngroup {gname} (floor {t.crps_floor.iloc[0]:.3f})")
        print(t[["forecast", "cell", "seed_mean", "seed_sd", "seed_min", "seed_max", "seeds_better_than_floor",
                 "seed_mean_minus_floor", "smf_lo", "smf_hi", "ensemble_minus_floor", "emf_lo", "emf_hi", "ensemble_minus_seed_mean", "ems_lo", "ems_hi"]]
              .to_string(index=False))
    print("\nforecast selected on the cal block (no eval scores used):")
    print(pd.DataFrame(sel).to_string(index=False))
    print("\ncell against cell, seed-mean row scores, all rows (a minus b):")
    print(P[P.group == "all"][["forecast", "a", "b", "a_mean", "b_mean", "diff", "lo", "hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
