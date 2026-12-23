"""Stage 5b: blends that hedge between the no-model floor and a learned model.

Run:  .venv\\Scripts\\python.exe src\\s5b_blend.py
      .venv\\Scripts\\python.exe src\\s5b_blend.py --models lgb__gate1__all+state__default
Needs: stage 4 cells for the chosen models on folds 1-5, and src\\s5_anticipate.py run with the current
version (it must have saved change probabilities for the cal block). No fitting; a few minutes.
Writes outputs\\stage5\\blend_*.csv. Does not read the test set.

For each model, four blends of {hybrid floor, model}, each with a weight w on the model:
  avg|cell   quantile averaging, one w per state cell (regime_now x minutes in that regime)
  mix|cell   mixture of the two distributions, one w per state cell
  avg|p      quantile averaging, one w per bin of the predicted probability that the regime changes
  mix|p      mixture of the two distributions, one w per probability bin
plus the references: floor, model, and switch (the stage-4b rule = avg|cell restricted to w in {0, 1}).
Every w is chosen on the fold's CAL block by CRPS (grid 0, 0.1, ... 1); groups with fewer than 100 cal rows
use w = 0 (the floor). The change probability is 1 - P(regime stays) from the stage-5 "full" classifier,
which is fitted on the fit block only.
Mixture: each 21-quantile forecast is treated as 21 atoms whose masses follow the grid spacing; the atoms
of both forecasts are pooled with masses (1 - w) and w, and the mixture quantiles are read off the pooled
cumulative mass. This keeps exact values such as 0 um or the current thickness, which averaging blurs.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as state_cells
from s4b_switch import hybrid

W_GRID = np.round(np.linspace(0, 1, 11), 2)
P_EDGES = [0.0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0001]
MIN_N = 100
DEFAULT_MODELS = ["lgb__gate1__all+state__default", "lgb__gate0__all+state__default", "ngb__gate1__top100__default"]
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]
MASS = np.empty(len(V.TAUS))
MASS[1:-1] = (V.TAUS[2:] - V.TAUS[:-2]) / 2
MASS[0] = V.TAUS[0] + (V.TAUS[1] - V.TAUS[0]) / 2
MASS[-1] = 1 - V.TAUS[-1] + (V.TAUS[-1] - V.TAUS[-2]) / 2


def average(Qf, Qm, w):
    return (1 - w)[:, None] * Qf + w[:, None] * Qm


def mixture(Qf, Qm, w):
    """Quantiles of the mixture (1 - w) * floor + w * model, row by row, from pooled weighted atoms."""
    vals = np.concatenate([Qf, Qm], axis=1)
    mass = np.concatenate([(1 - w)[:, None] * MASS[None, :], w[:, None] * MASS[None, :]], axis=1)
    o = np.argsort(vals, axis=1, kind="stable")
    v = np.take_along_axis(vals, o, axis=1)
    c = np.cumsum(np.take_along_axis(mass, o, axis=1), axis=1)
    idx = (c[:, :, None] >= V.TAUS[None, None, :] - 1e-12).argmax(axis=1)
    return np.take_along_axis(v, idx, axis=1)


def p_bin(p):
    b = np.digitize(p, P_EDGES[1:-1])
    return np.array([f"p {P_EDGES[i]:.2f}-{min(P_EDGES[i + 1], 1.0):.2f}" for i in b], dtype=object)


def choose_weights(combine, Qf, Qm, y, ok, grp, grid=W_GRID):
    """Per group: the weight with the lowest mean CRPS on the cal block."""
    out = {}
    scores = np.stack([V.crps_quantiles(y, V.clean_q(combine(Qf, Qm, np.full(len(y), w))), V.TAUS) for w in grid])
    for g in pd.unique(grp[ok]):
        m = ok & (grp == g)
        out[g] = float(grid[int(np.argmin(scores[:, m].mean(axis=1)))]) if m.sum() >= MIN_N else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 holds the test set; this stage runs on folds 1-5 only.")
    out = V.stage_dir("stage5")
    s4, s5 = V.ART2 / "stage4", V.ART2 / "stage5"
    models = [m for m in args.models if all((s4 / f"fold{k}" / f"{m}.joblib").exists() for k in args.folds)]
    if not models:
        raise SystemExit("none of the requested models has stage-4 predictions on every requested fold")
    for m in set(args.models) - set(models):
        print(f"skipped {m}: stage-4 predictions missing on some fold")

    S, W, J, M = [], [], {}, {}
    for k in args.folds:
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        okc = V.scored_mask(mc)
        Fc, Fe = hybrid(f, "cal"), hybrid(f, "eval")
        d5 = joblib.load(s5 / f"fold{k}_proba.joblib")
        if "proba_cal" not in d5:
            raise SystemExit("run the current src\\s5_anticipate.py first (it saves cal-block probabilities)")

        def p_change(P, meta):
            stay = np.column_stack([(meta["regime_now"].to_numpy() == c) for c in V.REGIMES])
            return 1.0 - (np.asarray(P, float) * stay).sum(axis=1)
        pc, pe = p_change(d5["proba_cal"]["full"], mc), p_change(d5["proba"]["full"], me)
        grp = {"cell": (state_cells(mc, True), state_cells(me, True)), "p": (p_bin(pc), p_bin(pe))}
        g = V.groups(me, ye)
        for name, mask in g.items():
            if name in GROUPS or name.startswith("trans:"):
                M.setdefault(name, {})[k] = mask
        n_e = len(ye)

        def keep(tag, Q):
            Q = V.clean_q(Q)
            S.append(V.score_table(ye, Q, me, tag, k, "eval"))
            J.setdefault(tag, {})[k] = np.nan_to_num(V.row_scores(ye, Q)["crps_grid"])
        keep("floor", Fe)
        for mname in models:
            d = joblib.load(s4 / f"fold{k}" / f"{mname}.joblib")
            Mc, Me = V.clean_q(np.asarray(d["cal_q"], float)), V.clean_q(np.asarray(d["eval_q"], float))
            keep(f"model|{mname}", Me)
            recipes = [("switch", average, "cell", np.array([0.0, 1.0]))] + \
                      [(f"{c}|{gname}", fn, gname, W_GRID) for gname in ("cell", "p") for c, fn in (("avg", average), ("mix", mixture))]
            for tag, fn, gname, grid in recipes:
                gc, ge = grp[gname]
                wt = choose_weights(fn, Fc, Mc, yc, okc, gc, grid)
                w = np.array([wt.get(x, 0.0) for x in ge])
                keep(f"{tag}|{mname}", fn(Fe, Me, w))
                for x, v in wt.items():
                    W.append({"fold": k, "model": mname, "blend": tag, "group": x, "cal_rows": int((okc & (gc == x)).sum()),
                              "weight_on_model": v, "eval_rows": int((ge == x).sum())})
        print(f"fold {k} done ({n_e} eval rows)", flush=True)

    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "blend_scores.csv", index=False)
    pd.DataFrame(W).to_csv(out / "blend_weights.csv", index=False)

    def joined(d):
        return np.concatenate([d[k] for k in args.folds])
    Jj = {t: joined(d) for t, d in J.items()}
    Mj = {name: np.concatenate([d.get(k, np.zeros(len(J["floor"][k]), bool)) for k in args.folds]) for name, d in M.items()}
    rows = []
    for tag in Jj:
        if tag == "floor":
            continue
        kind, mname = tag.rsplit("|", 1)
        ref = f"switch|{mname}"
        for name, m in Mj.items():
            if m.sum() < 100:
                continue
            a = V.boot_ci(Jj[tag] - Jj["floor"], m)
            b = V.boot_ci(Jj[tag] - Jj[ref], m) if tag != ref else (0.0, 0.0, 0.0)
            rows.append({"forecast": kind, "model": mname, "group": name, "n": int(m.sum()), "crps": Jj[tag][m].mean(),
                         "crps_floor": Jj["floor"][m].mean(), "minus_floor": a[0], "f_lo": a[1], "f_hi": a[2],
                         "minus_switch": b[0], "s_lo": b[1], "s_hi": b[2]})
    P = pd.DataFrame(rows)
    P.to_csv(out / "blend_paired.csv", index=False)
    per_fold = S[S.group == "all"].pivot(index="model", columns="fold", values="crps_grid")
    per_fold.to_csv(out / "blend_by_fold.csv")
    V.save_run_config(out, "s5b_blend.py", {"models": models, "folds": args.folds, "w_grid": list(W_GRID), "p_edges": P_EDGES, "min_n": MIN_N})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for mname in models:
        print(f"\n=== {mname}: CRPS, folds joined; differences are forecast minus reference (negative = better)")
        for gname in ("all", "running", "changing", "unchanged"):
            t = P[(P.model == mname) & (P.group == gname)].sort_values("crps")
            print(f"group {gname} (floor {t.crps_floor.iloc[0]:.3f}, n = {t.n.iloc[0]})")
            print(t[["forecast", "crps", "minus_floor", "f_lo", "f_hi", "minus_switch", "s_lo", "s_hi"]].to_string(index=False))
    best = P[P.group == "all"].sort_values("crps").iloc[0]
    tag = f"{best.forecast}|{best.model}"
    print(f"\nLowest overall CRPS: {tag}. By fold (floor in the first row):")
    print(per_fold.loc[["floor", tag, f"switch|{best.model}"]].to_string())
    a = S[(S.model.isin(["floor", tag, f"switch|{best.model}", f"model|{best.model}"])) & S.group.isin(["all", "changing", "unchanged"])]
    print("\nCoverage, width and interval score (mean over folds):")
    print(a.groupby(["group", "model"])[["cov50", "cov80", "cov95", "ties95", "width95", "winkler95"]].mean().to_string())
    t = P[(P.forecast == best.forecast) & (P.model == best.model) & P.group.str.startswith("trans:")]
    print(f"\n{tag} by transition:")
    print(t[["group", "n", "crps", "crps_floor", "minus_floor", "f_lo", "f_hi", "minus_switch", "s_lo", "s_hi"]].to_string(index=False))
    ww = pd.DataFrame(W)
    ww = ww[(ww.model == best.model) & (ww.blend == best.forecast)]
    print(f"\nWeights on the model chosen on cal for {tag} (rows = group, columns = fold):")
    print(ww.pivot(index="group", columns="fold", values="weight_on_model").to_string())


if __name__ == "__main__":
    main()
