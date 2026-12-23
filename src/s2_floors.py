"""Stage 2: floor baselines that need no learned model, on every fold.

Run:  .venv\\Scripts\\python.exe src\\s2_floors.py
      .venv\\Scripts\\python.exe src\\s2_floors.py --no-linear     (skip the linear quantile floor)
Needs: stage 1 (src\\s1_folds.py). Writes outputs\\stage2\\*.csv. Does not read the test set.

Every floor is "center + empirical residual quantiles", with the residual quantiles taken from the
fit rows of the fold and looked up by something known at forecast time:
  persist|regime        center = thickness now,  quantiles by regime_now            (the frozen baseline)
  setpoint|regime       center = setpoint,       quantiles by regime_now
  persist|regime+time   as above, by regime_now x minutes already spent in that regime
  setpoint|regime+time
  hybrid|regime+time    per (regime_now, time) cell, whichever of the two centers scored the lower
                        CRPS on the fold's cal block (selection never uses the eval block)
  linear quantile       21 linear quantile regressions on 8 state features (no process sensors)
Scoring: folds 1-5 on their eval block; fold 0 on its cal block (= the validation set), where the
frozen NGBoost and LightGBM validation predictions are scored next to the floors if they are found.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import v2_common as V

TIME_EDGES = [0, 5, 10, 20, 40, 80, 160, np.inf]      # minutes in the current regime
MIN_CELL = 200                                        # fit rows needed for a cell's own quantiles
LIN_ROWS = 10000                                      # fit rows used by the linear floor (evenly spaced)
REF = "persist|regime"


def time_bin(mins):
    return np.clip(np.digitize(np.nan_to_num(mins, nan=0.0), TIME_EDGES[1:-1]), 0, len(TIME_EDGES) - 2)


def cells(meta, with_time):
    r = meta["regime_now"].to_numpy().astype(object)
    if not with_time:
        return r
    b = time_bin(meta["mins_in_regime"].to_numpy(float))
    return np.array([f"{a}|{TIME_EDGES[i]:g}-{TIME_EDGES[i + 1]:g}" for a, i in zip(r, b)], dtype=object)


class ResidualTable:
    """Empirical residual quantiles per cell, falling back to the regime and then to all rows."""

    def fit(self, res, cell, regime):
        ok = ~np.isnan(res)
        res, cell, regime = res[ok], cell[ok], regime[ok]
        self.glob = np.quantile(res, V.TAUS)
        self.by_reg = {r: np.quantile(res[regime == r], V.TAUS) for r in pd.unique(regime)
                       if (regime == r).sum() >= 50}
        self.by_cell = {c: np.quantile(res[cell == c], V.TAUS) for c in pd.unique(cell)
                        if (cell == c).sum() >= MIN_CELL}
        self.n_cell = {c: int((cell == c).sum()) for c in pd.unique(cell)}
        return self

    def predict(self, center, cell, regime):
        q = np.array([self.by_cell[c] if c in self.by_cell else self.by_reg.get(r, self.glob)
                      for c, r in zip(cell, regime)])
        return center[:, None] + q


def floors(fit, part):
    """All table floors for one part, tables learned on fit."""
    out = {}
    for with_time, tag in ((False, "regime"), (True, "regime+time")):
        for cname, col in (("persist", "y_now"), ("setpoint", "setpoint")):
            cf, cp = fit["meta"][col].to_numpy(float), part["meta"][col].to_numpy(float)
            t = ResidualTable().fit(fit["y"] - cf, cells(fit["meta"], with_time),
                                    fit["meta"]["regime_now"].to_numpy())
            out[f"{cname}|{tag}"] = t.predict(cp, cells(part["meta"], with_time),
                                              part["meta"]["regime_now"].to_numpy())
    return out


def lin_features(meta):
    d = (meta["y_now"] - meta["setpoint"]).to_numpy(float)
    r = meta["regime_now"].to_numpy()
    lt = np.log1p(np.nan_to_num(meta["mins_in_regime"].to_numpy(float)))
    cols = [d, lt]
    for g in ("recipe_change", "startup", "off"):
        k = (r == g).astype(float)
        cols += [k, k * lt]
    return np.column_stack(cols)


def linear_floor(fit, parts):
    """Linear quantile regression of (y - setpoint) on state features, one fit per quantile level."""
    from sklearn.linear_model import QuantileRegressor
    ok = np.flatnonzero(V.scored_mask(fit["meta"]))
    idx = ok[np.linspace(0, len(ok) - 1, min(LIN_ROWS, len(ok))).astype(int)]
    A = lin_features(fit["meta"].iloc[idx])
    mu, sd = A.mean(axis=0), A.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    r = (fit["y"] - fit["meta"]["setpoint"].to_numpy(float))[idx]
    Bs = {p: (np.nan_to_num(lin_features(d["meta"])) - mu) / sd for p, d in parts.items()}
    Q = {p: np.zeros((len(d["y"]), len(V.TAUS))) for p, d in parts.items()}
    for j, tau in enumerate(V.TAUS):
        m = QuantileRegressor(quantile=float(tau), alpha=0.0, solver="highs").fit((A - mu) / sd, r)
        for p, d in parts.items():
            Q[p][:, j] = m.predict(Bs[p]) + d["meta"]["setpoint"].to_numpy(float)
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-linear", action="store_true")
    args = ap.parse_args()
    out = V.stage_dir("stage2")
    scores, rel, pit, paired, choice, vs_frozen = [], [], [], [], [], []

    for k in range(V.n_folds()):
        parts = ("fit", "cal") if k == V.FINAL_FOLD else V.FOLD_PARTS
        f = V.load_fold(k, parts=parts, need_X=False)
        target = "cal" if k == V.FINAL_FOLD else "eval"
        cal, ev = f["cal"], f[target]
        P_cal, P_ev = floors(f["fit"], cal), floors(f["fit"], ev)

        # hybrid: choose the center per cell on the cal block; on fold 0 the cal block is also the
        # scored block, so the choice there is made on the FIT rows instead (no reuse of scored rows)
        sel = f["fit"] if k == V.FINAL_FOLD else cal
        P_sel = floors(f["fit"], sel) if k == V.FINAL_FOLD else P_cal
        c_sel, c_ev = cells(sel["meta"], True), cells(ev["meta"], True)
        s_p = V.row_scores(sel["y"], V.clean_q(P_sel["persist|regime+time"]))["crps_grid"]
        s_s = V.row_scores(sel["y"], V.clean_q(P_sel["setpoint|regime+time"]))["crps_grid"]
        ok_sel = V.scored_mask(sel["meta"])
        use_sp = {}
        for c in pd.unique(c_sel[ok_sel]):
            m = ok_sel & (c_sel == c)
            use_sp[c] = bool(m.sum() >= 50 and s_s[m].mean() < s_p[m].mean())
            choice.append({"fold": k, "cell": c, "rows_selection": int(m.sum()),
                           "crps_persist": s_p[m].mean(), "crps_setpoint": s_s[m].mean(),
                           "center": "setpoint" if use_sp[c] else "persist",
                           "selected_on": "fit rows (in-sample)" if k == V.FINAL_FOLD else "cal block"})
        pick = np.array([use_sp.get(c, False) for c in c_ev])
        P_ev["hybrid|regime+time"] = np.where(pick[:, None], P_ev["setpoint|regime+time"],
                                              P_ev["persist|regime+time"])
        if not args.no_linear:
            P_ev["linear quantile (state features)"] = linear_floor(f["fit"], {target: ev})[target]

        if k == V.FINAL_FOLD:          # frozen models on the validation block, for reference
            pdir = Path("artifacts") / "dt10" / "preds"
            for name, fn in (("NGBoost (frozen) [early-stopped on these rows]", "ngb_final_val.joblib"),
                             ("LightGBM (frozen) [early-stopped on these rows]", "baselines_prob_val.joblib")):
                if (pdir / fn).exists():
                    P_ev[name] = np.asarray(joblib.load(pdir / fn)["val_q"], float)

        y, meta = ev["y"], ev["meta"]
        for name, Q in P_ev.items():
            scores.append(V.score_table(y, Q, meta, name, k, target))
            rel.append(V.reliability_table(y, Q, meta, name, k, target))
            pit.append(V.pit_table(y, Q, meta, name, k, target))
            if name != REF:
                paired.append(V.paired_table(y, Q, P_ev[REF], meta, name, REF, k, target,
                                             group_names=["all", "running", "changing", "unchanged"]
                                             + [f"now:{r}" for r in V.REGIMES]))
        if k == V.FINAL_FOLD:          # floors against the frozen models on the validation block
            for fz in [n for n in P_ev if "(frozen)" in n]:
                for name in [n for n in P_ev if "(frozen)" not in n]:
                    vs_frozen.append(V.paired_table(y, P_ev[name], P_ev[fz], meta, name, fz, k, target,
                                                    group_names=["all", "running", "changing", "unchanged"]
                                                    + [f"now:{r}" for r in V.REGIMES]))
        a = pd.concat(scores[-len(P_ev):])
        a = a[a.group == "all"].set_index("model")
        print(f"fold {k} ({target}, {int(a.n.iloc[0])} rows): " +
              "; ".join(f"{m[:28]} {v:.3f}" for m, v in a.crps_grid.items()), flush=True)

    S = pd.concat(scores, ignore_index=True)
    S.to_csv(out / "scores.csv", index=False)
    pd.concat(rel, ignore_index=True).to_csv(out / "reliability.csv", index=False)
    pd.concat(pit, ignore_index=True).to_csv(out / "pit.csv", index=False)
    Pd = pd.concat(paired, ignore_index=True)
    Pd["dm_p_holm"] = V.holm(Pd["dm_p"].to_numpy())
    Pd.to_csv(out / "paired_vs_persist_regime.csv", index=False)
    pd.DataFrame(choice).to_csv(out / "hybrid_choice.csv", index=False)
    if vs_frozen:
        pd.concat(vs_frozen, ignore_index=True).to_csv(out / "paired_vs_frozen_validation.csv", index=False)

    # rolling-origin summary: mean and spread over folds 1-5, and how often each floor beats the reference
    R = S[(S.fold > 0) & S.group.isin(["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES])]
    summ = (R.groupby(["model", "group"])
            .agg(folds=("fold", "nunique"), crps_mean=("crps_grid", "mean"), crps_min=("crps_grid", "min"),
                 crps_max=("crps_grid", "max"), cov95_mean=("cov95", "mean"), cov95_min=("cov95", "min"),
                 cov50_mean=("cov50", "mean"), width95_mean=("width95", "mean"),
                 winkler95_mean=("winkler95", "mean"), mae_mean=("mae", "mean")).reset_index())
    W = Pd[Pd.fold > 0].assign(win=lambda d: d.ci_hi < 0, loss=lambda d: d.ci_lo > 0)
    wins = W.groupby(["a", "group"]).agg(folds_better_than_ref=("win", "sum"), folds_worse_than_ref=("loss", "sum")).reset_index()
    summ = summ.merge(wins.rename(columns={"a": "model"}), on=["model", "group"], how="left")
    summ.to_csv(out / "summary_rolling.csv", index=False)
    V.save_run_config(out, "s2_floors.py", {"time_edges": TIME_EDGES, "min_cell": MIN_CELL,
                                            "linear_rows": LIN_ROWS, "linear": not args.no_linear})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for g in ("all", "running", "now:steady", "changing"):
        print(f"\nRolling origin (folds 1-5), group {g}: CRPS mean [min, max], coverage, folds better/worse than '{REF}'")
        print(summ[summ.group == g].sort_values("crps_mean")[["model", "crps_mean", "crps_min", "crps_max", "cov50_mean", "cov95_mean",
                                                             "width95_mean", "folds_better_than_ref", "folds_worse_than_ref"]].to_string(index=False))
    v = S[(S.fold == 0) & S.group.isin(["all", "running", "now:steady", "changing"])]
    print("\nFold 0, validation block:")
    print(v.pivot(index="model", columns="group", values="crps_grid").sort_values("all").to_string())
    if vs_frozen:
        vf = pd.concat(vs_frozen, ignore_index=True)
        vf = vf[(vf.a == "hybrid|regime+time") & vf.group.isin(["all", "running", "now:steady", "changing"])]
        print("\nHybrid floor minus frozen model on validation (negative = floor better), 95% block bootstrap:")
        print(vf[["b", "group", "n", "diff", "ci_lo", "ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
