"""Stage 8: horizon sweep. How forecast skill over the no-model floor changes with the lead time.

Run (resumable; fold 0 / the test set is refused):
  .venv\\Scripts\\python.exe src\\s8_horizon.py --quick     smoke test: fold 5, 15,000 rows, few trees
  .venv\\Scripts\\python.exe src\\s8_horizon.py             horizons 2, 5, 10, 15, 20 min, folds 1-5
Options: --horizons 5 10   --folds 3 5   --force
Writes artifacts_v2\\stage8\\h{h}\\fold{k}.joblib and outputs\\stage8\\horizon_*.csv. Does not read the test set.

Target at horizon h: the thickness of the first sample in the same segment taken at least h minutes after the
forecast time and at most h + 2 minutes after it. This is the frozen rule (delta_t 10, tolerance 2 min); the
script checks that h = 10 reproduces the stored target exactly wherever the target sample is a row of base.joblib
(all but about 0.06% of rows; the rest sit next to data gaps and are dropped). Samples are 2-3 minutes apart, so h = 2 means
the next sample. Every horizon is scored on the SAME rows: those with a target at every requested horizon.
regime_target at horizon h is the regime label of that target sample (labels as in each fold's stage-1 file).
The 40-minute embargo between fit, cal and eval covers horizons up to 40 minutes, so no target crosses a boundary.

Per horizon and fold, everything chosen on the fold's fit and cal blocks only:
  floor   stage-2 hybrid floor (center per regime x time cell chosen on cal), refitted on the horizon-h target
  lgb     LightGBM pinball, ungated, all+state features, frozen default settings (stage-4 cell
          lgb__gate0__all+state__default), refitted on the horizon-h target
  mix     mixture of floor and lgb, one weight per regime x time cell chosen on cal (stage-5 recipe that needs
          no change classifier, so nothing outside this script depends on the horizon)
Reported per horizon (folds joined): CRPS, skill = 1 - CRPS / CRPS(floor), paired differences with block-bootstrap
95% intervals, coverage, and the share of rows whose regime changes within the horizon.
"""
import argparse
import time
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as state_cells
from s4_factorial import STATE, run_cell, state_features
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, W_GRID

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HORIZONS = [2, 5, 10, 15, 20]
TOL = 2.0
CELL = ("lgb", 0, "all+state", "default")
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def target_index(meta, h, tol=TOL):
    """Row index of each row's horizon-h target (first row in the same segment with t + h <= time <= t + h + tol), else -1."""
    t = meta["Datum"].to_numpy("datetime64[s]").astype(np.int64) / 60.0
    seg = meta["segment"].to_numpy()
    out = np.full(len(t), -1, dtype=np.int64)
    for s in pd.unique(seg):
        ii = np.flatnonzero(seg == s)
        ts = t[ii]
        j = np.searchsorted(ts, ts + h - 1e-9, side="left")
        ok = j < len(ii)
        jj = np.where(ok, j, 0)
        ok &= ts[jj] <= ts + h + tol + 1e-9
        out[ii[ok]] = ii[jj[ok]]
    return out


def check_rule(meta):
    j = target_index(meta, 10)
    ok = j >= 0
    same = np.array_equal(meta["y_now"].to_numpy(float)[j[ok]], meta["y_target"].to_numpy(float)[ok], equal_nan=True)
    # A few target samples (next to data gaps) are not rows of base.joblib; those rows are dropped at every horizon.
    return {"rows_with_target": int(ok.sum()), "rows": len(j), "missing_share": float(1 - ok.mean()),
            "matches_stored_target": bool(same and ok.mean() > 0.995)}


def fold_at(k, h, jt, keep_rows, quick):
    """Fold k with the horizon-h target swapped in, restricted to rows that have a target at every horizon."""
    f = V.load_fold(k)
    raw = joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")
    y_all = joblib.load(V.ART2 / "base.joblib")["meta"]["y_now"].to_numpy(float)
    st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
    for p in V.FOLD_PARTS:
        idx = raw["idx"][p]
        keep = keep_rows[idx]
        j = jt[idx]
        m = f[p]["meta"]
        m["y_target"] = np.where(keep, y_all[np.maximum(j, 0)], np.nan)
        m["regime_target"] = np.where(keep, raw["regime_now"][np.maximum(j, 0)], m["regime_target"])
        X = pd.concat([f[p]["X"], st[p]], axis=1)
        f[p] = {"X": X[keep].reset_index(drop=True), "meta": m[keep].reset_index(drop=True),
                "y": m["y_target"].to_numpy(float)[keep]}
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=float, nargs="+", default=HORIZONS)
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 is the frozen split (test set). The sweep runs on folds 1-5 only.")
    folds = [5] if args.quick else args.folds
    hs = [h if h != int(h) else int(h) for h in args.horizons]
    if max(hs) + TOL > 40:
        raise SystemExit("horizons beyond 38 min would need a longer embargo than the folds have (40 min)")
    tag = "stage8_quick" if args.quick else "stage8"
    root, out = V.ART2 / tag, V.stage_dir(tag)

    meta = joblib.load(V.ART2 / "base.joblib")["meta"]
    rule = check_rule(meta)
    print(f"target rule check (h = 10 vs stored target): {rule}", flush=True)
    if not rule["matches_stored_target"]:
        raise SystemExit("the horizon rule does not reproduce the stored 10-minute target; stopping")
    jt = {h: target_index(meta, h) for h in hs}
    y_all = meta["y_now"].to_numpy(float)
    keep_rows = np.logical_and.reduce([(jt[h] >= 0) & ~np.isnan(y_all[np.maximum(jt[h], 0)]) for h in hs])   # target observed
    lag = {h: float(np.median((meta["Datum"].to_numpy()[jt[h][keep_rows]] - meta["Datum"].to_numpy()[keep_rows])
                              / np.timedelta64(1, "m"))) for h in hs}
    print(f"rows with a target at every horizon: {int(keep_rows.sum())} of {len(keep_rows)}; median lag {lag}", flush=True)
    V.save_run_config(out, "s8_horizon.py", {"horizons": hs, "tolerance_min": TOL, "folds": folds, "cell": "__".join(map(str, CELL)),
                                             "rows_kept": int(keep_rows.sum()), "median_lag_min": lag, "rule_check": rule,
                                             "mix": "mixture floor/lgb, weight per regime x time cell chosen on cal", "quick": args.quick})

    S, J, M, R = [], {}, {}, []
    for h in hs:
        for k in folds:
            path = root / f"h{h}" / f"fold{k}.joblib"
            f = fold_at(k, h, jt[h], keep_rows, args.quick)
            ye, me, yc, mc = f["eval"]["y"], f["eval"]["meta"], f["cal"]["y"], f["cal"]["meta"]
            if args.force or not path.exists():
                t0 = time.time()
                D = {"X": {p: f[p]["X"] for p in V.FOLD_PARTS}, "y": {p: f[p]["y"] for p in V.FOLD_PARTS},
                     "sp": {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS},
                     "regime": {p: f[p]["meta"]["regime_now"].to_numpy() for p in V.FOLD_PARTS},
                     "ok": {p: V.scored_mask(f[p]["meta"]) for p in V.FOLD_PARTS},
                     "cols": {"all+state": [c for c in f["fit"]["X"].columns if c not in STATE] + STATE}}
                Q, info = run_cell(*CELL, D, 0, args.quick, V.SEED)
                Fc, Fe = hybrid(f, "cal"), hybrid(f, "eval")
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump({"h": h, "fold": k, "lgb_cal": Q["cal"].astype("float32"), "lgb_eval": Q["eval"].astype("float32"),
                             "floor_cal": Fc.astype("float32"), "floor_eval": Fe.astype("float32"), "info": info}, path, compress=3)
                print(f"h {h:>2} min fold {k}: fitted in {(time.time() - t0) / 60:.1f} min", flush=True)
            d = joblib.load(path)
            Lc, Le = V.clean_q(np.asarray(d["lgb_cal"], float)), V.clean_q(np.asarray(d["lgb_eval"], float))
            Fc, Fe = V.clean_q(np.asarray(d["floor_cal"], float)), V.clean_q(np.asarray(d["floor_eval"], float))
            okc = V.scored_mask(mc)
            gc, ge = state_cells(mc, True), state_cells(me, True)
            wt = choose_weights(mixture, Fc, Lc, yc, okc, gc, W_GRID)
            Xe = mixture(Fe, Le, np.array([wt.get(x, 0.0) for x in ge]))
            for name, Q in (("floor", Fe), ("lgb", Le), ("mix", Xe)):
                tb = V.score_table(ye, Q, me, name, k, "eval")
                tb.insert(0, "horizon_min", h)
                S.append(tb)
                J.setdefault((h, name), {})[k] = np.nan_to_num(V.row_scores(ye, V.clean_q(Q))["crps_grid"])
            for g, mask in V.groups(me, ye).items():
                if g in GROUPS:
                    M.setdefault((h, g), {})[k] = mask
            ok = V.scored_mask(me)
            R.append({"horizon_min": h, "fold": k, "eval_rows": int(ok.sum()),
                      "changing_share": float((me["regime_now"].to_numpy() != me["regime_target"].to_numpy())[ok].mean())})

    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "horizon_scores.csv", index=False)
    pd.DataFrame(R).to_csv(out / "horizon_rows.csv", index=False)
    rows = []
    for h in hs:
        jn = {n: np.concatenate([J[(h, n)][k] for k in folds]) for n in ("floor", "lgb", "mix")}
        for g in GROUPS:
            if (h, g) not in M:
                continue
            m = np.concatenate([M[(h, g)].get(k, np.zeros(len(J[(h, "floor")][k]), bool)) for k in folds])
            if m.sum() < 100:
                continue
            cf = jn["floor"][m].mean()
            for n in ("lgb", "mix"):
                a = V.boot_ci(jn[n] - jn["floor"], m)
                rows.append({"horizon_min": h, "group": g, "forecast": n, "n": int(m.sum()), "crps": jn[n][m].mean(),
                             "crps_floor": cf, "skill_vs_floor": 1 - jn[n][m].mean() / cf,
                             "minus_floor": a[0], "lo": a[1], "hi": a[2]})
    P = pd.DataFrame(rows)
    P.to_csv(out / "horizon_paired.csv", index=False)
    by = S[S.group == "all"].groupby(["horizon_min", "model"])[["crps_grid", "cov50", "cov80", "cov95", "width95", "winkler95"]].mean()
    by.to_csv(out / "horizon_summary.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("\nMean over folds, all scored rows:")
    print(by.to_string())
    print("\nShare of eval rows whose regime changes within the horizon:")
    print(pd.DataFrame(R).groupby("horizon_min")["changing_share"].mean().to_string())
    for g in ("all", "running", "changing", "unchanged"):
        t = P[P.group == g]
        if len(t):
            print(f"\nGroup {g}, folds joined (minus_floor < 0 = better than the floor):")
            print(t[["horizon_min", "forecast", "n", "crps", "crps_floor", "skill_vs_floor", "minus_floor", "lo", "hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
