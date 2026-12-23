"""Stage 1: build the evaluation folds and check the new harness against the frozen results.

Run:  .venv\\Scripts\\python.exe src\\s1_folds.py
Writes artifacts_v2\\base.joblib, artifacts_v2\\folds\\fold{k}.joblib and outputs\\stage1\\*.csv.
Reads the frozen artifacts only to compare; never writes to artifacts\\dt10.

Fold 0 = the frozen split (fit = train, cal = validation, eval = TEST).
Folds 1..5 = expanding-window rolling origin INSIDE the first 90% (train + validation):
  the development rows are cut at 40/50/60/70/80/90/100% of their row count;
  fold k: fit = rows before cut(30+10k)%, cal = the next 10%, eval = the 10% after that.
  A cut is moved to a segment start when one lies within 1.5% of the rows ("blocked by segment");
  otherwise the cut is in time and the 40-minute embargo separates the parts.
Per fold, strictly from that fold's fit rows: the startup / recipe-change windows (90th percentile
of the settle time), the regime labels built from them, the non-constant feature list and the medians.
"""
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from ingest import load_config, load_data
from preprocess import embargo_minutes, make_supervised
from regime_labels import label_regimes
from segments import add_segments

FRACS = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SNAP = 0.015


def events(df, cfg):
    y, rg = cfg["data"]["target"], cfg["regimes"]
    off = rg["off_threshold"]
    g = df.groupby("segment")
    prev_y = g[y].shift(1)
    startup = (prev_y <= off) & (df[y] > off)
    recipe = pd.Series(False, index=df.index)
    for col in rg["recipe_cols"]:
        recipe |= (g[col].diff().abs() > rg["recipe_tol"]) & (prev_y > off) & (df[y] > off)
    return startup, recipe


def settle_p90(part, ev, cfg):
    """Same rule as the frozen regimes.py: minutes until thickness holds within 10% of its plateau."""
    y, rg, step = cfg["data"]["target"], cfg["regimes"], cfg["data"]["sampling_minutes"]
    off = rg["off_threshold"]
    lo, hi = [int(m / step) for m in rg["plateau_window_minutes"]]
    hold = int(rg["hold_minutes"] / step)
    res = []
    for _, seg in part.groupby("segment"):
        ys = seg[y].to_numpy()
        for p in np.flatnonzero(ev.loc[seg.index].to_numpy()):
            w = ys[p + lo: p + hi + 1]
            if len(w) < hi - lo + 1 or np.isnan(w).any() or (w <= off).any():
                continue
            plateau = np.median(w)
            within = np.abs(ys[p: p + hi + 1] - plateau) <= rg["settle_tol"] * plateau
            ok = np.convolve(within.astype(int), np.ones(hold, dtype=int), mode="valid") == hold
            if ok.any():
                res.append(int(np.argmax(ok)) * step)
    return (float(np.percentile(res, 90)) if res else np.nan), len(res)


def labels_for(df, cfg, startup_min, recipe_min):
    """Regime label and minutes spent in the current regime, for every raw row (causal)."""
    c = copy.deepcopy(cfg)
    c["regimes"]["startup_minutes"], c["regimes"]["recipe_change_minutes"] = startup_min, recipe_min
    tc = cfg["data"]["time_col"]
    lab = label_regimes(df, c)
    new_run = (lab != lab.groupby(df["segment"]).shift(1))
    start = df[tc].where(new_run).groupby(df["segment"]).ffill()
    mins = (df[tc] - start).dt.total_seconds() / 60
    return lab, mins


def main():
    cfg = load_config("config.yaml")
    tc = cfg["data"]["time_col"]
    out = V.stage_dir("stage1")
    (V.ART2 / "folds").mkdir(parents=True, exist_ok=True)
    emb = pd.Timedelta(minutes=embargo_minutes(cfg))

    df = add_segments(load_data(cfg), cfg)
    sup, feats = make_supervised(df, cfg)
    t = sup[tc]
    n = len(sup)
    meta = sup[[tc, "segment", "y_now", "y_target", "lag_minutes"]].copy()
    joblib.dump({"X": sup[feats].astype("float32"), "meta": meta, "features_all": feats},
                V.ART2 / "base.joblib", compress=3)
    startup_ev, recipe_ev = events(df, cfg)
    raw_t = df[tc]
    t_target = t + pd.to_timedelta(sup["lag_minutes"], unit="m")

    # ---- boundaries
    sp = cfg["split"]
    b1, b2 = t.iloc[int(n * sp["train"])], t.iloc[int(n * (sp["train"] + sp["val"]))]
    dev = np.flatnonzero((t < b2 - emb).to_numpy())
    n_dev = len(dev)
    seg_start = np.flatnonzero((sup["segment"] != sup["segment"].shift(1)).to_numpy())
    cuts, snapped = [], []
    for f in FRACS[:-1]:
        i = int(n_dev * f)
        near = seg_start[np.abs(seg_start - i) <= SNAP * n_dev]
        if len(near):
            i = int(near[np.argmin(np.abs(near - i))])
        cuts.append(t.iloc[i])
        snapped.append(bool(len(near)))
    cuts.append(b2 - emb)                                   # end of the development rows
    bounds = {0: (b1, b2, None)}
    for k in range(1, 6):
        bounds[k] = (cuts[k - 1], cuts[k], cuts[k + 1])     # cal start, eval start, eval end

    rows, trans, checks = [], [], []
    for k, (c_start, e_start, e_end) in bounds.items():
        idx = {"fit": np.flatnonzero((t < c_start - emb).to_numpy()),
               "cal": np.flatnonzero(((t >= c_start) & (t < e_start - emb)).to_numpy()),
               "eval": np.flatnonzero(((t >= e_start) & ((t < e_end) if e_end is not None else True)).to_numpy())}
        last_fit = t.iloc[idx["fit"][-1]]
        part = df[(raw_t <= last_fit) & df["segment_ok"]]
        s90, n_s = settle_p90(part, startup_ev, cfg)
        r90, n_r = settle_p90(part, recipe_ev, cfg)
        s_min, r_min = int(round(s90)), int(round(r90))
        lab, mins = labels_for(df, cfg, s_min, r_min)
        lab_t = pd.Series(lab.to_numpy(), index=raw_t.to_numpy())
        mins_t = pd.Series(mins.to_numpy(), index=raw_t.to_numpy())
        rnow = lab_t.reindex(t.to_numpy()).to_numpy()
        rtar = lab_t.reindex(t_target.to_numpy()).to_numpy()
        mir = mins_t.reindex(t.to_numpy()).to_numpy(float)

        Xfit = sup[feats].iloc[idx["fit"]]
        keep = [c for c in feats if Xfit[c].nunique(dropna=True) > 1]
        med = Xfit[keep].median()
        if V.SETPOINT_COL not in keep:
            raise SystemExit(f"fold {k}: the setpoint column is constant in the fit rows")
        joblib.dump({"fold": k, "idx": idx, "regime_now": rnow, "regime_target": rtar,
                     "mins_in_regime": mir, "features": keep, "median": med,
                     "startup_minutes": s_min, "recipe_change_minutes": r_min,
                     "bounds": {"cal_start": c_start, "eval_start": e_start, "eval_end": e_end,
                                "embargo_minutes": emb.total_seconds() / 60}},
                    V.ART2 / "folds" / f"fold{k}.joblib", compress=3)

        for p, ii in idx.items():
            ok = ~np.isnan(sup["y_now"].to_numpy(float)[ii])
            r = {"fold": k, "part": p, "rows": len(ii), "scored_rows": int(ok.sum()),
                 "start": t.iloc[ii[0]], "end": t.iloc[ii[-1]],
                 "segments": int(sup["segment"].iloc[ii].nunique()),
                 "startup_minutes": s_min, "recipe_change_minutes": r_min,
                 "startup_p90_raw": round(s90, 2), "recipe_p90_raw": round(r90, 2),
                 "startup_events_used": n_s, "recipe_events_used": n_r, "features_kept": len(keep),
                 "start_cut_at_segment_boundary": (snapped[k - 1] if (k > 0 and p == "cal") else
                                                   snapped[k] if (k > 0 and p == "eval") else "")}
            for g in V.REGIMES:
                r[f"now_{g}"] = int((rnow[ii][ok] == g).sum())
            for g in V.REGIMES:
                r[f"target_{g}"] = int((rtar[ii][ok] == g).sum())
            r["changing_rows"] = int((rnow[ii][ok] != rtar[ii][ok]).sum())
            r["startup_events"] = int(((rnow[ii] == "startup") & (np.concatenate([[""], rnow[ii][:-1]]) != "startup")).sum())
            rows.append(r)
            if p != "fit":
                ct = pd.crosstab(pd.Series(rnow[ii][ok], name="now"), pd.Series(rtar[ii][ok], name="target"))
                for a in ct.index:
                    for b in ct.columns:
                        trans.append({"fold": k, "part": p, "now": a, "target": b, "rows": int(ct.loc[a, b])})
        if k > 0:      # leakage checks on the new folds
            gap1 = (t.iloc[idx["cal"][0]] - t_target.iloc[idx["fit"]].max()).total_seconds() / 60
            gap2 = (t.iloc[idx["eval"][0]] - t_target.iloc[idx["cal"]].max()).total_seconds() / 60
            checks.append({"check": f"fold {k}: last fit target precedes first cal row", "ok": gap1 > 0, "detail": f"{gap1:.0f} min"})
            checks.append({"check": f"fold {k}: last cal target precedes first eval row", "ok": gap2 > 0, "detail": f"{gap2:.0f} min"})
            checks.append({"check": f"fold {k}: eval ends before the test set starts", "ok": bool(t.iloc[idx["eval"][-1]] < b2), "detail": str(t.iloc[idx["eval"][-1]])})
        print(f"fold {k}: fit {len(idx['fit'])}, cal {len(idx['cal'])}, eval {len(idx['eval'])} rows; "
              f"windows startup {s_min} (p90 {s90:.1f}), recipe {r_min} (p90 {r90:.1f}); {len(keep)} features", flush=True)

    (V.ART2 / "folds" / "index.json").write_text(json.dumps({"n_folds": 6, "final_fold": 0}))
    pd.DataFrame(rows).to_csv(out / "folds.csv", index=False)
    pd.DataFrame(trans).to_csv(out / "fold_transitions.csv", index=False)

    # ---- harness checks against the frozen artifacts (compare only)
    def add(name, ok, detail=""):
        checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})

    f0 = V.load_fold(0, final=True)          # comparison of stored arrays only; no model is scored here
    art = Path(cfg["artifacts"]["dir"]) / "dt10"
    for p, name in (("fit", "train"), ("cal", "val"), ("eval", "test")):
        fp = art / "splits" / f"{name}.joblib"
        if not fp.exists():
            add(f"fold 0 {p} equals frozen {name} split", False, "frozen split file not found")
            continue
        old = joblib.load(fp)
        new = f0[p]
        same_rows = len(old["y"]) == len(new["y"])
        add(f"fold 0 {p}: same rows as frozen {name}", same_rows, f"{len(new['y'])} vs {len(old['y'])}")
        if same_rows:
            add(f"fold 0 {p}: targets identical", np.array_equal(old["y"].to_numpy(float), new["y"], equal_nan=True))
            add(f"fold 0 {p}: regime_now identical", (old["meta"]["regime_now"].to_numpy() == new["meta"]["regime_now"].to_numpy()).all())
            add(f"fold 0 {p}: regime_target identical", (old["meta"]["regime_target"].to_numpy() == new["meta"]["regime_target"].to_numpy()).all())
            add(f"fold 0 {p}: feature matrix identical", list(old["X"].columns) == list(new["X"].columns)
                and np.array_equal(old["X"].to_numpy(), new["X"].to_numpy(), equal_nan=True), f"{new['X'].shape[1]} features")

    tq = art / "preds" / "test_q.joblib"
    if tq.exists():
        d = joblib.load(tq)
        y, m = f0["eval"]["y"], f0["eval"]["meta"]
        want = {"NGBoost (frozen, 5 seeds)": (2.915, 66.84, 0.964), "LightGBM quantile": (2.794, 53.39, 0.975),
                "Persistence + empirical quantiles": (3.495, 68.79, 0.958)}
        tabs, rel, pit = [], [], []
        for name, Q in d["models"].items():
            tb = V.score_table(y, Q, m, name, 0, "eval")
            tabs.append(tb)
            rel.append(V.reliability_table(y, Q, m, name, 0, "eval"))
            pit.append(V.pit_table(y, Q, m, name, 0, "eval"))
            a = tb[tb.group == "all"].iloc[0]
            w = want[name]
            add(f"new harness reproduces frozen test scores: {name}",
                abs(a.crps_grid - w[0]) < 6e-4 and abs(a.winkler95 - w[1]) < 6e-3 and abs(a.cov95 - w[2]) < 6e-4,
                f"CRPS {a.crps_grid:.3f}, Winkler {a.winkler95:.2f}, cov95 {a.cov95:.3f}")
        pd.concat(tabs).to_csv(out / "frozen_test_rescored.csv", index=False)
        pd.concat(rel).to_csv(out / "frozen_test_reliability.csv", index=False)
        pd.concat(pit).to_csv(out / "frozen_test_pit.csv", index=False)
        pt = V.paired_table(y, d["models"]["NGBoost (frozen, 5 seeds)"], d["models"]["LightGBM quantile"], m,
                            "NGBoost (frozen)", "LightGBM (frozen)", 0, "eval")
        pt.to_csv(out / "frozen_test_paired_ngb_minus_lgb.csv", index=False)
        a = pt[pt.group == "all"].iloc[0]
        sa = V.row_scores(y, V.clean_q(d["models"]["NGBoost (frozen, 5 seeds)"]))["crps_grid"]
        sb = V.row_scores(y, V.clean_q(d["models"]["LightGBM quantile"]))["crps_grid"]
        old_ci = V.boot_ci(sa - sb, V.scored_mask(m), n_boot=2000, seed=0)
        add("paired NGBoost - LightGBM CRPS, harness settings (1,000 draws, seed 42)", True,
            f"{a['diff']:+.3f} ({a.ci_lo:+.3f} to {a.ci_hi:+.3f}), DM p = {a.dm_p:.3f}")
        add("paired NGBoost - LightGBM CRPS, frozen settings (2,000 draws, seed 0); reported +0.121 (+0.028 to +0.211)",
            abs(old_ci[0] - 0.121) < 1e-3, f"{old_ci[0]:+.3f} ({old_ci[1]:+.3f} to {old_ci[2]:+.3f})")
    else:
        add("frozen test predictions found", False, "artifacts\\dt10\\preds\\test_q.joblib missing; rescoring skipped")

    ck = pd.DataFrame(checks)
    ck.to_csv(out / "checks.csv", index=False)
    V.save_run_config(out, "s1_folds.py", {"fracs": FRACS, "snap": SNAP, "embargo_minutes": emb.total_seconds() / 60})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    print("\n" + ck.to_string(index=False))
    bad = int((~ck["ok"]).sum())
    print("\nALL CHECKS PASSED" if bad == 0 else f"\n{bad} CHECK(S) FAILED")


if __name__ == "__main__":
    main()
