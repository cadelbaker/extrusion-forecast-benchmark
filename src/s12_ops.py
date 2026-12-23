"""Stage 12: what the final forecasts are worth to an operator, and what drives them. Runs after stage 11.

Run:  .venv\\Scripts\\python.exe src\\s12_ops.py                 (test set, from stage-11 forecasts; no new forecast)
      .venv\\Scripts\\python.exe src\\s12_ops.py --dry-run 5     (fold-5 dry run of stage 11)
Writes outputs\\stage12\\alerts.csv, shap_by_regime.csv, shap_top.csv.

Part A, out-of-tolerance alerts (design fixed in advance, same as the class-paper alert_eval.py):
  tolerance band setpoint * (1 -/+ r), r = 0.10 primary, 0.05 and 0.20 sensitivity;
  P(out of band) from each finalist's 21 quantiles (piecewise-linear CDF, exponential tails; alert_eval.p_oos);
  rows: scored rows with regime_now != off. Threshold-free scores: Brier, AUPRC (block-bootstrap 95% CI),
  false alarms per operating hour at 80% recall. Fixed operating point: alert when P >= 0.5.
  Episodes: runs of consecutive out-of-band target rows. An episode is "warned" if an alert fired at a forecast
  time no later than its first out-of-band forecast row (i.e. at least one horizon ahead of the excursion);
  lead time = minutes from the first alert in the 60 min before the episode to the episode's first row, + horizon.
Part B, TreeSHAP by regime (LightGBM, the gated all+state design lgb_g1 if a finalist uses it, else lgb_g0):
  the 0.025, 0.5 and 0.975 quantile models are refitted on the fit block exactly as in stage 11 (same rows,
  settings, seed; LightGBM is deterministic here), and LightGBM's own TreeSHAP (pred_contrib) is computed on up
  to 3,000 test rows per regime_now. Reported: mean |SHAP| per input for the median (where the forecast sits)
  and for the 95% width (q0.975 minus q0.025 contributions; how wide it is). This explains the learned model,
  not the floor mixture around it.
"""
import argparse
import warnings

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from alert_eval import avg_precision, alarms_at_recall, p_oos
from s4_factorial import DEFAULT, STATE, state_features

warnings.filterwarnings("ignore", category=UserWarning)
RATIOS = [0.10, 0.05, 0.20]
THR = 0.5
STEP_SECONDS = 130        # logging interval
LOOKBACK_MIN = 60
SHAP_ROWS = 3000
SHAP_TAUS = (0.025, 0.5, 0.975)


def episodes(ev, seg):
    """Start and end row (inclusive) of each run of consecutive True inside one segment."""
    out, start = [], None
    for i in range(len(ev)):
        new_seg = i > 0 and seg[i] != seg[i - 1]
        if start is not None and (not ev[i] or new_seg):
            out.append((start, i - 1))
            start = None
        if ev[i] and start is None:
            start = i
    if start is not None:
        out.append((start, len(ev) - 1))
    return out


def part_a(D, out):
    y, me = D["y"], D["meta"]
    tmin = me["Datum"].to_numpy("datetime64[s]").astype(np.int64) / 60.0
    seg = me["segment"].to_numpy()
    sp = me["setpoint"].to_numpy(float)
    lag = float(np.median(me["lag_minutes"])) if "lag_minutes" in me else 10.0
    m = V.scored_mask(me) & (me["regime_now"].to_numpy() != "off") & (sp > 0)
    idx = np.flatnonzero(m)
    hours = len(idx) * STEP_SECONDS / 3600      # timestamps are cut to the minute, so their median step (2 min) is too short
    rng = np.random.default_rng(V.BOOT_SEED)
    rows = []
    for r in RATIOS:
        lsl, usl = sp * (1 - r), sp * (1 + r)
        ev = ((y < lsl) | (y > usl))[idx]
        E = episodes(ev, seg[idx])
        for name, Q in D["forecasts"].items():
            s = p_oos(V.clean_q(Q)[idx], V.TAUS, lsl[idx], usl[idx])
            bri = (s - ev) ** 2
            nb = int(np.ceil(len(idx) / V.BLOCK))
            boot = []
            for _ in range(500):
                pick = rng.integers(0, nb, nb)
                ii = np.concatenate([np.arange(b * V.BLOCK, min((b + 1) * V.BLOCK, len(idx))) for b in pick])
                boot.append(avg_precision(s[ii], ev[ii]))
            fp, prec, _ = alarms_at_recall(s, ev)
            al = s >= THR
            warned, leads = 0, []
            for a, b in E:
                t0 = tmin[idx[a]]
                win = np.flatnonzero(al[:a + 1] & (tmin[idx[:a + 1]] >= t0 - LOOKBACK_MIN) & (seg[idx[:a + 1]] == seg[idx[a]]))
                if len(win):
                    warned += 1
                    leads.append(t0 - tmin[idx[win[0]]] + lag)
            rows.append({"r": r, "forecast": name, "rows": len(idx), "event_rows": int(ev.sum()), "episodes": len(E),
                         "hours": round(hours, 1), "brier": bri.mean(), "auprc": avg_precision(s, ev),
                         "auprc_lo": np.percentile(boot, 2.5), "auprc_hi": np.percentile(boot, 97.5),
                         "fa_per_hour_at_recall80": fp / hours, "precision_at_recall80": prec,
                         "alert_rate_at_0.5": al.mean(), "recall_rows_at_0.5": float((al & ev).sum() / max(ev.sum(), 1)),
                         "false_alarms_per_hour_at_0.5": float((al & ~ev).sum() / hours),
                         "episodes_warned_at_0.5": warned / max(len(E), 1),
                         "median_lead_min_at_0.5": float(np.median(leads)) if leads else np.nan})
    A = pd.DataFrame(rows)
    A.to_csv(out / "alerts.csv", index=False)
    return A


def part_b(k, final, D, out, quick):
    import lightgbm as lgb
    cell_gate = 1 if any("lgb_g1" in n or "vinc" in n for n in D["forecasts"]) else 0
    f = V.load_fold(k, final=final)
    st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
    X = {p: pd.concat([f[p]["X"], st[p]], axis=1) for p in ("fit", "eval")}
    cols = list(f["fit"]["X"].columns) + STATE
    sp = {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in ("fit", "eval")}
    r = f["fit"]["y"] - sp["fit"]
    reg = {p: f[p]["meta"]["regime_now"].to_numpy() for p in ("fit", "eval")}
    groups = [("steady", True), ("not_steady", False)] if cell_gate else [("all", None)]
    rows = []
    rng = np.random.default_rng(V.SEED)
    for gname, flag in groups:
        mfit = np.ones(len(r), bool) if flag is None else ((reg["fit"] == "steady") == flag)
        fr = np.flatnonzero(mfit)
        if quick:
            fr = fr[np.linspace(0, len(fr) - 1, min(15000, len(fr))).astype(int)]
        tr_i, es_i = V.es_split(len(fr))
        tr, es = fr[tr_i], fr[es_i]
        A = X["fit"][cols].to_numpy(np.float32)
        ev_m = V.scored_mask(f["eval"]["meta"]) & (np.ones(len(reg["eval"]), bool) if flag is None else ((reg["eval"] == "steady") == flag))
        contrib = {}
        sel = []
        for rg in V.REGIMES:
            ii = np.flatnonzero(ev_m & (reg["eval"] == rg))
            if len(ii):
                sel.append(np.sort(rng.choice(ii, min(SHAP_ROWS, len(ii)), replace=False)))
        if not sel:
            continue
        sel = np.concatenate(sel)
        B = X["eval"][cols].to_numpy(np.float32)[sel]
        for t in SHAP_TAUS:
            mdl = lgb.LGBMRegressor(objective="quantile", alpha=float(V.TAUS[V.tau_index(t)]), n_estimators=60 if quick else 600,
                                    subsample=0.8, subsample_freq=1, random_state=V.SEED, n_jobs=-1, verbose=-1, **DEFAULT["lgb"])
            mdl.fit(A[tr], r[tr], eval_set=[(A[es], r[es])], callbacks=[lgb.early_stopping(50, verbose=False)])
            contrib[t] = mdl.predict(B, pred_contrib=True, num_iteration=mdl.best_iteration_)[:, :-1]
        width = contrib[0.975] - contrib[0.025]
        for rg in V.REGIMES:
            mm = reg["eval"][sel] == rg
            if mm.sum() == 0:
                continue
            for j, c in enumerate(cols):
                rows.append({"model_gate": gname, "regime_now": rg, "n": int(mm.sum()), "feature": c,
                             "mean_abs_shap_median": float(np.abs(contrib[0.5][mm, j]).mean()),
                             "mean_abs_shap_width95": float(np.abs(width[mm, j]).mean())})
    S = pd.DataFrame(rows)
    S.to_csv(out / "shap_by_regime.csv", index=False)
    agg = S.groupby(["regime_now", "feature"])[["mean_abs_shap_median", "mean_abs_shap_width95"]].mean().reset_index()
    top = pd.concat([agg.sort_values(c, ascending=False).groupby("regime_now").head(15).assign(ranked_by=c)
                     for c in ("mean_abs_shap_median", "mean_abs_shap_width95")], ignore_index=True)
    top.to_csv(out / "shap_top.csv", index=False)
    return S, cell_gate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=int, default=None, metavar="FOLD")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--alerts-only", action="store_true", help="recompute alerts.csv from the stored forecasts; no refit")
    args = ap.parse_args()
    dry = args.dry_run is not None
    k = args.dry_run if dry else V.FINAL_FOLD
    src = V.ART2 / ("stage11_dry" if dry else "stage11") / "final_forecasts.joblib"
    out = V.stage_dir("stage12_dry" if dry else "stage12")
    if not dry and not V.TEST_LOG.exists():
        raise SystemExit("stage 11 has not run (no test log); stage 12 uses its test forecasts")
    d = joblib.load(src)
    D = {"y": d["y"], "meta": d["meta"], "forecasts": d["finalists"]}
    A = part_a(D, out)
    if args.alerts_only:
        print(A[A.r == 0.10].round(3).to_string())
        return
    S, gate = part_b(k, not dry, D, out, args.quick)
    V.save_run_config(out, "s12_ops.py", {"fold": k, "dry_run": dry, "ratios": RATIOS, "threshold": THR,
                                          "lookback_min": LOOKBACK_MIN, "shap_rows_per_regime": SHAP_ROWS,
                                          "shap_model": f"lgb gate{gate} all+state default"})
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    print("Alerts, r = 0.10 (rows with the line not off):")
    print(A[A.r == 0.10][["forecast", "event_rows", "episodes", "brier", "auprc", "auprc_lo", "auprc_hi",
                           "fa_per_hour_at_recall80", "episodes_warned_at_0.5", "median_lead_min_at_0.5",
                           "false_alarms_per_hour_at_0.5"]].to_string(index=False))
    for col, what in (("mean_abs_shap_median", "median (where the forecast sits)"), ("mean_abs_shap_width95", "95% width")):
        print(f"\nTop 6 inputs by mean |SHAP| on the {what}, per regime (um):")
        for rg, t in S.groupby("regime_now"):
            t = t.groupby("feature")[col].mean().sort_values(ascending=False)
            print(f"  {rg}: " + "; ".join(f"{c} {v:.2f}" for c, v in t.head(6).items()))
    print("A median model that stops after one tree (all |SHAP| near 0) means the median is the setpoint in that regime.")


if __name__ == "__main__":
    main()
