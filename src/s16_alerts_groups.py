"""Stage 16 (B2, B3): stricter alerts, and results grouped by what is known at the forecast time.

Run:  .venv\\Scripts\\python.exe src\\s16_alerts_groups.py      Needs stages 1, 4, 5, 7, 11 and s15. Minutes; nothing is fitted.
POST HOC: reads the STORED stage-11 test forecasts of the six frozen finalists. No new forecast is scored on the test month;
the transition-table forecasts of s15 appear on folds 1-5 only.
Writes outputs\\stage16\\*.csv.

B2 rules (written before any result was seen)
  Tolerance: setpoint at the forecast time -/+ 10%.
  Quality rows, "strict": line running now; at the target time not off, not in the startup window, and the setpoint equal to the
    setpoint now (a planned recipe change is not a quality event). Dropped rows count neither as events nor as false alarms.
  Row sets in between, to show what each exclusion does:  original (as in stage 12) > no_stops > no_stops_starts > strict.
    steady_only = strict and target regime steady.
  onset = strict and the thickness is inside the band now, so an alert is news and not a reading already out of tolerance.
  Episodes (strict): runs of out-of-band target rows whose previous target row was a strict row inside the band (new onsets only).
  Warned: an alert issued before the excursion begins and no earlier than the forecast that targets its first row,
    so the lead cannot exceed the 10-12 min horizon.
  Equal false-alarm rates: for each forecast, the lowest threshold with at most 0.1, 0.25, 0.5 or 1 false-alarm rows per hour
    on the same rows. The threshold is set on the scored data, equally for all, so this compares ranking, not a deployable setting.
B3 groups
  Known at the forecast time: regime now; steady rows by minutes in regime; predicted-change-probability bin (folds only).
  Known only afterwards: changing rows split into physical changes (start, stop, setpoint change) and timer expirations
    (startup or recipe-change window running out).
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from alert_eval import avg_precision, p_oos
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change
from s12_ops import STEP_SECONDS
from s15_classifier_floor import center_rule, clf_regime

R, BUDGETS, NB = 0.10, (0.1, 0.25, 0.5, 1.0), 1000


def fold_forecasts(k):
    f = V.load_fold(k, need_X=False)
    mc, me, yc = f["cal"]["meta"], f["eval"]["meta"], f["cal"]["y"]
    d = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
    Pc, Pe = d["proba_cal"]["full"], d["proba"]["full"]
    gc, ge = p_bin(p_change(Pc, mc)), p_bin(p_change(Pe, me))
    Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
    q = joblib.load(V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib")
    rule = center_rule(f)
    B = {"qrf": (V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])),
         "table": (clf_regime(f["fit"], f["cal"], Pc, rule), clf_regime(f["fit"], f["eval"], Pe, rule))}
    Q = {"floor": Fe}
    for n, (Xc, Xe) in B.items():
        w = choose_weights(mixture, Fc, Xc, yc, V.scored_mask(mc), gc)
        Q[f"model|{n}"], Q[f"mix|{n}"] = Xe, V.clean_q(mixture(Fe, Xe, np.array([w.get(x, 0.0) for x in ge])))
    for n, s in (("ngb_g1", "ngb__gate1__top100__default"), ("lgb_g0", "lgb__gate0__all+state__default")):
        p = V.ART2 / "stage4" / f"fold{k}" / f"{s}.joblib"
        if p.exists():
            Q[f"model|{n}"] = V.clean_q(joblib.load(p)["eval_q"])
    return me.reset_index(drop=True), f["eval"]["y"], Q, ge


def target_setpoint(me):
    """Setpoint in force at the target time, from the row that is the target (same segment)."""
    t = me["Datum"].to_numpy("datetime64[s]").astype(np.int64) / 60.0
    seg, sp, out = me["segment"].to_numpy(), me["setpoint"].to_numpy(float), np.full(len(me), np.nan)
    for s in pd.unique(seg):
        i = np.flatnonzero(seg == s)
        j = np.searchsorted(t[i], t[i] + me["lag_minutes"].to_numpy(float)[i])
        ok = j < len(i)
        out[i[ok]] = sp[i[j[ok]]]
    return np.where(np.isnan(out), sp, out), t


def rows_and_events(me, y):
    sp = me["setpoint"].to_numpy(float)
    spt, t = target_setpoint(me)
    now, tgt, yn = me["regime_now"].to_numpy(), me["regime_target"].to_numpy(), me["y_now"].to_numpy(float)
    lo, hi = sp * (1 - R), sp * (1 + R)
    base = V.scored_mask(me) & (now != "off") & (sp > 0)
    S = {"original": base, "no_stops": base & (tgt != "off")}
    S["no_stops_starts"] = S["no_stops"] & (tgt != "startup")
    S["strict"] = S["no_stops_starts"] & (np.abs(spt - sp) < 1e-6)
    S["steady_only"] = S["strict"] & (tgt == "steady")
    S["onset"] = S["strict"] & (yn >= lo) & (yn <= hi)
    return S, (y < lo) | (y > hi), lo, hi, t, base


def onsets(strict, ev, seg):
    return [i for i in range(1, len(ev)) if strict[i] and ev[i] and strict[i - 1] and not ev[i - 1] and seg[i] == seg[i - 1]]


def threshold(s, ev, hours, fa):
    """Lowest threshold whose false-alarm rows per hour do not exceed fa (ties move together)."""
    n = np.sort(s[~ev])[::-1]
    k = int(np.floor(fa * hours))
    return np.inf if len(n) == 0 else (0.0 if k >= len(n) else np.nextafter(n[k], np.inf))


def alerts(parts, tag):
    """parts: list of (meta, y, {name: Q}) in time order."""
    P = []
    for me, y, Q in parts:
        S, ev, lo, hi, t, base = rows_and_events(me, y)
        pr = {n: p_oos(V.clean_q(q), V.TAUS, lo, hi) for n, q in Q.items()}
        P.append((S, ev, t, me["segment"].to_numpy(), me["lag_minutes"].to_numpy(float), base, pr))
    names = [n for n in P[0][-1] if all(n in p[-1] for p in P)]
    rows, eq, bt = [], [], []
    for sname in P[0][0]:
        ev = np.concatenate([p[1][p[0][sname]] for p in P])
        hours = len(ev) * STEP_SECONDS / 3600
        sc = {n: np.concatenate([p[-1][n][p[0][sname]] for p in P]) for n in names}
        for n in names:
            s, al = sc[n], sc[n] >= 0.5
            rows.append({"set": tag, "rows_used": sname, "forecast": n, "rows": len(ev), "event_rows": int(ev.sum()), "event_rate": ev.mean(),
                         "hours": hours, "brier": ((s - ev) ** 2).mean(), "auprc": avg_precision(s, ev), "recall_at_0.5": (al & ev).sum() / max(ev.sum(), 1),
                         "fa_per_hour_at_0.5": (al & ~ev).sum() / hours})
            for fa in BUDGETS:
                a = s >= threshold(s, ev, hours, fa)
                eq.append({"set": tag, "rows_used": sname, "forecast": n, "fa_budget": fa, "fa_actual": (a & ~ev).sum() / hours,
                           "recall_rows": (a & ev).sum() / max(ev.sum(), 1)})
        if sname in ("strict", "onset"):
            nb = int(np.ceil(len(ev) / V.BLOCK))
            rng = np.random.default_rng(V.BOOT_SEED)
            pick = [rng.integers(0, nb, nb) for _ in range(NB)]
            ref = [n for n in ("mix|qrf",) if n in names][0]
            D = {n: [] for n in names}
            for p in pick:
                ii = np.concatenate([np.arange(b * V.BLOCK, min((b + 1) * V.BLOCK, len(ev))) for b in p])
                a0 = avg_precision(sc[ref][ii], ev[ii])
                for n in names:
                    D[n].append(a0 - avg_precision(sc[n][ii], ev[ii]))
            for n in names:
                if n != ref:
                    bt.append({"set": tag, "rows_used": sname, "comparison": f"{ref} minus {n}", "auprc_diff": avg_precision(sc[ref], ev) - avg_precision(sc[n], ev),
                               "lo": np.percentile(D[n], 2.5), "hi": np.percentile(D[n], 97.5)})
    ep = []
    evs = np.concatenate([p[1][p[0]["strict"]] for p in P])
    hs = len(evs) * STEP_SECONDS / 3600
    for n in names:
        s = np.concatenate([p[-1][n][p[0]["strict"]] for p in P])
        for lab, thr in [("P>=0.5", 0.5)] + [(f"{fa}/h", threshold(s, evs, hs, fa)) for fa in BUDGETS]:
            tot, lead = 0, []
            for S, ev, t, seg, lag, base, pr in P:
                for a in onsets(S["strict"], ev, seg):
                    tot += 1
                    T = t[a] + lag[a]
                    j = a
                    while j < len(t) and seg[j] == seg[a] and t[j] < T:
                        if base[j] and pr[n][j] >= thr:
                            lead.append(T - t[j])
                            break
                        j += 1
            ep.append({"set": tag, "forecast": n, "alert_rule": lab, "fa_per_hour": ((s >= thr) & ~evs).sum() / hs, "new_episodes": tot,
                       "warned": len(lead), "warned_share": len(lead) / max(tot, 1), "median_lead_min": np.median(lead) if lead else np.nan})
    return rows, eq, bt, ep


def b3(parts, tag):
    D = []
    for me, y, Q, b in parts:
        now, tgt = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
        mins = me["mins_in_regime"].to_numpy(float)
        spt, _ = target_setpoint(me)
        phys = (tgt == "off") | (now == "off") | ((tgt == "recipe_change") & (now != "startup")) | (np.abs(spt - me["setpoint"].to_numpy(float)) > 1e-6)
        known = np.where(now == "steady", np.where(mins < 160, "steady, under 160 min", "steady, 160 min or more"), now)
        after = np.where(now == tgt, "unchanged", np.where(phys, "physical change", "timer expiration"))
        c = {"known": known, "after": after, "bin": b if b is not None else ""}
        for n, q in Q.items():
            r = V.row_scores(y, V.clean_q(q))
            c[n] = r["crps_grid"]
            c["cov|" + n] = (y >= V.clean_q(q)[:, 0]) & (y <= V.clean_q(q)[:, -1])
        d = pd.DataFrame(c)
        d["ok"] = V.scored_mask(me)
        D.append(d)
    names = [n for n in parts[0][2]]
    D = pd.concat(D, ignore_index=True)
    out = []
    for kind in ("known", "after") + (("bin",) if parts[0][3] is not None else ()):
        for g in sorted(D[kind].unique()):
            m = (D["ok"] & (D[kind] == g)).to_numpy()
            if not m.any():
                continue
            for n in names:
                e, lo, hi = V.boot_ci((D[n] - D["floor"]).to_numpy(), m)
                out.append({"set": tag, "grouping": kind, "group": g, "rows": int(m.sum()), "share": m.sum() / D["ok"].sum(), "forecast": n, "crps": D[n][m].mean(),
                            "minus_floor": e, "lo": lo, "hi": hi, "cov95": D["cov|" + n][m].mean()})
    return out


def main():
    out = V.stage_dir("stage16")
    F = [fold_forecasts(k) for k in range(1, V.n_folds())]
    T = joblib.load(V.ART2 / "stage11" / "final_forecasts.joblib")
    mt, yt, Qt = T["meta"].reset_index(drop=True), T["y"], {n: V.clean_q(q) for n, q in T["finalists"].items()}
    A, B = alerts([(m, y, Q) for m, y, Q, _ in F], "folds 1-5"), alerts([(mt, yt, Qt)], "test")
    for i, n in enumerate(("alerts_rows", "alerts_equal_fa", "alerts_auprc_diff", "alerts_episodes")):
        pd.DataFrame(A[i] + B[i]).to_csv(out / f"{n}.csv", index=False)
    pd.DataFrame(b3(F, "folds 1-5") + b3([(mt, yt, Qt, None)], "test")).to_csv(out / "groups.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
