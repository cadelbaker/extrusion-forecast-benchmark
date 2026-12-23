"""Stage 15 (B1): does the mixture's gain come from the thickness model or from the change classifier?

Run:  python src\\s15_classifier_floor.py      Needs stages 1, 5, 7. No fitting of thickness models; a few minutes.
POST HOC: designed after the stage-11 test run. Folds 1-5 only; the test set is not read.
Writes outputs\\stage15\\*.csv.

Forecasts that use the stage-5 change classifier but NO learned thickness model (declared before any was scored):
  clf_bins        the hybrid floor's center, with error quantiles looked up by regime now x predicted-change-probability
                  bin. Errors come from the cal block, because the classifier has seen the fit block.
  clf_regime      for each possible regime at the target time, the empirical distribution of thickness for that
                  move (fit block), pooled with the classifier's four class probabilities as weights.
  mix|clf_bins    floor mixture with clf_bins in place of the QRF (cal predictions cross-fitted in two halves)
  mix|clf_regime  floor mixture with clf_regime in place of the QRF: same recipe as the primary
And one that asks what the QRF adds on top:
  clf_regime+qrf  the same mixture recipe with clf_regime as the base and the QRF as the model
References: floor, model|qrf, mix|qrf (the primary).
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import ResidualTable, cells
from s4b_switch import hybrid
from s5b_blend import MASS, MIN_N, W_GRID, choose_weights, mixture, p_bin
from s9_ensemble import p_change

GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]
MIN_MOVE = 50


def center_rule(f):
    """Center (setpoint or thickness now) per state cell, chosen on the cal block exactly as in the floor for eval."""
    from s2_floors import floors
    cal = f["cal"]
    P = floors(f["fit"], cal)
    c = cells(cal["meta"], True)
    a = V.row_scores(cal["y"], V.clean_q(P["persist|regime+time"]))["crps_grid"]
    b = V.row_scores(cal["y"], V.clean_q(P["setpoint|regime+time"]))["crps_grid"]
    ok = V.scored_mask(cal["meta"])
    return {s: bool((ok & (c == s)).sum() >= 50 and b[ok & (c == s)].mean() < a[ok & (c == s)].mean()) for s in pd.unique(c[ok])}


def center(meta, rule):
    pick = np.array([rule.get(s, False) for s in cells(meta, True)])
    return np.where(pick, meta["setpoint"].to_numpy(float), meta["y_now"].to_numpy(float))


def clf_bins(res, reg, b, ok, cen_new, reg_new, b_new, Q_floor):
    Q = Q_floor.copy()
    key, key_new = np.array([f"{x}|{y}" for x, y in zip(reg, b)]), np.array([f"{x}|{y}" for x, y in zip(reg_new, b_new)])
    for use, new in ((b, b_new), (key, key_new)):            # probability bin first, then regime x bin where it has enough rows
        for g in pd.unique(new):
            m = ok & (use == g)
            if m.sum() >= MIN_N:
                r = new == g
                Q[r] = cen_new[r][:, None] + np.quantile(res[m], V.TAUS)
    return V.clean_q(Q)


def pool(Qs, W):
    """Quantiles of a weighted mixture of several 21-quantile forecasts, row by row."""
    vals = np.concatenate(Qs, axis=1)
    mass = np.concatenate([w[:, None] * MASS[None, :] for w in W], axis=1)
    o = np.argsort(vals, axis=1, kind="stable")
    c = np.cumsum(np.take_along_axis(mass, o, axis=1), axis=1)
    c /= c[:, -1:]
    i = (c[:, :, None] >= V.TAUS[None, None, :] - 1e-12).argmax(axis=1)
    return np.take_along_axis(np.take_along_axis(vals, o, axis=1), i, axis=1)


def clf_regime(fit, part, P, rule):
    mf, yf, mp = fit["meta"], fit["y"], part["meta"]
    ok = V.scored_mask(mf) & ~np.isnan(yf)
    rn, rt = mf["regime_now"].to_numpy(), mf["regime_target"].to_numpy()
    rp = mp["regime_now"].to_numpy()
    n = len(mp)
    stay = ok & (rn == rt)
    cf = center(mf, rule)
    t = ResidualTable().fit((yf - cf)[stay], cells(mf, True)[stay], rn[stay])
    Q_stay = t.predict(center(mp, rule), cells(mp, True), rp)
    Qs, W = [], []
    for j, b in enumerate(V.REGIMES):
        Qb = np.zeros((n, len(V.TAUS)))
        for a in V.REGIMES:
            r = rp == a
            if not r.any():
                continue
            if a == b:
                Qb[r] = Q_stay[r]
                continue
            if b == "off":
                continue                                      # off means a thickness of zero
            m = ok & (rn == a) & (rt == b)
            if m.sum() < MIN_MOVE:
                m = ok & (rn != b) & (rt == b)
            best = min(("setpoint", "y_now"), key=lambda c: V.crps_quantiles(yf[m], np.sort(mf[c].to_numpy(float)[m][:, None]
                       + np.quantile((yf - mf[c].to_numpy(float))[m], V.TAUS), axis=1), V.TAUS).mean())
            Qb[r] = mp[best].to_numpy(float)[r][:, None] + np.quantile((yf - mf[best].to_numpy(float))[m], V.TAUS)
        Qs.append(np.maximum(Qb, 0))
        W.append(np.maximum(np.asarray(P, float)[:, j], 1e-9))
    return V.clean_q(np.nan_to_num(pool(Qs, W)))


def main():
    out = V.stage_dir("stage15")
    S, J, M, WT = [], {}, {}, []
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        okc = V.scored_mask(mc)
        d5 = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")
        Pc, Pe = d5["proba_cal"]["full"], d5["proba"]["full"]
        gc, ge = p_bin(p_change(Pc, mc)), p_bin(p_change(Pe, me))
        Fc, Fe = V.clean_q(hybrid(f, "cal")), V.clean_q(hybrid(f, "eval"))
        q = joblib.load(V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib")
        Mc, Me = V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])
        rule = center_rule(f)
        cc, ce = center(mc, rule), center(me, rule)
        rc, re_ = mc["regime_now"].to_numpy().astype(object), me["regime_now"].to_numpy().astype(object)
        res = yc - cc
        Be = clf_bins(res, rc, gc, okc, ce, re_, ge, Fe)
        half = np.arange(len(yc)) < len(yc) // 2
        Bc = Fc.copy()
        for h in (half, ~half):
            Bc[h] = clf_bins(res, rc, gc, okc & ~h, cc[h], rc[h], gc[h], Fc[h])
        Rc, Re = clf_regime(f["fit"], f["cal"], Pc, rule), clf_regime(f["fit"], f["eval"], Pe, rule)

        def mix(name, Ac, Ae, Xc, Xe):
            w = choose_weights(mixture, Ac, Xc, yc, okc, gc, W_GRID)
            WT.append({"fold": k, "forecast": name, **w})
            return V.clean_q(mixture(Ae, Xe, np.array([w.get(x, 0.0) for x in ge])))
        Q = {"floor": Fe, "model|qrf": Me, "mix|qrf": mix("mix|qrf", Fc, Fe, Mc, Me), "clf_bins": Be, "clf_regime": Re,
             "mix|clf_bins": mix("mix|clf_bins", Fc, Fe, Bc, Be), "mix|clf_regime": mix("mix|clf_regime", Fc, Fe, Rc, Re),
             "clf_regime+qrf": mix("clf_regime+qrf", Rc, Re, Mc, Me)}
        for g, m in V.groups(me, ye).items():
            if g in GROUPS:
                M.setdefault(g, []).append(m)
        for n, v in Q.items():
            S.append(V.score_table(ye, v, me, n, k, "eval"))
            J.setdefault(n, []).append(np.nan_to_num(V.row_scores(ye, v)["crps_grid"]))
        print(k, {n: round(float(J[n][-1][V.scored_mask(me)].mean()), 3) for n in Q}, flush=True)
    S = pd.concat(S, ignore_index=True)
    S.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(WT).to_csv(out / "mixture_weights.csv", index=False)
    a = S[S.group == "all"].pivot(index="model", columns="fold", values="crps_grid")
    a.columns = [f"fold{c}" for c in a.columns]
    a.insert(0, "mean_crps", a.mean(axis=1))
    a["folds_better_than_floor"] = (a.filter(like="fold").lt(a.loc["floor"].filter(like="fold"))).sum(axis=1)
    a.sort_values("mean_crps").to_csv(out / "by_fold.csv")
    J, M = {n: np.concatenate(v) for n, v in J.items()}, {g: np.concatenate(v) for g, v in M.items()}
    rows = []
    for n in J:
        for ref in ("floor", "mix|qrf", "mix|clf_regime", "clf_regime"):
            for g, m in M.items():
                if n != ref:
                    d, lo, hi = V.boot_ci(J[n] - J[ref], m)
                    rows.append({"forecast": n, "minus": ref, "group": g, "n": int(m.sum()), "crps": J[n][m].mean(),
                                 "crps_ref": J[ref][m].mean(), "diff": d, "lo": lo, "hi": hi})
    R = pd.DataFrame(rows)
    R.to_csv(out / "paired.csv", index=False)
    V.save_run_config(out, "s15_classifier_floor.py", {"post_hoc": True, "min_rows_bin": MIN_N, "min_rows_move": MIN_MOVE})
    pd.set_option("display.width", 220)
    print(a.sort_values("mean_crps").round(3).to_string())
    print(R[R.group.isin(["all", "changing", "unchanged"])].round(3).to_string())
    c = S[S.group.isin(["all", "changing"])].groupby(["group", "model"])[["cov50", "cov95", "width95"]].mean().round(3)
    print(c.to_string())


if __name__ == "__main__":
    main()
