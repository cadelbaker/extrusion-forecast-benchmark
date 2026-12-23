"""Stage 3: conformal and recalibration recipes applied to predictions that already exist.

Run:  .venv\\Scripts\\python.exe src\\s3_conformal.py
Needs: stage 1 and src\\s2_floors.py in the same folder. Writes outputs\\stage3\\*.csv.
Does not read the test set and does not refit any model.

Part A (frozen models, validation only): the validation rows are split in time order; the first half
  calibrates and the second half is scored. Caveat: the frozen NGBoost and LightGBM used validation
  rows for early stopping, so their validation residuals are somewhat optimistic.
Part B (clean, rolling origin): the same recipes on two model-free floors, calibrated on each fold's
  cal block and scored on its eval block (folds 1-5).

Recipes (all use only what is known at forecast time):
  none                 the base quantiles
  cqr                  split CQR on each symmetric quantile pair (0.025/0.975 ... 0.45/0.55)
  cqr|regime           the same, separate correction per regime_now (Mondrian)
  shift                each quantile moved by the tau-quantile of (y - q_tau) on the calibration rows
  shift|regime         the same per regime_now
  shift|regime+time    the same per regime_now x minutes in that regime
  scale|regime         spread around the median multiplied by one factor per regime_now (min. CRPS)
  scale+shift|regime   scale|regime, then shift|regime
  aci(g)               adaptive conformal (Gibbs and Candes) on each pair, step g, started from the
                       calibration scores; a row's outcome is used only 6 rows later (the target is
                       observed 10 to 12 minutes after the forecast)
"""
from bisect import insort
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells, floors

MIN_GROUP = 100
DELAY = 6
GAMMAS = (0.005, 0.02)
SCALES = np.geomspace(0.05, 4.0, 45)
MID = V.tau_index(0.5)
PAIRS = [(j, len(V.TAUS) - 1 - j) for j in range(MID)]
KEY_GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def conf_q(e, level):
    """Finite-sample conformal quantile: the ceil((n+1)*level)-th smallest score."""
    e = np.sort(e)
    k = min(int(np.ceil((len(e) + 1) * level)), len(e))
    return e[k - 1]


def by_group(fn, g_cal, g_ev, n_ev):
    """Apply fn(mask_cal) -> value per group of g_ev, global value for small or unseen groups."""
    glob = fn(np.ones(len(g_cal), bool))
    if g_cal is None:
        return np.full(n_ev, glob)
    table = {g: fn(g_cal == g) for g in pd.unique(g_cal) if (g_cal == g).sum() >= MIN_GROUP}
    return np.array([table.get(g, glob) for g in g_ev])


def cqr(Qc, yc, Qe, gc=None, ge=None):
    out = Qe.copy()
    for lo, hi in PAIRS:
        E = np.maximum(Qc[:, lo] - yc, yc - Qc[:, hi])
        level = V.TAUS[hi] - V.TAUS[lo]
        corr = by_group(lambda m: conf_q(E[m], level), gc if gc is not None else np.zeros(len(yc), int),
                        ge if ge is not None else np.zeros(len(Qe), int), len(Qe))
        out[:, lo], out[:, hi] = Qe[:, lo] - corr, Qe[:, hi] + corr
    return out


def shift(Qc, yc, Qe, gc=None, ge=None):
    out = Qe.copy()
    for j, tau in enumerate(V.TAUS):
        r = yc - Qc[:, j]
        d = by_group(lambda m: np.quantile(r[m], tau), gc if gc is not None else np.zeros(len(yc), int),
                     ge if ge is not None else np.zeros(len(Qe), int), len(Qe))
        out[:, j] = Qe[:, j] + d
    return out


def rescale(Q, s):
    m = Q[:, [MID]]
    return m + s[:, None] * (Q - m)


def scale(Qc, yc, Qe, gc, ge):
    def best(m):
        sc = [V.crps_quantiles(yc[m], V.clean_q(rescale(Qc[m], np.full(int(m.sum()), s))), V.TAUS).mean()
              for s in SCALES]
        return float(SCALES[int(np.argmin(sc))])
    s_e = by_group(best, gc, ge, len(Qe))
    s_c = by_group(best, gc, gc, len(Qc))
    return rescale(Qe, s_e), rescale(Qc, s_c)


def aci(Qc, yc, Qe, ye, valid, gamma):
    """Online adaptive conformal on each symmetric pair, with delayed feedback.
    Rows that are not scored (valid = False) never update the state."""
    out = Qe.copy()
    n = len(Qe)
    for lo, hi in PAIRS:
        alpha = 1.0 - (V.TAUS[hi] - V.TAUS[lo])
        pool = sorted(np.maximum(Qc[:, lo] - yc, yc - Qc[:, hi]).tolist())
        a_t = alpha
        E = np.maximum(Qe[:, lo] - ye, ye - Qe[:, hi])
        corr = np.empty(n)
        for t in range(n):
            if t >= DELAY:                       # outcome of row t-DELAY is known now
                u = t - DELAY
                if valid[u]:
                    err = 1.0 if E[u] > corr[u] else 0.0
                    a_t += gamma * (alpha - err)
                    insort(pool, float(E[u]))
            lvl = min(max(1.0 - a_t, 0.0), 1.0)
            k = min(int(np.ceil((len(pool) + 1) * lvl)), len(pool))
            corr[t] = pool[max(k, 1) - 1]
        out[:, lo], out[:, hi] = Qe[:, lo] - corr, Qe[:, hi] + corr
    return out


def recipes(Qc, yc, mc, Qe, ye, me):
    """All recipes for one base model. Calibration uses scored calibration rows only."""
    okc = V.scored_mask(mc)
    Qc, yc, mc = V.clean_q(Qc)[okc], yc[okc], mc[okc].reset_index(drop=True)
    Qe = V.clean_q(Qe)
    rc, re_ = mc["regime_now"].to_numpy().astype(object), me["regime_now"].to_numpy().astype(object)
    tc_, te_ = cells(mc, True), cells(me, True)
    out = {"none": Qe, "cqr": cqr(Qc, yc, Qe), "cqr|regime": cqr(Qc, yc, Qe, rc, re_),
           "shift": shift(Qc, yc, Qe), "shift|regime": shift(Qc, yc, Qe, rc, re_),
           "shift|regime+time": shift(Qc, yc, Qe, tc_, te_)}
    Se, Sc = scale(Qc, yc, Qe, rc, re_)
    out["scale|regime"] = Se
    out["scale+shift|regime"] = shift(V.clean_q(Sc), yc, V.clean_q(Se), rc, re_)
    valid = V.scored_mask(me) & ~np.isnan(Qe).any(axis=1)
    for g in GAMMAS:
        out[f"aci({g:g})"] = aci(Qc, yc, Qe, ye, valid, g)
    return out


def run(base, tag, fold, Qc, yc, mc, Qe, ye, me, S, P, T):
    R = recipes(Qc, yc, mc, Qe, ye, me)
    for name, Q in R.items():
        t = V.score_table(ye, Q, me, name, fold, tag)
        t.insert(0, "base", base)
        S.append(t)
        if name != "none":
            p = V.paired_table(ye, Q, R["none"], me, name, "none", fold, tag, group_names=KEY_GROUPS)
            p.insert(0, "base", base)
            P.append(p)
            for lv in (95,):
                pw = V.paired_table(ye, Q, R["none"], me, name, "none", fold, tag, metric=f"winkler{lv}",
                                    group_names=["all", "running"])
                pw.insert(0, "base", base)
                P.append(pw)
    a = pd.concat(S[-len(R):])
    a = a[a.group == "all"].set_index("model")
    print(f"{base[:26]:26s} fold {fold}: " + "; ".join(f"{m} {c:.3f}/{v:.3f}" for m, c, v in
                                                       zip(a.index, a.crps_grid, a.cov95)), flush=True)


def main():
    out = V.stage_dir("stage3")
    S, P, T = [], [], None

    # ---- Part A: frozen models, validation halves
    f0 = V.load_fold(0, parts=("fit", "cal"), need_X=False)
    va = f0["cal"]
    ok = np.flatnonzero(V.scored_mask(va["meta"]))
    half = ok[len(ok) // 2]
    A, B = np.arange(0, half), np.arange(half, len(va["y"]))
    gap = 20                                               # rows dropped between the halves (about 43 min)
    A = A[:-gap]
    pdir = Path("artifacts") / "dt10" / "preds"
    bases = {}
    for name, fn in (("NGBoost (frozen)", "ngb_final_val.joblib"), ("LightGBM (frozen)", "baselines_prob_val.joblib")):
        if (pdir / fn).exists():
            bases[name] = np.asarray(joblib.load(pdir / fn)["val_q"], float)
        else:
            print(f"skipped {name}: {pdir / fn} not found")
    Fl = floors(f0["fit"], va)
    bases["floor persist|regime+time"] = Fl["persist|regime+time"]
    print("Part A: validation, first half calibrates, second half scored (CRPS / 95% coverage)")
    mA, mB = va["meta"].iloc[A].reset_index(drop=True), va["meta"].iloc[B].reset_index(drop=True)
    for name, Q in bases.items():
        run(name, "val second half", 0, Q[A], va["y"][A], mA, Q[B], va["y"][B], mB, S, P, T)

    # ---- Part B: floors on the rolling folds (clean calibration blocks)
    print("\nPart B: rolling origin, cal block calibrates, eval block scored (CRPS / 95% coverage)")
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        Fc, Fe = floors(f["fit"], f["cal"]), floors(f["fit"], f["eval"])
        for name in ("persist|regime", "persist|regime+time"):
            run(f"floor {name}", "eval", k, Fc[name], f["cal"]["y"], f["cal"]["meta"],
                Fe[name], f["eval"]["y"], f["eval"]["meta"], S, P, T)

    S = pd.concat(S, ignore_index=True)
    P = pd.concat(P, ignore_index=True)
    P["dm_p_holm"] = V.holm(P["dm_p"].to_numpy())
    S.to_csv(out / "scores.csv", index=False)
    P.to_csv(out / "paired_vs_base.csv", index=False)

    keep = S[S.group.isin(KEY_GROUPS)]
    summ = (keep.groupby(["base", "part", "model", "group"])
            .agg(folds=("fold", "nunique"), n=("n", "sum"), crps=("crps_grid", "mean"), cov50=("cov50", "mean"),
                 cov80=("cov80", "mean"), cov90=("cov90", "mean"), cov95=("cov95", "mean"), cov95_min=("cov95", "min"),
                 width95=("width95", "mean"), winkler95=("winkler95", "mean")).reset_index())
    Pc = P[P.metric == "crps_grid"].assign(win=lambda d: d.ci_hi < 0, loss=lambda d: d.ci_lo > 0)
    wl = (Pc.groupby(["base", "part", "a", "group"]).agg(folds_better=("win", "sum"), folds_worse=("loss", "sum"))
          .reset_index().rename(columns={"a": "model"}))
    summ = summ.merge(wl, on=["base", "part", "model", "group"], how="left")
    summ.to_csv(out / "summary.csv", index=False)
    tr = S[S.group.str.startswith("trans:")][["base", "part", "model", "fold", "group", "n", "cov95", "width95", "crps_grid"]]
    tr.to_csv(out / "transitions.csv", index=False)
    V.save_run_config(out, "s3_conformal.py", {"min_group": MIN_GROUP, "delay_rows": DELAY, "gammas": GAMMAS,
                                               "val_half_gap_rows": gap, "scales": [float(SCALES[0]), float(SCALES[-1]), len(SCALES)]})

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for base, part in summ[["base", "part"]].drop_duplicates().itertuples(index=False):
        d = summ[(summ.base == base) & (summ.part == part)]
        w = d.pivot(index="model", columns="group", values="cov95")
        a = d[d.group == "all"].set_index("model")
        t = pd.DataFrame({"crps": a.crps, "winkler95": a.winkler95, "width95": a.width95, "cov50": a.cov50, "cov80": a.cov80,
                          "cov95": a.cov95, "cov95 changing": w["changing"], "cov95 unchanged": w["unchanged"],
                          "cov95 steady": w["now:steady"], "cov95 recipe": w["now:recipe_change"],
                          "cov95 startup": w["now:startup"], "cov95 off": w["now:off"],
                          "crps running": d[d.group == "running"].set_index("model").crps,
                          "folds better/worse": a.folds_better.fillna(0).astype(int).astype(str) + "/" + a.folds_worse.fillna(0).astype(int).astype(str)})
        print(f"\n{base}  ({d.part.iloc[0]}, mean over {int(a.folds.max())} fold(s))")
        print(t.sort_values("crps").to_string())


if __name__ == "__main__":
    main()
