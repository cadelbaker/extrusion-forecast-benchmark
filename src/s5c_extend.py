"""Stage 5c: two follow-ups on the floor + model mixture of src\\s5b_blend.py.

Run:  .venv\\Scripts\\python.exe src\\s5c_extend.py
Needs the same inputs as s5b_blend.py. No fitting; a few minutes. No test data.
Writes outputs\\stage5\\recal_*.csv and outputs\\stage5\\announce_*.csv.

Part A - recalibration of the mixture (clean split of the cal block, in time order):
  first half of cal  -> choose the mixture weights
  second half of cal -> fit the recalibration (the mixture there is out of sample)
  eval               -> scored only
  Forecasts: mixture with weights from all of cal (the s5b version, for reference), mixture with weights
  from the first half, and that mixture followed by shift|regime, shift|regime+time or cqr|regime
  (the stage-3 recipes).

Part B - ORACLE scenario "the operator announces changes" (an upper bound, not a deployable forecast):
  The data hold no schedule. The scenario reads the future regime label, which a real system would get
  from the operator, and assumes EVERY stop and EVERY recipe change is announced; unplanned stops cannot
  be told apart from planned ones in the data, so the stop result overstates what announcements can give.
  stops announced            rows whose target is off (line running or settling now): forecast = 0 um
  recipe announced           rows whose target is in recipe change (not yet now): setpoint now + residual
                             quantiles of earlier announced rows in the fit block
  recipe + new setpoint      the same, centered on the setpoint at the target time (operator knows the recipe)
  both                       stops announced and recipe + new setpoint
  All other rows keep the mixture forecast (weights by change-probability bin, all of cal).
"""
import argparse

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s2_floors import cells as state_cells
from s3_conformal import cqr, shift
from s4b_switch import hybrid
from s5b_blend import DEFAULT_MODELS, choose_weights, mixture, p_bin

GAP = 20
GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]


def p_change(P, meta):
    stay = np.column_stack([(meta["regime_now"].to_numpy() == c) for c in V.REGIMES])
    return 1.0 - (np.asarray(P, float) * stay).sum(axis=1)


def setpoint_at_target(k):
    """Setpoint at the target time for every supervised row (falls back to the setpoint now)."""
    base = joblib.load(V.ART2 / "base.joblib")
    f = joblib.load(V.ART2 / "folds" / f"fold{k}.joblib")
    meta = base["meta"]
    sp = base["X"][V.SETPOINT_COL].fillna(f["median"][V.SETPOINT_COL])
    by_time = pd.Series(sp.to_numpy(float), index=meta["Datum"].to_numpy())
    tt = (meta["Datum"] + pd.to_timedelta(meta["lag_minutes"], unit="m")).to_numpy()
    spt = by_time.reindex(tt).to_numpy(float)
    spt = np.where(np.isnan(spt), sp.to_numpy(float), spt)
    return {p: spt[f["idx"][p]] for p in V.FOLD_PARTS}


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

    S = {"recal": [], "announce": []}
    J = {"recal": {}, "announce": {}}
    M, covered = {}, []
    for k in args.folds:
        f = V.load_fold(k, need_X=False)
        yf, yc, ye = f["fit"]["y"], f["cal"]["y"], f["eval"]["y"]
        mf, mc, me = f["fit"]["meta"], f["cal"]["meta"], f["eval"]["meta"]
        okc = V.scored_mask(mc)
        Fc, Fe = hybrid(f, "cal"), hybrid(f, "eval")
        d5 = joblib.load(s5 / f"fold{k}_proba.joblib")
        pc, pe = p_change(d5["proba_cal"]["full"], mc), p_change(d5["proba"]["full"], me)
        grp = {"cell": (state_cells(mc, True), state_cells(me, True)), "p": (p_bin(pc), p_bin(pe))}
        for name, mask in V.groups(me, ye).items():
            if name in GROUPS or name.startswith("trans:"):
                M.setdefault(name, {})[k] = mask

        def keep(part, tag, Q):
            Q = V.clean_q(Q)
            t = V.score_table(ye, Q, me, tag, k, "eval")
            S[part].append(t)
            J[part].setdefault(tag, {})[k] = np.nan_to_num(V.row_scores(ye, Q)["crps_grid"])
        keep("recal", "floor", Fe)
        keep("announce", "floor", Fe)

        # halves of the cal block
        sc = np.flatnonzero(okc)
        half = sc[len(sc) // 2]
        A = np.zeros(len(yc), bool)
        A[: half - GAP] = True
        B = np.zeros(len(yc), bool)
        B[half:] = True
        okB = okc[B]
        rB, rE = mc["regime_now"].to_numpy().astype(object)[B][okB], me["regime_now"].to_numpy().astype(object)
        tB, tE = state_cells(mc[B].reset_index(drop=True), True)[okB], state_cells(me, True)

        # announced-change flags and reference tables (fit block)
        spt = setpoint_at_target(k)
        rn_f, rt_f = mf["regime_now"].to_numpy(), mf["regime_target"].to_numpy()
        rn_e, rt_e = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
        stop_e = (rt_e == "off") & (rn_e != "off") & V.scored_mask(me)
        rec_f = (rt_f == "recipe_change") & (rn_f != "recipe_change") & V.scored_mask(mf)
        rec_e = (rt_e == "recipe_change") & (rn_e != "recipe_change") & V.scored_mask(me)
        sp_f, sp_e = mf["setpoint"].to_numpy(float), me["setpoint"].to_numpy(float)

        def flag_table(center_f):
            res = (yf - center_f)[rec_f]
            pooled = np.quantile(res, V.TAUS)
            tab = {r: np.quantile(res[rn_f[rec_f] == r], V.TAUS) for r in pd.unique(rn_f[rec_f]) if (rn_f[rec_f] == r).sum() >= 50}
            return lambda r: tab.get(r, pooled)
        t_now, t_new = flag_table(sp_f), flag_table(spt["fit"])
        ch = V.scored_mask(me) & (rn_e != rt_e)
        covered.append({"fold": k, "changing_rows": int(ch.sum()), "stop_announced_rows": int(stop_e.sum()),
                        "recipe_announced_rows": int(rec_e.sum()), "fit_rows_behind_recipe_table": int(rec_f.sum())})

        for mname in models:
            d = joblib.load(s4 / f"fold{k}" / f"{mname}.joblib")
            Mc, Me = V.clean_q(np.asarray(d["cal_q"], float)), V.clean_q(np.asarray(d["eval_q"], float))
            for gname in ("cell", "p"):
                gc, ge = grp[gname]
                w_all = choose_weights(mixture, Fc, Mc, yc, okc, gc)
                w_A = choose_weights(mixture, Fc[A], Mc[A], yc[A], okc[A], gc[A])
                Q_all = V.clean_q(mixture(Fe, Me, np.array([w_all.get(x, 0.0) for x in ge])))
                Q_A = V.clean_q(mixture(Fe, Me, np.array([w_A.get(x, 0.0) for x in ge])))
                Q_B = V.clean_q(mixture(Fc[B], Mc[B], np.array([w_A.get(x, 0.0) for x in gc[B]])))[okB]
                yB = yc[B][okB]
                base_tag = f"mix|{gname}|{mname}"
                keep("recal", f"{base_tag} :: weights all cal", Q_all)
                keep("recal", f"{base_tag} :: weights cal first half", Q_A)
                keep("recal", f"{base_tag} :: + shift|regime", shift(Q_B, yB, Q_A, rB, rE))
                keep("recal", f"{base_tag} :: + shift|regime+time", shift(Q_B, yB, Q_A, tB, tE))
                keep("recal", f"{base_tag} :: + cqr|regime", cqr(Q_B, yB, Q_A, rB, rE))
                if gname == "p":       # Part B on the probability-weighted mixture
                    tag = f"mix|p|{mname}"
                    keep("announce", f"{tag} :: no announcement", Q_all)
                    Qs = Q_all.copy()
                    Qs[stop_e] = 0.0
                    keep("announce", f"{tag} :: stops announced", Qs)
                    Qr = Q_all.copy()
                    Qr[rec_e] = sp_e[rec_e][:, None] + np.array([t_now(r) for r in rn_e[rec_e]])
                    keep("announce", f"{tag} :: recipe announced", Qr)
                    Qn = Q_all.copy()
                    Qn[rec_e] = spt["eval"][rec_e][:, None] + np.array([t_new(r) for r in rn_e[rec_e]])
                    keep("announce", f"{tag} :: recipe + new setpoint", Qn)
                    Qb = Qn.copy()
                    Qb[stop_e] = 0.0
                    keep("announce", f"{tag} :: both", Qb)
        print(f"fold {k} done", flush=True)

    def joined(d):
        return np.concatenate([d[k] for k in args.folds])
    n_by_fold = {k: len(J["recal"]["floor"][k]) for k in args.folds}
    Mj = {name: np.concatenate([d.get(k, np.zeros(n_by_fold[k], bool)) for k in args.folds]) for name, d in M.items()}

    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", lambda v: f"{v:.3f}")
    for part, ref_suffix, fname in (("recal", "weights all cal", "recal"), ("announce", "no announcement", "announce")):
        Sp = pd.concat(S[part], ignore_index=True)
        Sp.to_csv(out / f"{fname}_scores.csv", index=False)
        Jj = {t: joined(d) for t, d in J[part].items()}
        rows = []
        for tag in Jj:
            if tag == "floor":
                continue
            head, variant = tag.split(" :: ")
            ref = f"{head} :: {ref_suffix}"
            for name, m in Mj.items():
                if m.sum() < 100:
                    continue
                a = V.boot_ci(Jj[tag] - Jj["floor"], m)
                b = V.boot_ci(Jj[tag] - Jj[ref], m) if tag != ref else (0.0, 0.0, 0.0)
                rows.append({"mixture": head, "variant": variant, "group": name, "n": int(m.sum()), "crps": Jj[tag][m].mean(),
                             "crps_floor": Jj["floor"][m].mean(), "minus_floor": a[0], "f_lo": a[1], "f_hi": a[2],
                             "minus_reference": b[0], "r_lo": b[1], "r_hi": b[2], "reference": ref_suffix})
        P = pd.DataFrame(rows)
        P.to_csv(out / f"{fname}_paired.csv", index=False)
        cov = (Sp[Sp.group.isin(["all", "changing", "unchanged"])].groupby(["model", "group"])
               [["crps_grid", "cov50", "cov80", "cov90", "cov95", "ties95", "width95", "winkler95"]].mean().reset_index())
        cov.to_csv(out / f"{fname}_coverage.csv", index=False)

        if part == "recal":
            print("\nPART A - recalibration. CRPS, folds joined; reference = mixture with weights from all of cal")
            a = P[P.group == "all"][["mixture", "variant", "crps", "minus_floor", "f_lo", "f_hi", "minus_reference", "r_lo", "r_hi"]]
            print(a.to_string(index=False))
            c = cov[cov.model.str.startswith(f"mix|p|{models[0]}") | (cov.model == "floor")]
            print(f"\nCoverage and width (mean over folds), mixture by probability with {models[0]}:")
            print(c.sort_values(["group", "model"]).to_string(index=False))
        else:
            print("\nPART B - ORACLE announcement scenario (upper bound). CRPS, folds joined; reference = no announcement")
            for g in ("all", "running", "changing"):
                a = P[P.group == g][["mixture", "variant", "n", "crps", "minus_floor", "minus_reference", "r_lo", "r_hi"]]
                print(f"group {g}")
                print(a.to_string(index=False))
            pd.DataFrame(covered).to_csv(out / "announce_rows.csv", index=False)
            print("\nrows the announcements touch:")
            print(pd.DataFrame(covered).to_string(index=False))
    V.save_run_config(out, "s5c_extend.py", {"models": models, "folds": args.folds, "cal_half_gap_rows": GAP})


if __name__ == "__main__":
    main()
