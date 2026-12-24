"""Stage 24 (review item R2): skill of the change classifier with timer expirations taken out.

Run:  .venv\\Scripts\\python.exe src\\s24_classifier_skill.py     Needs stages 1, 5. About a minute; nothing is fitted.
POST HOC, folds 1-5 only; the test set is not read.

Design, written before anything was scored
  Physical change (definition of s16_alerts_groups.py, among rows whose regime changes): the line stops or starts, a recipe change begins,
  or the setpoint at the target time differs from the setpoint now. Every other change is a startup or recipe window ending on its timer.
  Tasks (rows used; event; score):
    all changes                 all scored rows; regime differs; 1 - P(stay)
    physical changes only       timer rows dropped; physical change; 1 - P(stay)
    timer expirations only      physical-change rows dropped; timer expiration; 1 - P(stay)
    stops, from running rows    regime now not off; target off; P(off)
    starts, from off rows       regime now off; target not off; 1 - P(off)
    any change, from steady     regime now steady; regime differs; 1 - P(stay)
    stops, from steady          regime now steady; target off; P(off)
    recipe changes, from steady regime now steady; target recipe change; P(recipe change)
  Scores compared: the classifier (full), its reduced input sets (state, no_winder, no_derived), and past transition rates (table).
  AUPRC and AUROC are computed per fold and averaged, as in stage 5; the base rate is the AUPRC of a random score.
  Difference classifier minus past rates in AUPRC: folds pooled by averaging, 200-row blocks resampled within each fold (500 draws).
Writes outputs\\stage24\\skill.csv, skill_by_fold.csv, auprc_diff.csv, recall_above_half.csv, change_rows.csv
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s16_alerts_groups import target_setpoint
from s5_anticipate import auroc, avg_precision
from s9_ensemble import p_change

SETS, NB = ("full", "table", "state", "no_winder", "no_derived"), 500
OFF, REC = V.REGIMES.index("off"), V.REGIMES.index("recipe_change")


def load(k):
    f = V.load_fold(k, parts=("eval",), need_X=False)
    me = f["eval"]["meta"].reset_index(drop=True)
    now, tgt = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
    spt, _ = target_setpoint(me)
    moved = np.abs(spt - me["setpoint"].to_numpy(float)) > 1e-6
    ch = now != tgt
    phys = ch & ((tgt == "off") | (now == "off") | ((tgt == "recipe_change") & (now != "startup")) | moved)
    P = {n: np.asarray(p, float) for n, p in joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")["proba"].items() if n in SETS}
    return me, now, tgt, ch, phys, moved, V.scored_mask(me), P


def tasks(now, tgt, ch, phys, ok):
    st = now == "steady"
    return {"all changes": (ok, ch, "chg"), "physical changes only": (ok & ~(ch & ~phys), phys, "chg"), "timer expirations only": (ok & ~phys, ch & ~phys, "chg"),
            "stops, from running rows": (ok & (now != "off"), tgt == "off", "off"), "starts, from off rows": (ok & (now == "off"), tgt != "off", "noff"),
            "any change, from steady": (ok & st, ch, "chg"), "stops, from steady": (ok & st, tgt == "off", "off"), "recipe changes, from steady": (ok & st, tgt == "recipe_change", "rec")}


def main():
    out = V.stage_dir("stage24")
    F, D, H, C = [], {}, [], []
    for k in range(1, V.n_folds()):
        me, now, tgt, ch, phys, moved, ok, P = load(k)
        s = {n: {"chg": p_change(p, me), "off": p[:, OFF], "noff": 1 - p[:, OFF], "rec": p[:, REC]} for n, p in P.items()}
        for a in V.REGIMES:
            for b in V.REGIMES:
                m = ok & (now == a) & (tgt == b)
                if a != b and m.any():
                    H.append({"fold": k, "transition": f"{a}->{b}", "rows": int(m.sum()), "physical": int(phys[m].sum()), "moved": int(moved[m].sum()), **{f"above_half_{n}": int((s[n]["chg"][m] > .5).sum()) for n in ("full", "table")}})
        C.append({"fold": k, "rows": int(ok.sum()), "changes": int((ok & ch).sum()), "physical": int((ok & phys).sum()), "timer": int((ok & ch & ~phys).sum())})
        for t, (m, ev, key) in tasks(now, tgt, ch, phys, ok).items():
            for n in SETS:
                x, e = s[n][key][m], ev[m]
                F.append({"fold": k, "task": t, "score": n, "rows": int(m.sum()), "events": int(e.sum()), "base_rate": e.mean(), "auprc": avg_precision(x, e), "auroc": auroc(x, e)})
            blk = np.arange(len(m)) // V.BLOCK
            nb = blk[-1] + 1
            rng = np.random.default_rng(V.BOOT_SEED + k)
            idx = [np.flatnonzero(m & (blk == b)) for b in range(nb)]
            dd = []
            for _ in range(NB):
                i = np.concatenate([idx[b] for b in rng.integers(0, nb, nb)])
                dd.append(avg_precision(s["full"][key][i], ev[i]) - avg_precision(s["table"][key][i], ev[i]) if ev[i].any() else np.nan)
            D.setdefault(t, []).append(dd)
    F = pd.DataFrame(F)
    F.to_csv(out / "skill_by_fold.csv", index=False)
    S = F.groupby(["task", "score"], sort=False).agg(rows=("rows", "sum"), events=("events", "sum"), base_rate=("base_rate", "mean"), auprc=("auprc", "mean"), auroc=("auroc", "mean")).reset_index()
    S.to_csv(out / "skill.csv", index=False)
    w = S.pivot(index="task", columns="score", values="auprc")
    R = pd.DataFrame([{"task": t, "auprc_full_minus_table": w.loc[t, "full"] - w.loc[t, "table"], **dict(zip(("lo", "hi"), np.nanpercentile(np.nanmean(np.array(v), axis=0), [2.5, 97.5])))} for t, v in D.items()])
    R.to_csv(out / "auprc_diff.csv", index=False)
    H = pd.DataFrame(H).drop(columns="fold").groupby("transition").sum()
    for n in ("full", "table"):
        H[f"share_{n}"] = H[f"above_half_{n}"] / H.rows
    H.sort_values("share_full", ascending=False).to_csv(out / "recall_above_half.csv")
    pd.DataFrame(C).to_csv(out / "change_rows.csv", index=False)
    V.save_run_config(out, "s24_classifier_skill.py", {"post_hoc": True, "draws": NB})
    pd.set_option("display.width", 220)
    print(S.round(3).to_string()); print(R.round(3).to_string()); print(H.round(3).to_string()); print(pd.DataFrame(C).sum())


if __name__ == "__main__":
    main()
