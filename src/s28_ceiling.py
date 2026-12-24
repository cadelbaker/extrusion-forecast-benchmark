"""Stage 28: how good could the forecast be if the next operating regime were known?

Run:  .venv\\Scripts\\python.exe src\\s28_ceiling.py     Needs stages 1, 5, 7, s15, s16. A few minutes; nothing is fitted.
POST HOC, folds 1-5 only; the test set is not read. Design, written before anything was scored.

These are NOT usable forecasts: they are given facts about the target time that nobody has at the forecast time, to measure what better
information would be worth. All use the transition-table mixture recipe of s15 (past outcomes per transition, pooled by the four regime
probabilities, then mixed with the floor; weights from the calibration block, which is given the same facts).
  existing        probabilities from the change classifier
  on/off known    it is known whether the line will be off or running at the target time; the classifier splits the rest
  regime known    the regime at the target time is known
  regime+setpoint the regime and the thickness setpoint in force at the target time are known. This is the CEILING of this recipe
  floor+setpoint  the floor, given only the setpoint in force at the target time (no regime information)
Partial schedule: a share of the PHYSICAL changes (s16 definition: start, stop, new setpoint) is announced in advance, drawn at random per run of
  consecutive changing rows with the same transition, so an event is announced as a whole; for announced rows the regime and setpoint are known,
  for all others the classifier is used and no false announcements occur. Shares 25, 50 and 75%, 100%; mean of 5 draws (seeds 0-4).
  Unannounced rows do not learn that nothing was announced, so the partial results are conservative.
Reported: CRPS by fold and row group, difference from the floor, and the share of the distance from the floor to the ceiling that the QRF mixture
  and the existing transition-table mixture already cover. Blocks of 200 rows, 1,000 draws.
Writes outputs\\stage28\\*.csv
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s15_classifier_floor import center_rule, clf_regime
from s16_alerts_groups import target_setpoint
from s4b_switch import hybrid
from s5b_blend import choose_weights, mixture, p_bin
from s9_ensemble import p_change

GROUPS = ["all", "running", "changing", "unchanged"] + [f"now:{r}" for r in V.REGIMES]
OFF, SHARES, DRAWS = V.REGIMES.index("off"), (.25, .5, .75, 1.0), 5


def onehot(r):
    return np.column_stack([(r == c) * 1.0 for c in V.REGIMES])


def know_onoff(P, tgt):
    P, off = np.asarray(P, float).copy(), tgt == "off"
    P[off] = onehot(np.array(["off"] * off.sum(), dtype=object)) if off.any() else P[off]
    P[~off, OFF] = 0
    s = P.sum(axis=1, keepdims=True)
    return np.where(s > 0, P / np.maximum(s, 1e-12), onehot(tgt))


def physical(me, spt):
    now, tgt = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
    moved = np.abs(spt - me["setpoint"].to_numpy(float)) > 1e-6
    return ((now != tgt) & ((tgt == "off") | (now == "off") | ((tgt == "recipe_change") & (now != "startup")))) | moved


def events(me, phys):
    """Run number of consecutive physical-change rows with the same transition; -1 elsewhere."""
    key = np.char.add(np.char.add(me["regime_now"].to_numpy().astype(str), ">"), me["regime_target"].to_numpy().astype(str))
    new = phys & ~(np.r_[False, phys[:-1]] & np.r_[False, key[1:] == key[:-1]])
    return np.where(phys, np.cumsum(new) - 1, -1)


def main():
    out, J, M, F = V.stage_dir("stage28"), {}, {}, []
    for k in range(1, V.n_folds()):
        f = V.load_fold(k, need_X=False)
        g = {p: {**f[p], "meta": f[p]["meta"].assign(setpoint=target_setpoint(f[p]["meta"].reset_index(drop=True))[0])} for p in V.FOLD_PARTS}
        g["info"] = f["info"]
        yc, ye, mc, me = f["cal"]["y"], f["eval"]["y"], f["cal"]["meta"], f["eval"]["meta"]
        okc = V.scored_mask(mc)
        d, q = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib"), joblib.load(V.ART2 / "stage7" / f"fold{k}" / "qrf.joblib")
        Pc, Pe = d["proba_cal"]["full"], d["proba"]["full"]
        tc, te = mc["regime_target"].to_numpy(), me["regime_target"].to_numpy()
        Fc, Fe, Gc, Ge = (V.clean_q(x) for x in (hybrid(f, "cal"), hybrid(f, "eval"), hybrid(g, "cal"), hybrid(g, "eval")))

        def recipe(h, Ac, Ae, Bc, Be, X=None):
            rule = center_rule(h)
            Xc, Xe = X or (clf_regime(h["fit"], h["cal"], Bc, rule), clf_regime(h["fit"], h["eval"], Be, rule))
            b = p_bin(p_change(Bc, mc)), p_bin(p_change(Be, me))
            w = choose_weights(mixture, Ac, Xc, yc, okc, b[0])
            return V.clean_q(mixture(Ae, Xe, np.array([w.get(x, 0.0) for x in b[1]]))), Xc, Xe
        Q = {"floor": Fe, "QRF mixture": recipe(f, Fc, Fe, Pc, Pe, (V.clean_q(q["cal_q"]), V.clean_q(q["eval_q"])))[0], "floor+setpoint": Ge}
        Q["existing"], Ec, Ee = recipe(f, Fc, Fe, Pc, Pe)
        Q["on/off known"] = recipe(f, Fc, Fe, know_onoff(Pc, tc), know_onoff(Pe, te))[0]
        Q["regime known"] = recipe(f, Fc, Fe, onehot(tc), onehot(te))[0]
        Q["regime+setpoint"] = recipe(g, Gc, Ge, onehot(tc), onehot(te))[0]
        S = {n: np.nan_to_num(V.row_scores(ye, x)["crps_grid"]) for n, x in Q.items()}
        ph = physical(me, g["eval"]["meta"]["setpoint"].to_numpy(float))
        ev = events(me, ph)
        for s in SHARES:
            a = []
            for r in range(DRAWS):
                u = np.random.default_rng(1000 * k + r).random(ev.max() + 1) < s if s < 1 else np.ones(ev.max() + 1, bool)
                a.append(np.where((ev >= 0) & u[np.maximum(ev, 0)], S["regime+setpoint"], S["existing"]))
            S[f"announced {s:.0%}"] = np.mean(a, axis=0)
        for n, x in S.items():
            J.setdefault(n, []).append(x)
        G = V.groups(me, ye)
        G["physical"] = V.scored_mask(me) & ph & (me["regime_now"].to_numpy() != te)
        for n in GROUPS + ["physical"]:
            M.setdefault(n, []).append(G.get(n, np.zeros(len(me), bool)))
        F.append({"fold": k, "events": int(ev.max() + 1), **{n: S[n][V.scored_mask(me)].mean() for n in S}})
    F = pd.DataFrame(F).set_index("fold").T
    F.insert(0, "mean", F.mean(axis=1))
    F.to_csv(out / "by_fold.csv", index_label="forecast")
    J, M, R = {n: np.concatenate(v) for n, v in J.items()}, {g: np.concatenate(v) for g, v in M.items()}, []
    for g_, m in M.items():
        span = (J["floor"] - J["regime+setpoint"])[m].mean()
        for n in J:
            e, lo, hi = V.boot_ci(J[n] - J["floor"], m)
            R.append({"group": g_, "n": int(m.sum()), "forecast": n, "crps": J[n][m].mean(), "minus_floor": e, "lo": lo, "hi": hi, "share_of_ceiling": -e / span})
    R = pd.DataFrame(R)
    R.to_csv(out / "ceiling.csv", index=False)
    V.save_run_config(out, "s28_ceiling.py", {"post_hoc": True, "shares": SHARES, "draws": DRAWS})
    pd.set_option("display.width", 200)
    print(F.round(3).to_string()); print(R.round(3).to_string())


if __name__ == "__main__":
    main()
