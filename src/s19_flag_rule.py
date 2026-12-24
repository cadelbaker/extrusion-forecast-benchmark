"""Stage 19: flag film when the forecast gives at least a 25% chance of falling outside setpoint +/-0.5 um.

Run:  .venv\\Scripts\\python.exe src\\s19_flag_rule.py     Needs stages 1, 5, 7, 11, s15, s16, s18. About a minute; nothing is fitted.
POST HOC, folds 1-5 only; no forecast is scored on the test month. +/-0.5 um is an example, not a customer specification.
Rules set before scoring: P(outside) is read from the 21 quantiles as in alert_eval; the setpoint is the one at the forecast time;
rows count if the line is running at the target time (there is film to flag). 0.25 is the example rule (chosen by the author
  after a first look at 0.5, 0.25 and 0.1, so it is illustrative, not tuned or tested); 0.5 and 0.1 are kept for comparison.
Example rolls (eval blocks of the folds, 3,400-6,900 ft, one setpoint, no gap): the roll beginning in startup with the most readings outside
tolerance during startup, and the fully steady roll of the same winder, setpoint and similar length nearest in time (its flags not looked at).
Writes outputs\\stage19\\flag_rule.csv, example_rolls.csv, fig_flag_rolls.png/.pdf
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import v2_common as V
from alert_eval import p_oos
from s16_alerts_groups import fold_forecasts
from s18_roll_map import FT, load, pieces

TOL, THR, NAMES = 0.5, (0.5, 0.25, 0.10), ["mix|qrf", "mix|table", "floor"]


def table():
    A = []
    for k in range(1, V.n_folds()):
        me, y, Q, _ = fold_forecasts(k)
        sp, now, tgt = me["setpoint"].to_numpy(float), me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
        d = pd.DataFrame({"fold": k, "Datum": me["Datum"], "target": me["Datum"] + pd.to_timedelta(me["lag_minutes"], unit="min"), "sp": sp, "y": y, "now": now, "tgt": tgt,
                          "ok": V.scored_mask(me) & (sp > 0) & (y > 0) & (tgt != "off")})
        d["out"] = np.abs(y - sp).round(3) > TOL + 1e-3
        for n in NAMES:
            # tolerance edges belong to the band (0.1 um log steps), so probability is counted beyond half a step outside them
            d["p|" + n] = p_oos(V.clean_q(Q[n]), V.TAUS, sp - TOL - .05, sp + TOL + .05)
            for t, c in ((.025, "lo"), (.5, "med"), (.975, "hi")):
                d[f"{c}|{n}"] = V.clean_q(Q[n])[:, V.tau_index(t)]
        A.append(d)
    return pd.concat(A, ignore_index=True)


def figure(q, out):
    INK, OKC, BAD, SUB, FL = "#222222", "#5f6f7e", "#b3261e", "#5c5c58", "#2f6db3"
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9})
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 7.4), sharex=True, height_ratios=[2.1, 1.25, 2.1, 1.25])
    for j, (n, d) in enumerate(q.items()):
        a, b, sp = ax[2 * j], ax[2 * j + 1], d.setpoint.iloc[0]
        a.axhspan(sp - TOL, sp + TOL, color="#cfd9e3", lw=0)
        a.axhline(sp, color=SUB, lw=.8, ls=(0, (4, 3)))
        for t in d.itertuples():
            c = BAD if t.bad else OKC
            a.plot([t.ft0, t.ft1], [t.y_now] * 2, color=c, lw=2.4, solid_capstyle="butt")
            a.plot((t.ft0 + t.ft1) / 2, t.y_now, "D" if t.bad else "o", color=c, ms=5, mec="white", mew=.6)
        fl = (d["p|mix|qrf"] >= .25).to_numpy()
        b.bar(d.ft0, d["p|mix|qrf"] * 100, d.ft1 - d.ft0, align="edge", color=np.where(fl, FL, "#c3d5ea"), edgecolor="white", lw=.6)
        b.axhline(25, color=INK, lw=.9)
        b.text(1.006, 25, "flag at\n25%", transform=b.get_yaxis_transform(), va="center", fontsize=8, color=SUB)
        N = d.row.nunique()
        a.set_title(f"({'ab'[j]}) {'Roll that begins in startup' if n == 'startup' else 'Roll in steady running throughout'}, {d.Datum.iloc[0]:%b} {d.Datum.iloc[0].day}, {d.Datum.iloc[0].year}: "
                    f"{d.bad.sum()} of {N} readings outside setpoint ± 0.5 µm\nFlagged 10 to 12 min ahead: {fl.sum()} readings, of which {(fl & d.bad.to_numpy()).sum()} were outside", loc="left", fontsize=9, color=INK, pad=6)
        a.set_ylim(35.3, 41.2)
        a.set_yticks([36, 37, 38, 39, 40, 41])
        a.set_ylabel("Reported (µm)")
        b.set_ylim(0, 65)
        b.set_yticks([0, 25, 50])
        b.set_ylabel("Chance\noutside (%)")
        for x in (a, b):
            x.spines[["top", "right"]].set_visible(False)
    ax[3].set_xlabel("Position on the roll (ft from its start)")
    ax[3].xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax[3].set_xlim(0, None)
    h = [plt.Rectangle((0, 0), 1, 1, color="#cfd9e3", label="Tolerance"), plt.Line2D([], [], color=OKC, marker="o", lw=2.4, ms=5, mec="white", label="Reading inside"),
         plt.Line2D([], [], color=BAD, marker="D", lw=2.4, ms=5, mec="white", label="Reading outside"), plt.Rectangle((0, 0), 1, 1, color=FL, label="Flagged"), plt.Rectangle((0, 0), 1, 1, color="#c3d5ea", label="Not flagged")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=8.5, columnspacing=1.3)
    fig.subplots_adjust(left=.095, right=.94, top=.935, bottom=.115, hspace=.16)
    for i in (2, 3):
        bx = ax[i].get_position()
        ax[i].set_position([bx.x0, bx.y0 - .012, bx.width, bx.height * .96])
    for i in (0, 1):
        bx = ax[i].get_position()
        ax[i].set_position([bx.x0, bx.y0 + .03, bx.width, bx.height * .93])
    for e in ("png", "pdf"):
        fig.savefig(out / f"fig_flag_rolls.{e}", dpi=220)


def main():
    out, A = V.stage_dir("stage19"), table()
    X, R = A[A.ok], []
    grp = {"all running": np.ones(len(X), bool), "steady now": (X.now == "steady").to_numpy(), "recipe change now": (X.now == "recipe_change").to_numpy(),
           "startup now": (X.now == "startup").to_numpy(), "off now": (X.now == "off").to_numpy()}
    for g, m in grp.items():
        for n in NAMES:
            for th in THR:
                f, o = (X["p|" + n] >= th).to_numpy() & m, X.out.to_numpy() & m
                R.append({"group": g, "forecast": n, "threshold": th, "readings": int(m.sum()), "outside": o.sum() / m.sum(), "flagged": f.sum() / m.sum(),
                          "caught": (f & o).sum() / o.sum(), "right": (f & o).sum() / max(f.sum(), 1)})
    R = pd.DataFrame(R)
    R.to_csv(out / "flag_rule.csv", index=False)
    print(R[R.forecast != "floor"].round(3).to_string())
    print(R[(R.forecast == "floor") & (R.threshold == .5)].round(3).to_string())
    D = load()
    P = pd.concat([pieces(D, w) for w in ("113", "114")], ignore_index=True)
    P["ft0"], P["ft1"] = P.m0 * FT, P.m1 * FT
    F = A.sort_values("Datum").drop_duplicates("target", keep="last").rename(columns={"Datum": "made"})
    P = P.merge(F.drop(columns=["ok"]), left_on="Datum", right_on="target", how="left")
    P["bad"] = (P.y_now - P.setpoint).abs().round(3) > TOL + 1e-3
    P["badsu"], P["st"], P["su"] = P.bad & (P.regime_now == "startup"), P.regime_now == "steady", P.regime_now == "startup"
    P["have"] = P.made.notna()
    W, w_ = P[P.have & (P.regime_now != "off")], []
    W = W.assign(ft=W.ft1 - W.ft0)
    for g, m in (("all film on rolls", W.ft > 0), ("steady film", W.st), ("startup film", W.su), ("recipe-change film", W.regime_now == "recipe_change")):
        for n in NAMES:
            for th in THR:
                f, o = (W["p|" + n] >= th) & m, W.bad & m
                w_.append({"group": g, "forecast": n, "threshold": th, "feet": W.ft[m].sum(), "outside": W.ft[o].sum() / W.ft[m].sum(), "flagged": W.ft[f].sum() / W.ft[m].sum(),
                           "caught": W.ft[f & o].sum() / W.ft[o].sum(), "right": W.ft[f & o].sum() / max(W.ft[f].sum(), 1)})
    w_ = pd.DataFrame(w_)
    w_.to_csv(out / "flag_rule_on_rolls.csv", index=False)
    print(w_.round(3).to_string())
    G = P.groupby(["winder", "roll"]).agg(t=("Datum", "first"), n=("row", "nunique"), ft=("ft1", "max"), ft0=("ft0", "min"), bs=("badsu", "sum"), b=("bad", "sum"), su0=("su", "first"), st=("st", "all"),
                                          s0=("setpoint", "min"), s1=("setpoint", "max"), r0=("row", "min"), r1=("row", "max"), have=("have", "mean")).reset_index()
    ok = (G.r1 - G.r0 + 1 == G.n) & (G.ft0 < 700) & (G.s0 == G.s1) & (G.have == 1)
    C = G[ok & G.su0 & G.ft.between(3400, 6900)].sort_values(["bs", "b"], ascending=False)
    print(len(C), C.head(5)[["winder", "roll", "t", "n", "ft", "bs", "b", "s0"]].to_string())
    s = C.iloc[0]
    K = G[ok & G.st & (G.winder == s.winder) & ((G.s0 - s.s0).abs() < 1e-3) & ((G.ft / s.ft - 1).abs() < .15)]
    k = K.iloc[(K.t - s.t).abs().argmin()]
    q = {n: P[(P.winder == r.winder) & (P.roll == r.roll)].sort_values(["row", "ft0"]) for n, r in (("startup", s), ("steady", k))}
    E = pd.concat(q)[["Datum", "made", "winder", "roll", "ft0", "ft1", "regime_now", "now", "sp", "setpoint", "y_now", "bad"] + [f"{c}|mix|qrf" for c in ("p", "lo", "med", "hi")]]
    E.round(3).to_csv(out / "example_rolls.csv")
    figure(q, out)


if __name__ == "__main__":
    main()
