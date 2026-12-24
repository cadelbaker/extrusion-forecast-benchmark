"""Stage 18b: checks and figure for the roll map. Run after s18: .venv\\Scripts\\python.exe src\\s18b_roll_figure.py
Writes outputs\\stage18\\startup_check.csv and roll_map.png (example window chosen for variety, not typical)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import v2_common as V
from s18_roll_map import FT, RUN, load, pieces


def main():
    out, D = V.stage_dir("stage18"), load()
    P = {w: pieces(D, w) for w in ("113", "114")}
    A = pd.concat(P.values())
    D["wound"] = D.index.isin(A.row)
    r = D[D.run]
    C = r.groupby("regime_now").apply(lambda g: pd.Series({"readings": len(g), "not_wound": (~g.wound).mean(), "out5_wound": (g.dev[g.wound].abs() > .05).mean(), "out5_not_wound": (g.dev[~g.wound].abs() > .05).mean()}), include_groups=False)
    C.to_csv(out / "startup_check.csv")
    print(C.round(3))
    for b in (2, 5):
        R = pd.read_csv(out / f"ranges_{b}pct.csv")
        R["g"] = np.where(R.regime == "steady", "steady", "transition")
        R["mx"] = R[["lowest_pct", "highest_pct"]].abs().max(axis=1)
        print(b, R.groupby("g").agg(n=("mx", "size"), single=("readings", lambda s: (s == 1).mean()), med_dev=("mx", "median"), ft=("length_ft", "sum"), med_ft=("length_ft", "median")).round(2))
    N, best = 14, None
    q = P["113"].copy()
    q["lv"] = np.select([q.dev.abs() > .05, q.dev.abs() > .02], [2, 1], 0)
    rl = q.groupby("roll").agg(ft=("m1", "max"), s=("regime_now", lambda s: (s == "startup").any()), c=("regime_now", lambda s: (s == "recipe_change").any()),
                               o2=("lv", lambda s: (s == 1).any()), o5=("lv", lambda s: (s == 2).any()), st=("lv", "size"))
    so = q[(q.regime_now == "steady") & (q.lv > 0)].groupby("roll").size()
    rl["so"] = so.reindex(rl.index).fillna(0) > 0
    full = rl.ft * FT > 2500
    sc = [(min(w.s.sum(), 2) + min(w.c.sum(), 3) + 2 * min(w.so.sum(), 3) + min(w.o5.sum(), 5) + min(w.o2.sum(), 3) + 6 * full.iloc[i:i + N].mean(), i) for i in range(len(rl) - N) for w in [rl.iloc[i:i + N]]]
    best = max(sc)[1]
    ids = rl.index[best:best + N]
    W = q[q.roll.isin(ids)]
    print(max(sc), W.Datum.min(), W.Datum.max(), W.setpoint.unique())
    S = pd.read_csv(out / "summary_by_regime.csv").set_index("regime")
    G, Y, O, INK = "#d9dcd6", "#e8a838", "#b3261e", "#222222"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 6.4), width_ratios=[3.1, 1.25])
    a = ax[0]
    for j, k in enumerate(ids):
        for t in W[W.roll == k].itertuples():
            a.barh(j, (t.m1 - t.m0) * FT, .62, left=t.m0 * FT, color=[G, Y, O][t.lv], edgecolor="none", lw=0)
            if t.regime_now != "steady":
                a.barh(j + .42, (t.m1 - t.m0) * FT, .10, left=t.m0 * FT, color="#1f5fb0" if t.regime_now == "startup" else "#7aa6dc")
    a.set_yticks(range(N), [f"{W[W.roll == k].Datum.min():%H:%M}  {W[W.roll == k].setpoint.iloc[-1]:.0f} µm" for k in ids])
    a.invert_yaxis()
    a.set_xlabel("Position on the roll (ft from its start)")
    a.set_title(f"Example: {N} rolls in a row on winder 1, {W.Datum.min():%b %d, %Y}\n(label: start time and setpoint)", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    a.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    c, y = ax[1], np.arange(3)
    v2, v5 = [S.loc[g, "film_out_2%"] * 100 for g in RUN], [S.loc[g, "film_out_5%"] * 100 for g in RUN]
    c.barh(y - .19, v2, .34, color=Y)
    c.barh(y + .19, v5, .34, color=O)
    for i in range(3):
        c.text(v2[i] + .15, i - .19, f"{v2[i]:.1f}%", va="center", color=INK)
        c.text(v5[i] + .15, i + .19, f"{v5[i]:.1f}%", va="center", color=INK)
    c.set_yticks(y, ["Steady", "Recipe\nchange", "Startup"])
    c.invert_yaxis()
    c.set_xlim(0, 10)
    c.set_xlabel("Share of wound film")
    c.xaxis.set_major_formatter(lambda x, _: f"{x:.0f}%")
    c.set_title("Full year: film outside\nthe band, by regime", loc="left", fontsize=10.5, fontweight="bold", color=INK)
    for x in ax:
        x.spines[["top", "right", "left"]].set_visible(False)
        x.tick_params(length=0)
    fig.suptitle("Where on each roll the reported thickness left its setpoint", x=.015, y=.985, ha="left", fontsize=14, fontweight="bold", color=INK)
    fig.legend(handles=[Patch(color=G, label="Within 2%"), Patch(color=Y, label="More than 2% off"), Patch(color=O, label="More than 5% off"), Patch(color="#1f5fb0", label="Startup (line under roll)"), Patch(color="#7aa6dc", label="Recipe change (line under roll)")],
               loc="upper left", bbox_to_anchor=(.008, .945), ncol=5, frameon=False, fontsize=9)
    fig.text(.015, .012, "On the left, red is part of 'more than 2% off' too. The right panel counts it in both bars. Example window picked because it shows many kinds of events; most rolls have none.\n"
             "Thickness is calculated by the controller, not measured. Positions are good to about one reading (300 to 550 ft), and die-to-winder travel is not included.", fontsize=8, color="#5c5c58", va="bottom")
    fig.subplots_adjust(left=.105, right=.98, top=.80, bottom=.155, wspace=.24)
    fig.savefig(out / "roll_map.png", dpi=180)


if __name__ == "__main__":
    main()
