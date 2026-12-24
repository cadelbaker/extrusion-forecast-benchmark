"""Stage 18d: the two rolls of s18c with one tolerance of +/-0.5 um around the setpoint (example value, not a customer spec).

Run after s18c:  .venv\\Scripts\\python.exe src\\s18d_half_micron.py
Writes outputs\\stage18\\half_micron_context.csv, half_micron_by_regime.csv and fig7_two_rolls_half_micron.png/.pdf
The rolls are the ones s18c chose; they were not re-chosen for this tolerance. A reading exactly 0.5 um off counts as inside.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import v2_common as V
from s18_roll_map import FT, RUN, load, pieces

TOL = 0.5


def main():
    out, D = V.stage_dir("stage18"), load()
    P = pd.concat([pieces(D, w) for w in ("113", "114")], ignore_index=True)
    P["ft0"], P["ft1"] = P.m0 * FT, P.m1 * FT
    P["bad"] = (P.y_now - P.setpoint).abs().round(3) > TOL + 1e-3
    P["st"], P["su"], P["len"] = P.regime_now == "steady", P.regime_now == "startup", P.ft1 - P.ft0
    G = P.groupby(["winder", "roll"]).agg(n=("row", "nunique"), ft=("ft1", "max"), ft0=("ft0", "min"), bad=("bad", "sum"), su0=("su", "first"), st=("st", "all"),
                                          s0=("setpoint", "min"), s1=("setpoint", "max"), r0=("row", "min"), r1=("row", "max"))
    ok = (G.r1 - G.r0 + 1 == G.n) & (G.ft0 < 700) & (G.s0 == G.s1) & G.ft.between(3400, 6900)
    C = pd.DataFrame([{"kind": k, "rolls": int(m.sum()), "with_any_outside": int((G.bad[m] > 0).sum()), "share": (G.bad[m] > 0).mean()} for k, m in (("begins in startup", ok & G.su0), ("steady throughout", ok & G.st))])
    C.to_csv(out / "half_micron_context.csv", index=False)
    r = D[D.run]
    e = (r.y_now - r.setpoint).abs().round(3) > TOL + 1e-3
    Z = pd.DataFrame([{"regime": g, "readings_outside": e[r.regime_now == g].mean(), "film_outside": P.len[P.bad & (P.regime_now == g)].sum() / P.len[P.regime_now == g].sum()} for g in RUN])
    Z.to_csv(out / "half_micron_by_regime.csv", index=False)
    T = pd.read_csv(out / "two_rolls.csv", index_col=0)
    print(C.round(3).to_string(), "\n", Z.round(3).to_string())
    INK, OKC, BAD, SUB = "#222222", "#5f6f7e", "#b3261e", "#5c5c58"
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.7), sharex=True)
    lo, hi, top = 28.7, 33.9, 33.5
    for x, n, L in zip(ax, ("startup", "steady"), "ab"):
        q = T.loc[n]
        w, rl = q.winder.iloc[0], q.roll.iloc[0]
        q = P[(P.winder == w) & (P.roll == rl)].sort_values(["row", "ft0"])
        sp = q.setpoint.iloc[0]
        x.axhspan(sp - TOL, sp + TOL, color="#cfd9e3", lw=0, zorder=0)
        x.axhline(sp, color=SUB, lw=.8, ls=(0, (4, 3)), zorder=1)
        for t in q.itertuples():
            v, c = min(t.y_now, top), BAD if t.bad else OKC
            x.plot([t.ft0, t.ft1], [v, v], color=c, lw=2.6, solid_capstyle="butt", zorder=3)
            x.plot((t.ft0 + t.ft1) / 2, v, "D" if t.bad else "o", color=c, ms=5.5, mec="white", mew=.6, zorder=4)
        far = q[q.y_now > top]
        if len(far):
            x.annotate("Off the scale: " + ", ".join(f"{v:.1f}" for v in far.y_now) + " µm", (far.ft1.max(), top), xytext=(7, 0), textcoords="offset points", va="center", fontsize=8.5, fontweight="bold", color=BAD)
        nb, N, fb = q.row[q.bad].nunique(), q.row.nunique(), q.len[q.bad].sum()
        x.set_title(f"({L}) {'Roll that begins in startup' if n == 'startup' else 'Roll in steady running throughout'}, {q.Datum.iloc[0]:%b} {q.Datum.iloc[0].day}, {q.Datum.iloc[0].year}\n"
                    f"Outside tolerance: {nb} of {N} readings, {round(fb, -1):,.0f} of {round(q.len.sum(), -1):,.0f} ft", loc="left", fontsize=9.5, color=INK, pad=7)
        print(n, sp, nb, N, round(fb), round(q.len.sum()), q[["y_now", "bad"]].values.tolist())
        x.set_ylim(lo, hi)
        x.set_yticks([29, 30, 31, 32, 33])
        x.set_ylabel("Thickness (µm)")
        x.text(1.008, sp + TOL, f"{sp+TOL:.1f}", transform=x.get_yaxis_transform(), va="center", fontsize=8, color=SUB)
        x.text(1.008, sp, "setpoint", transform=x.get_yaxis_transform(), va="center", fontsize=8, color=SUB)
        x.text(1.008, sp - TOL, f"{sp-TOL:.1f}", transform=x.get_yaxis_transform(), va="center", fontsize=8, color=SUB)
        x.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlabel("Position on the roll (ft from its start)")
    ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax[1].set_xlim(0, None)
    h = [plt.Rectangle((0, 0), 1, 1, color="#cfd9e3", label="Tolerance, setpoint ± 0.5 µm"), plt.Line2D([], [], color=OKC, marker="o", lw=2.6, ms=5.5, mec="white", label="Inside"),
         plt.Line2D([], [], color=BAD, marker="D", lw=2.6, ms=5.5, mec="white", label="Outside (flagged)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.085, right=.92, top=.91, bottom=.15, hspace=.40)
    for e_ in ("png", "pdf"):
        fig.savefig(out / f"fig7_two_rolls_half_micron.{e_}", dpi=220)


if __name__ == "__main__":
    main()
