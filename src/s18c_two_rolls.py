"""Stage 18c: one startup roll and one steady roll at the same setpoint, with +/-2, 5 and 10% bands (paper figure).

Run:  .venv\\Scripts\\python.exe src\\s18c_two_rolls.py      Writes outputs\\stage18\\two_rolls.csv, two_rolls_context.csv, fig7_two_rolls.png/.pdf
Selection rules
  Startup roll: among rolls of 3,400-6,900 ft that begin in startup, with one setpoint and no gap in the readings, the one with the
    most readings beyond 10% while still in startup (chosen to show the bands, so NOT typical; context counts are written next to it).
  Steady roll: same winder and setpoint, steady from first to last reading, no gap, length within 15% of the startup roll,
    nearest in time to it. Its flags were not looked at when it was chosen.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import v2_common as V
from s18_roll_map import FT, load, pieces

B = (0.02, 0.05, 0.10)


def main():
    out, D = V.stage_dir("stage18"), load()
    P = pd.concat([pieces(D, w) for w in ("113", "114")], ignore_index=True)
    P["ft0"], P["ft1"], a = P.m0 * FT, P.m1 * FT, P.dev.abs()
    for b in B:
        P[f"o{int(b*100)}"] = a > b + 1e-6
    P["o10su"] = P.o10 & (P.regime_now == "startup")
    P["su"], P["st"] = P.regime_now == "startup", P.regime_now == "steady"
    G = P.groupby(["winder", "roll"]).agg(t=("Datum", "first"), n=("row", "nunique"), ft=("ft1", "max"), ft0=("ft0", "min"), o2=("o2", "sum"), o5=("o5", "sum"), o10=("o10", "sum"), o10su=("o10su", "sum"),
                                          su0=("su", "first"), st=("st", "all"), s0=("setpoint", "min"), s1=("setpoint", "max"), r0=("row", "min"), r1=("row", "max")).reset_index()
    ok = (G.r1 - G.r0 + 1 == G.n) & (G.ft0 < 700) & (G.s0 == G.s1)
    C = G[ok & G.su0 & G.ft.between(3400, 6900)]
    s = C.sort_values(["o10su", "o10", "o5", "o2"], ascending=False).iloc[0]
    K = G[ok & G.st & (G.winder == s.winder) & ((G.s0 - s.s0).abs() < 1e-3) & ((G.ft / s.ft - 1).abs() < .15)]
    k = K.iloc[(K.t - s.t).abs().argmin()]
    Z = G[ok & G.st & G.ft.between(3400, 6900)]
    ctx = pd.DataFrame([{"kind": n, "rolls": len(q), **{f"any_beyond_{int(b*100)}pct": int((q[f"o{int(b*100)}"] > 0).sum()) for b in B}} for n, q in (("begins in startup", C), ("steady throughout", Z))])
    ctx.to_csv(out / "two_rolls_context.csv", index=False)
    R = {n: P[(P.winder == r.winder) & (P.roll == r.roll)].sort_values(["row", "ft0"]) for n, r in (("startup", s), ("steady", k))}
    pd.concat(R)[["Datum", "winder", "roll", "ft0", "ft1", "regime_now", "setpoint", "y_now", "dev", "o2", "o5", "o10"]].round(4).to_csv(out / "two_rolls.csv")
    print(ctx.to_string(), "\n", pd.concat(R)[["Datum", "ft0", "ft1", "regime_now", "y_now", "dev"]].round(3).to_string(), len(K))
    INK, SH = "#222222", {.10: "#eef1f4", .05: "#d5dce4", .02: "#b4c0cd"}
    COL = [("#7a8794", "Within 2%", "o"), ("#e8a838", "Beyond 2%", "s"), ("#d9662b", "Beyond 5%", "^"), ("#a01818", "Beyond 10%", "D")]
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9.5})
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.9), sharex=True)
    hi, TOP = 15, 12.8          # readings beyond the axis are drawn at TOP and labeled
    for x, (n, q), L in zip(ax, R.items(), "ab"):
        for b in (.10, .05, .02):
            x.axhspan(-b * 100, b * 100, color=SH[b], lw=0, zorder=0)
            x.text(1.008, b * 100, f"+{b:.0%}", transform=x.get_yaxis_transform(), va="center", fontsize=8, color="#5c5c58")
            x.text(1.008, -b * 100, f"−{b:.0%}", transform=x.get_yaxis_transform(), va="center", fontsize=8, color="#5c5c58")
        x.axhline(0, color="#5c5c58", lw=.8, ls=(0, (4, 3)))
        lv = q.o2.astype(int) + q.o5.astype(int) + q.o10.astype(int)
        for r, l in zip(q.itertuples(), lv):
            d = r.dev * 100
            c, _, mk = COL[l]
            v = np.clip(d, -TOP, TOP)
            x.plot([r.ft0, r.ft1], [v, v], color=c, lw=2.6, solid_capstyle="butt", zorder=3)
            x.plot((r.ft0 + r.ft1) / 2, v, mk, color=c, ms=5.5, zorder=4, mec="white", mew=.6)
        far = q[q.dev.abs() * 100 > TOP]
        if len(far):
            x.annotate("Off the scale: " + ", ".join(f"{d*100:+.0f}%".replace("-", "−") for d in far.dev), (far.ft1.max(), TOP), xytext=(7, 0), textcoords="offset points",
                       va="center", fontsize=8.5, fontweight="bold", color=COL[3][0])
        N = q.row.nunique()
        cnt = {b: q[q[f"o{int(b*100)}"]].row.nunique() for b in B}
        t = f"({L}) {'Roll that begins in startup' if n == 'startup' else 'Roll in steady running throughout'}: {q.setpoint.iloc[0]:.1f} µm setpoint, {q.Datum.iloc[0]:%b} {q.Datum.iloc[0].day}, {q.Datum.iloc[0].year}"
        x.set_title(t + f"\nFlagged readings of {N}:  {cnt[.02]} beyond 2%,  {cnt[.05]} beyond 5%,  {cnt[.10]} beyond 10%", loc="left", fontsize=9.5, color=INK, pad=7)
        x.set_ylim(-hi, hi)
        x.set_yticks([-10, -5, 0, 5, 10])
        x.set_ylabel("Off setpoint (%)")
        x.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlabel("Position on the roll (ft from its start)")
    ax[1].xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax[1].set_xlim(0, None)
    h = [plt.Line2D([], [], color=c, marker=m, lw=2.6, ms=5.5, mec="white", label=l) for c, l, m in COL]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.095, right=.93, top=.885, bottom=.145, hspace=.42)
    for e in ("png", "pdf"):
        fig.savefig(out / f"fig7_two_rolls.{e}", dpi=220)


if __name__ == "__main__":
    main()
