"""Stage 18: where on each roll the reported thickness was outside +/-2, 5 and 10% of the setpoint, by regime.

Run:  .venv\\Scripts\\python.exe src\\s18_roll_map.py      Needs stages 1 and 11 (regime labels). Seconds; no model, no forecast.
Descriptive: uses only the logged thickness, setpoint and winder length counters (ActLen, PrevLen) for the full year.
Writes outputs\\stage18\\summary_by_regime.csv, rolls_summary.csv, ranges_2pct.csv, ranges_5pct.csv and roll_map.png.
Rules: a reading stands for the film wound since the previous reading (about 130 s). Consecutive readings outside the band on the
same roll form one range. Rows with the line off are left out (no film). The setpoint is the one in force at the reading.
Limits: the thickness is calculated by the controller, not measured; the travel time from die to winder is not recorded, so a
position at the winder left the die earlier; ranges are no finer than one reading.
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V

FT, BANDS, RUN = 3.28084, (0.02, 0.05, 0.10), ["steady", "recipe_change", "startup"]


def load():
    b = joblib.load(V.ART2 / "base.joblib")
    X, M = b["X"], b["meta"].reset_index(drop=True)
    f = V.load_fold(5, need_X=False)
    T = joblib.load(V.ART2 / "stage11" / "final_forecasts.joblib")["meta"]
    A = pd.concat([f[p]["meta"] for p in ("fit", "cal", "eval")] + [T]).drop_duplicates(["Datum", "segment"])
    D = M[["Datum", "segment", "y_now"]].merge(A[["Datum", "segment", "regime_now", "setpoint"]], how="left", on=["Datum", "segment"])
    for w in ("113", "114"):
        D["act" + w], D["prev" + w] = X[f"ST{w}_VARActLen"].to_numpy(float), X[f"ST{w}_VARPrevLen"].to_numpy(float)
    D["speed"] = X["ST112_VARAbzug_1_SollSpeed"].to_numpy(float)
    D["run"] = D.regime_now.isin(RUN) & (D.setpoint > 0) & D.y_now.notna()
    D["dev"] = np.where(D.run, D.y_now / D.setpoint - 1, np.nan)
    return D


def pieces(D, w):
    """One line per stretch of film on a roll: (row, roll, start m, end m). A roll change inside a reading gives two."""
    a, p, seg = D["act" + w].to_numpy(), D["prev" + w].to_numpy(), D["segment"].to_numpy()
    out, roll = [], 0
    for i in range(1, len(D)):
        new = seg[i] != seg[i - 1]
        d = a[i] - a[i - 1]
        if new or d < -20:
            if not new and p[i] >= a[i - 1] and p[i] - a[i - 1] < 500:
                out.append((i, roll, a[i - 1], p[i]))
            roll += 1
            if not new and 0 < a[i] < 500:
                out.append((i, roll, 0.0, a[i]))
        elif 0 < d < 500:
            out.append((i, roll, a[i - 1], a[i]))
    P = pd.DataFrame(out, columns=["row", "roll", "m0", "m1"])
    P["winder"] = {"113": 1, "114": 2}[w]
    return P.merge(D[["Datum", "regime_now", "setpoint", "y_now", "dev", "run"]], left_on="row", right_index=True).query("run")


def ranges(P, band):
    P = P.sort_values(["winder", "row", "m0"]).reset_index(drop=True)
    bad = P.dev.abs() > band + 1e-6
    brk = (P.winder != P.winder.shift()) | (P.roll != P.roll.shift()) | (P.row - P.row.shift() > 1) | (~bad.shift(fill_value=False))
    P["rid"] = brk.cumsum()
    g = P[bad].groupby("rid")
    R = g.agg(winder=("winder", "first"), roll=("roll", "first"), start_time=("Datum", "first"), end_time=("Datum", "last"), ft_start=("m0", "min"), ft_end=("m1", "max"),
              readings=("row", "nunique"), regime=("regime_now", lambda s: " + ".join(dict.fromkeys(s))), setpoint_um=("setpoint", "last"),
              lowest_pct=("dev", "min"), highest_pct=("dev", "max")).reset_index(drop=True)
    R[["ft_start", "ft_end"]] *= FT
    R["length_ft"] = R.ft_end - R.ft_start
    R[["lowest_pct", "highest_pct"]] *= 100
    return R.round({"ft_start": 0, "ft_end": 0, "length_ft": 0, "lowest_pct": 1, "highest_pct": 1, "setpoint_um": 1})


def main():
    out, D = V.stage_dir("stage18"), load()
    P = pd.concat([pieces(D, w) for w in ("113", "114")], ignore_index=True)
    P["ft"] = (P.m1 - P.m0) * FT
    r = D[D.run]
    S = []
    for g in RUN + ["all running"]:
        a, q = (r, P) if g == "all running" else (r[r.regime_now == g], P[P.regime_now == g])
        c = {"regime": g, "readings": len(a), "share_of_film": q.ft.sum() / P.ft.sum()}
        for b in BANDS:
            c[f"readings_out_{b:.0%}"] = (a.dev.abs() > b + 1e-6).mean()
            c[f"film_out_{b:.0%}"] = q.ft[q.dev.abs() > b + 1e-6].sum() / q.ft.sum()
            c[f"share_of_out_film_{b:.0%}"] = q.ft[q.dev.abs() > b + 1e-6].sum() / P.ft[P.dev.abs() > b + 1e-6].sum()
        S.append(c)
    S = pd.DataFrame(S)
    S.to_csv(out / "summary_by_regime.csv", index=False)
    rl = P.groupby(["winder", "roll"]).agg(ft=("ft", "sum"), **{f"out{int(b*100)}": ("dev", lambda s, b=b: (s.abs() > b + 1e-6).any()) for b in BANDS})
    rl = rl[rl.ft > 500]
    RS = {"rolls_over_500ft": len(rl), "median_roll_ft": rl.ft.median(), **{f"rolls_with_any_out_{int(b*100)}pct": rl[f"out{int(b*100)}"].mean() for b in BANDS}}
    for b in (0.02, 0.05):
        R = ranges(P, b)
        R.to_csv(out / f"ranges_{int(b*100)}pct.csv", index=False)
        RS |= {f"ranges_{int(b*100)}pct": len(R), f"median_range_ft_{int(b*100)}pct": R.length_ft.median()}
        print(R.regime.value_counts().head(8).to_string(), "\n", R.groupby("regime").length_ft.median().round(0).loc[RUN].to_dict())
    pd.Series(RS).to_csv(out / "rolls_summary.csv", header=False)
    P.to_pickle("/tmp/P.pkl") if __import__("os").path.isdir("/tmp") else None
    print(S.round(4).T.to_string(), "\n", RS)
    t = P.ft.sum() / FT
    print("film m per winder-reading check: total km", round(t / 1000), " speed x time km (both winders)", round(2 * r.speed.sum() * 130 / 60 / 1000))


if __name__ == "__main__":
    main()
