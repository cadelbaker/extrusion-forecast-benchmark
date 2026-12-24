"""Stage 20: facts quoted in the Discussion on why predicting the regime helps. Descriptive; nothing is fitted.
Run: .venv\\Scripts\\python.exe src\\s20_paper_facts.py   Writes outputs\\stage20\\facts.csv, startup_by_minute.csv, classifier_gain.csv, probability_check.csv
Thickness facts use rows before the test month. Classifier facts use folds 1-5."""
import joblib
import numpy as np
import pandas as pd
import v2_common as V
from s18_roll_map import load


def main():
    out, D = V.stage_dir("stage20"), load()
    D = D[D.Datum < "2019-05-22"]
    r = D[D.run]
    s = r[r.regime_now == "steady"].dev
    st = (D.regime_now.eq("startup") & ~D.regime_now.shift().eq("startup"))
    ep = st.cumsum()
    days = (D.Datum.max() - D.Datum.min()).days
    F = {"steady_rows": len(s), "steady_within_1pct": (s.abs() <= .01 + 1e-6).mean(), "steady_dev_p2.5": s.quantile(.025), "steady_dev_p97.5": s.quantile(.975), "steady_beyond_10pct": (s.abs() > .1).mean(),
         "startups": int(st.sum()), "days": days, "startups_per_day": st.sum() / days}
    u = r[r.regime_now == "startup"].copy()
    u["ep"] = ep[u.index]
    u["min"] = u.groupby("ep").cumcount() * 130 / 60
    first = u[u["min"] == 0]
    F |= {"first_reading_median_ratio": (first.dev + 1).median(), "first_speed_median": first.speed.median(), "steady_speed_median": r[r.regime_now == "steady"].speed.median()}
    pd.Series(F).to_csv(out / "facts.csv", header=False)
    T = u.groupby(pd.cut(u["min"], [-1, 10, 15, 20, 30, 60])).dev.agg(rows="size", beyond_10pct=lambda x: (x.abs() > .1).mean())
    T.to_csv(out / "startup_by_minute.csv")
    G = []
    for k in range(1, V.n_folds()):
        g = joblib.load(V.ART2 / "stage5" / f"fold{k}_proba.joblib")["gain"]["full"]
        G.append(g / g.sum())
    g = pd.concat(G, axis=1).fillna(0).mean(axis=1).sort_values(ascending=False)
    g.to_csv(out / "classifier_gain.csv")
    b = pd.read_csv(V.stage_dir("stage15") / "by_probability_bin.csv")
    b.iloc[:, :3].to_csv(out / "probability_check.csv", index=False)
    print({k: round(float(v), 4) for k, v in F.items()}, T.round(3), g.head(8).round(3), b.iloc[:, :3].round(3), sep="\n")


if __name__ == "__main__":
    main()
