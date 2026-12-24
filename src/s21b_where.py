"""Stage 21b: where the transition-table mixture differs from the QRF mixture on the test month. Reads the two stored forecasts; no new forecast."""
import joblib
import numpy as np
import pandas as pd
import v2_common as V
T = joblib.load(V.ART2 / "stage11" / "final_forecasts.joblib")
q = joblib.load(V.ART2 / "stage11" / "table_mixture.joblib")["q"]
y, me = T["y"], T["meta"]
ok = V.scored_mask(me)
a, b, f = (V.row_scores(y, V.clean_q(x))["crps_grid"] for x in (q, T["finalists"]["mix|qrf"], T["finalists"]["floor"]))
now, tgt = me["regime_now"].to_numpy(), me["regime_target"].to_numpy()
R = []
for n, m in {"off now and at the target": (now == "off") & (tgt == "off"), "running at the target": y > 0, "stops (running now, off at the target)": (now != "off") & (tgt == "off"),
             "steady now and at the target": (now == "steady") & (tgt == "steady"), "off now, running at the target": (now == "off") & (tgt != "off")}.items():
    m = m & ok
    d, lo, hi = V.boot_ci(np.nan_to_num(a - b), m)
    R.append({"rows": n, "n": int(m.sum()), "table_mixture": a[m].mean(), "qrf_mixture": b[m].mean(), "floor": f[m].mean(), "diff": d, "lo": lo, "hi": hi, "share_of_total_difference": (a - b)[m].sum() / (a - b)[ok].sum()})
R = pd.DataFrame(R)
R.to_csv(V.stage_dir("stage21") / "where.csv", index=False)
print(R.round(3).to_string())
