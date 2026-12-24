"""Stage 25 (review item R3): do the main intervals hold with longer bootstrap blocks?

Run:  .venv\\Scripts\\python.exe src\\s25_block_length.py     Needs stages 1, 5, 7, 11, s15, s21. About a minute; nothing is fitted.
POST HOC robustness check. The test month is read only through forecasts already stored and scored by s11_test.py and s21_test_table.py;
no new forecast is scored. Declared before running: blocks of 200 (as in the paper), 400 and 800 rows (7.2, 14.4 and 28.9 h at 130 s a row),
1,000 draws, percentile intervals; QRF mixture and transition-table mixture minus the floor, and one minus the other, folds 1-5 and test,
for all, running, changing and unchanged rows. The 200-row lines must equal the published ones.
Writes outputs\\stage25\\block_length.csv
"""
import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s16_alerts_groups import fold_forecasts

PAIRS = (("mix|qrf", "floor"), ("mix|table", "floor"), ("mix|table", "mix|qrf"))


def main():
    out, parts = V.stage_dir("stage25"), {"folds 1-5": []}
    for k in range(1, V.n_folds()):
        me, y, Q, _ = fold_forecasts(k)
        parts["folds 1-5"].append((me, y, Q))
    T = joblib.load(V.ART2 / "stage11" / "final_forecasts.joblib")
    q = joblib.load(V.ART2 / "stage11" / "table_mixture.joblib")["q"]
    parts["test"] = [(T["meta"].reset_index(drop=True), T["y"], {**T["finalists"], "mix|table": q})]
    R = []
    for tag, P in parts.items():
        J = {n: np.concatenate([np.nan_to_num(V.row_scores(y, V.clean_q(Q[n]))["crps_grid"]) for _, y, Q in P]) for n in ("floor", "mix|qrf", "mix|table")}
        G = [V.groups(me, y) for me, y, _ in P]
        for g in ("all", "running", "changing", "unchanged"):
            m = np.concatenate([x[g] for x in G])
            for a, b in PAIRS:
                for L in (200, 400, 800):
                    d, lo, hi = V.boot_ci(J[a] - J[b], m, block=L)
                    R.append({"set": tag, "group": g, "a": a, "b": b, "block_rows": L, "blocks": int(np.ceil(len(m) / L)), "diff": d, "lo": lo, "hi": hi, "excludes_zero": lo > 0 or hi < 0})
    R = pd.DataFrame(R)
    R.to_csv(out / "block_length.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(3).to_string())


if __name__ == "__main__":
    main()
