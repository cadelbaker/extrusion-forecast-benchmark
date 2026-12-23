"""Stage 14: is the target a calculated value?

Run:  python src\\s14_target_formula.py      Needs stage 1. Uses only the fit rows of fold 0 (the training split).
Checks h = h_set * m / m_set and m = throughput * 1000 / 60 / haul-off speed at the forecast time.
Writes outputs\\stage14\\target_formula.csv and formula_tag_ranks.csv.
"""
import json

import joblib
import numpy as np
import pandas as pd

import v2_common as V

T = {"h_set": "ST110_VAREx_0_SDickeSoll", "m": "ST110_VAREx_0_Dos_0_IstLMGewicht", "m_set": "ST110_VAREx_0_SollLM",
     "throughput": "ST110_VAREx_0_GesamtDS", "haul_off_set": "ST112_VARAbzug_1_SollSpeed"}


def main():
    out = V.stage_dir("stage14")
    base = joblib.load(V.ART2 / "base.joblib")
    f0 = joblib.load(V.ART2 / "folds" / "fold0.joblib")
    idx = f0["idx"]["fit"]
    X = base["X"].iloc[idx]
    me = base["meta"].iloc[idx]
    h = me["y_now"].to_numpy(float)
    x = {k: X[c].to_numpy(float) for k, c in T.items()}
    reg = f0["regime_now"][idx]
    run = h > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        hf = x["h_set"] * x["m"] / x["m_set"]
        mf = x["throughput"] * 1000 / 60 / x["haul_off_set"]
    ok = run & np.isfinite(hf)
    okm = run & np.isfinite(mf) & np.isfinite(x["m"]) & (x["m"] > 0)
    e = np.abs(h - hf)
    has = np.isfinite(h) & np.isfinite(x["m"])
    seg = me["segment"].to_numpy()
    start = np.r_[False, (h[1:] > 0) & (h[:-1] == 0) & (seg[1:] == seg[:-1])]
    st = run & (reg == "steady")
    R = {"fit rows": len(h), "running rows (thickness now > 0)": run.sum(), "running rows with the formula defined": ok.sum(),
         "thickness: share within 0.1 um": (e[ok] <= 0.1 + 1e-9).mean(), "thickness: share within 1%": (e[ok] <= 0.01 * h[ok]).mean(),
         "thickness: R2": 1 - ((h[ok] - hf[ok]) ** 2).sum() / ((h[ok] - h[ok].mean()) ** 2).sum(),
         "weight per meter: share within 1% of throughput / haul-off setpoint": (np.abs(x["m"] - mf)[okm] <= 0.01 * x["m"][okm]).mean(),
         "rows where (thickness = 0) differs from (m = 0)": ((h == 0) != (x["m"] == 0))[has].sum(),
         "line starts": start.sum(), "first row after a start: median thickness / setpoint": np.nanmedian((h / x["h_set"])[start]),
         "first row after a start: median haul-off setpoint (m/min)": np.nanmedian(x["haul_off_set"][start]),
         "steady running: median haul-off setpoint (m/min)": np.nanmedian(x["haul_off_set"][st])}
    r = pd.DataFrame({"quantity": list(R), "value": [float(v) for v in R.values()]})
    r.to_csv(out / "target_formula.csv", index=False)
    print(r.to_string())
    rows = []
    for k in [1, 2, 3, 4, 5, "final"]:
        p = V.ART2 / ("stage11" if k == "final" else f"stage4/fold{k}") / "feature_rank.json"
        L = json.loads(p.read_text())
        rows.append({"fold": k, **{n: L.index(c) + 1 if c in L else np.nan for n, c in T.items()}})
    q = pd.DataFrame(rows)
    q.to_csv(out / "formula_tag_ranks.csv", index=False)
    print(q)
    V.save_run_config(out, "s14_target_formula.py", {"tags": T})


if __name__ == "__main__":
    main()
