"""Stage 6 check: are the seed-42 predictions copied from stage 4 the same as a fresh fit today?

Run:  .venv\\Scripts\\python.exe src\\s6_verify42.py                      (fold 1, one LightGBM and one NGBoost cell; about 10 minutes)
      .venv\\Scripts\\python.exe src\\s6_verify42.py --folds 1 5 --cells lgb__gate0__all+state
Refits each cell with seed 42 and the stage-4 default settings into memory (nothing in artifacts_v2 is
overwritten), compares the cal and eval quantiles with artifacts_v2\\stage4\\fold{k}\\<cell>__default.joblib,
and writes outputs\\stage6\\verify_seed42.csv plus a pip freeze of the current environment. No test data.
Verdicts: "identical" (max |difference| < 1e-4 um, float32 storage), "close" (eval CRPS within 0.001),
otherwise "different".
"""
import argparse
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s4_factorial import STATE, rank_features, run_cell, state_features
from s6_seeds import parse_cell

CELLS = ["lgb__gate1__all+state", "ngb__gate1__top100"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1])
    ap.add_argument("--cells", nargs="+", default=CELLS)
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 is the frozen split (test set); this check runs on folds 1-5 only.")
    if V.SEED != 42:
        raise SystemExit("v2_common.SEED is not 42")
    out, s4 = V.stage_dir("stage6"), V.ART2 / "stage4"
    rows = []
    for k in args.folds:
        f = V.load_fold(k)
        st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
        D = {"X": {p: pd.concat([f[p]["X"], st[p]], axis=1) for p in V.FOLD_PARTS},
             "y": {p: f[p]["y"] for p in V.FOLD_PARTS},
             "sp": {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS},
             "regime": {p: f[p]["meta"]["regime_now"].to_numpy() for p in V.FOLD_PARTS},
             "ok": {p: V.scored_mask(f[p]["meta"]) for p in V.FOLD_PARTS}}
        base_cols = list(f["fit"]["X"].columns)
        tr_i, es_i = V.es_split(len(D["y"]["fit"]))
        ranked = rank_features(f["fit"]["X"], D["y"]["fit"] - D["sp"]["fit"], tr_i, es_i, s4 / f"fold{k}" / "feature_rank.json")
        D["cols"] = {"top100": ranked[:100], "all": base_cols, "all+state": base_cols + STATE}
        ye, oke = D["y"]["eval"], D["ok"]["eval"]
        for c in args.cells:
            old = joblib.load(s4 / f"fold{k}" / f"{c}__default.joblib")
            learner, gate, feat = parse_cell(c)
            Q, info = run_cell(learner, gate, feat, "default", D, 0, False, 42)
            new = {p: Q[p].astype("float32").astype(float) for p in ("cal", "eval")}
            o = {p: np.asarray(old[f"{p}_q"], float) for p in ("cal", "eval")}
            d = {p: np.nanmax(np.abs(new[p] - o[p])) for p in ("cal", "eval")}
            c_old = V.crps_quantiles(ye[oke], V.clean_q(o["eval"])[oke], V.TAUS).mean()
            c_new = V.crps_quantiles(ye[oke], V.clean_q(new["eval"])[oke], V.TAUS).mean()
            it_old = {g: v["iters"] for g, v in old["info"].items()}
            it_new = {g: v["iters"] for g, v in info.items()}
            verdict = "identical" if max(d.values()) < 1e-4 else ("close" if abs(c_new - c_old) < 1e-3 else "different")
            rows.append({"fold": k, "cell": c, "max_abs_diff_cal": d["cal"], "max_abs_diff_eval": d["eval"],
                         "eval_crps_stage4": c_old, "eval_crps_refit": c_new, "same_iterations": it_old == it_new, "verdict": verdict})
            print(rows[-1], flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(out / "verify_seed42.csv", index=False)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (out / "pip_freeze.txt").write_text(freeze)
    V.save_run_config(out, "s6_verify42.py", {"folds": args.folds, "cells": args.cells})
    pd.set_option("display.width", 200)
    print("\n" + R.to_string(index=False))


if __name__ == "__main__":
    main()
