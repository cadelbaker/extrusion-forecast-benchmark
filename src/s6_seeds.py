"""Stage 6, fitting: the leading default cells refitted with several seeds on every rolling-origin fold.

Run (resumable: finished fits are skipped; fold 0 / the test set is refused):
  .venv\\Scripts\\python.exe src\\s6_seeds.py --quick       smoke test: fold 5, 2 seeds, small fits, a few minutes
  .venv\\Scripts\\python.exe src\\s6_seeds.py               3 cells x 5 folds x 4 new seeds (seed 42 is the stage-4 fit)
  .venv\\Scripts\\python.exe src\\s6_seeds.py --cells ngb__gate1__all+state     add a cell (this one is slow)
Options: --folds 1 2 3 4 5   --seeds 42 43 44 45 46   --force
Then:  .venv\\Scripts\\python.exe src\\s6_analyze.py

What a seed changes: the learner's own randomness only (LightGBM row and column subsampling; NGBoost
minibatch and column sampling). Rows, early-stopping rows, the feature lists (top100 ranking from stage 4)
and the settings are the stage-4 default ones for every seed, so differences between seeds are fit noise.
Seed 42 is not refitted: its predictions are copied from artifacts_v2\\stage4 (same code, same seed).
Writes artifacts_v2\\stage6\\fold{k}\\<cell>__seed<s>.joblib and outputs\\stage6\\fit_log.csv.
"""
import argparse
import shutil
import time

import joblib
import numpy as np
import pandas as pd

import v2_common as V
from s4_factorial import STATE, rank_features, run_cell, state_features

CELLS = ["lgb__gate0__all+state", "lgb__gate1__all+state", "ngb__gate1__top100"]
SEEDS = [42, 43, 44, 45, 46]
STAGE4_SEED = 42


def parse_cell(c):
    learner, gate, feat = c.split("__")
    return learner, int(gate.replace("gate", "")), feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--cells", nargs="+", default=CELLS, help="learner__gateN__features, default settings")
    ap.add_argument("--quick", action="store_true", help="smoke test: fold 5, seeds 42 and 43, 15,000 rows, few trees")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if V.FINAL_FOLD in args.folds:
        raise SystemExit("fold 0 is the frozen split (test set). Stage 6 runs on folds 1-5 only.")
    if V.SEED != STAGE4_SEED:
        raise SystemExit("v2_common.SEED changed; the stage-4 fits would no longer be the seed-42 fits.")
    folds = [5] if args.quick else args.folds
    seeds = [42, 43] if args.quick else args.seeds
    tag = "stage6_quick" if args.quick else "stage6"
    root, out, s4 = V.ART2 / tag, V.stage_dir(tag), V.ART2 / "stage4"
    V.save_run_config(out, "s6_seeds.py", {"cells": args.cells, "seeds": seeds, "folds": folds, "quick": args.quick,
                                          "settings": "stage-4 default", "seed_42_source": "copied from artifacts_v2/stage4 (not in quick mode)",
                                          "seed_changes": "learner randomness only; rows, early-stopping rows and feature lists fixed"})
    log_path = out / "fit_log.csv"

    def path(k, c, s):
        return root / f"fold{k}" / f"{c}__seed{s}.joblib"
    todo = []
    for k in folds:
        (root / f"fold{k}").mkdir(parents=True, exist_ok=True)
        for c in args.cells:
            for s in seeds:
                src = s4 / f"fold{k}" / f"{c}__default.joblib"
                if s == STAGE4_SEED and not args.quick and src.exists():
                    if args.force or not path(k, c, s).exists():
                        shutil.copyfile(src, path(k, c, s))
                elif args.force or not path(k, c, s).exists():
                    todo.append((k, c, s))
    print(f"{len(todo)} fits to run ({len(folds) * len(args.cells) * len(seeds) - len(todo)} already there)", flush=True)

    t_start, done = time.time(), 0
    for k in folds:
        mine = [(c, s) for kk, c, s in todo if kk == k]
        if not mine:
            continue
        f = V.load_fold(k)
        st = state_features(k, {p: f[p] for p in V.FOLD_PARTS})
        D = {"X": {p: pd.concat([f[p]["X"], st[p]], axis=1) for p in V.FOLD_PARTS},
             "y": {p: f[p]["y"] for p in V.FOLD_PARTS},
             "sp": {p: f[p]["meta"]["setpoint"].to_numpy(float) for p in V.FOLD_PARTS},
             "regime": {p: f[p]["meta"]["regime_now"].to_numpy() for p in V.FOLD_PARTS},
             "ok": {p: V.scored_mask(f[p]["meta"]) for p in V.FOLD_PARTS}}
        base_cols = list(f["fit"]["X"].columns)
        tr_i, es_i = V.es_split(len(D["y"]["fit"]))
        (s4 / f"fold{k}").mkdir(parents=True, exist_ok=True)
        ranked = rank_features(f["fit"]["X"], D["y"]["fit"] - D["sp"]["fit"], tr_i, es_i, s4 / f"fold{k}" / "feature_rank.json")
        D["cols"] = {"top100": ranked[:100], "all": base_cols, "all+state": base_cols + STATE}
        for c, s in mine:
            learner, gate, feat = parse_cell(c)
            t0 = time.time()
            V.SEED = s                                   # the stage-4 fit functions read v2_common.SEED when they are called
            try:
                Q, info = run_cell(learner, gate, feat, "default", D, 0, args.quick, s)
            finally:
                V.SEED = STAGE4_SEED
            sec = time.time() - t0
            joblib.dump({"cell": c, "seed": s, "fold": k, "cal_q": Q["cal"].astype("float32"), "eval_q": Q["eval"].astype("float32"),
                         "info": info}, path(k, c, s), compress=3)
            okc = D["ok"]["cal"]
            crps_cal = float(V.crps_quantiles(D["y"]["cal"][okc], Q["cal"][okc], V.TAUS).mean())
            pd.DataFrame([{"fold": k, "cell": c, "seed": s, "seconds": round(sec, 1), "cal_crps": round(crps_cal, 4),
                           "iters": str({g: (int(np.median(v["iters"])), int(np.max(v["iters"]))) for g, v in info.items()})}]
                         ).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)
            done += 1
            eta = (time.time() - t_start) / done * (len(todo) - done) / 3600
            print(f"fold {k} {c:24s} seed {s}  {sec / 60:6.1f} min  cal CRPS {crps_cal:.3f}  "
                  f"[{done}/{len(todo)}, about {eta:.1f} h left at this pace]", flush=True)
    print("done. Next: .venv\\Scripts\\python.exe src\\s6_analyze.py" + (" --quick" if args.quick else ""))


if __name__ == "__main__":
    main()
