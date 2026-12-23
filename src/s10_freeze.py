"""Stage 10: freeze the finalists before the test set is touched (pre-registration record).

Run:  .venv\\Scripts\\python.exe src\\s10_freeze.py           (after stage 9)
      .venv\\Scripts\\python.exe src\\s10_freeze.py --quick   (reads stage9_quick; pipeline check only)
Writes outputs\\stage10\\finalists.json and finalists.csv. The runner commits them to git BEFORE stage 11 runs,
so the commit time proves the list was fixed without test results. Uses rolling-origin results (folds 1-5) only.

Rule, written before any stage-9 result was seen:
  primary          the forecast with the lowest mean eval CRPS over folds 1-5 among all stage-9 candidates
  floor            the stage-2 hybrid floor (no learned model): the reference every claim is made against
  ngb_alone        NGBoost alone (model|ngb_g1): the model of the class paper
  lgb_alone        LightGBM alone (model|lgb_g0): the frozen comparison model's design
  best_single      the best single learned model used alone (family "model")
  best_mixture     the best floor mixture of a single model (family "mix")
  best_ensemble    the best forecast that uses an ensemble (vinc_*)
Duplicates collapse to one entry that keeps every role. Hypotheses on the test set:
  H1 (primary)     primary vs floor, CRPS, all scored rows
  H2 (secondary)   primary vs each other finalist, CRPS, all scored rows
  Holm correction over H1 and H2 together (DM test, Newey-West); 95% block-bootstrap intervals for every difference.
  Group results (running, changing, unchanged, by regime) are reported as descriptive, without tests.
"""
import argparse
import json
import subprocess
from datetime import datetime, timezone

import pandas as pd

import v2_common as V

ROLES = ["primary", "floor", "ngb_alone", "lgb_alone", "best_single", "best_mixture", "best_ensemble"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    src = V.OUT / ("stage9_quick" if args.quick else "stage9") / "candidates.csv"
    out = V.stage_dir("stage10_quick" if args.quick else "stage10")
    if V.TEST_LOG.exists() and not args.quick:
        raise SystemExit(f"{V.TEST_LOG} exists: a model has already been scored on the test set, so a freeze now would not be "
                         "a pre-registration. Stopping.")
    c = pd.read_csv(src).sort_values("mean_crps").reset_index(drop=True)
    fam = c.family.to_numpy()

    def best(mask):
        sub = c[mask]
        return None if sub.empty else sub.iloc[0].forecast
    pick = {"primary": c.iloc[0].forecast, "floor": "floor",
            "ngb_alone": "model|ngb_g1" if "model|ngb_g1" in set(c.forecast) else None,
            "lgb_alone": "model|lgb_g0" if "model|lgb_g0" in set(c.forecast) else None,
            "best_single": best(fam == "model"), "best_mixture": best(fam == "mix"),
            "best_ensemble": best(c.forecast.str.contains("vinc").to_numpy())}
    fin = {}
    for role in ROLES:
        f = pick[role]
        if f is not None:
            fin.setdefault(f, []).append(role)
    rows = c[c.forecast.isin(fin)].copy()
    rows["roles"] = [", ".join(fin[f]) for f in rows.forecast]
    rows.to_csv(out / "finalists.csv", index=False)
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    rec = {"frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code_commit_at_freeze": commit,
           "source": str(src), "rule": __doc__.split("Rule, written")[1].split("Hypotheses")[0].strip(),
           "finalists": {f: fin[f] for f in rows.forecast}, "primary": pick["primary"],
           "hypotheses": {"H1": [pick["primary"], "floor"],
                          "H2": [[pick["primary"], f] for f in rows.forecast if f not in (pick["primary"], "floor")]},
           "metric": "crps_grid, all scored rows", "test": "Diebold-Mariano (Newey-West), Holm over H1 + H2",
           "intervals": "95% percentile block bootstrap, 200-row blocks, 1,000 resamples, seed 42",
           "rolling_mean_crps": dict(zip(rows.forecast, rows.mean_crps.round(4)))}
    (out / "finalists.json").write_text(json.dumps(rec, indent=2))
    V.save_run_config(out, "s10_freeze.py", {"source": str(src)})
    print(json.dumps(rec["finalists"], indent=2))
    print(f"primary: {rec['primary']}  ->  wrote {out / 'finalists.json'}")


if __name__ == "__main__":
    main()
