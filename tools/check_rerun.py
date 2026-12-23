"""Compare rerun stage 1-3 tables with the committed ones, and import every script.

Run in a scratch clone, never in the main folder (stages 1-3 overwrite their outputs):
  python tools\\check_rerun.py <folder with the committed outputs>
Never runs s11_test.py. Rows of the earlier course models are skipped: their predictions are not in this repo.
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ref = Path(sys.argv[1])
bad = 0


def compare(rel, keys, keep=None):
    global bad
    a, b = pd.read_csv(ref / rel), pd.read_csv(Path("outputs") / rel)
    if keep:
        a, b = a[keep(a)], b[keep(b)]
    m = a.merge(b, on=keys, suffixes=("_old", "_new"), how="outer", indicator=True)
    miss = int((m._merge != "both").sum())
    worst = 0.0
    for c in a.columns.difference(keys):
        if c in b.columns and pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            x, y = m[c + "_old"].to_numpy(float), m[c + "_new"].to_numpy(float)
            both = m._merge.eq("both").to_numpy()
            if (np.isnan(x) != np.isnan(y))[both].any():
                miss += 1
            d = np.abs(x - y)[both]
            worst = max(worst, float(np.nanmax(d)) if np.isfinite(d).any() else 0.0)
    ok = miss == 0 and worst < 1e-6 and len(a) > 0
    bad += not ok
    print(f"{'OK  ' if ok else 'DIFF'} {rel}: {len(a)} rows, {miss} unmatched, largest difference {worst:.2e}")


not_old = lambda d: ~d["model"].astype(str).str.contains("frozen")
compare("stage2/summary_rolling.csv", ["model", "group"], not_old)
compare("stage3/summary.csv", ["base", "part", "model", "group"], lambda d: d["base"].str.startswith("floor"))

sys.path.insert(0, "src")
for p in sorted(Path("src").glob("*.py")):
    try:
        importlib.import_module(p.stem)
    except Exception as e:  # report every failure
        bad += 1
        print(f"IMPORT FAILED {p.name}: {type(e).__name__}: {e}")
print("CHECK PASSED" if bad == 0 else f"CHECK FOUND {bad} PROBLEM(S)")
sys.exit(bad > 0)
