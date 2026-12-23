"""Trailing time-window features. Window = (t - w, t], inside one segment only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def rolling_columns(cfg, feats):
    k = cfg["features"].get("rolling_top_k", 0)
    if not k:
        return []
    path = Path(cfg["features"].get("rolling_columns_file", "artifacts/rolling_columns.json"))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run src/screen_rolling.py first")
    cols = json.loads(path.read_text())
    keep = [c for c in cols if c in set(feats)]
    return keep[:k]


def add_rolling(df, cols, windows, tc, seg_col="segment"):
    n, k = len(df), len(cols)
    t_all = df[tc].to_numpy("datetime64[ns]")
    X_all = df[cols].to_numpy(np.float64)
    out = {}
    for w in windows:
        for stat in ("mean", "std", "delta"):
            out[(w, stat)] = np.full((n, k), np.nan)
    for pos in df.groupby(seg_col, sort=False).indices.values():
        pos = np.sort(pos)
        t, X = t_all[pos], X_all[pos]
        valid = np.isfinite(X)
        X0 = np.where(valid, X, 0.0)
        z = np.zeros((1, k))
        cs = np.vstack([z, np.cumsum(X0, axis=0)])
        cs2 = np.vstack([z, np.cumsum(X0 ** 2, axis=0)])
        cn = np.vstack([z, np.cumsum(valid, axis=0)])
        i = np.arange(len(pos))
        for w in windows:
            span = np.timedelta64(int(round(w * 60 * 1e9)), "ns")
            lo = np.searchsorted(t, t - span, side="right")
            cnt = cn[i + 1] - cn[lo]
            s = cs[i + 1] - cs[lo]
            s2 = cs2[i + 1] - cs2[lo]
            with np.errstate(divide="ignore", invalid="ignore"):
                mean = s / cnt
                var = s2 / cnt - mean ** 2
            std = np.where(cnt >= 2, np.sqrt(np.maximum(var, 0.0)), 0.0)
            out[(w, "mean")][pos] = np.where(cnt > 0, mean, np.nan)
            out[(w, "std")][pos] = std
            out[(w, "delta")][pos] = X - X[lo]
    data = {}
    for (w, stat), arr in out.items():
        for j, c in enumerate(cols):
            data[f"{c}__{stat}{w}"] = arr[:, j].astype("float32")
    return pd.DataFrame(data, index=df.index)