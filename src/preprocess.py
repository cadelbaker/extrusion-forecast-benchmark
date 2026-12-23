from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ingest import load_data
from regime_labels import label_regimes
from rolling import add_rolling, rolling_columns
from segments import add_segments


def horizon_steps(cfg):
    step, dt = cfg["data"]["sampling_minutes"], cfg["horizon"]["delta_t_minutes"]
    if dt % step:
        raise ValueError("delta_t_minutes must be a multiple of sampling_minutes")
    return dt // step


def embargo_minutes(cfg):
    e = cfg["split"].get("embargo_minutes")
    if e:
        return e
    windows = cfg["features"].get("rolling_minutes") or []
    return cfg["horizon"]["delta_t_minutes"] + (max(windows) if windows else 0)


def feature_columns(df, cfg):
    drop = ({cfg["data"]["time_col"], cfg["data"]["target"], "segment", "segment_ok", "regime"}
            | set(cfg["features"]["exclude"]))
    return [c for c in df.columns if c not in drop]


def make_supervised(df, cfg):
    """Features at t; target = the observation nearest to t + delta_t in the same segment."""
    tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
    dt = pd.Timedelta(minutes=cfg["horizon"]["delta_t_minutes"])
    tol = pd.Timedelta(minutes=cfg["horizon"]["target_tolerance_minutes"])
    feats = feature_columns(df, cfg)

    df = df.copy()
    df["regime"] = label_regimes(df, cfg)
    df[feats] = df[feats].astype("float32")
    # causal forward-fill inside each segment only; the target is never filled
    df[feats] = df.groupby("segment")[feats].ffill()
    cols = rolling_columns(cfg, feats)
    if cols:
        new = add_rolling(df, cols, cfg["features"]["rolling_minutes"], tc)
        df = pd.concat([df, new], axis=1)
        feats = feats + list(new.columns)
    df = df.copy()

    left = pd.DataFrame({"_i": df.index, "segment": df["segment"].to_numpy(),
                         "t_want": (df[tc] + dt).to_numpy()})
    right = (df[[tc, "segment", y, "regime"]]
             .rename(columns={tc: "t_target", y: "y_target", "regime": "regime_target"})
             .sort_values("t_target"))
    m = pd.merge_asof(left.sort_values("t_want"), right, left_on="t_want",
                      right_on="t_target", by="segment", direction="forward",
                      tolerance=tol).set_index("_i")

    df["y_target"] = m["y_target"]
    df["regime_target"] = m["regime_target"]
    df["lag_minutes"] = (m["t_target"] - df[tc]).dt.total_seconds() / 60
    df = df.rename(columns={y: "y_now", "regime": "regime_now"})
    ok = df["segment_ok"] & df["y_target"].notna()
    return df.loc[ok].reset_index(drop=True), feats


def split_by_time(sup, cfg):
    """Chronological split with an embargo gap before each boundary."""
    tc = cfg["data"]["time_col"]
    sp = cfg["split"]
    n = len(sup)
    b1 = sup[tc].iloc[int(n * sp["train"])]
    b2 = sup[tc].iloc[int(n * (sp["train"] + sp["val"]))]
    emb = pd.Timedelta(minutes=embargo_minutes(cfg))
    t = sup[tc]
    parts = {
        "train": sup[t < b1 - emb],
        "val": sup[(t >= b1) & (t < b2 - emb)],
        "test": sup[t >= b2],
    }
    return parts, {"train_end": b1, "val_end": b2, "embargo": emb}


def fit_preprocessor(train, feats):
    """Everything here is learned from the training split only."""
    X = train[feats]
    keep = [c for c in feats if X[c].nunique(dropna=True) > 1]
    med = X[keep].median()
    scaler = StandardScaler().fit(X[keep].fillna(med))   # used by the ANN only
    return {"features": keep, "median": med, "scaler": scaler}


def transform(part, prep):
    return part[prep["features"]].fillna(prep["median"]).astype("float32").reset_index(drop=True)


def unseen_share(parts, cfg):
    res = {}
    for col in cfg["regimes"]["recipe_cols"]:
        seen = set(parts["train"][col].dropna().unique())
        for name in ("val", "test"):
            res[f"{col} {name}"] = float((~parts[name][col].isin(seen)).mean())
    return res


def prepare(cfg):
    tc = cfg["data"]["time_col"]
    dt = cfg["horizon"]["delta_t_minutes"]
    art = Path(cfg["artifacts"]["dir"]) / f"dt{dt}"
    out = Path(cfg["outputs"]["dir"])
    (art / "splits").mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)

    df = add_segments(load_data(cfg), cfg)
    sup, feats = make_supervised(df, cfg)
    print("actual lag (minutes), counts:\n",
          sup["lag_minutes"].round().value_counts().sort_index())
    parts, info = split_by_time(sup, cfg)
    prep = fit_preprocessor(parts["train"], feats)

    rows = []
    for name, part in parts.items():
        part = part.reset_index(drop=True)
        joblib.dump(
            {"X": transform(part, prep), "y": part["y_target"],
             "meta": part[[tc, "segment", "y_now", "regime_now",
                           "regime_target", "lag_minutes"]]},
            art / "splits" / f"{name}.joblib", compress=3)
        rows.append({"split": name, "rows": len(part), "start": part[tc].min(),
                     "end": part[tc].max(), **part["regime_target"].value_counts().to_dict()})
    joblib.dump({"prep": prep, "info": info, "config": cfg}, art / "preprocess.joblib")

    report = pd.DataFrame(rows)
    report.to_csv(out / f"split_report_dt{dt}.csv", index=False)
    print("delta_t (min):", dt, "| embargo (min):", info["embargo"].total_seconds() / 60)
    print("train/val boundary:", info["train_end"], "| val/test boundary:", info["val_end"])
    print("features kept after train-only screening:", len(prep["features"]), "of", len(feats))
    print(report.to_string(index=False))
    for key, v in unseen_share(parts, cfg).items():
        print(f"unseen setpoint share, {key}: {v:.3f}")