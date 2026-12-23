import numpy as np
import pandas as pd


def label_regimes(df, cfg):
    """Row-wise regime label from the target and setpoint (rules fixed in config)."""
    tc, y = cfg["data"]["time_col"], cfg["data"]["target"]
    rg = cfg["regimes"]
    off = rg["off_threshold"]
    g = df.groupby("segment")
    prev_y = g[y].shift(1)
    startup_ev = (prev_y <= off) & (df[y] > off)
    recipe_ev = pd.Series(False, index=df.index)
    for col in rg["recipe_cols"]:
        d = g[col].diff().abs()
        recipe_ev |= (d > rg["recipe_tol"]) & (prev_y > off) & (df[y] > off)

    def minutes_since(mask):
        last = df[tc].where(mask).groupby(df["segment"]).ffill()
        return (df[tc] - last).dt.total_seconds() / 60

    since_start = minutes_since(startup_ev)
    since_recipe = minutes_since(recipe_ev)
    label = np.where(df[y].isna(), "missing",
            np.where(df[y] <= off, "off",
            np.where(since_start <= rg["startup_minutes"], "startup",
            np.where(since_recipe <= rg["recipe_change_minutes"], "recipe_change", "steady"))))
    return pd.Series(label, index=df.index, name="regime")