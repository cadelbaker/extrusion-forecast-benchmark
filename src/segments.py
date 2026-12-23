import pandas as pd


def add_segments(df, cfg):
    """Label continuous segments; a gap over max_gap_minutes starts a new one."""
    tc = cfg["data"]["time_col"]
    out = df.copy()
    gap = out[tc].diff() > pd.Timedelta(minutes=cfg["data"]["max_gap_minutes"])
    out["segment"] = gap.cumsum()
    size = out.groupby("segment")[tc].transform("size")
    out["segment_ok"] = size >= cfg["data"]["min_segment_rows"]
    return out


def train_rows(df, cfg):
    """Mask for the chronological training portion (first train fraction of rows)."""
    n_train = int(len(df) * cfg["split"]["train"])
    mask = pd.Series(False, index=df.index)
    mask.iloc[:n_train] = True
    return mask