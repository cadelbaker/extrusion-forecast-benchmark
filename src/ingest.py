import os

import pandas as pd
import yaml


def load_config(path="config.yaml"):
    path = os.environ.get("EXTRUSION_CONFIG", path)
    with open(path) as f:
        return yaml.safe_load(f)


def load_data(cfg):
    df = pd.read_csv(cfg["data"]["path"])
    tc = cfg["data"].get("time_col")
    if tc:
        df[tc] = pd.to_datetime(df[tc], format=cfg["data"]["date_format"])
        df = df.sort_values(tc).reset_index(drop=True)
    return df

