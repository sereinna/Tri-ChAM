from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=1)
def monomer_table():
    return pd.read_csv(DATA_DIRECTORY / "monomers.csv", keep_default_na=False)


def vocabulary():
    return dict(zip(monomer_table().token, monomer_table().token_id.astype(int)))


def prepare_data(frame):
    frame = frame.copy()
    if "uid" not in frame:
        frame["uid"] = [str(index) for index in range(len(frame))]
    if "label" in frame:
        frame["label"] = pd.to_numeric(frame.label)
    return frame


def read_data(path):
    return prepare_data(pd.read_csv(path, dtype={"uid": str}, keep_default_na=False))
