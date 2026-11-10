import json
from functools import lru_cache
from pathlib import Path

import pandas as pd
from rdkit import Chem

DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=1)
def monomer_table():
    return pd.read_csv(DATA_DIRECTORY / "monomers.csv", keep_default_na=False)


def vocabulary():
    return dict(zip(monomer_table().token, monomer_table().token_id.astype(int)))


def parse_tokens(value):
    tokens = json.loads(value)
    if (
        not isinstance(tokens, list)
        or not tokens
        or not all(isinstance(token, str) and token for token in tokens)
    ):
        raise ValueError("Invalid sequence_json")
    return tokens


def validate_data(frame, require_labels=False):
    frame = frame.copy()
    if frame.empty:
        raise ValueError("Empty data")
    if "uid" not in frame:
        frame["uid"] = [str(index) for index in range(len(frame))]
    if "label" in frame:
        frame["label"] = pd.to_numeric(frame.label, errors="raise")
        if not frame.label.isin([0, 1]).all():
            raise ValueError("Invalid labels")
    if "split" in frame and not frame.split.isin(["train", "validation", "test"]).all():
        raise ValueError("Invalid split")
    if require_labels:
        identities = []
        for smiles in frame.smiles:
            molecule = Chem.MolFromSmiles(smiles)
            if (
                molecule is None
                or molecule.GetNumAtoms() == 0
                or len(Chem.GetMolFrags(molecule)) != 1
            ):
                raise ValueError("Invalid SMILES")
            identities.append(Chem.MolToSmiles(molecule, isomericSmiles=True))
        if (
            pd.DataFrame({"identity": identities, "split": frame.split})
            .groupby("identity")
            .split.nunique()
            .max()
            > 1
        ):
            raise ValueError("Molecule overlaps across splits")
    return frame


def read_data(path, require_labels=False):
    frame = pd.read_csv(path, dtype={"uid": str}, keep_default_na=False)
    return validate_data(frame, require_labels)
