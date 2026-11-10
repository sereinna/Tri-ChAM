"""Final dataset schema, portable resource paths and monomer vocabulary."""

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
        raise ValueError("sequence_json must be a non-empty JSON list of monomer names")
    return tokens


def validate_data(frame, require_labels=False):
    frame = frame.copy()
    required = {"smiles", "sequence_json"} | (
        {"label", "split"} if require_labels else set()
    )
    if not required.issubset(frame):
        raise ValueError(f"Missing columns: {sorted(required - set(frame))}")
    if frame.empty:
        raise ValueError("The input table is empty")
    if "uid" not in frame:
        frame["uid"] = [str(index) for index in range(len(frame))]
    if frame.uid.duplicated().any():
        raise ValueError("Duplicate uid values")
    if "label" in frame:
        frame["label"] = pd.to_numeric(frame.label, errors="raise")
        if not frame.label.isin([0, 1]).all():
            raise ValueError("Labels must be 0 or 1")
    if "split" in frame and not frame.split.isin(["train", "validation", "test"]).all():
        raise ValueError("split must be train, validation or test")
    frame.sequence_json.map(parse_tokens)
    if require_labels:
        identities = []
        for smiles in frame.smiles:
            molecule = Chem.MolFromSmiles(smiles)
            if (
                molecule is None
                or molecule.GetNumAtoms() == 0
                or len(Chem.GetMolFrags(molecule)) != 1
            ):
                raise ValueError("SMILES must describe one valid molecule")
            identities.append(Chem.MolToSmiles(molecule, isomericSmiles=True))
        if (
            pd.DataFrame({"identity": identities, "split": frame.split})
            .groupby("identity")
            .split.nunique()
            .max()
            > 1
        ):
            raise ValueError("The same molecular identity occurs in different splits")
    return frame


def read_data(path, require_labels=False):
    """Read a molecule table and validate its labels, tokens and split roles."""
    frame = pd.read_csv(path, dtype={"uid": str}, keep_default_na=False)
    return validate_data(frame, require_labels)
