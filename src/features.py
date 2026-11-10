import warnings
from argparse import Namespace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDConfig
from rdkit.Chem import ChemicalFeatures, Descriptors, rdFingerprintGenerator
from torch.nn import functional as F

from .chemistry import chemical_features
from .data import monomer_table, parse_tokens, vocabulary

DESCRIPTOR_NAMES = (
    "MaxAbsEStateIndex",
    "MaxEStateIndex",
    "MinAbsEStateIndex",
    "MinEStateIndex",
    "qed",
    "SPS",
    "MolWt",
    "HeavyAtomMolWt",
    "ExactMolWt",
    "NumValenceElectrons",
    "NumRadicalElectrons",
    "MaxPartialCharge",
    "MinPartialCharge",
    "MaxAbsPartialCharge",
    "MinAbsPartialCharge",
    "FpDensityMorgan1",
    "FpDensityMorgan2",
    "FpDensityMorgan3",
    "BCUT2D_MWHI",
    "BCUT2D_MWLOW",
    "BCUT2D_CHGHI",
    "BCUT2D_CHGLO",
    "BCUT2D_LOGPHI",
    "BCUT2D_LOGPLOW",
    "BCUT2D_MRHI",
    "BCUT2D_MRLOW",
    "AvgIpc",
    "BalabanJ",
    "BertzCT",
    "Chi0",
    "Chi0n",
    "Chi0v",
    "Chi1",
    "Chi1n",
    "Chi1v",
    "Chi2n",
    "Chi2v",
    "Chi3n",
    "Chi3v",
    "Chi4n",
    "Chi4v",
    "HallKierAlpha",
    "Ipc",
    "Kappa1",
    "Kappa2",
    "Kappa3",
    "LabuteASA",
    "PEOE_VSA1",
    "PEOE_VSA10",
    "PEOE_VSA11",
    "PEOE_VSA12",
    "PEOE_VSA13",
    "PEOE_VSA14",
    "PEOE_VSA2",
    "PEOE_VSA3",
    "PEOE_VSA4",
    "PEOE_VSA5",
    "PEOE_VSA6",
    "PEOE_VSA7",
    "PEOE_VSA8",
    "PEOE_VSA9",
    "SMR_VSA1",
    "SMR_VSA10",
    "SMR_VSA2",
    "SMR_VSA3",
    "SMR_VSA4",
    "SMR_VSA5",
    "SMR_VSA6",
    "SMR_VSA7",
    "SMR_VSA8",
    "SMR_VSA9",
    "SlogP_VSA1",
    "SlogP_VSA10",
    "SlogP_VSA11",
    "SlogP_VSA12",
    "SlogP_VSA2",
    "SlogP_VSA3",
    "SlogP_VSA4",
    "SlogP_VSA5",
    "SlogP_VSA6",
    "SlogP_VSA7",
    "SlogP_VSA8",
    "SlogP_VSA9",
    "TPSA",
    "EState_VSA1",
    "EState_VSA10",
    "EState_VSA11",
    "EState_VSA2",
    "EState_VSA3",
    "EState_VSA4",
    "EState_VSA5",
    "EState_VSA6",
    "EState_VSA7",
    "EState_VSA8",
    "EState_VSA9",
    "VSA_EState1",
    "VSA_EState10",
    "VSA_EState2",
    "VSA_EState3",
    "VSA_EState4",
    "VSA_EState5",
    "VSA_EState6",
    "VSA_EState7",
    "VSA_EState8",
    "VSA_EState9",
    "FractionCSP3",
    "HeavyAtomCount",
    "NHOHCount",
    "NOCount",
    "NumAliphaticCarbocycles",
    "NumAliphaticHeterocycles",
    "NumAliphaticRings",
    "NumAromaticCarbocycles",
    "NumAromaticHeterocycles",
    "NumAromaticRings",
    "NumHAcceptors",
    "NumHDonors",
    "NumHeteroatoms",
    "NumRotatableBonds",
    "NumSaturatedCarbocycles",
    "NumSaturatedHeterocycles",
    "NumSaturatedRings",
    "RingCount",
    "MolLogP",
    "MolMR",
    "fr_Al_COO",
    "fr_Al_OH",
    "fr_Al_OH_noTert",
    "fr_ArN",
    "fr_Ar_COO",
    "fr_Ar_N",
    "fr_Ar_NH",
    "fr_Ar_OH",
    "fr_COO",
    "fr_COO2",
    "fr_C_O",
    "fr_C_O_noCOO",
    "fr_C_S",
    "fr_HOCCN",
    "fr_Imine",
    "fr_NH0",
    "fr_NH1",
    "fr_NH2",
    "fr_N_O",
    "fr_Ndealkylation1",
    "fr_Ndealkylation2",
    "fr_Nhpyrrole",
    "fr_SH",
    "fr_aldehyde",
    "fr_alkyl_carbamate",
    "fr_alkyl_halide",
    "fr_allylic_oxid",
    "fr_amide",
    "fr_amidine",
    "fr_aniline",
    "fr_aryl_methyl",
    "fr_azide",
    "fr_azo",
    "fr_barbitur",
    "fr_benzene",
    "fr_benzodiazepine",
    "fr_bicyclic",
    "fr_diazo",
    "fr_dihydropyridine",
    "fr_epoxide",
    "fr_ester",
    "fr_ether",
    "fr_furan",
    "fr_guanido",
    "fr_halogen",
    "fr_hdrzine",
    "fr_hdrzone",
    "fr_imidazole",
    "fr_imide",
    "fr_isocyan",
    "fr_isothiocyan",
    "fr_ketone",
    "fr_ketone_Topliss",
    "fr_lactam",
    "fr_lactone",
    "fr_methoxy",
    "fr_morpholine",
    "fr_nitrile",
    "fr_nitro",
    "fr_nitro_arom",
    "fr_nitro_arom_nonortho",
    "fr_nitroso",
    "fr_oxazole",
    "fr_oxime",
    "fr_para_hydroxylation",
    "fr_phenol",
    "fr_phenol_noOrthoHbond",
    "fr_phos_acid",
    "fr_phos_ester",
    "fr_piperdine",
    "fr_piperzine",
    "fr_priamide",
    "fr_prisulfonamd",
    "fr_pyridine",
    "fr_quatN",
    "fr_sulfide",
    "fr_sulfonamd",
    "fr_sulfone",
    "fr_term_acetylene",
    "fr_tetrazole",
    "fr_thiazole",
    "fr_thiocyan",
    "fr_thiophene",
    "fr_unbrch_alkane",
    "fr_urea",
)


@lru_cache(maxsize=1)
def feature_factory():
    return ChemicalFeatures.BuildFeatureFactory(
        str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef")
    )


def graph_features(molecule):
    donors, acceptors = set(), set()
    for feature in feature_factory().GetFeaturesForMol(molecule):
        if feature.GetFamily() == "Donor":
            donors.update(feature.GetAtomIds())
        elif feature.GetFamily() == "Acceptor":
            acceptors.update(feature.GetAtomIds())
    elements = {
        number: 18 + index
        for index, number in enumerate([6, 7, 8, 16, 15, 9, 17, 35, 53, 5])
    }
    nodes = np.zeros((molecule.GetNumAtoms(), 29), dtype=np.float32)
    for index, atom in enumerate(molecule.GetAtoms()):
        nodes[index, elements.get(atom.GetAtomicNum(), 28)] = 1
        nodes[index, min(atom.GetDegree(), 5)] = 1
        charge = atom.GetFormalCharge()
        nodes[index, 6 + (0 if charge < 0 else 1 if charge == 0 else 2)] = 1
        nodes[index, 9:14] = [
            atom.GetIsAromatic(),
            atom.IsInRing(),
            index in donors,
            index in acceptors,
            atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED,
        ]
        nodes[
            index,
            {
                Chem.HybridizationType.SP: 14,
                Chem.HybridizationType.SP2: 15,
                Chem.HybridizationType.SP3: 16,
            }.get(atom.GetHybridization(), 17),
        ] = 1
    edges, attributes = [], []
    for bond in molecule.GetBonds():
        feature = np.zeros(7, dtype=np.float32)
        feature[
            {
                Chem.BondType.SINGLE: 0,
                Chem.BondType.DOUBLE: 1,
                Chem.BondType.TRIPLE: 2,
                Chem.BondType.AROMATIC: 3,
            }.get(bond.GetBondType(), 6)
        ] = 1
        feature[4:6] = [bond.GetIsConjugated(), bond.IsInRing()]
        source, target = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges.extend([(source, target), (target, source)])
        attributes.extend([feature, feature.copy()])
    return (
        torch.from_numpy(nodes),
        torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T,
        torch.tensor(np.asarray(attributes), dtype=torch.float32).reshape(-1, 7),
    )


def fingerprints(molecule):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=1024, includeChirality=True
    )
    morgan = np.zeros(1024, dtype=np.uint8)
    path = np.zeros(1024, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(generator.GetFingerprint(molecule), morgan)
    DataStructs.ConvertToNumpyArray(
        Chem.RDKFingerprint(molecule, fpSize=1024, minPath=1, maxPath=7), path
    )
    return torch.from_numpy(np.concatenate([morgan, path]).astype(np.float32))


class ESMEncoder:
    def __init__(self, checkpoint=None, device="cpu"):
        import esm

        with torch.serialization.safe_globals([Namespace]):
            if checkpoint:
                self.model, alphabet = esm.pretrained.load_model_and_alphabet_local(
                    str(checkpoint)
                )
            else:
                self.model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        self.device = torch.device(device)
        self.model = self.model.eval().to(self.device)
        self.converter = alphabet.get_batch_converter()
        self.mapping = dict(zip(monomer_table().token, monomer_table().esm))

    def letters(self, tokens):
        return [
            self.mapping.get(
                token,
                token if len(token) == 1 and token in "ACDEFGHIKLMNPQRSTVWY" else "X",
            )
            for token in tokens
        ]

    @torch.inference_mode()
    def encode(self, sequences):
        strings = sorted({"".join(self.letters(tokens)) for tokens in sequences})
        if not all(strings):
            raise ValueError("Empty ESM sequence")
        representations = {}
        for start in range(0, len(strings), 32):
            block = strings[start : start + 32]
            _, _, ids = self.converter(
                [(str(index), value) for index, value in enumerate(block)]
            )
            values = (
                self.model(ids.to(self.device), repr_layers=[6])["representations"][6]
                .float()
                .cpu()
            )
            for index, value in enumerate(block):
                representations[value] = (
                    values[index, 1 : len(value) + 1].half().float().clone()
                )
        aligned = []
        for tokens in sequences:
            letters = self.letters(tokens)
            positions = [index for index, letter in enumerate(letters) if letter]
            values = torch.zeros(len(tokens), 320)
            mask = torch.zeros(len(tokens), dtype=torch.bool)
            values[positions] = representations["".join(letters)]
            mask[positions] = True
            aligned.append((values, mask))
        return aligned


class FeatureData:
    def __init__(self, frame, esm_checkpoint=None, device="cpu", *, esm_encoder=None):
        self.frame = frame.reset_index(drop=True)
        tokens = self.frame.sequence_json.map(parse_tokens).tolist()
        encoder = (
            esm_encoder
            if esm_encoder is not None
            else ESMEncoder(esm_checkpoint, device)
        )
        embedded = encoder.encode(tokens)
        del encoder
        vocab = vocabulary()
        funcs = dict(Descriptors._descList)
        self.records, descriptors = [], []
        for index, row in enumerate(self.frame.itertuples()):
            molecule = Chem.MolFromSmiles(row.smiles)
            if (
                molecule is None
                or molecule.GetNumAtoms() == 0
                or len(Chem.GetMolFrags(molecule)) != 1
            ):
                raise ValueError(f"Invalid SMILES: {row.uid}")
            Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
            chemical = chemical_features(row.smiles, tokens[index])
            nodes, edges, attrs = graph_features(molecule)
            values = []
            for name in DESCRIPTOR_NAMES:
                try:
                    values.append(float(funcs[name](molecule)))
                except (ValueError, RuntimeError, ZeroDivisionError, OverflowError):
                    values.append(float("nan"))
            descriptors.append(values)
            self.records.append(
                dict(
                    nodes=nodes,
                    edges=edges,
                    attributes=attrs,
                    chemical=chemical,
                    ids=torch.tensor(
                        [vocab.get(token, 1) for token in tokens[index]],
                        dtype=torch.long,
                    ),
                    esm=embedded[index][0],
                    esm_mask=embedded[index][1],
                    fingerprints=fingerprints(molecule),
                )
            )
        self.raw = np.asarray(descriptors, dtype=np.float64)
        self.raw[~np.isfinite(self.raw)] = np.nan

    def standardize(self, train_rows=None, statistics=None):
        if statistics is None:
            if train_rows is None or not len(train_rows):
                raise ValueError(
                    "Missing training rows"
                )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                median = np.nan_to_num(np.nanmedian(self.raw[train_rows], axis=0))
            filled = np.where(np.isnan(self.raw), median, self.raw)
            mean = filled[train_rows].mean(0)
            scale = filled[train_rows].std(0)
            scale[scale < 1e-8] = 1
            statistics = dict(
                median=median.tolist(), mean=mean.tolist(), scale=scale.tolist()
            )
        filled = np.where(np.isnan(self.raw), statistics["median"], self.raw)
        self.x = np.clip(
            (filled - np.asarray(statistics["mean"])) / np.asarray(statistics["scale"]),
            -8,
            8,
        ).astype(np.float32)
        if not np.isfinite(self.x).all():
            raise ValueError("Non-finite descriptors")
        return statistics

    def batches(self, rows, device="cpu", shuffle=False):
        rows = np.asarray(rows).copy()
        if shuffle:
            np.random.shuffle(rows)
        for start in range(0, len(rows), 64):
            selected = rows[start : start + 64]
            records = [self.records[index] for index in selected]
            length = max(len(record["ids"]) for record in records)
            edges, offset = [], 0
            for record in records:
                edges.append(record["edges"] + offset)
                offset += len(record["nodes"])
            graph = SimpleNamespace(
                node_features=torch.cat([r["nodes"] for r in records]).to(device),
                bond_edge_index=torch.cat(edges, 1).to(device),
                bond_edge_attr=torch.cat([r["attributes"] for r in records]).to(device),
                atom_to_molecule=torch.cat(
                    [
                        torch.full((len(r["nodes"]),), index, dtype=torch.long)
                        for index, r in enumerate(records)
                    ]
                ).to(device),
            )
            ids = torch.stack(
                [F.pad(r["ids"], (0, length - len(r["ids"]))) for r in records]
            ).to(device)
            batch = SimpleNamespace(
                graph=graph,
                token_ids=ids,
                token_mask=ids.ne(0),
                atom_residue=torch.cat(
                    [
                        F.pad(
                            r["chemical"]["atom_residue"], (0, length - len(r["ids"]))
                        )
                        for r in records
                    ]
                ).to(device),
                residue_chem=torch.stack(
                    [
                        F.pad(
                            r["chemical"]["residue_chem"],
                            (0, 0, 0, length - len(r["ids"])),
                        )
                        for r in records
                    ]
                ).to(device),
                signed_cip=torch.cat([r["chemical"]["signed_cip"] for r in records]).to(
                    device
                ),
                esm_representations=torch.stack(
                    [
                        F.pad(r["esm"], (0, 0, 0, length - len(r["ids"])))
                        for r in records
                    ]
                ).to(device),
                esm_mask=torch.stack(
                    [F.pad(r["esm_mask"], (0, length - len(r["ids"]))) for r in records]
                ).to(device),
                dual_fp=torch.stack([r["fingerprints"] for r in records]).to(device),
            )
            yield selected, batch, torch.as_tensor(self.x[selected], device=device)


def numerical_metadata(values):
    indices = [
        column
        for column in range(values.shape[1])
        if len(np.unique(values[:, column])) > 2
    ]
    left, right, columns = [], [], []
    for column in indices:
        edges = np.unique(
            np.quantile(values[:, column], np.linspace(0, 1, 5)).astype(np.float32)
        )
        for low, high in zip(edges[:-1], edges[1:]):
            if high - low > 1e-6:
                left.append(float(low))
                right.append(float(high))
                columns.append(column)
    return dict(indices=indices, left=left, right=right, columns=columns)
