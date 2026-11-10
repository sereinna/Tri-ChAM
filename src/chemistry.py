from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from .data import monomer_table


@dataclass(frozen=True)
class _MacrocycleLinker:
    carbonyl_carbon: int
    terminus: int
    bond_index: int
    kind: str


class ResidueMapper:
    def __init__(self):
        self._chem = Chem
        self.min_macrocycle_atoms = 6

    @staticmethod
    def _is_carbonyl_carbon(atom: Any) -> bool:
        if atom.GetAtomicNum() != 6:
            return False
        return any(
            (
                bond.GetBondTypeAsDouble() == 2.0
                and bond.GetOtherAtom(atom).GetAtomicNum() == 8
                for bond in atom.GetBonds()
            )
        )

    def _candidate_macrocycles(self, molecule: Any) -> list[frozenset[int]]:
        rings = {
            frozenset((int(bond_index) for bond_index in ring))
            for ring in molecule.GetRingInfo().BondRings()
            if len(ring) >= self.min_macrocycle_atoms
        }
        return sorted(rings, key=lambda ring: (len(ring), tuple(sorted(ring))))

    def _linkers_on_ring(
        self, molecule: Any, ring_bonds: frozenset[int]
    ) -> list[_MacrocycleLinker]:
        linkers: list[_MacrocycleLinker] = []
        for bond_index in sorted(ring_bonds):
            bond = molecule.GetBondWithIdx(int(bond_index))
            if bond.GetBondTypeAsDouble() != 1.0:
                continue
            begin = bond.GetBeginAtom()
            end = bond.GetEndAtom()
            orientations = ((begin, end), (end, begin))
            for carbonyl, terminus in orientations:
                if not self._is_carbonyl_carbon(carbonyl):
                    continue
                atomic_number = int(terminus.GetAtomicNum())
                if atomic_number == 7:
                    kind = "amide"
                elif atomic_number == 8:
                    kind = "ester"
                elif atomic_number not in {1, 6}:
                    raise ValueError("Unsupported ring linker")
                else:
                    continue
                linkers.append(
                    _MacrocycleLinker(
                        carbonyl_carbon=int(carbonyl.GetIdx()),
                        terminus=int(terminus.GetIdx()),
                        bond_index=int(bond_index),
                        kind=kind,
                    )
                )
        if not linkers:
            raise ValueError("No peptide linkers")
        return linkers

    def _cut_and_cap(
        self, molecule: Any, linkers: list[_MacrocycleLinker]
    ) -> tuple[list[Any], dict[int, int]]:
        editable = self._chem.RWMol(molecule)
        for linker in linkers:
            editable.RemoveBond(linker.carbonyl_carbon, linker.terminus)
        for linker in linkers:
            oxygen_index = editable.AddAtom(self._chem.Atom(8))
            editable.AddBond(
                linker.carbonyl_carbon, oxygen_index, self._chem.BondType.SINGLE
            )
            terminus_atom = editable.GetAtomWithIdx(linker.terminus)
            terminus_atom.SetNumExplicitHs(0)
            terminus_atom.SetNoImplicit(False)
        capped = editable.GetMol()
        self._chem.SanitizeMol(capped)
        self._chem.AssignStereochemistry(capped, cleanIt=True, force=True)
        atom_maps: list[tuple[int, ...]] = []
        fragments = list(
            self._chem.GetMolFrags(
                capped, asMols=True, sanitizeFrags=True, fragsMolAtomMapping=atom_maps
            )
        )
        component_by_atom = {
            atom_index: component_index
            for component_index, atom_indices in enumerate(atom_maps)
            for atom_index in atom_indices
        }
        return (fragments, component_by_atom)

    @staticmethod
    def _directed_cycle_order(
        fragment_count: int,
        component_by_atom: Mapping[int, int],
        linkers: list[_MacrocycleLinker],
    ) -> list[int]:
        successors: dict[int, int] = {}
        predecessors: dict[int, int] = {}
        for linker in linkers:
            source = int(component_by_atom[linker.carbonyl_carbon])
            destination = int(component_by_atom[linker.terminus])
            if source == destination:
                raise ValueError("Unseparated residues")
            if source in successors and successors[source] != destination:
                raise ValueError("Branched successor")
            if destination in predecessors and predecessors[destination] != source:
                raise ValueError(
                    "Branched predecessor"
                )
            successors[source] = destination
            predecessors[destination] = source
        components = set(range(fragment_count))
        if set(successors) != components or set(predecessors) != components:
            raise ValueError("Incomplete peptide cycle")
        start = min(components)
        order: list[int] = []
        current = start
        while current not in order:
            order.append(current)
            current = successors[current]
        if current != start or len(order) != fragment_count:
            raise ValueError(
                "Multiple peptide cycles"
            )
        return order

    def connected_assignments(self, molecule, target):
        bonds = frozenset(
            bond.GetIdx()
            for bond in molecule.GetBonds()
            if any(
                self._is_carbonyl_carbon(carbonyl)
                and terminus.GetAtomicNum() in {7, 8}
                and terminus.GetDegree() > 1
                for carbonyl, terminus in (
                    (bond.GetBeginAtom(), bond.GetEndAtom()),
                    (bond.GetEndAtom(), bond.GetBeginAtom()),
                )
            )
        )
        try:
            links = self._linkers_on_ring(molecule, bonds)
            fragments, component = self._cut_and_cap(molecule, links)
        except (ValueError, RuntimeError):
            return
        if len(fragments) != len(target):
            return
        strings = [Chem.MolToSmiles(f, isomericSmiles=True) for f in fragments]
        candidates = [[i for i, value in enumerate(strings) if value == t] for t in target]
        edges = {
            (component[link.carbonyl_carbon], component[link.terminus])
            for link in links
        }

        def paths(order):
            if len(order) == len(target):
                yield order
                return
            for index in candidates[len(order)]:
                if index not in order and (not order or (order[-1], index) in edges):
                    yield from paths(order + [index])

        for order in paths([]):
            inverse = {index: position for position, index in enumerate(order)}
            assignment = np.zeros((molecule.GetNumAtoms(), len(target)), np.float32)
            for atom in range(molecule.GetNumAtoms()):
                assignment[atom, inverse[component[atom]]] = 1
            yield assignment


@lru_cache(maxsize=1)
def mapper():
    table = monomer_table()
    lookup = {}
    for row in table.itertuples():
        molecule = Chem.MolFromSmiles(row.smiles) if row.smiles else None
        if molecule is not None:
            lookup[row.token] = Chem.MolToSmiles(molecule, isomericSmiles=True)
    return ResidueMapper(), lookup


@lru_cache(maxsize=512)
def monomer_features(smiles):
    if smiles is None:
        return np.zeros(24, np.float32)
    m = Chem.MolFromSmiles(smiles)
    Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    atoms = list(m.GetAtoms())
    n = len(atoms)
    zs = [a.GetAtomicNum() for a in atoms]
    cip = [a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "" for a in atoms]
    vals = [
        Descriptors.MolWt(m) / 300,
        Descriptors.MolLogP(m) / 5,
        Descriptors.TPSA(m) / 100,
        rdMolDescriptors.CalcNumHBD(m) / 3,
        rdMolDescriptors.CalcNumHBA(m) / 5,
        rdMolDescriptors.CalcNumRotatableBonds(m) / 8,
        rdMolDescriptors.CalcNumRings(m) / 3,
        rdMolDescriptors.CalcNumAromaticRings(m) / 3,
        rdMolDescriptors.CalcFractionCSP3(m),
        n / 30,
        sum((a.GetFormalCharge() for a in atoms)) / 3,
        cip.count("R") / 3,
        cip.count("S") / 3,
        sum((a.GetIsAromatic() for a in atoms)) / n,
    ] + [zs.count(z) / n for z in [6, 7, 8, 16, 9, 17, 35]]
    vals += [
        sum((a.GetAtomicNum() == 7 and a.GetDegree() >= 3 for a in atoms)) / 3,
        sum(
            (
                a.GetAtomicNum() == 7
                and any(
                    (
                        q.GetAtomicNum() == 6 and q.GetTotalNumHs() == 3
                        for q in a.GetNeighbors()
                    )
                )
                for a in atoms
            )
        )
        / 3,
        1.0,
    ]
    return np.clip(np.nan_to_num(vals), -5, 5).astype(np.float32)


def chemical_features(smiles, tokens):
    mp, lookup = mapper()
    mol = Chem.MolFromSmiles(smiles)
    n = mol.GetNumAtoms()
    length = len(tokens)
    target = [lookup.get(t) for t in tokens]
    residue = np.stack([monomer_features(s) for s in target])
    assignments = []
    seen = set()
    directions = []
    for ring in mp._candidate_macrocycles(mol):
        try:
            links = mp._linkers_on_ring(mol, ring)
            key = tuple(sorted((x.bond_index for x in links)))
            if key in seen:
                continue
            seen.add(key)
            fragments, component = mp._cut_and_cap(mol, links)
            if len(fragments) != length:
                continue
            order = mp._directed_cycle_order(length, component, links)
            strings = [Chem.MolToSmiles(f, isomericSmiles=True) for f in fragments]
            for direction in [1, -1]:
                for shift in range(length):
                    perm = [
                        order[(shift + direction * j) % length] for j in range(length)
                    ]
                    if any(
                        (
                            target[j] is None or strings[perm[j]] != target[j]
                            for j in range(length)
                        )
                    ):
                        continue
                    inverse = {comp: j for j, comp in enumerate(perm)}
                    a = np.zeros((n, length), np.float32)
                    for i in range(n):
                        a[i, inverse[component[i]]] = 1
                    if not any((np.array_equal(a, b) for b in assignments)):
                        assignments.append(a)
                        directions.append(direction)
        except (ValueError, RuntimeError):
            continue
    if not assignments:
        assignments.extend(mp.connected_assignments(mol, target))
        directions.extend([1] * len(assignments))
    amap = (
        np.mean(assignments, axis=0)
        if assignments
        else np.zeros((n, length), np.float32)
    )
    cip = np.asarray(
        [
            {"R": 1.0, "S": -1.0}.get(
                a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "", 0.0
            )
            for a in mol.GetAtoms()
        ],
        np.float32,
    )
    return {
        "atom_residue": torch.from_numpy(amap),
        "residue_chem": torch.from_numpy(residue),
        "signed_cip": torch.from_numpy(cip),
        "mapping_count": len(assignments),
        "mapping_directions": directions,
    }
