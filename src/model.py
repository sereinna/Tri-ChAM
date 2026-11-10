"""Tri-ChAM: chemical graph, modified residues, ESM and molecular descriptors."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.utils import scatter, to_dense_batch


@dataclass
class Output:
    logit: torch.Tensor
    auxiliary: dict
    representations: torch.Tensor


def meanmax(values, mask):
    mean = (values * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
    maximum = values.masked_fill(~mask.unsqueeze(-1), -1e4).max(1).values
    return torch.cat([mean, maximum], dim=-1)


class GraphBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(2 * width + 24, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(2 * width, width),
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(self, nodes, edges, attributes):
        source, target = edges
        messages = self.message(
            torch.cat([nodes[source], nodes[target], attributes], -1)
        )
        update = scatter(messages, target, dim=0, dim_size=len(nodes), reduce="mean")
        nodes = self.norm(nodes + F.dropout(update, 0.12, self.training))
        return self.norm2(nodes + self.ff(nodes))


class ChemicalGraph(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(30, width)
        self.layers = nn.ModuleList([GraphBlock(width) for _ in range(3)])
        self.register_buffer("centers", torch.linspace(0, 6, 16))

    def forward(self, batch):
        graph = batch.graph
        nodes = F.silu(
            self.input(torch.cat([graph.node_features, batch.signed_cip[:, None]], -1))
        )
        attributes = torch.cat(
            [
                graph.bond_edge_attr,
                nodes.new_zeros((graph.bond_edge_index.shape[1], 17)),
            ],
            -1,
        )
        for layer in self.layers:
            nodes = layer(nodes, graph.bond_edge_index, attributes)
        return nodes


class RingLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.local = nn.Sequential(
            nn.Linear(5 * width, 2 * width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(2 * width, width),
        )
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(2 * width, width),
        )
        self.norm2 = nn.LayerNorm(width)

    def forward(self, values, mask):
        count, length, width = values.shape
        lengths = mask.sum(1)
        positions = torch.arange(length, device=values.device)
        neighbors = [
            values.gather(
                1,
                ((positions[None] + shift) % lengths[:, None])
                .unsqueeze(-1)
                .expand(count, length, width),
            )
            for shift in [-2, -1, 0, 1, 2]
        ]
        update = self.local(torch.cat(neighbors, -1))
        values = self.norm(values + F.dropout(update, 0.12, self.training))
        return self.norm2(values + self.ff(values)) * mask.unsqueeze(-1)


class Hierarchy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_atom = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.to_residue = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.an = nn.LayerNorm(width)
        self.rn = nn.LayerNorm(width)

    def forward(self, nodes, residues, batch):
        dense, mask = to_dense_batch(nodes, batch.graph.atom_to_molecule)
        mapping, _ = to_dense_batch(batch.atom_residue, batch.graph.atom_to_molecule)
        context = mapping @ residues
        dense = self.an(
            dense
            + self.to_atom(torch.cat([dense, context], -1))
            * mapping.sum(-1, keepdim=True)
        )
        total = mapping.sum(1).unsqueeze(-1)
        pooled = mapping.transpose(1, 2) @ dense / total.clamp_min(1)
        residues = self.rn(
            residues + self.to_residue(torch.cat([residues, pooled], -1)) * (total > 0)
        )
        return dense[mask], residues * batch.token_mask.unsqueeze(-1)


class NumericEncoder(nn.Module):
    def __init__(self, metadata, width):
        super().__init__()
        self.register_buffer(
            "indices", torch.tensor(metadata["indices"], dtype=torch.long)
        )
        self.register_buffer(
            "columns", torch.tensor(metadata["columns"], dtype=torch.long)
        )
        self.register_buffer(
            "left", torch.tensor(metadata["left"], dtype=torch.float32)
        )
        self.register_buffer(
            "span", torch.tensor(metadata["right"], dtype=torch.float32) - self.left
        )
        self.project = nn.Sequential(
            nn.Linear(210 + len(metadata["columns"]), 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(128, width),
            nn.LayerNorm(width),
        )

    def encode(self, values):
        return ((values[:, self.columns] - self.left) / self.span).clamp(0, 1)

    def forward(self, values):
        return self.project(torch.cat([values, self.encode(values)], -1))


class FingerprintChemistry(nn.Module):
    def __init__(self, metadata, width):
        super().__init__()
        self.base = NumericEncoder(metadata, width)
        self.morgan_project = nn.Sequential(
            nn.Linear(1024, 40), nn.SiLU(), nn.LayerNorm(40)
        )
        self.rdkit_project = nn.Sequential(
            nn.Linear(1024, 40), nn.SiLU(), nn.LayerNorm(40)
        )
        self.fingerprint_mix = nn.Sequential(
            nn.Linear(80, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.fingerprint_gate = nn.Parameter(torch.full((width,), math.log(0.1 / 0.9)))

    def fingerprint_context(self, fingerprints):
        values = torch.cat(
            [
                self.morgan_project(fingerprints[:, :1024]),
                self.rdkit_project(fingerprints[:, 1024:]),
            ],
            -1,
        )
        return self.fingerprint_gate.sigmoid() * self.fingerprint_mix(values)

    def context(self, values, fingerprints):
        hidden = torch.cat([values, self.base.encode(values)], -1)
        for layer in self.base.project:
            if not isinstance(layer, nn.Dropout):
                hidden = layer(hidden)
        return hidden + self.fingerprint_context(fingerprints)

    def forward(self, values, fingerprints):
        return self.base(values) + self.fingerprint_context(fingerprints)


class Encoder(nn.Module):
    def __init__(self, vocabulary_size, metadata):
        super().__init__()
        width = 80
        self.graph = ChemicalGraph(width)
        self.token = nn.Embedding(vocabulary_size, width, padding_idx=0)
        self.token_chem = nn.Linear(24, width)
        self.ring = nn.ModuleList([RingLayer(width) for _ in range(2)])
        self.esm = nn.Sequential(
            nn.LayerNorm(320), nn.Linear(320, width), nn.SiLU(), nn.LayerNorm(width)
        )
        self.chem = FingerprintChemistry(metadata, width)
        self.exchange = nn.ModuleList([Hierarchy(width)])
        self.pool = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(2 * width, width), nn.SiLU(), nn.LayerNorm(width)
                )
                for name in ["graph", "sequence", "esm"]
            }
        )
        self.film = nn.ModuleDict(
            {
                "token": nn.Sequential(
                    nn.LayerNorm(width),
                    nn.Linear(width, 32),
                    nn.SiLU(),
                    nn.Linear(32, 2 * width),
                )
            }
        )
        nn.init.zeros_(self.film["token"][-1].weight)
        nn.init.zeros_(self.film["token"][-1].bias)

    def forward(self, batch, descriptors):
        context = self.chem.context(descriptors, batch.dual_fp)
        nodes = self.graph(batch)
        tokens = self.token(batch.token_ids) + self.token_chem(batch.residue_chem)
        gamma, beta = self.film["token"](context).chunk(2, -1)
        tokens = tokens * (1 + 0.1 * gamma[:, None].tanh()) + 0.1 * beta[:, None]
        for layer in self.ring:
            tokens = layer(tokens, batch.token_mask)
        esm = self.esm(batch.esm_representations) * batch.esm_mask.unsqueeze(-1)
        residues = tokens + 0.5 * esm
        for exchange in self.exchange:
            nodes, residues = exchange(nodes, residues, batch)
        dense, graph_mask = to_dense_batch(nodes, batch.graph.atom_to_molecule)
        graph = self.pool["graph"](meanmax(dense, graph_mask))
        tokens = self.pool["sequence"](meanmax(residues, batch.token_mask))
        esm = self.pool["esm"](meanmax(esm, batch.esm_mask))
        chemistry = self.chem(descriptors, batch.dual_fp)
        return torch.stack([graph, tokens, esm, chemistry], 1)


class TriChAM(nn.Module):
    def __init__(self, vocabulary_size, numerical_metadata):
        super().__init__()
        self.encoders = nn.ModuleList(
            [Encoder(vocabulary_size, numerical_metadata) for _ in range(2)]
        )
        self.expert_query = nn.Parameter(torch.zeros(4, 80))
        self.heads = nn.ModuleDict(
            {
                name: nn.Linear(80, 1)
                for name in ["graph", "sequence", "esm", "chemistry"]
            }
        )
        self.classifier = nn.Sequential(
            nn.Linear(320, 128),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.LayerNorm(128),
            nn.Linear(128, 1),
        )

    def forward(self, batch, descriptors):
        experts = torch.stack(
            [encoder(batch, descriptors) for encoder in self.encoders], 1
        )
        normalized = F.layer_norm(experts, (80,))
        weights = (
            torch.einsum("bkmd,md->bkm", normalized, self.expert_query) / math.sqrt(80)
        ).softmax(1)
        representations = F.layer_norm(
            (normalized * weights.unsqueeze(-1)).sum(1), (80,)
        )
        auxiliary = {
            name: head(representations[:, index]).squeeze(-1)
            for index, (name, head) in enumerate(self.heads.items())
        }
        return Output(
            self.classifier(representations.flatten(1)).squeeze(-1),
            auxiliary,
            representations,
        )
