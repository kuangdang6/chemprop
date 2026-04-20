from __future__ import annotations

from collections import deque

import numpy as np
from rdkit import Chem

from .candidate_bonds import get_bridge_bond_indices

ATOM_TYPE_CATEGORIES: list[tuple[str, int]] = [
    ("C", 6),
    ("N", 7),
    ("O", 8),
    ("S", 16),
    ("P", 15),
    ("F", 9),
    ("Cl", 17),
    ("Br", 35),
    ("I", 53),
]


def _build_descriptor_names() -> list[str]:
    names = [
        "is_bridge",
        "is_non_ring",
        "is_ring",
        "lg_degree_1",
        "lg_degree_2",
        "lg_degree_3",
        "lg_betweenness",
        "bond_order",
        "is_single",
        "is_double",
        "is_triple",
        "is_aromatic_bond",
        "is_conjugated",
        "is_amide_like",
        "is_ester_like",
        "is_ether_like",
    ]
    for prefix in ("begin", "end"):
        names.extend(
            [
                f"{prefix}_atomic_num",
                f"{prefix}_degree",
                f"{prefix}_formal_charge",
                f"{prefix}_is_aromatic",
                f"{prefix}_is_hetero",
            ]
        )
        for label, _atomic_num in ATOM_TYPE_CATEGORIES:
            names.append(f"{prefix}_is_{label}")
        names.append(f"{prefix}_is_other")
    names.extend(
        [
            "begin_1hop_hetero_count",
            "end_1hop_hetero_count",
            "begin_1hop_ring_count",
            "end_1hop_ring_count",
        ]
    )
    return names


BOND_DESCRIPTOR_NAMES = _build_descriptor_names()
BOND_DESCRIPTOR_DIM = len(BOND_DESCRIPTOR_NAMES)


def _build_line_graph_adjacency(mol: Chem.Mol) -> list[set[int]]:
    adjacency = [set() for _ in range(mol.GetNumBonds())]
    for atom in mol.GetAtoms():
        bond_indices = [bond.GetIdx() for bond in atom.GetBonds()]
        for i, bond_idx in enumerate(bond_indices):
            for other_bond_idx in bond_indices[i + 1 :]:
                adjacency[bond_idx].add(other_bond_idx)
                adjacency[other_bond_idx].add(bond_idx)
    return adjacency


def _line_graph_hop_counts(adjacency: list[set[int]], source_idx: int, max_hop: int = 3) -> list[int]:
    distances = {int(source_idx): 0}
    queue: deque[int] = deque([int(source_idx)])
    while queue:
        node_idx = queue.popleft()
        hop = distances[node_idx]
        if hop >= max_hop:
            continue
        for neighbor_idx in adjacency[node_idx]:
            if neighbor_idx in distances:
                continue
            distances[neighbor_idx] = hop + 1
            queue.append(neighbor_idx)

    return [sum(1 for distance in distances.values() if distance == hop) for hop in range(1, max_hop + 1)]


def _normalized_line_graph_betweenness(adjacency: list[set[int]]) -> list[float]:
    n = len(adjacency)
    if n == 0:
        return []
    if n <= 2:
        return [0.0] * n

    betweenness = [0.0] * n
    for source_idx in range(n):
        stack: list[int] = []
        predecessors: list[list[int]] = [[] for _ in range(n)]
        sigma = [0.0] * n
        sigma[source_idx] = 1.0
        distances = [-1] * n
        distances[source_idx] = 0
        queue: deque[int] = deque([source_idx])

        while queue:
            vertex = queue.popleft()
            stack.append(vertex)
            for neighbor in adjacency[vertex]:
                if distances[neighbor] < 0:
                    queue.append(neighbor)
                    distances[neighbor] = distances[vertex] + 1
                if distances[neighbor] == distances[vertex] + 1:
                    sigma[neighbor] += sigma[vertex]
                    predecessors[neighbor].append(vertex)

        dependency = [0.0] * n
        while stack:
            vertex = stack.pop()
            for predecessor in predecessors[vertex]:
                if sigma[vertex] == 0:
                    continue
                dependency[predecessor] += (sigma[predecessor] / sigma[vertex]) * (1.0 + dependency[vertex])
            if vertex != source_idx:
                betweenness[vertex] += dependency[vertex]

    scale = 1.0 / float((n - 1) * (n - 2))
    return [float(value * scale) for value in betweenness]


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    for bond in atom.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        other_atom = bond.GetOtherAtom(atom)
        if other_atom.GetAtomicNum() == 8:
            return True
    return False


def _bond_matches_carbonyl_hetero(mol: Chem.Mol, bond_idx: int, hetero_atomic_nums: set[int]) -> bool:
    bond = mol.GetBondWithIdx(int(bond_idx))
    if bond.GetBondType() != Chem.BondType.SINGLE:
        return False
    atom_a = bond.GetBeginAtom()
    atom_b = bond.GetEndAtom()
    return (
        _is_carbonyl_carbon(atom_a)
        and atom_b.GetAtomicNum() in hetero_atomic_nums
        or _is_carbonyl_carbon(atom_b)
        and atom_a.GetAtomicNum() in hetero_atomic_nums
    )


def is_amide_like_bond(mol: Chem.Mol, bond_idx: int) -> bool:
    return _bond_matches_carbonyl_hetero(mol, bond_idx, {7})


def is_ester_like_bond(mol: Chem.Mol, bond_idx: int) -> bool:
    return _bond_matches_carbonyl_hetero(mol, bond_idx, {8})


def is_ether_like_bond(mol: Chem.Mol, bond_idx: int) -> bool:
    bond = mol.GetBondWithIdx(int(bond_idx))
    if bond.GetBondType() != Chem.BondType.SINGLE:
        return False
    atom_a = bond.GetBeginAtom()
    atom_b = bond.GetEndAtom()
    atom_nums = {atom_a.GetAtomicNum(), atom_b.GetAtomicNum()}
    if atom_nums != {6, 8}:
        return False
    if _is_carbonyl_carbon(atom_a) or _is_carbonyl_carbon(atom_b):
        return False
    oxygen_atom = atom_a if atom_a.GetAtomicNum() == 8 else atom_b
    return oxygen_atom.GetDegree() == 2


def _atom_type_one_hot(atom: Chem.Atom) -> list[float]:
    atomic_num = atom.GetAtomicNum()
    values = [1.0 if atomic_num == expected_atomic_num else 0.0 for _label, expected_atomic_num in ATOM_TYPE_CATEGORIES]
    values.append(1.0 if all(atomic_num != expected_atomic_num for _label, expected_atomic_num in ATOM_TYPE_CATEGORIES) else 0.0)
    return values


def _atom_descriptor_values(atom: Chem.Atom) -> list[float]:
    return [
        float(atom.GetAtomicNum()),
        float(atom.GetDegree()),
        float(atom.GetFormalCharge()),
        float(atom.GetIsAromatic()),
        float(atom.GetAtomicNum() not in {1, 6}),
        *_atom_type_one_hot(atom),
    ]


def _one_hop_environment_counts(center_atom: Chem.Atom, other_atom_idx: int) -> tuple[float, float]:
    hetero_count = 0
    ring_count = 0
    for neighbor in center_atom.GetNeighbors():
        if neighbor.GetIdx() == other_atom_idx:
            continue
        if neighbor.GetAtomicNum() not in {1, 6}:
            hetero_count += 1
        if neighbor.IsInRing():
            ring_count += 1
    return float(hetero_count), float(ring_count)


def compute_bond_descriptors(mol: Chem.Mol) -> np.ndarray:
    n_bonds = mol.GetNumBonds()
    if n_bonds == 0:
        return np.zeros((0, BOND_DESCRIPTOR_DIM), dtype=np.float32)

    bridge_bond_indices = get_bridge_bond_indices(mol)
    line_graph_adjacency = _build_line_graph_adjacency(mol)
    line_graph_betweenness = _normalized_line_graph_betweenness(line_graph_adjacency)

    descriptors: list[list[float]] = []
    for bond in mol.GetBonds():
        bond_idx = bond.GetIdx()
        begin_atom = bond.GetBeginAtom()
        end_atom = bond.GetEndAtom()
        hop_counts = _line_graph_hop_counts(line_graph_adjacency, bond_idx, max_hop=3)
        begin_hetero_count, begin_ring_count = _one_hop_environment_counts(begin_atom, end_atom.GetIdx())
        end_hetero_count, end_ring_count = _one_hop_environment_counts(end_atom, begin_atom.GetIdx())

        descriptor_row = [
            float(bond_idx in bridge_bond_indices),
            float(not bond.IsInRing()),
            float(bond.IsInRing()),
            float(hop_counts[0]),
            float(hop_counts[1]),
            float(hop_counts[2]),
            float(line_graph_betweenness[bond_idx]),
            float(bond.GetBondTypeAsDouble()),
            float(bond.GetBondType() == Chem.BondType.SINGLE),
            float(bond.GetBondType() == Chem.BondType.DOUBLE),
            float(bond.GetBondType() == Chem.BondType.TRIPLE),
            float(bond.GetIsAromatic()),
            float(bond.GetIsConjugated()),
            float(is_amide_like_bond(mol, bond_idx)),
            float(is_ester_like_bond(mol, bond_idx)),
            float(is_ether_like_bond(mol, bond_idx)),
            *_atom_descriptor_values(begin_atom),
            *_atom_descriptor_values(end_atom),
            begin_hetero_count,
            end_hetero_count,
            begin_ring_count,
            end_ring_count,
        ]
        descriptors.append(descriptor_row)

    descriptor_array = np.asarray(descriptors, dtype=np.float32)
    if descriptor_array.shape[1] != BOND_DESCRIPTOR_DIM:
        raise RuntimeError(
            f"Bond descriptor dimension mismatch: expected {BOND_DESCRIPTOR_DIM}, got {descriptor_array.shape[1]}"
        )
    return descriptor_array
