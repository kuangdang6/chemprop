from __future__ import annotations

from rdkit import Chem

CANDIDATE_BOND_MODES = {
    "non-ring-bridge",
    "non-ring",
    "bridge",
    "all",
}


def bond_atom_pair(mol: Chem.Mol, bond_idx: int) -> tuple[int, int]:
    bond = mol.GetBondWithIdx(int(bond_idx))
    return bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()


def _find_bridge_bond_indices(mol: Chem.Mol) -> set[int]:
    n_atoms = mol.GetNumAtoms()
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n_atoms)]
    for bond in mol.GetBonds():
        bond_idx = bond.GetIdx()
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        adjacency[begin].append((end, bond_idx))
        adjacency[end].append((begin, bond_idx))

    discovery = [-1] * n_atoms
    low = [-1] * n_atoms
    bridges: set[int] = set()
    time = 0

    def dfs(atom_idx: int, parent_bond_idx: int) -> None:
        nonlocal time
        discovery[atom_idx] = time
        low[atom_idx] = time
        time += 1

        for neighbor_idx, bond_idx in adjacency[atom_idx]:
            if bond_idx == parent_bond_idx:
                continue
            if discovery[neighbor_idx] == -1:
                dfs(neighbor_idx, bond_idx)
                low[atom_idx] = min(low[atom_idx], low[neighbor_idx])
                if low[neighbor_idx] > discovery[atom_idx]:
                    bridges.add(bond_idx)
            else:
                low[atom_idx] = min(low[atom_idx], discovery[neighbor_idx])

    for atom_idx in range(n_atoms):
        if discovery[atom_idx] == -1:
            dfs(atom_idx, -1)

    return bridges


def get_bridge_bond_indices(mol: Chem.Mol) -> set[int]:
    return _find_bridge_bond_indices(mol)


def bond_is_bridge(mol: Chem.Mol, bond_idx: int) -> bool:
    return int(bond_idx) in get_bridge_bond_indices(mol)


def get_candidate_bond_indices(mol: Chem.Mol, mode: str = "non-ring-bridge") -> list[int]:
    if mode not in CANDIDATE_BOND_MODES:
        raise ValueError(
            f"Unsupported candidate bond mode '{mode}'. Expected one of {sorted(CANDIDATE_BOND_MODES)}."
        )

    bridge_bond_indices = get_bridge_bond_indices(mol) if mode in {"bridge", "non-ring-bridge"} else set()
    candidates: list[int] = []
    for bond in mol.GetBonds():
        idx = bond.GetIdx()
        is_non_ring = not bond.IsInRing()
        is_bridge = idx in bridge_bond_indices

        if mode == "all":
            keep = True
        elif mode == "non-ring":
            keep = is_non_ring
        elif mode == "bridge":
            keep = is_bridge
        else:
            keep = is_non_ring and is_bridge

        if keep:
            candidates.append(idx)

    return candidates
