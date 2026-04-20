from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import re
from typing import Mapping, Sequence

from rdkit import Chem

from .candidate_bonds import get_candidate_bond_indices
from .decode import fragment_on_bond_pair
from .utils import canonicalize_smiles, normalize_optional_text

_INT_RE = re.compile(r"\d+")


@dataclass(slots=True)
class InferredCutLabel:
    success: bool
    failure_reason: str = ""
    cut_bond_indices: tuple[int, int] | None = None
    ordered_cut_bond_indices: tuple[int, int] | None = None
    cut_atom_pairs: tuple[tuple[int, int], tuple[int, int]] | None = None
    label_source: str = ""
    candidate_mode: str = ""
    search_space_size: int = 0


def _canonicalize_gt_fragments(fragments: Mapping[str, str]) -> dict[str, str]:
    return {
        "warhead": canonicalize_smiles(fragments.get("warhead")),
        "linker": canonicalize_smiles(fragments.get("linker")),
        "e3": canonicalize_smiles(fragments.get("e3")),
    }


def _parse_single_cut_spec(value: str | None, mol: Chem.Mol) -> int | None:
    text = normalize_optional_text(value)
    if not text:
        return None

    if text.isdigit():
        raw_idx = int(text)
        if 0 <= raw_idx < mol.GetNumBonds():
            return raw_idx
        if 1 <= raw_idx <= mol.GetNumBonds():
            return raw_idx - 1

    ints = [int(v) for v in _INT_RE.findall(text)]
    if len(ints) < 2:
        return None

    atom_pairs = [
        (ints[0], ints[1]),
        (ints[0] - 1, ints[1] - 1),
    ]
    for atom_a, atom_b in atom_pairs:
        if atom_a < 0 or atom_b < 0:
            continue
        bond = mol.GetBondBetweenAtoms(atom_a, atom_b)
        if bond is not None:
            return bond.GetIdx()

    return None


def infer_cut_labels(
    mol: Chem.Mol,
    *,
    gt_fragments: Mapping[str, str] | None = None,
    direct_cut_values: tuple[str | None, str | None] | None = None,
    candidate_modes: Sequence[str] = ("non-ring-bridge", "non-ring", "all"),
) -> InferredCutLabel:
    if direct_cut_values is not None:
        cut_a = _parse_single_cut_spec(direct_cut_values[0], mol)
        cut_b = _parse_single_cut_spec(direct_cut_values[1], mol)
        if cut_a is not None and cut_b is not None and cut_a != cut_b:
            decoded = fragment_on_bond_pair(mol, (cut_a, cut_b), require_reassembly=False)
            atom_pairs = decoded.cut_atom_pairs
            if atom_pairs is None:
                atom_pairs = (
                    (
                        mol.GetBondWithIdx(cut_a).GetBeginAtomIdx(),
                        mol.GetBondWithIdx(cut_a).GetEndAtomIdx(),
                    ),
                    (
                        mol.GetBondWithIdx(cut_b).GetBeginAtomIdx(),
                        mol.GetBondWithIdx(cut_b).GetEndAtomIdx(),
                    ),
                )
            return InferredCutLabel(
                success=True,
                cut_bond_indices=tuple(sorted((cut_a, cut_b))),
                ordered_cut_bond_indices=(cut_a, cut_b),
                cut_atom_pairs=atom_pairs,
                label_source="direct_cut_columns",
            )

    if not gt_fragments:
        return InferredCutLabel(success=False, failure_reason="missing_cut_columns_and_gt_fragments")

    canonical_gt = _canonicalize_gt_fragments(gt_fragments)
    if not all(canonical_gt.values()):
        return InferredCutLabel(success=False, failure_reason="invalid_gt_fragments")

    for mode in candidate_modes:
        candidate_bonds = get_candidate_bond_indices(mol, mode)
        if len(candidate_bonds) < 2:
            continue

        for bond_pair in combinations(candidate_bonds, 2):
            for ordered_pair in (bond_pair, (bond_pair[1], bond_pair[0])):
                decoded = fragment_on_bond_pair(mol, ordered_pair, require_reassembly=False)
                if not decoded.success:
                    continue

                if (
                    decoded.pred_warhead == canonical_gt["warhead"]
                    and decoded.pred_linker == canonical_gt["linker"]
                    and decoded.pred_e3 == canonical_gt["e3"]
                ):
                    return InferredCutLabel(
                        success=True,
                        cut_bond_indices=tuple(sorted((int(bond_pair[0]), int(bond_pair[1])))),
                        ordered_cut_bond_indices=(int(ordered_pair[0]), int(ordered_pair[1])),
                        cut_atom_pairs=decoded.cut_atom_pairs,
                        label_source="fragment_match",
                        candidate_mode=mode,
                        search_space_size=len(candidate_bonds),
                    )

    return InferredCutLabel(success=False, failure_reason="failed_to_match_gt_fragments")
