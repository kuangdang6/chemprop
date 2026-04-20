from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

from rdkit import Chem

from .candidate_bonds import bond_atom_pair
from .utils import canonicalize_smiles, max_library_similarity, remove_stereo_smiles


@dataclass(slots=True)
class DecodedSplit:
    success: bool
    failure_reason: str = ""
    cut_bond_indices: tuple[int, int] | None = None
    cut_atom_pairs: tuple[tuple[int, int], tuple[int, int]] | None = None
    pred_warhead: str = ""
    pred_linker: str = ""
    pred_e3: str = ""
    pair_score: float = float("-inf")
    role_score: float = 0.0
    cut_scores: tuple[float, float] | None = None
    reassembly_ok: bool = False
    stereo_relaxed_reassembly: bool = False
    used_exhaustive_fallback: bool = False
    top_k_considered: int = 0
    decode_strategy: str = ""
    local_shift_distance: int = 0

    @property
    def prediction_smiles(self) -> str:
        if not self.success:
            return ""
        return ".".join([self.pred_warhead, self.pred_linker, self.pred_e3])


@dataclass(frozen=True, slots=True)
class BondShiftOption:
    bond_idx: int
    hop_distance: int
    shift_kind: str


def _copy_without_stereo(mol: Chem.Mol) -> Chem.Mol:
    mol = Chem.Mol(mol)
    Chem.rdmolops.RemoveStereochemistry(mol)
    return mol


def _normalize_fragment_dummy_labels(fragment: Chem.Mol) -> Chem.Mol:
    fragment = Chem.Mol(fragment)
    for atom in fragment.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        label = atom.GetAtomMapNum() or atom.GetIsotope()
        atom.SetAtomMapNum(int(label) if label else 0)
        atom.SetIsotope(0)
        atom.SetNoImplicit(True)
    return fragment


def _dummy_label_set(fragment: Chem.Mol) -> set[int]:
    labels: set[int] = set()
    for atom in fragment.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        label = atom.GetAtomMapNum() or atom.GetIsotope()
        if label:
            labels.add(int(label))
    return labels


def _reassemble_ok(full_mol: Chem.Mol, triple_smiles: str) -> bool:
    target_full_smiles = canonicalize_smiles(Chem.MolToSmiles(full_mol))
    return _reassemble_ok_against_target(triple_smiles, target_full_smiles)


def _reassemble_ok_against_target(
    triple_smiles: str,
    target_full_smiles: str,
    *,
    ignore_stereo: bool = False,
) -> bool:
    if not target_full_smiles:
        return False
    combined = Chem.MolFromSmiles(triple_smiles)
    if combined is None:
        return False
    try:
        rebuilt = Chem.molzip(combined)
    except Exception:
        return False
    if rebuilt is None:
        return False
    rebuilt_smiles = Chem.MolToSmiles(_copy_without_stereo(rebuilt) if ignore_stereo else rebuilt)
    target_smiles = remove_stereo_smiles(target_full_smiles) if ignore_stereo else target_full_smiles
    return canonicalize_smiles(rebuilt_smiles) == canonicalize_smiles(target_smiles)


def fragment_on_bond_pair(
    mol: Chem.Mol,
    ordered_bond_indices: tuple[int, int],
    *,
    require_reassembly: bool = True,
    target_full_smiles: str | None = None,
    allow_stereo_insensitive_reassembly: bool = False,
) -> DecodedSplit:
    bond_indices = [int(ordered_bond_indices[0]), int(ordered_bond_indices[1])]
    if bond_indices[0] == bond_indices[1]:
        return DecodedSplit(success=False, failure_reason="duplicate_bond")

    try:
        fragmented = Chem.FragmentOnBonds(
            mol,
            bondIndices=bond_indices,
            addDummies=True,
            dummyLabels=[(1, 1), (2, 2)],
        )
        fragments = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
    except Exception:
        return DecodedSplit(success=False, failure_reason="fragmentation_failed")

    if len(fragments) != 3:
        return DecodedSplit(success=False, failure_reason="not_three_fragments")

    role_smiles: dict[str, str] = {}
    for fragment in fragments:
        normalized = _normalize_fragment_dummy_labels(fragment)
        labels = _dummy_label_set(normalized)
        smiles = Chem.MolToSmiles(normalized, canonical=True)

        if labels == {1, 2}:
            role = "linker"
        elif labels == {1}:
            role = "warhead"
        elif labels == {2}:
            role = "e3"
        else:
            return DecodedSplit(success=False, failure_reason="invalid_attachment_pattern")

        if role in role_smiles:
            return DecodedSplit(success=False, failure_reason="duplicate_role_fragment")
        role_smiles[role] = smiles

    if set(role_smiles) != {"warhead", "linker", "e3"}:
        return DecodedSplit(success=False, failure_reason="missing_role_fragment")

    triple_smiles = ".".join([role_smiles["warhead"], role_smiles["linker"], role_smiles["e3"]])
    stereo_relaxed_reassembly = False
    if require_reassembly:
        target = target_full_smiles or canonicalize_smiles(Chem.MolToSmiles(mol))
        reassembly_ok = _reassemble_ok_against_target(triple_smiles, target)
        if not reassembly_ok and allow_stereo_insensitive_reassembly:
            stereo_relaxed_reassembly = _reassemble_ok_against_target(
                triple_smiles,
                target,
                ignore_stereo=True,
            )
            reassembly_ok = stereo_relaxed_reassembly
    else:
        reassembly_ok = False
    if require_reassembly and not reassembly_ok:
        return DecodedSplit(success=False, failure_reason="reassembly_failed")

    return DecodedSplit(
        success=True,
        cut_bond_indices=(bond_indices[0], bond_indices[1]),
        cut_atom_pairs=(
            bond_atom_pair(mol, bond_indices[0]),
            bond_atom_pair(mol, bond_indices[1]),
        ),
        pred_warhead=role_smiles["warhead"],
        pred_linker=role_smiles["linker"],
        pred_e3=role_smiles["e3"],
        reassembly_ok=reassembly_ok,
        stereo_relaxed_reassembly=stereo_relaxed_reassembly,
    )


def _role_assignment_score(
    warhead_smiles: str,
    e3_smiles: str,
    reference_library: dict[str, list[str]] | None,
) -> float:
    if not reference_library:
        return 0.0
    return max_library_similarity(warhead_smiles, reference_library.get("warhead")) + max_library_similarity(
        e3_smiles, reference_library.get("e3")
    )


def _is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    for bond in atom.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE:
            continue
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() == 8:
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


def _is_amide_like_bond(mol: Chem.Mol, bond_idx: int) -> bool:
    return _bond_matches_carbonyl_hetero(mol, bond_idx, {7})


def _is_ester_like_bond(mol: Chem.Mol, bond_idx: int) -> bool:
    return _bond_matches_carbonyl_hetero(mol, bond_idx, {8})


def _bond_distances(mol: Chem.Mol, start_bond_idx: int, max_hop: int) -> dict[int, int]:
    if max_hop <= 0:
        return {int(start_bond_idx): 0}

    visited = {int(start_bond_idx): 0}
    queue: deque[int] = deque([int(start_bond_idx)])

    while queue:
        bond_idx = queue.popleft()
        hop = visited[bond_idx]
        if hop >= max_hop:
            continue
        bond = mol.GetBondWithIdx(int(bond_idx))
        neighbor_bonds: set[int] = set()
        for atom in (bond.GetBeginAtom(), bond.GetEndAtom()):
            for neighbor_bond in atom.GetBonds():
                neighbor_bond_idx = neighbor_bond.GetIdx()
                if neighbor_bond_idx == bond_idx:
                    continue
                neighbor_bonds.add(int(neighbor_bond_idx))
        for neighbor_bond_idx in neighbor_bonds:
            if neighbor_bond_idx in visited:
                continue
            visited[neighbor_bond_idx] = hop + 1
            queue.append(neighbor_bond_idx)

    return visited


def _collect_shift_options(
    mol: Chem.Mol,
    source_bond_idx: int,
    candidate_bond_indices: Sequence[int],
    bond_scores: Sequence[float],
    *,
    max_hop: int,
    max_candidates: int,
    enable_amide_ester_shift: bool,
) -> list[BondShiftOption]:
    source_bond_idx = int(source_bond_idx)
    if max_candidates <= 1:
        return [BondShiftOption(source_bond_idx, 0, "original")]

    candidate_set = {int(idx) for idx in candidate_bond_indices}
    distances = _bond_distances(mol, source_bond_idx, max_hop)

    motif_candidates: list[tuple[int, int]] = []
    generic_candidates: list[tuple[int, int]] = []
    for bond_idx, hop_distance in distances.items():
        if bond_idx == source_bond_idx or bond_idx not in candidate_set:
            continue
        if enable_amide_ester_shift and (
            _is_amide_like_bond(mol, bond_idx) or _is_ester_like_bond(mol, bond_idx)
        ):
            motif_candidates.append((bond_idx, hop_distance))
        else:
            generic_candidates.append((bond_idx, hop_distance))

    motif_candidates.sort(key=lambda item: (item[1], -float(bond_scores[item[0]]), item[0]))
    generic_candidates.sort(key=lambda item: (item[1], -float(bond_scores[item[0]]), item[0]))

    options = [BondShiftOption(source_bond_idx, 0, "original")]
    for bond_idx, hop_distance in motif_candidates:
        if len(options) >= max_candidates:
            break
        options.append(BondShiftOption(int(bond_idx), int(hop_distance), "motif"))
    for bond_idx, hop_distance in generic_candidates:
        if len(options) >= max_candidates:
            break
        options.append(BondShiftOption(int(bond_idx), int(hop_distance), "generic"))

    return options


def _categorize_pair_options(option_a: BondShiftOption, option_b: BondShiftOption) -> str:
    kinds = {option_a.shift_kind, option_b.shift_kind}
    if kinds == {"original"}:
        return "original"
    if "generic" in kinds:
        return "generic"
    return "motif"


def _enumerate_shifted_pairs(
    pair_a_options: Sequence[BondShiftOption],
    pair_b_options: Sequence[BondShiftOption],
) -> dict[str, list[tuple[tuple[int, int], int]]]:
    grouped_pairs: dict[str, list[tuple[tuple[int, int], int]]] = {
        "motif": [],
        "generic": [],
    }
    seen_pairs: set[tuple[int, int]] = set()
    for option_a in pair_a_options:
        for option_b in pair_b_options:
            if option_a.bond_idx == option_b.bond_idx:
                continue
            pair = (int(option_a.bond_idx), int(option_b.bond_idx))
            pair_key = tuple(sorted(pair))
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            category = _categorize_pair_options(option_a, option_b)
            if category == "original":
                continue
            grouped_pairs[category].append((pair, option_a.hop_distance + option_b.hop_distance))
    return grouped_pairs


def _attempt_pair_decodes(
    mol: Chem.Mol,
    pair_candidates: Sequence[tuple[tuple[int, int], int]],
    bond_scores: Sequence[float],
    *,
    require_reassembly: bool,
    target_full_smiles: str,
    allow_stereo_insensitive_reassembly: bool,
    reference_library: dict[str, list[str]] | None,
    role_reference_mode: str,
    decode_strategy: str,
    top_k_considered: int,
) -> list[DecodedSplit]:
    decoded_candidates: list[DecodedSplit] = []
    for pair, total_shift_distance in pair_candidates:
        pair_score = float(bond_scores[pair[0]]) + float(bond_scores[pair[1]])
        for ordered_pair in (pair, (pair[1], pair[0])):
            decoded = fragment_on_bond_pair(
                mol,
                (int(ordered_pair[0]), int(ordered_pair[1])),
                require_reassembly=require_reassembly,
                target_full_smiles=target_full_smiles,
                allow_stereo_insensitive_reassembly=allow_stereo_insensitive_reassembly,
            )
            if not decoded.success:
                continue
            decoded.pair_score = pair_score
            decoded.role_score = (
                _role_assignment_score(decoded.pred_warhead, decoded.pred_e3, reference_library)
                if role_reference_mode == "orientation"
                else 0.0
            )
            decoded.cut_scores = (
                float(bond_scores[ordered_pair[0]]),
                float(bond_scores[ordered_pair[1]]),
            )
            decoded.used_exhaustive_fallback = False
            decoded.top_k_considered = top_k_considered
            decoded.decode_strategy = decode_strategy
            decoded.local_shift_distance = total_shift_distance
            decoded_candidates.append(decoded)
    return decoded_candidates


def _select_best_decoded_split(decoded_candidates: Sequence[DecodedSplit]) -> DecodedSplit:
    return max(
        decoded_candidates,
        key=lambda item: (
            item.pair_score,
            item.role_score,
            -int(item.stereo_relaxed_reassembly),
            -item.local_shift_distance,
        ),
    )


def decode_best_bond_pair(
    mol: Chem.Mol,
    bond_scores: Sequence[float],
    candidate_bond_indices: Sequence[int],
    *,
    top_k: int = 10,
    require_reassembly: bool = True,
    fallback_to_all_pairs: bool = True,
    reference_library: dict[str, list[str]] | None = None,
    role_reference_mode: str = "orientation",
    decoder_mode: str = "top2-local-fixing",
    enable_stereo_strip_recheck: bool = True,
    enable_amide_ester_shift: bool = True,
    local_shift_hop: int = 1,
    max_local_shift_candidates: int = 3,
) -> DecodedSplit:
    if len(candidate_bond_indices) < 2:
        return DecodedSplit(success=False, failure_reason="fewer_than_two_candidate_bonds")
    if role_reference_mode not in {"off", "orientation"}:
        raise ValueError(
            f"Unsupported role_reference_mode '{role_reference_mode}'. Expected one of ['off', 'orientation']."
        )
    if decoder_mode not in {"top2-only", "top2-local-fixing"}:
        raise ValueError(
            f"Unsupported decoder_mode '{decoder_mode}'. Expected one of ['top2-only', 'top2-local-fixing']."
        )

    target_full_smiles = canonicalize_smiles(Chem.MolToSmiles(mol)) if require_reassembly else ""
    ranked_bonds = sorted(
        [int(idx) for idx in candidate_bond_indices],
        key=lambda idx: (float(bond_scores[idx]), -idx),
        reverse=True,
    )
    selected_pair = (ranked_bonds[0], ranked_bonds[1])
    strict_top2_candidates = _attempt_pair_decodes(
        mol,
        [(selected_pair, 0)],
        bond_scores,
        require_reassembly=require_reassembly,
        target_full_smiles=target_full_smiles,
        allow_stereo_insensitive_reassembly=False,
        reference_library=reference_library,
        role_reference_mode=role_reference_mode,
        decode_strategy="top2_strict",
        top_k_considered=2,
    )
    if strict_top2_candidates:
        return _select_best_decoded_split(strict_top2_candidates)

    if decoder_mode == "top2-only":
        return DecodedSplit(success=False, failure_reason="top2_pair_not_legal")

    if enable_stereo_strip_recheck:
        stereo_top2_candidates = _attempt_pair_decodes(
            mol,
            [(selected_pair, 0)],
            bond_scores,
            require_reassembly=require_reassembly,
            target_full_smiles=target_full_smiles,
            allow_stereo_insensitive_reassembly=True,
            reference_library=reference_library,
            role_reference_mode=role_reference_mode,
            decode_strategy="top2_stereo_relaxed",
            top_k_considered=2,
        )
        if stereo_top2_candidates:
            return _select_best_decoded_split(stereo_top2_candidates)

    pair_a_options = _collect_shift_options(
        mol,
        selected_pair[0],
        candidate_bond_indices,
        bond_scores,
        max_hop=max(1, int(local_shift_hop)),
        max_candidates=max(1, int(max_local_shift_candidates)),
        enable_amide_ester_shift=enable_amide_ester_shift,
    )
    pair_b_options = _collect_shift_options(
        mol,
        selected_pair[1],
        candidate_bond_indices,
        bond_scores,
        max_hop=max(1, int(local_shift_hop)),
        max_candidates=max(1, int(max_local_shift_candidates)),
        enable_amide_ester_shift=enable_amide_ester_shift,
    )
    shifted_pairs = _enumerate_shifted_pairs(pair_a_options, pair_b_options)

    if enable_amide_ester_shift and shifted_pairs["motif"]:
        motif_shift_candidates = _attempt_pair_decodes(
            mol,
            shifted_pairs["motif"],
            bond_scores,
            require_reassembly=require_reassembly,
            target_full_smiles=target_full_smiles,
            allow_stereo_insensitive_reassembly=False,
            reference_library=reference_library,
            role_reference_mode=role_reference_mode,
            decode_strategy="top2_motif_shift",
            top_k_considered=2,
        )
        if motif_shift_candidates:
            return _select_best_decoded_split(motif_shift_candidates)

    if shifted_pairs["generic"]:
        generic_shift_candidates = _attempt_pair_decodes(
            mol,
            shifted_pairs["generic"],
            bond_scores,
            require_reassembly=require_reassembly,
            target_full_smiles=target_full_smiles,
            allow_stereo_insensitive_reassembly=False,
            reference_library=reference_library,
            role_reference_mode=role_reference_mode,
            decode_strategy="top2_local_shift",
            top_k_considered=2,
        )
        if generic_shift_candidates:
            return _select_best_decoded_split(generic_shift_candidates)

    if enable_stereo_strip_recheck and enable_amide_ester_shift and shifted_pairs["motif"]:
        motif_stereo_candidates = _attempt_pair_decodes(
            mol,
            shifted_pairs["motif"],
            bond_scores,
            require_reassembly=require_reassembly,
            target_full_smiles=target_full_smiles,
            allow_stereo_insensitive_reassembly=True,
            reference_library=reference_library,
            role_reference_mode=role_reference_mode,
            decode_strategy="top2_motif_shift_stereo_relaxed",
            top_k_considered=2,
        )
        if motif_stereo_candidates:
            return _select_best_decoded_split(motif_stereo_candidates)

    if enable_stereo_strip_recheck and shifted_pairs["generic"]:
        generic_stereo_candidates = _attempt_pair_decodes(
            mol,
            shifted_pairs["generic"],
            bond_scores,
            require_reassembly=require_reassembly,
            target_full_smiles=target_full_smiles,
            allow_stereo_insensitive_reassembly=True,
            reference_library=reference_library,
            role_reference_mode=role_reference_mode,
            decode_strategy="top2_local_shift_stereo_relaxed",
            top_k_considered=2,
        )
        if generic_stereo_candidates:
            return _select_best_decoded_split(generic_stereo_candidates)

    return DecodedSplit(success=False, failure_reason="top2_pair_not_legal")
