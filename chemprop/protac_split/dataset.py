from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from chemprop.data import MolAtomBondDatapoint, MolAtomBondDataset

from .bond_descriptors import BOND_DESCRIPTOR_NAMES, compute_bond_descriptors
from .candidate_bonds import get_candidate_bond_indices
from .labeling import InferredCutLabel, infer_cut_labels
from .utils import (
    ensure_dir,
    make_mol_safe,
    normalize_optional_text,
    read_json,
    remove_dummy_atoms_smiles,
    write_json,
)

logger = logging.getLogger(__name__)

FULL_SMILES_CANDIDATES = [
    "full_smiles",
    "full_smiles_canonical",
    "Original_SMILES",
    "original_smiles",
    "SMILES",
    "smiles",
    "protac_smiles",
]
ID_CANDIDATES = ["record_id", "pair_id", "pair_key", "id", "molecule_id", "compound_id"]
ROLE_COLUMN_CANDIDATES = {
    "warhead": ["final_warhead", "canonical_warhead", "Warhead_SMILES", "warhead_smiles", "warhead"],
    "linker": ["final_linker", "canonical_linker", "Linker_SMILES", "linker_smiles", "linker"],
    "e3": ["final_e3", "canonical_e3", "E3_SMILES", "e3_smiles", "e3"],
}
DIRECT_CUT_COLUMN_PAIRS = [
    ("resolved_cut_bond_1", "resolved_cut_bond_2"),
    ("reference_cut_bond_1", "reference_cut_bond_2"),
    ("cut_bond_1", "cut_bond_2"),
]
METADATA_COLUMNS = [
    "record_id",
    "pair_id",
    "pair_key",
    "molecule_id",
    "patent_id",
    "source",
    "dataset_split",
]


@dataclass(slots=True)
class ProtacColumns:
    id_col: str | None
    full_smiles_col: str
    warhead_col: str | None
    linker_col: str | None
    e3_col: str | None
    cut_bond_cols: tuple[str | None, str | None]


@dataclass(slots=True)
class ProtacSample:
    row_index: int
    sample_id: str
    full_smiles: str
    mol: object
    candidate_bond_indices: list[int]
    datapoint: MolAtomBondDatapoint
    metadata: dict[str, str] = field(default_factory=dict)
    gt_fragments: dict[str, str] | None = None
    cut_bond_indices: tuple[int, int] | None = None
    ordered_cut_bond_indices: tuple[int, int] | None = None
    cut_atom_pairs: tuple[tuple[int, int], tuple[int, int]] | None = None
    label_source: str = ""


@dataclass(slots=True)
class ProtacDatasetBundle:
    csv_path: Path
    dataset: MolAtomBondDataset
    samples: list[ProtacSample]
    columns: ProtacColumns
    summary: dict[str, object]


def _pick_first_existing(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def detect_protac_columns(df: pd.DataFrame) -> ProtacColumns:
    full_smiles_col = _pick_first_existing(df, FULL_SMILES_CANDIDATES)
    if full_smiles_col is None:
        raise ValueError(
            f"Could not detect full-molecule SMILES column. Tried: {FULL_SMILES_CANDIDATES}"
        )

    cut_bond_cols: tuple[str | None, str | None] = (None, None)
    for col_a, col_b in DIRECT_CUT_COLUMN_PAIRS:
        if col_a in df.columns and col_b in df.columns:
            cut_bond_cols = (col_a, col_b)
            break

    return ProtacColumns(
        id_col=_pick_first_existing(df, ID_CANDIDATES),
        full_smiles_col=full_smiles_col,
        warhead_col=_pick_first_existing(df, ROLE_COLUMN_CANDIDATES["warhead"]),
        linker_col=_pick_first_existing(df, ROLE_COLUMN_CANDIDATES["linker"]),
        e3_col=_pick_first_existing(df, ROLE_COLUMN_CANDIDATES["e3"]),
        cut_bond_cols=cut_bond_cols,
    )


def _extract_gt_fragments(row: pd.Series, columns: ProtacColumns) -> dict[str, str] | None:
    if not all([columns.warhead_col, columns.linker_col, columns.e3_col]):
        return None

    fragments = {
        "warhead": normalize_optional_text(row[columns.warhead_col]),
        "linker": normalize_optional_text(row[columns.linker_col]),
        "e3": normalize_optional_text(row[columns.e3_col]),
    }
    if not all(fragments.values()):
        return None
    return fragments


def _extract_metadata(row: pd.Series) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for col in METADATA_COLUMNS:
        if col in row.index:
            value = normalize_optional_text(row[col])
            if value:
                metadata[col] = value
    return metadata


def _build_bond_targets(
    n_bonds: int,
    candidate_bond_indices: list[int],
    cut_bond_indices: tuple[int, int],
) -> np.ndarray:
    bond_targets = np.full((n_bonds, 1), np.nan, dtype=np.float32)
    for bond_idx in candidate_bond_indices:
        bond_targets[int(bond_idx), 0] = 0.0
    for bond_idx in cut_bond_indices:
        bond_targets[int(bond_idx), 0] = 1.0
    return bond_targets


def build_protac_dataset(
    csv_path: str | Path,
    *,
    require_labels: bool,
    candidate_mode: str = "non-ring-bridge",
    label_search_modes: tuple[str, ...] = ("non-ring-bridge", "non-ring", "all"),
    ignore_stereo: bool = False,
    use_bond_descriptors: bool = False,
    cache_graphs: bool = False,
    n_workers: int = 0,
) -> ProtacDatasetBundle:
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)
    columns = detect_protac_columns(df)

    summary_counter = Counter()
    skip_reasons = Counter()
    candidate_counts: list[int] = []
    samples: list[ProtacSample] = []

    for row_idx, row in df.iterrows():
        summary_counter["rows_seen"] += 1

        full_smiles = normalize_optional_text(row[columns.full_smiles_col])
        if not full_smiles:
            skip_reasons["missing_full_smiles"] += 1
            continue

        mol = make_mol_safe(full_smiles, ignore_stereo=ignore_stereo, reorder_atoms=True)
        if mol is None:
            skip_reasons["invalid_full_smiles"] += 1
            continue

        candidate_bond_indices = get_candidate_bond_indices(mol, candidate_mode)
        candidate_counts.append(len(candidate_bond_indices))
        if len(candidate_bond_indices) < 2:
            skip_reasons["fewer_than_two_candidates"] += 1
            if require_labels:
                continue

        bond_descriptors = compute_bond_descriptors(mol) if use_bond_descriptors else None

        gt_fragments = _extract_gt_fragments(row, columns)
        direct_cut_values = None
        if all(columns.cut_bond_cols):
            direct_cut_values = (
                normalize_optional_text(row[columns.cut_bond_cols[0]]),
                normalize_optional_text(row[columns.cut_bond_cols[1]]),
            )

        inferred_labels: InferredCutLabel | None = None
        bond_targets = None

        if require_labels:
            inferred_labels = infer_cut_labels(
                mol,
                gt_fragments=gt_fragments,
                direct_cut_values=direct_cut_values,
                candidate_modes=label_search_modes,
            )
            if not inferred_labels.success or inferred_labels.cut_bond_indices is None:
                skip_reasons[inferred_labels.failure_reason or "label_inference_failed"] += 1
                continue

            if any(bond_idx not in candidate_bond_indices for bond_idx in inferred_labels.cut_bond_indices):
                skip_reasons["true_cut_not_in_candidate_set"] += 1
                continue

            bond_targets = _build_bond_targets(
                mol.GetNumBonds(),
                candidate_bond_indices,
                inferred_labels.cut_bond_indices,
            )
            summary_counter[f"label_source::{inferred_labels.label_source}"] += 1

        sample_id = (
            normalize_optional_text(row[columns.id_col])
            if columns.id_col is not None
            else f"row_{row_idx:06d}"
        )
        metadata = _extract_metadata(row)
        datapoint = MolAtomBondDatapoint(
            mol=mol,
            bond_y=bond_targets,
            E_d=bond_descriptors,
            name=sample_id,
        )

        samples.append(
            ProtacSample(
                row_index=int(row_idx),
                sample_id=sample_id,
                full_smiles=full_smiles,
                mol=mol,
                candidate_bond_indices=candidate_bond_indices,
                datapoint=datapoint,
                metadata=metadata,
                gt_fragments=gt_fragments,
                cut_bond_indices=None if inferred_labels is None else inferred_labels.cut_bond_indices,
                ordered_cut_bond_indices=None
                if inferred_labels is None
                else inferred_labels.ordered_cut_bond_indices,
                cut_atom_pairs=None if inferred_labels is None else inferred_labels.cut_atom_pairs,
                label_source="" if inferred_labels is None else inferred_labels.label_source,
            )
        )

    if not samples:
        raise RuntimeError(f"No usable samples were built from {csv_path}. Skip reasons: {dict(skip_reasons)}")

    dataset = MolAtomBondDataset([sample.datapoint for sample in samples], n_workers=n_workers)
    dataset.cache = cache_graphs

    summary = {
        "csv_path": str(csv_path),
        "rows_seen": int(summary_counter["rows_seen"]),
        "rows_kept": len(samples),
        "rows_skipped": int(summary_counter["rows_seen"] - len(samples)),
        "skip_reasons": dict(skip_reasons),
        "candidate_mode": candidate_mode,
        "label_search_modes": list(label_search_modes),
        "use_bond_descriptors": bool(use_bond_descriptors),
        "bond_descriptor_dim": 0 if not use_bond_descriptors else int(len(BOND_DESCRIPTOR_NAMES)),
        "bond_descriptor_names": [] if not use_bond_descriptors else list(BOND_DESCRIPTOR_NAMES),
        "mean_candidate_bonds": float(mean(candidate_counts)) if candidate_counts else 0.0,
        "min_candidate_bonds": int(min(candidate_counts)) if candidate_counts else 0,
        "max_candidate_bonds": int(max(candidate_counts)) if candidate_counts else 0,
        "label_source_counts": {
            key.split("::", 1)[1]: int(value)
            for key, value in summary_counter.items()
            if key.startswith("label_source::")
        },
        "columns": asdict(columns),
    }

    logger.info(
        "Built PROTAC dataset from %s: kept=%d skipped=%d candidate_mode=%s",
        csv_path,
        len(samples),
        summary["rows_skipped"],
        candidate_mode,
    )

    return ProtacDatasetBundle(
        csv_path=csv_path,
        dataset=dataset,
        samples=samples,
        columns=columns,
        summary=summary,
    )


def build_role_reference_library(samples: list[ProtacSample]) -> dict[str, list[str]]:
    library: dict[str, set[str]] = {"warhead": set(), "e3": set()}
    for sample in samples:
        if not sample.gt_fragments:
            continue
        for role in ["warhead", "e3"]:
            canonical = remove_dummy_atoms_smiles(sample.gt_fragments.get(role))
            if canonical:
                library[role].add(canonical)
    return {role: sorted(values) for role, values in library.items()}


def save_role_reference_library(path: str | Path, library: dict[str, list[str]]) -> None:
    write_json(path, library)


def load_role_reference_library(path: str | Path | None) -> dict[str, list[str]] | None:
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    data = read_json(path)
    return {
        "warhead": sorted(
            {
                remove_dummy_atoms_smiles(s)
                for s in data.get("warhead", [])
                if s
            }
        ),
        "e3": sorted(
            {
                remove_dummy_atoms_smiles(s)
                for s in data.get("e3", [])
                if s
            }
        ),
    }


def save_bundle_metadata(out_dir: str | Path, bundle: ProtacDatasetBundle, filename: str) -> None:
    out_dir = ensure_dir(out_dir)
    write_json(out_dir / filename, bundle.summary)
