"""PROTAC bond-level splitter prototype built on top of Chemprop v2."""

from .candidate_bonds import CANDIDATE_BOND_MODES, get_candidate_bond_indices
from .dataset import (
    ProtacColumns,
    ProtacDatasetBundle,
    ProtacSample,
    build_protac_dataset,
    build_role_reference_library,
    detect_protac_columns,
    load_role_reference_library,
    save_role_reference_library,
)
from .decode import DecodedSplit, decode_best_bond_pair, fragment_on_bond_pair
from .labeling import InferredCutLabel, infer_cut_labels
from .nn import WeightedBCELoss, build_bond_splitter_model

__all__ = [
    "CANDIDATE_BOND_MODES",
    "DecodedSplit",
    "InferredCutLabel",
    "ProtacColumns",
    "ProtacDatasetBundle",
    "ProtacSample",
    "WeightedBCELoss",
    "build_bond_splitter_model",
    "build_protac_dataset",
    "build_role_reference_library",
    "decode_best_bond_pair",
    "detect_protac_columns",
    "fragment_on_bond_pair",
    "get_candidate_bond_indices",
    "infer_cut_labels",
    "load_role_reference_library",
    "save_role_reference_library",
]
