from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

from chemprop.utils import make_mol

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")


def normalize_optional_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        try:
            if value != value:
                return ""
        except Exception:
            pass
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "null"}:
        return ""
    return text


def canonicalize_smiles(smiles: str | None) -> str:
    text = normalize_optional_text(smiles)
    if not text:
        return ""
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return ""
    return Chem.MolToSmiles(mol, canonical=True)


def make_mol_safe(
    smiles: str | None,
    *,
    keep_h: bool = False,
    add_h: bool = False,
    ignore_stereo: bool = False,
    reorder_atoms: bool = True,
) -> Chem.Mol | None:
    text = normalize_optional_text(smiles)
    if not text:
        return None
    try:
        return make_mol(
            text,
            keep_h=keep_h,
            add_h=add_h,
            ignore_stereo=ignore_stereo,
            reorder_atoms=reorder_atoms,
        )
    except Exception:
        return None


def _copy_without_dummy_atoms(mol: Chem.Mol) -> Chem.Mol | None:
    mol_no_dummy = Chem.DeleteSubstructs(mol, Chem.MolFromSmarts("[#0]"))
    if mol_no_dummy is None or mol_no_dummy.GetNumAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(mol_no_dummy)
    except Exception:
        return None
    return mol_no_dummy


def remove_dummy_atoms_smiles(smiles: str | None) -> str:
    text = normalize_optional_text(smiles)
    if not text:
        return ""
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return ""
    mol_no_dummy = _copy_without_dummy_atoms(mol)
    if mol_no_dummy is None:
        return ""
    return Chem.MolToSmiles(mol_no_dummy, canonical=True)


def remove_stereo_smiles(smiles: str | None) -> str:
    text = normalize_optional_text(smiles)
    if not text:
        return ""
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return ""
    Chem.rdmolops.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


@lru_cache(maxsize=8192)
def smiles_to_fp(smiles: str | None):
    canonical = remove_dummy_atoms_smiles(smiles)
    if not canonical:
        return None
    mol = Chem.MolFromSmiles(canonical)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def max_library_similarity(smiles: str | None, library: list[str] | None) -> float:
    if not library:
        return 0.0
    fp = smiles_to_fp(smiles)
    if fp is None:
        return 0.0
    max_score = 0.0
    for candidate in library:
        candidate_fp = smiles_to_fp(candidate)
        if candidate_fp is None:
            continue
        max_score = max(max_score, float(DataStructs.TanimotoSimilarity(fp, candidate_fp)))
    return max_score
