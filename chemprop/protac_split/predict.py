from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from chemprop import models
from chemprop.data import MolAtomBondTrainingBatch, collate_mol_atom_bond_batch

from .dataset import build_protac_dataset, load_role_reference_library
from .decode import decode_best_bond_pair
from .nn import ProtacBondMPNN
from .utils import ensure_dir, read_json

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict PROTAC cut bonds and fragments.")
    parser.add_argument("--checkpoint", required=True, help="Path to exported best.pt or Lightning .ckpt.")
    parser.add_argument("--test", required=True, help="Test CSV path.")
    parser.add_argument("--out", required=True, help="Output CSV path.")
    parser.add_argument("--candidate-mode", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-graphs", action="store_true")
    parser.add_argument(
        "--top-k",
        type=int,
        default=2,
        help="Deprecated compatibility flag. Decoder now always uses the top-2 highest-scoring bonds only.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--reference-library", default=None, help="Optional role_references.json override.")
    parser.add_argument(
        "--no-fallback-all-pairs",
        action="store_true",
        help="Deprecated compatibility flag. Top-2 decoder never falls back to all pairs.",
    )
    parser.add_argument(
        "--decoder-mode",
        default="top2-local-fixing",
        choices=["top2-only", "top2-local-fixing"],
        help="Top-2 decoder mode. 'top2-local-fixing' adds local repairing around the top-2 bonds.",
    )
    parser.add_argument(
        "--role-reference-mode",
        default="orientation",
        choices=["off", "orientation"],
        help="Use reference-library fingerprints only for warhead/e3 orientation assignment, or disable entirely.",
    )
    parser.add_argument(
        "--enable-stereo-strip-recheck",
        action="store_true",
        help="If strict reassembly fails, also try a stereochemistry-insensitive reassembly check.",
    )
    parser.add_argument(
        "--enable-amide-ester-shift",
        action="store_true",
        help="Prioritize local cut shifting onto nearby amide/ester bonds during top-2 local fixing.",
    )
    parser.add_argument("--local-shift-hop", type=int, default=1)
    parser.add_argument("--max-local-shift-candidates", type=int, default=3)
    parser.add_argument("--progress-every", type=int, default=25)
    return parser


def _configure_logging(out_dir: Path) -> None:
    ensure_dir(out_dir)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / "predict.log", encoding="utf-8"),
        ],
        force=True,
    )


def _resolve_device(device_name: str) -> torch.device:
    if device_name == "cpu":
        return torch.device("cpu")
    if device_name == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _move_batch_to_device(batch: MolAtomBondTrainingBatch, device: torch.device) -> MolAtomBondTrainingBatch:
    bmg, V_d, E_d, X_d, Ys, w, lt_masks, gt_masks, constraints = batch
    bmg.to(device)
    if V_d is not None:
        V_d = V_d.to(device)
    if E_d is not None:
        E_d = E_d.to(device)
    if X_d is not None:
        X_d = X_d.to(device)
    if constraints is not None:
        constraints = [None if item is None else item.to(device) for item in constraints]
    return MolAtomBondTrainingBatch(bmg, V_d, E_d, X_d, Ys, w, lt_masks, gt_masks, constraints)


def _load_model(checkpoint_path: Path):
    if checkpoint_path.suffix == ".ckpt":
        return ProtacBondMPNN.load_from_checkpoint(checkpoint_path)
    return ProtacBondMPNN.load_from_file(checkpoint_path, map_location=torch.device("cpu"))


def main() -> None:
    args = build_parser().parse_args()
    checkpoint_path = Path(args.checkpoint)
    out_path = Path(args.out)
    out_dir = ensure_dir(out_path.parent)
    _configure_logging(out_dir)
    if args.top_k != 2:
        logger.warning("Ignoring --top-k=%s because decoder is now hard-coded to top-2 bonds only.", args.top_k)
    if args.no_fallback_all_pairs:
        logger.warning("Ignoring --no-fallback-all-pairs because top-2 decoder never falls back to all pairs.")
    if args.decoder_mode == "top2-only":
        if args.enable_stereo_strip_recheck:
            logger.warning(
                "Ignoring --enable-stereo-strip-recheck because decoder_mode=top2-only keeps only the raw top-2 decode."
            )
        if args.enable_amide_ester_shift or args.local_shift_hop != 1 or args.max_local_shift_candidates != 3:
            logger.warning(
                "Ignoring local-fixing arguments because decoder_mode=top2-only disables local repairing."
            )

    metadata_path = checkpoint_path.parent / "run_metadata.json"
    metadata = read_json(metadata_path) if metadata_path.exists() else {}
    candidate_mode = args.candidate_mode or metadata.get("candidate_mode") or "non-ring-bridge"
    use_bond_descriptors = bool(metadata.get("use_bond_descriptors", False))

    reference_library_path = (
        Path(args.reference_library)
        if args.reference_library
        else checkpoint_path.parent / "role_references.json"
    )
    reference_library = (
        load_role_reference_library(reference_library_path)
        if args.role_reference_mode == "orientation"
        else None
    )
    logger.info(
        "Using candidate_mode=%s, decoder_mode=%s, role_reference_mode=%s, reference_library=%s, "
        "stereo_strip_recheck=%s, amide_ester_shift=%s, local_shift_hop=%d, max_local_shift_candidates=%d, "
        "use_bond_descriptors=%s",
        candidate_mode,
        args.decoder_mode,
        args.role_reference_mode,
        reference_library_path if reference_library else "none",
        args.enable_stereo_strip_recheck,
        args.enable_amide_ester_shift,
        args.local_shift_hop,
        args.max_local_shift_candidates,
        use_bond_descriptors,
    )

    bundle = build_protac_dataset(
        args.test,
        require_labels=False,
        candidate_mode=candidate_mode,
        use_bond_descriptors=use_bond_descriptors,
        cache_graphs=args.cache_graphs,
        n_workers=args.num_workers,
    )
    loader = DataLoader(
        bundle.dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_mol_atom_bond_batch,
    )

    device = _resolve_device(args.device)
    model = _load_model(checkpoint_path)
    model = model.to(device)
    model.eval()
    logger.info(
        "Loaded model from %s onto %s; dataset rows=%d; batch_size=%d; decoder=%s; role_reference_mode=%s",
        checkpoint_path,
        device,
        len(bundle.samples),
        args.batch_size,
        args.decoder_mode,
        args.role_reference_mode,
    )

    rows: list[dict[str, object]] = []
    sample_offset = 0
    with torch.inference_mode():
        for batch in loader:
            batch = _move_batch_to_device(batch, device)
            bmg, V_d, E_d, X_d, *_, constraints = batch
            _, _, bond_probs = model(bmg, V_d, E_d, X_d, constraints)
            if bond_probs is None:
                raise RuntimeError("Loaded model did not return bond-level predictions.")

            bond_probs = bond_probs.squeeze(-1).detach().cpu()
            bond_counts = torch.bincount(batch.bmg.bond_batch[::2].cpu(), minlength=len(batch.bmg)).tolist()

            cursor = 0
            for local_idx, n_bonds in enumerate(bond_counts):
                sample = bundle.samples[sample_offset + local_idx]
                scores = bond_probs[cursor : cursor + n_bonds].numpy()
                cursor += n_bonds

                decoded = decode_best_bond_pair(
                    sample.mol,
                    scores,
                    sample.candidate_bond_indices,
                    top_k=2,
                    require_reassembly=True,
                    fallback_to_all_pairs=False,
                    reference_library=reference_library,
                    role_reference_mode=args.role_reference_mode,
                    decoder_mode=args.decoder_mode,
                    enable_stereo_strip_recheck=args.enable_stereo_strip_recheck,
                    enable_amide_ester_shift=args.enable_amide_ester_shift,
                    local_shift_hop=args.local_shift_hop,
                    max_local_shift_candidates=args.max_local_shift_candidates,
                )

                ranked_candidates = sorted(
                    sample.candidate_bond_indices,
                    key=lambda idx: float(scores[idx]),
                    reverse=True,
                )
                top_bond_payload = [
                    {
                        "bond_idx": int(idx),
                        "atoms": [
                            sample.mol.GetBondWithIdx(int(idx)).GetBeginAtomIdx(),
                            sample.mol.GetBondWithIdx(int(idx)).GetEndAtomIdx(),
                        ],
                        "score": float(scores[idx]),
                    }
                    for idx in ranked_candidates[:2]
                ]

                row = {
                    "record_id": sample.metadata.get("record_id", sample.sample_id),
                    "full_smiles": sample.full_smiles,
                    "predicted_cut_bond_1": "",
                    "predicted_cut_bond_2": "",
                    "predicted_cut_bond_1_atoms": "",
                    "predicted_cut_bond_2_atoms": "",
                    "pred_warhead": "",
                    "pred_linker": "",
                    "pred_e3": "",
                    "prediction_smiles": "",
                    "pair_score": "",
                    "cut_score_1": "",
                    "cut_score_2": "",
                    "decode_success": decoded.success,
                    "failure_reason": decoded.failure_reason,
                    "reassembly_ok": decoded.reassembly_ok,
                    "candidate_bond_count": len(sample.candidate_bond_indices),
                    "used_exhaustive_fallback": decoded.used_exhaustive_fallback,
                    "top_k_considered": decoded.top_k_considered,
                    "decode_strategy": decoded.decode_strategy,
                    "stereo_relaxed_reassembly": decoded.stereo_relaxed_reassembly,
                    "local_shift_distance": decoded.local_shift_distance,
                    "top_candidate_bonds_json": json.dumps(top_bond_payload, ensure_ascii=False),
                }
                row.update(sample.metadata)

                if decoded.success and decoded.cut_bond_indices is not None and decoded.cut_atom_pairs is not None:
                    row.update(
                        {
                            "predicted_cut_bond_1": int(decoded.cut_bond_indices[0]),
                            "predicted_cut_bond_2": int(decoded.cut_bond_indices[1]),
                            "predicted_cut_bond_1_atoms": f"{decoded.cut_atom_pairs[0][0]}-{decoded.cut_atom_pairs[0][1]}",
                            "predicted_cut_bond_2_atoms": f"{decoded.cut_atom_pairs[1][0]}-{decoded.cut_atom_pairs[1][1]}",
                            "pred_warhead": decoded.pred_warhead,
                            "pred_linker": decoded.pred_linker,
                            "pred_e3": decoded.pred_e3,
                            "prediction_smiles": decoded.prediction_smiles,
                            "pair_score": decoded.pair_score,
                            "cut_score_1": None if decoded.cut_scores is None else decoded.cut_scores[0],
                            "cut_score_2": None if decoded.cut_scores is None else decoded.cut_scores[1],
                        }
                    )

                rows.append(row)
                if args.progress_every > 0 and len(rows) % args.progress_every == 0:
                    logger.info("Decoded %d/%d test molecules", len(rows), len(bundle.samples))

            sample_offset += len(bond_counts)

    pd.DataFrame(rows).to_csv(out_path, index=False)
    logger.info("Wrote %d predictions to %s", len(rows), out_path)


if __name__ == "__main__":
    main()
