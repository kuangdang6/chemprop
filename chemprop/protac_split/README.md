# PROTAC Bond-Level Splitter Prototype

This module adds a minimal PROTAC splitter on top of Chemprop v2.2.3 without rewriting the main Chemprop stack.

## Input expectations

The CSV reader auto-detects common columns for:

- full PROTAC SMILES: `full_smiles`, `full_smiles_canonical`, `Original_SMILES`, `original_smiles`, `SMILES`, `smiles`, `protac_smiles`
- warhead/linker/E3 fragments: `final_*`, `canonical_*`, `*_smiles`
- optional direct cut bonds: `resolved_cut_bond_1/2`, `reference_cut_bond_1/2`, `cut_bond_1/2`

If direct cut bonds are missing, the code enumerates bond pairs and matches the fragmented result against the provided GT warhead/linker/E3 fragments.

## Training

Run from the repository root:

```bash
python -m chemprop.protac_split.train \
  --train ../data/train.csv \
  --val ../data/val.csv \
  --out outputs/protac_split_run1 \
  --cache-graphs
```

Main behavior:

- candidate bonds default to `non-ring-bridge`
- labels are only applied on candidate bonds; non-candidates stay masked with `NaN`
- model uses `MABBondMessagePassing + MolAtomBondMPNN + bond-level binary classifier`
- loss is weighted BCE with automatically estimated positive-class weight unless `--pos-weight` is supplied

## Prediction

```bash
python -m chemprop.protac_split.predict \
  --checkpoint outputs/protac_split_run1/best.pt \
  --test ../data/test.csv \
  --out outputs/protac_split_run1/test_predictions.csv \
  --cache-graphs
```

Prediction flow:

1. score every bond with the Chemprop bond predictor
2. keep top-K candidate bonds
3. enumerate bond pairs
4. fragment with RDKit
5. keep only legal 3-fragment decompositions
6. rank legal pairs by summed cut score, with a light prototype-based warhead/E3 role tie-breaker

## Output CSV

The prediction CSV includes:

- `record_id`
- `full_smiles`
- `predicted_cut_bond_1`, `predicted_cut_bond_2`
- `predicted_cut_bond_1_atoms`, `predicted_cut_bond_2_atoms`
- `pred_warhead`, `pred_linker`, `pred_e3`
- `prediction_smiles`
- `pair_score`, `cut_score_1`, `cut_score_2`
- `decode_success`, `failure_reason`

`evaluation.py` can read `pred_warhead/pred_linker/pred_e3` directly.

## Files written by training

- `best.pt`: exported Chemprop model
- `checkpoints/*.ckpt`: Lightning checkpoints
- `role_references.json`: prototype library derived from training GT fragments
- `run_metadata.json`
- `train_dataset_summary.json`
- `val_dataset_summary.json`

## Current limitations

- default candidate bonds are conservative: only `non-ring-bridge`
- samples whose GT cuts cannot be recovered or fall outside the candidate set are skipped during training
- warhead vs E3 assignment at inference uses a simple similarity-to-prototype rule
- no custom integration into the existing Chemprop CLI was added; the prototype is exposed through standalone module entry points
