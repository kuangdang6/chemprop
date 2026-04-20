from __future__ import annotations

from collections import defaultdict

import torch
from torch import Tensor
from torch.nn import functional as F

from chemprop import models
from chemprop import nn as chemprop_nn
from chemprop.nn.transforms import ScaleTransform


class WeightedBCELoss(chemprop_nn.ChempropMetric):
    def __init__(self, pos_weight: float = 1.0, task_weights=1.0):
        super().__init__(task_weights=task_weights)
        self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float))

    def _calc_unreduced_loss(self, preds: Tensor, targets: Tensor, *args) -> Tensor:
        return F.binary_cross_entropy_with_logits(
            preds,
            targets,
            reduction="none",
            pos_weight=self.pos_weight.to(preds.device),
        )

    def extra_repr(self) -> str:
        return f"task_weights={self.task_weights.tolist()}, pos_weight={self.pos_weight.item():.4f}"


class ProtacBondMPNN(models.MolAtomBondMPNN):
    @staticmethod
    def _compute_top2_pair_hit_rate(
        preds: Tensor,
        targets: Tensor,
        mask: Tensor,
        bond_batch: Tensor,
    ) -> tuple[float, int]:
        preds_1d = preds.squeeze(-1) if preds.ndim > 1 else preds
        targets_1d = targets.squeeze(-1) if targets.ndim > 1 else targets
        mask_1d = mask.squeeze(-1) if mask.ndim > 1 else mask
        bond_batch_1d = bond_batch.view(-1)

        grouped_indices: dict[int, list[int]] = defaultdict(list)
        for bond_idx, mol_idx in enumerate(bond_batch_1d.tolist()):
            grouped_indices[int(mol_idx)].append(int(bond_idx))

        n_hits = 0
        n_valid = 0
        for mol_idx in sorted(grouped_indices):
            bond_indices = grouped_indices[mol_idx]
            candidate_indices = [idx for idx in bond_indices if bool(mask_1d[idx].item())]
            if len(candidate_indices) < 2:
                continue

            gt_positive_indices = [
                idx for idx in candidate_indices if float(targets_1d[idx].item()) > 0.5
            ]
            if len(gt_positive_indices) != 2:
                continue

            ranked_candidate_indices = sorted(
                candidate_indices,
                key=lambda idx: (float(preds_1d[idx].item()), -idx),
                reverse=True,
            )
            top2_pred_indices = ranked_candidate_indices[:2]
            n_hits += int(set(top2_pred_indices) == set(gt_positive_indices))
            n_valid += 1

        hit_rate = 0.0 if n_valid == 0 else float(n_hits) / float(n_valid)
        return hit_rate, n_valid

    def _evaluate_batch(self, batch, label: str) -> None:
        bmg, V_d, E_d, X_d, targetss, weightss, lt_masks, gt_masks, constraints = batch
        predss = self(bmg, V_d, E_d, X_d, constraints)

        for preds, predictor, targets, weights, lt_mask, gt_mask, kind, metrics in zip(
            predss,
            self.predictors,
            targetss,
            weightss,
            lt_masks,
            gt_masks,
            ["mol", "atom", "bond"],
            self.metricss,
        ):
            if predictor is None:
                continue

            mask = targets.isfinite()
            targets = targets.nan_to_num(nan=0.0)
            weights = torch.ones_like(weights)
            if predictor.n_targets > 1:
                preds = preds[..., 0]

            for m in metrics[:-1]:
                m.update(preds, targets, mask, weights, lt_mask, gt_mask)
                self.log(f"{kind}_{label}/{m.alias}", m, batch_size=targets.shape[0])

            if kind == "bond":
                top2_hit_rate, n_valid_molecules = self._compute_top2_pair_hit_rate(
                    preds,
                    targets,
                    mask,
                    bmg.bond_batch[::2],
                )
                if n_valid_molecules > 0:
                    self.log(
                        f"{kind}_{label}/top2_pair_hit",
                        torch.tensor(top2_hit_rate, dtype=torch.float, device=preds.device),
                        batch_size=n_valid_molecules,
                        prog_bar=False,
                        on_step=False,
                        on_epoch=True,
                    )


def build_bond_splitter_metrics() -> list[chemprop_nn.ChempropMetric]:
    return [
        chemprop_nn.BinaryF1Score(),
        chemprop_nn.BinaryAUROC(),
        chemprop_nn.BinaryAUPRC(),
        chemprop_nn.BinaryMCCMetric(),
    ]


def build_bond_splitter_model(
    *,
    hidden_dim: int = 300,
    depth: int = 3,
    dropout: float = 0.0,
    bond_descriptor_dim: int = 0,
    bond_descriptor_transform: ScaleTransform | None = None,
    pos_weight: float = 1.0,
    init_lr: float = 1e-4,
    max_lr: float = 1e-3,
    final_lr: float = 1e-4,
    warmup_epochs: int = 2,
) -> ProtacBondMPNN:
    message_passing = chemprop_nn.MABBondMessagePassing(
        d_h=hidden_dim,
        depth=depth,
        dropout=dropout,
        d_ed=bond_descriptor_dim if bond_descriptor_dim > 0 else None,
        E_d_transform=bond_descriptor_transform,
        return_vertex_embeddings=False,
        return_edge_embeddings=True,
    )
    bond_predictor = chemprop_nn.BinaryClassificationFFN(
        input_dim=message_passing.output_dims[1] * 2,
        hidden_dim=hidden_dim,
        n_layers=1,
        dropout=dropout,
        criterion=WeightedBCELoss(pos_weight=pos_weight),
    )
    return ProtacBondMPNN(
        message_passing=message_passing,
        bond_predictor=bond_predictor,
        metrics=build_bond_splitter_metrics(),
        warmup_epochs=warmup_epochs,
        init_lr=init_lr,
        max_lr=max_lr,
        final_lr=final_lr,
    )
