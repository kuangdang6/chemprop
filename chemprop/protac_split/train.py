from __future__ import annotations

import argparse
import logging
from pathlib import Path

from lightning import pytorch as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.utils.data import DataLoader

from chemprop import models
from chemprop.data import collate_mol_atom_bond_batch
from chemprop.nn.transforms import ScaleTransform

from .dataset import (
    build_protac_dataset,
    build_role_reference_library,
    save_bundle_metadata,
    save_role_reference_library,
)
from .nn import ProtacBondMPNN, build_bond_splitter_model
from .utils import ensure_dir, write_json

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a Chemprop-based PROTAC bond splitter.")
    parser.add_argument("--train", required=True, help="Training CSV path.")
    parser.add_argument("--val", required=True, help="Validation CSV path.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--candidate-mode", default="non-ring-bridge")
    parser.add_argument("--label-search-modes", nargs="+", default=["non-ring-bridge", "non-ring", "all"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-graphs", action="store_true")
    parser.add_argument(
        "--disable-bond-descriptors",
        action="store_true",
        help="Disable paper-lite bond descriptors. By default they are added via E_d.",
    )
    parser.add_argument("--hidden-dim", type=int, default=300)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--init-lr", type=float, default=1e-4)
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--final-lr", type=float, default=1e-4)
    parser.add_argument("--pos-weight", type=float, default=None)
    parser.add_argument(
        "--checkpoint-monitor",
        default="bond_val/prc",
        help="Metric name to monitor for best-checkpoint selection, e.g. bond_val/prc or val_loss.",
    )
    parser.add_argument(
        "--checkpoint-monitor-mode",
        default="auto",
        choices=["auto", "min", "max"],
        help="Whether lower or higher is better for the monitored checkpoint metric.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--accelerator", default="auto", choices=["auto", "cpu", "gpu"])
    parser.add_argument("--devices", default="1", help="Lightning devices argument.")
    parser.add_argument("--wandb-project", default=None, help="Weights & Biases project name.")
    parser.add_argument("--wandb-name", default=None, help="Weights & Biases run name.")
    parser.add_argument("--wandb-entity", default=None, help="Weights & Biases entity/team.")
    parser.add_argument("--wandb-group", default=None, help="Weights & Biases run group.")
    parser.add_argument("--wandb-tags", nargs="*", default=None, help="Weights & Biases run tags.")
    parser.add_argument(
        "--wandb-mode",
        default="online",
        choices=["online", "offline", "disabled"],
        help="Weights & Biases logging mode.",
    )
    return parser


def _configure_logging(out_dir: Path) -> None:
    ensure_dir(out_dir)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(out_dir / "train.log", encoding="utf-8"),
        ],
        force=True,
    )


def _estimate_pos_weight(train_bundle) -> float:
    pos_count = 0
    neg_count = 0
    for sample in train_bundle.samples:
        if sample.cut_bond_indices is None:
            continue
        pos_count += len(sample.cut_bond_indices)
        neg_count += max(len(sample.candidate_bond_indices) - len(sample.cut_bond_indices), 0)
    if pos_count == 0:
        return 1.0
    return max(float(neg_count) / float(pos_count), 1.0)


def _parse_devices_argument(raw_value: str):
    text = str(raw_value).strip()
    if text.lower() == "auto":
        return "auto"
    if text.isdigit():
        return int(text)
    return text


def _resolve_checkpoint_monitor_mode(monitor_name: str, raw_mode: str) -> str:
    if raw_mode in {"min", "max"}:
        return raw_mode
    return "min" if "loss" in monitor_name.lower() else "max"


def _fit_bond_descriptor_scaler(train_bundle, val_bundle):
    if train_bundle.dataset.d_ed == 0:
        return None

    scaler = train_bundle.dataset.normalize_inputs("E_d")
    if val_bundle is not None:
        val_bundle.dataset.normalize_inputs("E_d", scaler)

    return ScaleTransform.from_standard_scaler(scaler)


def _build_logger(args, out_dir: Path):
    if args.wandb_mode == "disabled" or not args.wandb_project:
        return CSVLogger(save_dir=str(out_dir), name="csv_logs")

    try:
        from lightning.pytorch.loggers import WandbLogger
    except ImportError as exc:
        raise ImportError(
            "W&B logging was requested, but the 'wandb' package is not installed. "
            "Install it with `python -m pip install wandb` or set --wandb-mode disabled."
        ) from exc

    return WandbLogger(
        save_dir=str(out_dir),
        project=args.wandb_project,
        name=args.wandb_name,
        entity=args.wandb_entity,
        group=args.wandb_group,
        tags=args.wandb_tags,
        mode=args.wandb_mode,
        log_model=False,
    )


def main() -> None:
    args = build_parser().parse_args()
    out_dir = ensure_dir(args.out)
    _configure_logging(out_dir)
    pl.seed_everything(args.seed, workers=True)
    trainer_logger = _build_logger(args, out_dir)

    logger.info("Building training dataset from %s", args.train)
    train_bundle = build_protac_dataset(
        args.train,
        require_labels=True,
        candidate_mode=args.candidate_mode,
        label_search_modes=tuple(args.label_search_modes),
        use_bond_descriptors=not args.disable_bond_descriptors,
        cache_graphs=args.cache_graphs,
        n_workers=args.num_workers,
    )
    logger.info("Building validation dataset from %s", args.val)
    val_bundle = build_protac_dataset(
        args.val,
        require_labels=True,
        candidate_mode=args.candidate_mode,
        label_search_modes=tuple(args.label_search_modes),
        use_bond_descriptors=not args.disable_bond_descriptors,
        cache_graphs=args.cache_graphs,
        n_workers=args.num_workers,
    )

    bond_descriptor_transform = _fit_bond_descriptor_scaler(train_bundle, val_bundle)
    bond_descriptor_dim = int(train_bundle.dataset.d_ed)
    logger.info(
        "Using bond descriptors=%s (dim=%d)",
        bond_descriptor_dim > 0,
        bond_descriptor_dim,
    )

    pos_weight = args.pos_weight if args.pos_weight is not None else _estimate_pos_weight(train_bundle)
    logger.info("Using BCE positive class weight %.4f", pos_weight)
    checkpoint_monitor_mode = _resolve_checkpoint_monitor_mode(
        args.checkpoint_monitor,
        args.checkpoint_monitor_mode,
    )
    logger.info(
        "Selecting best checkpoint using monitor=%s mode=%s",
        args.checkpoint_monitor,
        checkpoint_monitor_mode,
    )

    model = build_bond_splitter_model(
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        bond_descriptor_dim=bond_descriptor_dim,
        bond_descriptor_transform=bond_descriptor_transform,
        pos_weight=pos_weight,
        init_lr=args.init_lr,
        max_lr=args.max_lr,
        final_lr=args.final_lr,
        warmup_epochs=args.warmup_epochs,
    )

    train_loader = DataLoader(
        train_bundle.dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_mol_atom_bond_batch,
    )
    val_loader = DataLoader(
        val_bundle.dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_mol_atom_bond_batch,
    )

    checkpoint_callback = ModelCheckpoint(
        dirpath=out_dir / "checkpoints",
        filename="epoch{epoch:02d}",
        monitor=args.checkpoint_monitor,
        mode=checkpoint_monitor_mode,
        save_top_k=1,
        save_last=True,
    )
    trainer_logger.log_hyperparams(
        {
            "train_csv": str(Path(args.train).resolve()),
            "val_csv": str(Path(args.val).resolve()),
            "candidate_mode": args.candidate_mode,
            "label_search_modes": list(args.label_search_modes),
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "depth": args.depth,
            "dropout": args.dropout,
            "warmup_epochs": args.warmup_epochs,
            "init_lr": args.init_lr,
            "max_lr": args.max_lr,
            "final_lr": args.final_lr,
            "pos_weight": pos_weight,
            "checkpoint_monitor": args.checkpoint_monitor,
            "checkpoint_monitor_mode": checkpoint_monitor_mode,
            "use_bond_descriptors": bond_descriptor_dim > 0,
            "bond_descriptor_dim": bond_descriptor_dim,
            "bond_descriptor_names": train_bundle.summary.get("bond_descriptor_names", []),
            "train_rows_kept": train_bundle.summary["rows_kept"],
            "val_rows_kept": val_bundle.summary["rows_kept"],
        }
    )

    trainer = pl.Trainer(
        default_root_dir=out_dir,
        accelerator=args.accelerator,
        devices=_parse_devices_argument(args.devices),
        max_epochs=args.epochs,
        callbacks=[checkpoint_callback],
        logger=trainer_logger,
        log_every_n_steps=1,
        enable_model_summary=False,
    )
    trainer.fit(model, train_loader, val_loader)

    best_ckpt_path = checkpoint_callback.best_model_path or checkpoint_callback.last_model_path
    if not best_ckpt_path:
        raise RuntimeError("Lightning did not produce a checkpoint.")

    logger.info("Loading best checkpoint from %s", best_ckpt_path)
    best_model = ProtacBondMPNN.load_from_checkpoint(best_ckpt_path)
    exported_model_path = out_dir / "best.pt"
    models.save_model(exported_model_path, best_model)
    logger.info("Exported Chemprop model to %s", exported_model_path)

    role_library = build_role_reference_library(train_bundle.samples)
    save_role_reference_library(out_dir / "role_references.json", role_library)
    save_bundle_metadata(out_dir, train_bundle, "train_dataset_summary.json")
    save_bundle_metadata(out_dir, val_bundle, "val_dataset_summary.json")
    write_json(
        out_dir / "run_metadata.json",
        {
            "train_csv": str(Path(args.train).resolve()),
            "val_csv": str(Path(args.val).resolve()),
            "candidate_mode": args.candidate_mode,
            "label_search_modes": list(args.label_search_modes),
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "hidden_dim": args.hidden_dim,
            "depth": args.depth,
            "dropout": args.dropout,
            "warmup_epochs": args.warmup_epochs,
            "init_lr": args.init_lr,
            "max_lr": args.max_lr,
            "final_lr": args.final_lr,
            "pos_weight": pos_weight,
            "checkpoint_monitor": args.checkpoint_monitor,
            "checkpoint_monitor_mode": checkpoint_monitor_mode,
            "use_bond_descriptors": bond_descriptor_dim > 0,
            "bond_descriptor_dim": bond_descriptor_dim,
            "bond_descriptor_names": train_bundle.summary.get("bond_descriptor_names", []),
            "train_rows_kept": train_bundle.summary["rows_kept"],
            "val_rows_kept": val_bundle.summary["rows_kept"],
        },
    )

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
