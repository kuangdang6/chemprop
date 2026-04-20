#!/bin/bash
# Submit directly with:
# sbatch --export=ALL,WANDB_API_KEY=your_key,WANDB_ENTITY=your_entity scripts/train_protac_split_b1_wandb.sh

#SBATCH --job-name=protac_split_b1
#SBATCH --partition=A800
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=/share/home/u25511/protac_team/logs/protac_split_b1_%j.out
#SBATCH --error=/share/home/u25511/protac_team/logs/protac_split_b1_%j.err
#SBATCH --chdir=/share/home/u25511/protac_team/VV1/chemprop

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/share/home/u25511/protac_team/VV1/chemprop}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/protac_split_b1}"
WANDB_PROJECT="${WANDB_PROJECT:-protac-split}"
WANDB_NAME="${WANDB_NAME:-protac_split_b1}"
WANDB_GROUP="${WANDB_GROUP:-protac_split_b1}"
WANDB_TAGS="${WANDB_TAGS:-chemprop protac splitter bond-level b1 paper-lite descriptors}"
CHECKPOINT_MONITOR="${CHECKPOINT_MONITOR:-bond_val/top2_pair_hit}"
CHECKPOINT_MONITOR_MODE="${CHECKPOINT_MONITOR_MODE:-auto}"
DISABLE_BOND_DESCRIPTORS="${DISABLE_BOND_DESCRIPTORS:-false}"

export REPO_ROOT
export OUT_ROOT
export WANDB_PROJECT
export WANDB_NAME
export WANDB_GROUP
export WANDB_TAGS
export CHECKPOINT_MONITOR
export CHECKPOINT_MONITOR_MODE
export DISABLE_BOND_DESCRIPTORS

bash "${REPO_ROOT}/scripts/train_protac_split_wandb.sh"
