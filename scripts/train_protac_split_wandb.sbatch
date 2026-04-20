#!/usr/bin/env bash
# Adjust the SBATCH resources below for your cluster before first use.
# Submit with:
#   sbatch --export=ALL,WANDB_API_KEY=your_key,WANDB_ENTITY=your_entity scripts/train_protac_split_wandb.sbatch

#SBATCH --job-name=protac_split
#SBATCH --output=/share/home/u25511/protac_team/VV1/chemprop/outputs/slurm-%j.out
#SBATCH --error=/share/home/u25511/protac_team/VV1/chemprop/outputs/slurm-%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --open-mode=append

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/share/home/u25511/protac_team/VV1/chemprop}"
CONDA_ENV="${CONDA_ENV:-VV1}"

mkdir -p "${REPO_ROOT}/outputs"
cd "${REPO_ROOT}"

if [[ -f "${HOME}/.bashrc" ]]; then
  # shellcheck disable=SC1090
  source "${HOME}/.bashrc"
fi

if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV}"
else
  echo "[error] conda not found in PATH" >&2
  exit 1
fi

echo "[info] host: $(hostname)"
echo "[info] cwd: $(pwd)"
echo "[info] python: $(which python)"
echo "[info] conda env: ${CONDA_ENV}"
echo "[info] start time: $(date)"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi || true
fi

if [[ -z "${WANDB_API_KEY:-}" ]]; then
  echo "[warn] WANDB_API_KEY is not set. W&B logging may fail unless you logged in earlier."
fi

bash scripts/train_protac_split_wandb.sh

echo "[info] end time: $(date)"
