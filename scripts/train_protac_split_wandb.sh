#!/bin/bash
# Submit directly with:
# sbatch --export=ALL,WANDB_API_KEY=your_key,WANDB_ENTITY=your_entity,WANDB_PROJECT=protac-split,WANDB_NAME=run1 scripts/train_protac_split_wandb.sh

#SBATCH --job-name=protac_split
#SBATCH --partition=A800
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --output=/share/home/u25511/protac_team/logs/protac_split_%j.out
#SBATCH --error=/share/home/u25511/protac_team/logs/protac_split_%j.err
#SBATCH --chdir=/share/home/u25511/protac_team/VV1/chemprop

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/share/home/u25511/protac_team/VV1/chemprop}"
DATA_ROOT="${DATA_ROOT:-/share/home/u25511/protac_team/VV1/data}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/protac_split_run1}"

TRAIN_CSV="${TRAIN_CSV:-${DATA_ROOT}/train.csv}"
VAL_CSV="${VAL_CSV:-${DATA_ROOT}/val.csv}"
TEST_CSV="${TEST_CSV:-${DATA_ROOT}/test.csv}"

CONDA_ACTIVATE_SCRIPT="${CONDA_ACTIVATE_SCRIPT:-/share/home/u25511/pharosdrug/miniforge3/bin/activate}"
CONDA_ENV="${CONDA_ENV:-/share/home/u25511/pharosdrug/miniforge3/envs/VV1}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.1}"

EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
HIDDEN_DIM="${HIDDEN_DIM:-300}"
DEPTH="${DEPTH:-3}"
DROPOUT="${DROPOUT:-0.0}"
WARMUP_EPOCHS="${WARMUP_EPOCHS:-2}"
INIT_LR="${INIT_LR:-1e-4}"
MAX_LR="${MAX_LR:-1e-3}"
FINAL_LR="${FINAL_LR:-1e-4}"
POS_WEIGHT="${POS_WEIGHT:-}"
CHECKPOINT_MONITOR="${CHECKPOINT_MONITOR:-bond_val/prc}"
CHECKPOINT_MONITOR_MODE="${CHECKPOINT_MONITOR_MODE:-auto}"
SEED="${SEED:-42}"
ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
CANDIDATE_MODE="${CANDIDATE_MODE:-non-ring-bridge}"
LABEL_SEARCH_MODES="${LABEL_SEARCH_MODES:-non-ring-bridge non-ring all}"
DISABLE_BOND_DESCRIPTORS="${DISABLE_BOND_DESCRIPTORS:-false}"

WANDB_PROJECT="${WANDB_PROJECT:-protac-split}"
WANDB_NAME="${WANDB_NAME:-protac_split_run1}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_GROUP="${WANDB_GROUP:-protac_split}"
WANDB_MODE="${WANDB_MODE:-online}"
WANDB_TAGS="${WANDB_TAGS:-chemprop protac splitter bond-level}"

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export MKL_INTERFACE_LAYER="${MKL_INTERFACE_LAYER:-LP64}"

if type module >/dev/null 2>&1 && [[ -n "${CUDA_MODULE}" ]]; then
    module load "${CUDA_MODULE}" || true
fi

if [[ ! -f "${CONDA_ACTIVATE_SCRIPT}" ]]; then
    echo "[error] Missing conda activate script: ${CONDA_ACTIVATE_SCRIPT}" >&2
    exit 1
fi

# shellcheck disable=SC1090
source "${CONDA_ACTIVATE_SCRIPT}"
conda activate "${CONDA_ENV}"

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    export WANDB_API_KEY
fi
if [[ -n "${WANDB_PROJECT:-}" ]]; then
    export WANDB_PROJECT
fi
if [[ -n "${WANDB_ENTITY:-}" ]]; then
    export WANDB_ENTITY
fi
if [[ -n "${WANDB_NAME:-}" ]]; then
    export WANDB_NAME
fi

mkdir -p "${OUT_ROOT}"

echo "[info] job id: ${SLURM_JOB_ID:-no_slurm}"
echo "[info] host: $(hostname)"
echo "[info] cwd: $(pwd)"
echo "[info] python: $(which python)"
echo "[info] repo root: ${REPO_ROOT}"
echo "[info] train csv: ${TRAIN_CSV}"
echo "[info] val csv: ${VAL_CSV}"
echo "[info] test csv: ${TEST_CSV}"
echo "[info] output dir: ${OUT_ROOT}"
echo "[info] conda env target: ${CONDA_ENV}"
echo "[info] wandb project/name: ${WANDB_PROJECT} / ${WANDB_NAME}"
echo "[info] checkpoint monitor/mode: ${CHECKPOINT_MONITOR} / ${CHECKPOINT_MONITOR_MODE}"
echo "[info] bond descriptors enabled: $([[ "${DISABLE_BOND_DESCRIPTORS}" == "true" ]] && echo false || echo true)"
echo "[info] start time: $(date)"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || true
fi

for path in "${REPO_ROOT}" "${TRAIN_CSV}" "${VAL_CSV}"; do
    if [[ ! -e "${path}" ]]; then
        echo "[error] Missing required path: ${path}" >&2
        exit 1
    fi
done

cd "${REPO_ROOT}"

# shellcheck disable=SC2206
LABEL_SEARCH_MODE_ARRAY=(${LABEL_SEARCH_MODES})
# shellcheck disable=SC2206
WANDB_TAG_ARRAY=(${WANDB_TAGS})

cmd=(
    python -u -m chemprop.protac_split.train
    --train "${TRAIN_CSV}"
    --val "${VAL_CSV}"
    --out "${OUT_ROOT}"
    --candidate-mode "${CANDIDATE_MODE}"
    --label-search-modes "${LABEL_SEARCH_MODE_ARRAY[@]}"
    --epochs "${EPOCHS}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --hidden-dim "${HIDDEN_DIM}"
    --depth "${DEPTH}"
    --dropout "${DROPOUT}"
    --warmup-epochs "${WARMUP_EPOCHS}"
    --init-lr "${INIT_LR}"
    --max-lr "${MAX_LR}"
    --final-lr "${FINAL_LR}"
    --seed "${SEED}"
    --accelerator "${ACCELERATOR}"
    --devices "${DEVICES}"
    --checkpoint-monitor "${CHECKPOINT_MONITOR}"
    --checkpoint-monitor-mode "${CHECKPOINT_MONITOR_MODE}"
    --wandb-project "${WANDB_PROJECT}"
    --wandb-name "${WANDB_NAME}"
    --wandb-group "${WANDB_GROUP}"
    --wandb-mode "${WANDB_MODE}"
    --wandb-tags "${WANDB_TAG_ARRAY[@]}"
    --cache-graphs
)

if [[ -n "${WANDB_ENTITY}" ]]; then
    cmd+=(--wandb-entity "${WANDB_ENTITY}")
fi

if [[ -n "${POS_WEIGHT}" ]]; then
    cmd+=(--pos-weight "${POS_WEIGHT}")
fi

if [[ "${DISABLE_BOND_DESCRIPTORS}" == "true" ]]; then
    cmd+=(--disable-bond-descriptors)
fi

printf '[info] running command:\n%s\n' "${cmd[*]}"
srun "${cmd[@]}"

echo "[info] end time: $(date)"
echo "[info] best exported model: ${OUT_ROOT}/best.pt"
