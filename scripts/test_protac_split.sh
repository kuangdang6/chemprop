#!/bin/bash
# Submit directly with:
# sbatch scripts/test_protac_split.sh

#SBATCH --job-name=protac_split_test
#SBATCH --partition=A800
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a800:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/share/home/u25511/protac_team/logs/protac_split_test_%j.out
#SBATCH --error=/share/home/u25511/protac_team/logs/protac_split_test_%j.err
#SBATCH --chdir=/share/home/u25511/protac_team/VV1/chemprop

set -euo pipefail

VV1_ROOT="${VV1_ROOT:-/share/home/u25511/protac_team/VV1}"
REPO_ROOT="${REPO_ROOT:-${VV1_ROOT}/chemprop}"
DATA_ROOT="${DATA_ROOT:-${VV1_ROOT}/data}"

CONDA_ACTIVATE_SCRIPT="${CONDA_ACTIVATE_SCRIPT:-/share/home/u25511/pharosdrug/miniforge3/bin/activate}"
CONDA_ENV="${CONDA_ENV:-/share/home/u25511/pharosdrug/miniforge3/envs/VV1}"
CUDA_MODULE="${CUDA_MODULE:-cuda/12.1}"

RUN_DIR="${RUN_DIR:-${REPO_ROOT}/outputs/protac_split_run1}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${RUN_DIR}/best.pt}"
TEST_CSV="${TEST_CSV:-${DATA_ROOT}/test.csv}"
TEST_PAIR_CSV="${TEST_PAIR_CSV:-${DATA_ROOT}/test_pair.csv}"
PREDICTION_CSV="${PREDICTION_CSV:-${RUN_DIR}/test_predictions.csv}"
EVAL_OUT_DIR="${EVAL_OUT_DIR:-${RUN_DIR}/eval}"
REFERENCE_LIBRARY="${REFERENCE_LIBRARY:-${RUN_DIR}/role_references.json}"

BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-4}"
PREDICT_DEVICE="${PREDICT_DEVICE:-auto}"
CACHE_GRAPHS="${CACHE_GRAPHS:-true}"
RUN_EVAL="${RUN_EVAL:-true}"
DECODER_MODE="${DECODER_MODE:-top2-local-fixing}"
ROLE_REFERENCE_MODE="${ROLE_REFERENCE_MODE:-orientation}"
ENABLE_STEREO_STRIP_RECHECK="${ENABLE_STEREO_STRIP_RECHECK:-true}"
ENABLE_AMIDE_ESTER_SHIFT="${ENABLE_AMIDE_ESTER_SHIFT:-true}"
LOCAL_SHIFT_HOP="${LOCAL_SHIFT_HOP:-1}"
MAX_LOCAL_SHIFT_CANDIDATES="${MAX_LOCAL_SHIFT_CANDIDATES:-3}"
PROGRESS_EVERY="${PROGRESS_EVERY:-25}"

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

mkdir -p "${RUN_DIR}" "${EVAL_OUT_DIR}" /share/home/u25511/protac_team/logs

echo "[info] job id: ${SLURM_JOB_ID:-no_slurm}"
echo "[info] host: $(hostname)"
echo "[info] cwd: $(pwd)"
echo "[info] python: $(which python)"
echo "[info] vv1 root: ${VV1_ROOT}"
echo "[info] repo root: ${REPO_ROOT}"
echo "[info] conda env target: ${CONDA_ENV}"
echo "[info] checkpoint: ${CHECKPOINT_PATH}"
echo "[info] test csv: ${TEST_CSV}"
echo "[info] prediction csv: ${PREDICTION_CSV}"
echo "[info] eval out dir: ${EVAL_OUT_DIR}"
echo "[info] device: ${PREDICT_DEVICE}"
echo "[info] decoder mode: ${DECODER_MODE}"
echo "[info] role reference mode: ${ROLE_REFERENCE_MODE}"
echo "[info] stereo strip recheck: ${ENABLE_STEREO_STRIP_RECHECK}"
echo "[info] amide/ester shift: ${ENABLE_AMIDE_ESTER_SHIFT}"
echo "[info] local shift hop: ${LOCAL_SHIFT_HOP}"
echo "[info] max local shift candidates: ${MAX_LOCAL_SHIFT_CANDIDATES}"
echo "[info] start time: $(date)"

if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || true
fi

for path in "${VV1_ROOT}" "${REPO_ROOT}" "${CHECKPOINT_PATH}" "${TEST_CSV}"; do
    if [[ ! -e "${path}" ]]; then
        echo "[error] Missing required path: ${path}" >&2
        exit 1
    fi
done

cd "${REPO_ROOT}"

predict_cmd=(
    python -u -m chemprop.protac_split.predict
    --checkpoint "${CHECKPOINT_PATH}"
    --test "${TEST_CSV}"
    --out "${PREDICTION_CSV}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --device "${PREDICT_DEVICE}"
    --reference-library "${REFERENCE_LIBRARY}"
    --decoder-mode "${DECODER_MODE}"
    --role-reference-mode "${ROLE_REFERENCE_MODE}"
    --progress-every "${PROGRESS_EVERY}"
    --local-shift-hop "${LOCAL_SHIFT_HOP}"
    --max-local-shift-candidates "${MAX_LOCAL_SHIFT_CANDIDATES}"
)

if [[ "${CACHE_GRAPHS}" == "true" ]]; then
    predict_cmd+=(--cache-graphs)
fi

if [[ "${ENABLE_STEREO_STRIP_RECHECK}" == "true" ]]; then
    predict_cmd+=(--enable-stereo-strip-recheck)
fi

if [[ "${ENABLE_AMIDE_ESTER_SHIFT}" == "true" ]]; then
    predict_cmd+=(--enable-amide-ester-shift)
fi

printf '[info] running predict command:\n%s\n' "${predict_cmd[*]}"
srun "${predict_cmd[@]}"

echo "[info] prediction finished: ${PREDICTION_CSV}"

if [[ "${RUN_EVAL}" == "true" ]]; then
    if [[ ! -e "${TEST_PAIR_CSV}" ]]; then
        echo "[error] RUN_EVAL=true but missing test pair csv: ${TEST_PAIR_CSV}" >&2
        exit 1
    fi

    cd "${VV1_ROOT}"
    eval_cmd=(
        python -u evaluation.py
        --test_csv "${TEST_CSV}"
        --test_pair_csv "${TEST_PAIR_CSV}"
        --prediction_csv "${PREDICTION_CSV}"
        --output_dir "${EVAL_OUT_DIR}"
    )

    printf '[info] running evaluation command:\n%s\n' "${eval_cmd[*]}"
    srun "${eval_cmd[@]}"
    echo "[info] evaluation finished: ${EVAL_OUT_DIR}"
fi

echo "[info] end time: $(date)"
