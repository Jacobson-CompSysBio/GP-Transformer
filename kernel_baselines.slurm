#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J kernel-stage-a
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH --array=0-2
#SBATCH -o logs/kernel_baselines/%x-%A_%a.out
#SBATCH -e logs/kernel_baselines/%x-%A_%a.err
#SBATCH --open-mode=truncate

set -euo pipefail

if [[ -n "${REPO_ROOT:-}" ]]; then
    repo_candidate="$REPO_ROOT"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
    repo_candidate="$SLURM_SUBMIT_DIR"
else
    repo_candidate="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
fi
if [[ "$repo_candidate" != /* || ! -f "$repo_candidate/kernel_baselines.slurm" || ! -f "$repo_candidate/scripts/train_kernel_gxe.py" ]]; then
    echo "[ERROR] Cannot locate the GP-Transformer repository at '$repo_candidate'." >&2
    echo "[ERROR] Submit from the repository root or export an absolute REPO_ROOT." >&2
    exit 2
fi
REPO_ROOT="$(cd -- "$repo_candidate" && pwd -P)"
export REPO_ROOT
cd "$REPO_ROOT"

: "${CAMPAIGN_ID:?CAMPAIGN_ID is required; use submit_kernel_baselines.sh}"
if [[ ! "$CAMPAIGN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "[ERROR] CAMPAIGN_ID may contain only letters, digits, dot, dash, and underscore." >&2
    exit 2
fi

CELLS=(linear_main linear_rn gaussian_rn)
TASK_ID="${SLURM_ARRAY_TASK_ID:?This launcher must run as a Slurm array task}"
if ! [[ "$TASK_ID" =~ ^[0-9]+$ ]] || (( TASK_ID < 0 || TASK_ID >= ${#CELLS[@]} )); then
    echo "[ERROR] SLURM_ARRAY_TASK_ID=$TASK_ID is outside the supported 0-2 range." >&2
    exit 2
fi
CELL="${CELLS[$TASK_ID]}"

module purge
module load PrgEnv-gnu/8.6.0

source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm/

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-56}}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$OMP_NUM_THREADS}"

export DATA_DIR="${DATA_DIR:-data/maize_data_2014-2023_vs_2024_v2}"
export OUT_ROOT="${OUT_ROOT:-data/results/kernel_baselines}"
export VAL_SCHEME="${VAL_SCHEME:-year}"
export VAL_YEAR="${VAL_YEAR:-2023}"
export TRAIN_YEAR_MAX="${TRAIN_YEAR_MAX:-2022}"
export LEO_VAL_FRACTION="${LEO_VAL_FRACTION:-0.15}"
export SPLIT_SEED="${SPLIT_SEED:-1}"
export SEED="${SEED:-1}"
export ALPHAS="${ALPHAS:-1,10,100,1000,10000}"
export INTERACTION_DIM="${INTERACTION_DIM:-2048}"
export RBF_G_DIM="${RBF_G_DIM:-1024}"
export RBF_E_DIM="${RBF_E_DIM:-256}"
export SOLVER_TOL="${SOLVER_TOL:-1e-4}"
export SOLVER_MAX_ITER="${SOLVER_MAX_ITER:-500}"
export SCORE_TEST="${SCORE_TEST:-True}"

export WANDB_REPORT="${WANDB_REPORT:-True}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_GROUP="${WANDB_GROUP:-kernel-baselines-${CAMPAIGN_ID}}"
export WANDB_DIR="${WANDB_DIR:-${GPTRANSFORMER_WANDB_DIR:-/lustre/orion/syb114/scratch/${USER}/wandb/gp-transformer}}"
export WANDB_HTTP_TIMEOUT="${WANDB_HTTP_TIMEOUT:-90}"
export https_proxy="${https_proxy:-http://proxy.ccs.ornl.gov:3128}"
export http_proxy="${http_proxy:-$https_proxy}"

mkdir -p logs/kernel_baselines "$OUT_ROOT" "$WANDB_DIR"

is_true() {
    case "${1,,}" in
        1|true|yes|on) return 0 ;;
        *) return 1 ;;
    esac
}

WANDB_ARGS=()
if is_true "$WANDB_REPORT"; then
    WANDB_ARGS=(
        --wandb
        --wandb-name "${CAMPAIGN_ID}-${CELL}"
        --wandb-group "$WANDB_GROUP"
        --wandb-mode "$WANDB_MODE"
    )
    if [[ -n "${WANDB_PROJECT:-}" ]]; then
        WANDB_ARGS+=(--wandb-project "$WANDB_PROJECT")
    fi
    if [[ -n "${WANDB_ENTITY:-}" ]]; then
        WANDB_ARGS+=(--wandb-entity "$WANDB_ENTITY")
    fi
fi

RUN_DIR="$OUT_ROOT/$CAMPAIGN_ID/$CELL"

echo "[INFO] Stage-A kernel cell $((TASK_ID + 1))/${#CELLS[@]}: $CELL"
echo "[INFO] campaign=$CAMPAIGN_ID run_dir=$RUN_DIR"
echo "[INFO] validation=$VAL_SCHEME val_year=$VAL_YEAR train_year_max=$TRAIN_YEAR_MAX split_seed=$SPLIT_SEED seed=$SEED"
echo "[INFO] alphas=$ALPHAS interaction_dim=$INTERACTION_DIM rbf_g_dim=$RBF_G_DIM rbf_e_dim=$RBF_E_DIM"
echo "[INFO] solver_tol=$SOLVER_TOL solver_max_iter=$SOLVER_MAX_ITER score_test=$SCORE_TEST wandb_mode=${WANDB_MODE:-disabled}"

python -u scripts/train_kernel_gxe.py \
    --cell "$CELL" \
    --campaign-id "$CAMPAIGN_ID" \
    --data-dir "$DATA_DIR" \
    --out-root "$OUT_ROOT" \
    --val-scheme "$VAL_SCHEME" \
    --val-year "$VAL_YEAR" \
    --train-year-max "$TRAIN_YEAR_MAX" \
    --leo-val-fraction "$LEO_VAL_FRACTION" \
    --split-seed "$SPLIT_SEED" \
    --seed "$SEED" \
    --alphas "$ALPHAS" \
    --interaction-dim "$INTERACTION_DIM" \
    --rbf-g-dim "$RBF_G_DIM" \
    --rbf-e-dim "$RBF_E_DIM" \
    --solver-tol "$SOLVER_TOL" \
    --solver-max-iter "$SOLVER_MAX_ITER" \
    "${WANDB_ARGS[@]}"

if is_true "$SCORE_TEST"; then
    if [[ ! -f scripts/score_kernel_predictions.py ]]; then
        echo "[ERROR] SCORE_TEST=$SCORE_TEST but scripts/score_kernel_predictions.py is missing." >&2
        exit 2
    fi
    SCORE_WANDB_ARGS=()
    if is_true "$WANDB_REPORT"; then
        SCORE_WANDB_ARGS=(
            --wandb
            --wandb-name "${CAMPAIGN_ID}-${CELL}-score"
            --wandb-group "$WANDB_GROUP"
            --wandb-mode "$WANDB_MODE"
        )
        if [[ -n "${WANDB_PROJECT:-}" ]]; then
            SCORE_WANDB_ARGS+=(--wandb-project "$WANDB_PROJECT")
        fi
        if [[ -n "${WANDB_ENTITY:-}" ]]; then
            SCORE_WANDB_ARGS+=(--wandb-entity "$WANDB_ENTITY")
        fi
    fi
    python -u scripts/score_kernel_predictions.py \
        --run-dir "$RUN_DIR" \
        --data-dir "$DATA_DIR" \
        "${SCORE_WANDB_ARGS[@]}"
else
    echo "[INFO] SCORE_TEST=$SCORE_TEST; leaving the frozen 2024 predictions unscored."
fi

echo "[INFO] Completed cell=$CELL campaign=$CAMPAIGN_ID"
