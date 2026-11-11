#!/bin/bash

set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./submit_kernel_baselines.sh [--dry-run] [--campaign-id ID]

Submit exactly three deterministic Stage-A kernel cells as one Slurm array:
  0 linear_main
  1 linear_rn
  2 gaussian_rn

Environment overrides include DATA_DIR, OUT_ROOT, VAL_SCHEME, VAL_YEAR,
TRAIN_YEAR_MAX, ALPHAS, INTERACTION_DIM, RBF_G_DIM, RBF_E_DIM, SCORE_TEST,
WANDB_REPORT, WANDB_MODE, WANDB_PROJECT, and WANDB_ENTITY.
EOF
}

DRY_RUN=False
REQUESTED_CAMPAIGN_ID="${CAMPAIGN_ID:-}"

while (( $# )); do
    case "$1" in
        --dry-run)
            DRY_RUN=True
            shift
            ;;
        --campaign-id)
            if (( $# < 2 )); then
                echo "[ERROR] --campaign-id requires a value." >&2
                exit 2
            fi
            REQUESTED_CAMPAIGN_ID="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
REPO_ROOT="${REPO_ROOT:-$SCRIPT_DIR}"
if [[ "$REPO_ROOT" != /* || ! -f "$REPO_ROOT/kernel_baselines.slurm" || ! -f "$REPO_ROOT/best_train.slurm" ]]; then
    echo "[ERROR] Cannot locate the GP-Transformer repository at '$REPO_ROOT'." >&2
    exit 2
fi
REPO_ROOT="$(cd -- "$REPO_ROOT" && pwd -P)"

CAMPAIGN_ID="${REQUESTED_CAMPAIGN_ID:-kernel-stage-a-$(date -u +%Y%m%d-%H%M%S)}"
if [[ ! "$CAMPAIGN_ID" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "[ERROR] Campaign ID may contain only letters, digits, dot, dash, and underscore." >&2
    exit 2
fi

OUT_ROOT_VALUE="${OUT_ROOT:-data/results/kernel_baselines}"
if [[ "$OUT_ROOT_VALUE" = /* ]]; then
    CAMPAIGN_DIR="$OUT_ROOT_VALUE/$CAMPAIGN_ID"
else
    CAMPAIGN_DIR="$REPO_ROOT/$OUT_ROOT_VALUE/$CAMPAIGN_ID"
fi
if [[ -e "$CAMPAIGN_DIR" ]]; then
    echo "[ERROR] Campaign output already exists: $CAMPAIGN_DIR" >&2
    echo "[ERROR] Use a new --campaign-id to avoid mixing or overwriting cells." >&2
    exit 2
fi

SBATCH_CMD=(
    sbatch
    --parsable
    --export="ALL,REPO_ROOT=$REPO_ROOT,CAMPAIGN_ID=$CAMPAIGN_ID"
    "$REPO_ROOT/kernel_baselines.slurm"
)

echo "[INFO] campaign=$CAMPAIGN_ID"
echo "[INFO] cells=linear_main,linear_rn,gaussian_rn"
echo "[INFO] partition=batch array=0-2 nodes_per_cell=1 cpus_per_cell=56 walltime=02:00:00"
echo "[INFO] score_test=${SCORE_TEST:-True} wandb_report=${WANDB_REPORT:-True} wandb_mode=${WANDB_MODE:-online}"

if [[ "$DRY_RUN" == "True" ]]; then
    printf '[DRY RUN] '
    printf '%q ' "${SBATCH_CMD[@]}"
    printf '\n'
    exit 0
fi

mkdir -p "$REPO_ROOT/logs/kernel_baselines"
job_id="$("${SBATCH_CMD[@]}")"
echo "[INFO] submitted job_array=$job_id campaign=$CAMPAIGN_ID"
