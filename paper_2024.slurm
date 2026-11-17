#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J paper-2024
#SBATCH -N 4
#SBATCH -t 10:00:00
#SBATCH -p extended
#SBATCH --array=1-5
#SBATCH -o logs/%x-%A_%a.out
#SBATCH -e logs/%x-%A_%a.err
#SBATCH --open-mode=truncate

# Chapter 3 frozen recipe (configs/paper_recipe_v1.env = j4227430), one seed per array task.
# The array task id is the seed; seed also picks the LEO validation environments.
# Partition: 4-node batch jobs are capped at 2 h, but the recipe can train up to 3000 epochs
# (~7.7 h at ~9.2 s/epoch; seeds 2/4/5 of job 5935151 were still improving at ~760 epochs).
# extended allows 4 nodes for longer but runs one job per user at a time.
#
#   Headline (pre-register in docs/DEVELOPMENT_PLAN.md first):
#     sbatch paper_2024.slurm
#   Equivalence check against j4227430's validation curve (no 2024 evaluation):
#     sbatch --array=1 --export=ALL,RUN_EVAL=False paper_2024.slurm
#   No-env / shuffled-env baselines (C4):
#     sbatch --array=1-3 --export=ALL,ENV_INPUT_MODE=zero paper_2024.slurm
#
# Then score all seeds on the same rows with intervals, e.g.
#   python scripts/score_predictions.py --output-dir data/results/paper_eval/paper_recipe_v1 \
#     --model merge 'data/results/*affcal*_s[1-5]_j<ARRAY_JOB_ID>_scored_predictions.csv' \
#     --model ridge_het data/results/reference_baselines/v1/2024/ridge_het.csv.gz --rank-only ridge_het \
#     --reference ridge_het
# (calibrated predictions are on the yield scale, so MSE is reported for this recipe).

set -eo pipefail
ulimit -S -c 0

module purge
module load PrgEnv-gnu/8.6.0
module load rocm/6.3.1
module load craype-accel-amd-gfx90a
source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm/

RECIPE_FILE="${RECIPE_FILE:-configs/paper_recipe_v1.env}"
if [[ ! -f "$RECIPE_FILE" ]]; then
    echo "[ERROR] recipe file not found: $RECIPE_FILE" >&2
    exit 2
fi
source "$RECIPE_FILE"
export RECIPE_FILE
export SEED="${SLURM_ARRAY_TASK_ID:-${SEED:-1}}"
RUN_EVAL="${RUN_EVAL:-True}"

NGPUS=$(($SLURM_NNODES * 8))
if (( GBS % NGPUS != 0 )); then
    echo "[ERROR] GBS=$GBS is not divisible by $NGPUS GPUs" >&2
    exit 2
fi
export BATCH_SIZE=$(($GBS / $NGPUS))
echo "[INFO] recipe=$PAPER_RECIPE_ID (source $RECIPE_SOURCE_RUN @ ${RECIPE_SOURCE_COMMIT:0:7}) seed=$SEED"
echo "[INFO] env_input_mode=$ENV_INPUT_MODE run_eval=$RUN_EVAL gbs=$GBS gpus=$NGPUS microbatch=$BATCH_SIZE"
echo "[INFO] code: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked file(s)"

export https_proxy=http://proxy.ccs.ornl.gov:3128
export http_proxy=$https_proxy
export WANDB_HTTP_TIMEOUT=90

RUN_KEY="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p logs/ckpt_ids logs/run_ids checkpoints data/results
export WANDB_RUN_ID_FILE="logs/run_ids/wandb_run_id_${RUN_KEY}.txt"
export CHECKPOINT_DIR_FILE="logs/ckpt_ids/checkpoint_dir_${RUN_KEY}.txt"
rm -f "$WANDB_RUN_ID_FILE" "$CHECKPOINT_DIR_FILE"

export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n1)
export MASTER_PORT=6000
export NCCL_SOCKET_IFNAME=hsn0
export MIOPEN_USER_DB_PATH=/tmp/miopen-$SLURM_JOB_ID
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
rm -rf "$MIOPEN_USER_DB_PATH" && mkdir -p "$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=NORMAL

srun -N ${SLURM_NNODES} \
    -n ${NGPUS} \
    --gpus-per-task=1 \
    --cpu-bind=cores \
    --export=ALL \
    --kill-on-bad-exit=1 \
    python -u scripts/train.py \
        --batch_size $BATCH_SIZE \
        --gbs $GBS \
        --g_enc $G_ENC \
        --e_enc $E_ENC \
        --ld_enc $LD_ENC \
        --gxe_enc $GXE_ENC \
        --wg $WG \
        --full_transformer $FULL_TRANSFORMER \
        --g_encoder_type $G_ENCODER_TYPE \
        --moe_num_experts $MOE_NUM_EXPERTS \
        --moe_top_k $MOE_TOP_K \
        --moe_shared_expert $MOE_SHARED_EXPERT \
        --moe_expert_hidden_dim $MOE_EXPERT_HIDDEN_DIM \
        --moe_shared_expert_hidden_dim $MOE_SHARED_EXPERT_HIDDEN_DIM \
        --moe_loss_weight $MOE_LOSS_WEIGHT \
        --num_epochs $NUM_EPOCHS \
        --lr $LR \
        --weight_decay $WEIGHT_DECAY \
        --dropout $DROPOUT \
        --early_stop $EARLY_STOP \
        --g_layers $G_LAYERS \
        --ld_layers $LD_LAYERS \
        --mlp_layers $MLP_LAYERS \
        --gxe_layers $GXE_LAYERS \
        --heads $HEADS \
        --emb_size $EMB_SIZE \
        --seed $SEED \
        --g_input_type $G_INPUT_TYPE \
        --env_categorical_mode $ENV_CATEGORICAL_MODE \
        --loss $LOSS \
        --loss_weights $LOSS_WEIGHTS \
        --scale_targets $SCALE_TARGETS \
        --env_stratified $ENV_STRATIFIED \
        --min_samples_per_env $MIN_SAMPLES_PER_ENV \
        --contrastive_mode $CONTRASTIVE_MODE \
        --contrastive_weight $CONTRASTIVE_WEIGHT \
        --contrastive_temperature $CONTRASTIVE_TEMPERATURE \
        --contrastive_sim_type $CONTRASTIVE_SIM_TYPE \
        --contrastive_loss_type $CONTRASTIVE_LOSS_TYPE \
        --env_contrastive_weight $ENV_CONTRASTIVE_WEIGHT \
        --env_contrastive_temperature $ENV_CONTRASTIVE_TEMPERATURE \
        --contrastive_warmup_epochs $CONTRASTIVE_WARMUP_EPOCHS \
        --contrastive_ramp_epochs $CONTRASTIVE_RAMP_EPOCHS \
        --val_scheme $VAL_SCHEME \
        --leo_val $LEO_VAL \
        --leo_val_fraction $LEO_VAL_FRACTION \
        --proxy_validation_mode $PROXY_VALIDATION_MODE \
        --proxy_tester $PROXY_TESTER \
        --proxy_holdout_frac $PROXY_HOLDOUT_FRAC \
        --proxy_seed $PROXY_SEED \
        --proxy_disjoint_from_leo $PROXY_DISJOINT_FROM_LEO \
        --calibration_mode $CALIBRATION_MODE \
        --calibration_start_epoch $CALIBRATION_START_EPOCH \
        --calibration_ramp_epochs $CALIBRATION_RAMP_EPOCHS \
        --calibration_detach_rank_until_epoch $CALIBRATION_DETACH_RANK_UNTIL_EPOCH \
        --calibration_joint_grad_fraction $CALIBRATION_JOINT_GRAD_FRACTION \
        --envccc_weight $ENVCCC_WEIGHT \
        --huber_weight $HUBER_WEIGHT \
        --use_parent_embeddings $USE_PARENT_EMBEDDINGS \
        --use_dual_channel $USE_DUAL_CHANNEL

if [[ "${RUN_EVAL,,}" != "true" ]]; then
    echo "[INFO] RUN_EVAL=$RUN_EVAL: training only; 2024 was not evaluated."
    exit 0
fi

if [[ -f "$WANDB_RUN_ID_FILE" ]]; then
    export WANDB_RESUME=allow
    export WANDB_RUN_ID=$(cat "$WANDB_RUN_ID_FILE")
else
    echo "[WARNING] WandB run id file not found; eval will start a new run."
    unset WANDB_RESUME WANDB_RUN_ID
fi
if [[ ! -f "$CHECKPOINT_DIR_FILE" ]]; then
    echo "[ERROR] checkpoint dir file not found: $CHECKPOINT_DIR_FILE" >&2
    exit 2
fi
CHECKPOINT_DIR=$(cat "$CHECKPOINT_DIR_FILE")
echo "[INFO] evaluating $CHECKPOINT_DIR ($CHECKPOINT_TAG) on 2024"

python -u scripts/eval.py \
    --batch_size $BATCH_SIZE \
    --gbs $GBS \
    --g_enc $G_ENC \
    --e_enc $E_ENC \
    --ld_enc $LD_ENC \
    --gxe_enc $GXE_ENC \
    --wg $WG \
    --full_transformer $FULL_TRANSFORMER \
    --num_epochs $NUM_EPOCHS \
    --lr $LR \
    --weight_decay $WEIGHT_DECAY \
    --dropout $DROPOUT \
    --early_stop $EARLY_STOP \
    --g_layers $G_LAYERS \
    --ld_layers $LD_LAYERS \
    --mlp_layers $MLP_LAYERS \
    --gxe_layers $GXE_LAYERS \
    --heads $HEADS \
    --emb_size $EMB_SIZE \
    --g_input_type $G_INPUT_TYPE \
    --env_categorical_mode $ENV_CATEGORICAL_MODE \
    --checkpoint_dir "$CHECKPOINT_DIR" \
    --checkpoint_tag $CHECKPOINT_TAG \
    --loss $LOSS \
    --loss_weights $LOSS_WEIGHTS \
    --scale_targets $SCALE_TARGETS \
    --calibration_mode $CALIBRATION_MODE
