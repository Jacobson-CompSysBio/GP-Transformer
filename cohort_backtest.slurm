#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J cohort-cv00
#SBATCH -N 4
#SBATCH -t 01:20:00
#SBATCH -p batch
#SBATCH --array=0-4
#SBATCH -o logs/%x-%A_%a.out # Out Path
#SBATCH -e logs/%x-%A_%a.err # Err Path
#SBATCH --open-mode=truncate # Overwrite .out/.err

# Two-year-cohort CV00 backtest: one array task per held-out cohort.
# Inner validation holds out 15% of the fold's training envs and ~15% of its rows
# by parent1 group. Two selectors are tracked on the same trajectory: 'leo' (known
# hybrids in held-out envs) and 'novel' (held-out hybrids in held-out envs). Each
# one's best checkpoint is scored once on the outer cohort afterwards
# (checkpoints/<run>/backtest/). The 2024 test set is never evaluated here.
# INNER_HOLDOUT_PARENT1_FRAC=0 restores the plain-LEO setup.
#
# Build folds first:
#   python scripts/build_cohort_folds.py --output-dir data/results/cohort_cv00/v1
# Run the control recipe (override any hyperparameter with --export=ALL,VAR=...):
#   sbatch cohort_backtest.slurm
#   sbatch --array=4 --export=ALL,SEED=2 cohort_backtest.slurm
# Score a recipe at a fixed epoch chosen leave-one-cohort-out from the audit curves:
#   python scripts/loco_fixed_epoch.py --run-glob '<recipe glob>' [--reference-glob '<control glob>']

### env, modules, and settings ###
set -eo pipefail

ulimit -S -c 0 # disaple core dumps

module purge
module load PrgEnv-gnu/8.6.0
module load rocm/6.3.1
module load craype-accel-amd-gfx90a

source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm/

### backtest fold ###
# BACKTEST_FOLDS overrides the fold list (colon-separated; match --array to its length), e.g.
#   sbatch --array=0-3 --export=ALL,BACKTEST_ASSIGNMENTS_PATH=data/results/known_tester_cv00/v1/assignments.csv.gz,BACKTEST_FOLDS=year_2014:year_2015:year_2016:year_2019 cohort_backtest.slurm
IFS=: read -ra FOLDS <<< "${BACKTEST_FOLDS:-cohort_2014_2015:cohort_2016_2017:cohort_2018_2019:cohort_2020_2021:cohort_2022_2023}"
export BACKTEST_FOLD_ID="${BACKTEST_FOLD_ID:-${FOLDS[${SLURM_ARRAY_TASK_ID:-4}]}}"
export BACKTEST_ASSIGNMENTS_PATH="${BACKTEST_ASSIGNMENTS_PATH:-data/results/cohort_cv00/v1/assignments.csv.gz}"
export OUTER_AUDIT_EVERY="${OUTER_AUDIT_EVERY:-25}"  # audit-only outer scores; never used for selection
export MAX_TRAIN_MINUTES="${MAX_TRAIN_MINUTES:-65}"  # safeguard; 400 epochs take ~45 min. Leaves time for outer scoring inside -t 01:20:00
# novel-hybrid inner cell: held-out parent1 groups (~15% of training rows) in the held-out LEO envs
export INNER_HOLDOUT_PARENT1_FRAC="${INNER_HOLDOUT_PARENT1_FRAC:-0.15}"
export INNER_SELECTOR="${INNER_SELECTOR:-novel}"
export MARKER_MASK_PROB="${MARKER_MASK_PROB:-0}"
export VAL_SCHEME=backtest
export PROXY_VALIDATION_MODE=none
export LEO_VAL_FRACTION="${LEO_VAL_FRACTION:-0.15}"
if [[ ! -f "$BACKTEST_ASSIGNMENTS_PATH" ]]; then
    echo "[ERROR] assignments not found: $BACKTEST_ASSIGNMENTS_PATH (run scripts/build_cohort_folds.py)"
    exit 2
fi
echo "[INFO] fold=$BACKTEST_FOLD_ID assignments=$BACKTEST_ASSIGNMENTS_PATH"

### train hyperparameters (control = best_train.slurm) ###
export G_ENC="${G_ENC:-True}"
export E_ENC="${E_ENC:-True}"
export LD_ENC="${LD_ENC:-True}"
export GXE_ENC="${GXE_ENC:-tf}"
export WG="${WG:-True}"
export FULL_TRANSFORMER="${FULL_TRANSFORMER:-True}"

export G_ENCODER_TYPE="${G_ENCODER_TYPE:-moe}"
export MOE_NUM_EXPERTS="${MOE_NUM_EXPERTS:-8}"
export MOE_TOP_K="${MOE_TOP_K:-2}"
export MOE_SHARED_EXPERT="${MOE_SHARED_EXPERT:-True}"
export MOE_EXPERT_HIDDEN_DIM="${MOE_EXPERT_HIDDEN_DIM:-256}"
export MOE_SHARED_EXPERT_HIDDEN_DIM="${MOE_SHARED_EXPERT_HIDDEN_DIM:-256}"
export MOE_LOSS_WEIGHT="${MOE_LOSS_WEIGHT:-0.01}"

export GBS="${GBS:-8192}"
NGPUS=$(($SLURM_NNODES * 8))
MBS=$(($GBS / $NGPUS))
export BATCH_SIZE=$MBS
echo "Training with global batch size $GBS on $NGPUS GPUs (microbatch size $MBS)"

# 400 epochs with EARLY_STOP=400 runs the whole audit curve and keeps the 400-epoch cosine horizon
# (min(2*EARLY_STOP, NUM_EPOCHS)) of the Phase 0 control runs (3000 epochs, EARLY_STOP=200).
export NUM_EPOCHS="${NUM_EPOCHS:-400}"
export LR="${LR:-1e-4}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
export DROPOUT="${DROPOUT:-0.15}"
export EARLY_STOP="${EARLY_STOP:-400}"

export G_LAYERS="${G_LAYERS:-1}"
export LD_LAYERS="${LD_LAYERS:-1}"
export MLP_LAYERS="${MLP_LAYERS:-1}"
export GXE_LAYERS="${GXE_LAYERS:-1}"

export HEADS="${HEADS:-4}"
export EMB_SIZE="${EMB_SIZE:-256}"
export SEED="${SEED:-1}"
export SCALE_TARGETS="${SCALE_TARGETS:-False}"
export G_INPUT_TYPE="${G_INPUT_TYPE:-tokens}"
export ENV_CATEGORICAL_MODE="${ENV_CATEGORICAL_MODE:-drop}"

export LOSS="${LOSS:-envpcc}"
export LOSS_WEIGHTS="${LOSS_WEIGHTS:-1.0}"
export ENV_STRATIFIED="${ENV_STRATIFIED:-True}"
export MIN_SAMPLES_PER_ENV="${MIN_SAMPLES_PER_ENV:-32}"

export CONTRASTIVE_MODE="${CONTRASTIVE_MODE:-e}"
export CONTRASTIVE_WEIGHT="${CONTRASTIVE_WEIGHT:-0.1}"
export CONTRASTIVE_TEMPERATURE="${CONTRASTIVE_TEMPERATURE:-0.1}"
export CONTRASTIVE_SIM_TYPE="${CONTRASTIVE_SIM_TYPE:-grm}"
export CONTRASTIVE_LOSS_TYPE="${CONTRASTIVE_LOSS_TYPE:-mse}"
export ENV_CONTRASTIVE_WEIGHT="${ENV_CONTRASTIVE_WEIGHT:-0.1}"
export ENV_CONTRASTIVE_TEMPERATURE="${ENV_CONTRASTIVE_TEMPERATURE:-0.5}"
export CONTRASTIVE_WARMUP_EPOCHS="${CONTRASTIVE_WARMUP_EPOCHS:-50}"
export CONTRASTIVE_RAMP_EPOCHS="${CONTRASTIVE_RAMP_EPOCHS:-50}"

export CALIBRATION_MODE="${CALIBRATION_MODE:-none}"
export CALIBRATION_START_EPOCH="${CALIBRATION_START_EPOCH:-150}"
export CALIBRATION_RAMP_EPOCHS="${CALIBRATION_RAMP_EPOCHS:-100}"
export CALIBRATION_DETACH_RANK_UNTIL_EPOCH="${CALIBRATION_DETACH_RANK_UNTIL_EPOCH:-250}"
export CALIBRATION_JOINT_GRAD_FRACTION="${CALIBRATION_JOINT_GRAD_FRACTION:-0.10}"
export ENVCCC_WEIGHT="${ENVCCC_WEIGHT:-0.10}"
export HUBER_WEIGHT="${HUBER_WEIGHT:-0.02}"
export USE_PARENT_EMBEDDINGS="${USE_PARENT_EMBEDDINGS:-False}"
export USE_DUAL_CHANNEL="${USE_DUAL_CHANNEL:-False}"

### wandb settings ###
export https_proxy=http://proxy.ccs.ornl.gov:3128
export http_proxy=$https_proxy
export WANDB_HTTP_TIMEOUT=90

mkdir -p logs/ckpt_ids logs/run_ids checkpoints data/results
RUN_KEY="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
export WANDB_RUN_ID_FILE="logs/run_ids/wandb_run_id_${RUN_KEY}.txt"
export CHECKPOINT_DIR_FILE="logs/ckpt_ids/checkpoint_dir_${RUN_KEY}.txt"
rm -f "$WANDB_RUN_ID_FILE" "$CHECKPOINT_DIR_FILE"

### network / rccl settings ###
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n1)
export MASTER_PORT=6000
export NCCL_SOCKET_IFNAME=hsn0

### miopen settings ###
export MIOPEN_USER_DB_PATH=/tmp/miopen-$SLURM_JOB_ID
export MIOPEN_CUSTOM_CACHE_DIR=$MIOPEN_USER_DB_PATH
rm -rf "$MIOPEN_USER_DB_PATH" && mkdir -p "$MIOPEN_USER_DB_PATH"
export MIOPEN_FIND_MODE=NORMAL

### srun (nested backtest: train with inner LEO, then score the outer cohort once) ###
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
        --leo_val_fraction $LEO_VAL_FRACTION \
        --proxy_validation_mode $PROXY_VALIDATION_MODE \
        --backtest_assignments_path $BACKTEST_ASSIGNMENTS_PATH \
        --backtest_fold_id $BACKTEST_FOLD_ID \
        --outer_audit_every $OUTER_AUDIT_EVERY \
        --max_train_minutes $MAX_TRAIN_MINUTES \
        --inner_holdout_parent1_frac $INNER_HOLDOUT_PARENT1_FRAC \
        --inner_selector $INNER_SELECTOR \
        --marker_mask_prob $MARKER_MASK_PROB \
        --calibration_mode $CALIBRATION_MODE \
        --calibration_start_epoch $CALIBRATION_START_EPOCH \
        --calibration_ramp_epochs $CALIBRATION_RAMP_EPOCHS \
        --calibration_detach_rank_until_epoch $CALIBRATION_DETACH_RANK_UNTIL_EPOCH \
        --calibration_joint_grad_fraction $CALIBRATION_JOINT_GRAD_FRACTION \
        --envccc_weight $ENVCCC_WEIGHT \
        --huber_weight $HUBER_WEIGHT \
        --use_parent_embeddings $USE_PARENT_EMBEDDINGS \
        --use_dual_channel $USE_DUAL_CHANNEL
