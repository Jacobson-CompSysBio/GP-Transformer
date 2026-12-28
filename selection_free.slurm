#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J selection-free
#SBATCH -N 4
#SBATCH -t 12:00:00
#SBATCH -p extended
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --open-mode=truncate

# Selection-free runs of the frozen recipe (j4227430, the env-affine calibrated run of record):
# train on every 2014-2023 environment (FULL_DATA=True: the LEO split is only an in-sample
# monitor), save checkpoints at fixed epochs 25-400, and choose none of them. The prediction is
# the average over checkpoints and seeds (scripts/average_checkpoints.py).
#
# CELLS lists the runs, done one after another in this allocation: a seed, or seed:fold.
#   2024:  each run's 16 checkpoints are scored on 2024 by scripts/eval.py.
#     CELLS="1 2 3 4 5" sbatch selection_free.slurm
#     python scripts/average_checkpoints.py --job <job> --seeds 1 2 3 4 5
#     HYBRID_BAGS=8 CELLS="1 2 3" sbatch selection_free.slurm  # omit a different eighth per seed
#     TRAINING_TARGETS_PATH=<csv> CELLS="1 2 3" sbatch selection_free.slurm  # fitted values as targets
#     DISTILL_TARGETS_PATH=<csv> CELLS="1 2 3" sbatch selection_free.slurm   # + ranking loss toward them
#       (DISTILL_WEIGHT, default 1.0, weights that second term; the main target stays the yield)
#   EXPECTED_CODE_COMMIT=<sha> makes a queued job stop if scripts/ or utils/ changed after submission.
#   Year-ahead folds (scripts/build_forward_folds.py): train on the years before the fold's year,
#   score every checkpoint on that year inside train.py. 2024 is not read.
#     CELLS="1:fwd_2018 1:fwd_2020 1:fwd_2022 2:fwd_2018 2:fwd_2020 2:fwd_2022 3:fwd_2018 3:fwd_2020 3:fwd_2022" \
#       sbatch selection_free.slurm
#     python scripts/average_checkpoints.py --job <job> --folds fwd_2018 fwd_2020 fwd_2022
#     To compare the three seeds per fold automatically, set ANALYSIS_FOLDS and ANALYSIS_CONTROL_JOB.
#   Smoke test (one node needs GBS=2048 to fit in memory):
#     sbatch -N 1 -p batch -t 0:30:00 --export=ALL,CELLS=1,GBS=2048,NUM_EPOCHS=5,MIN_EPOCHS=5,CHECKPOINT_EPOCHS="2 4" \
#       selection_free.slurm
# Any recipe variable below can be overridden the same way with --export. A failed run is
# reported and the next one still runs; the job exits nonzero if any failed.
#
# GBS and the node count together set the per-GPU microbatch, and envpcc averages correlations
# over the environments of that microbatch only (MIN_SAMPLES_PER_ENV rows each), so GBS/NGPUS/32
# is how many environments each gradient sees: 8 at the default GBS=8192 on 4 nodes.
#
# Time: about 75 min of training per run on 4 nodes, plus ~1 min per checkpoint scored on 2024.

set -o pipefail
ulimit -S -c 0

module purge
module load PrgEnv-gnu/8.6.0
module load rocm/6.3.1
module load craype-accel-amd-gfx90a
source /lustre/orion/syb111/proj-shared/Environments/source_miniconda_frontier.sh
source activate /lustre/orion/syb111/world-shared/environments/pytorch-rocm/

### frozen recipe (j4227430: wandb jail-ai/gxe-transformer/tkrp3xxb, commit 08b0ee5) ###
export G_ENC=True E_ENC=True LD_ENC=True GXE_ENC=tf WG=True FULL_TRANSFORMER=True
export G_ENCODER_TYPE=moe MOE_NUM_EXPERTS=8 MOE_TOP_K=2 MOE_SHARED_EXPERT=True
export MOE_EXPERT_HIDDEN_DIM=256 MOE_SHARED_EXPERT_HIDDEN_DIM=256 MOE_LOSS_WEIGHT=0.01
export G_LAYERS=1 LD_LAYERS=1 MLP_LAYERS=1 GXE_LAYERS=1 HEADS=4 EMB_SIZE=256 DROPOUT=0.15
export G_INPUT_TYPE=tokens ENV_CATEGORICAL_MODE=drop SCALE_TARGETS=False
export SNP_TOKENIZER="${SNP_TOKENIZER:-shared}"
export GBS="${GBS:-8192}" LR="${LR:-1e-4}" WEIGHT_DECAY=1e-5 EARLY_STOP=200
export LOSS="${LOSS:-envpcc}" LOSS_WEIGHTS="${LOSS_WEIGHTS:-1.0}" ENV_STRATIFIED=True MIN_SAMPLES_PER_ENV=32
export RANKING_TEMPERATURE="${RANKING_TEMPERATURE:-1.0}" PAIR_HUBER_DELTA="${PAIR_HUBER_DELTA:-1.0}"
export CONTRASTIVE_MODE=e CONTRASTIVE_WEIGHT=0.1 CONTRASTIVE_TEMPERATURE=0.1 CONTRASTIVE_SIM_TYPE=grm
export CONTRASTIVE_LOSS_TYPE=mse ENV_CONTRASTIVE_WEIGHT=0.1 ENV_CONTRASTIVE_TEMPERATURE=0.5
export CONTRASTIVE_WARMUP_EPOCHS=50 CONTRASTIVE_RAMP_EPOCHS=50
export CALIBRATION_MODE=env_affine
export CALIBRATION_START_EPOCH="${CALIBRATION_START_EPOCH:-150}" CALIBRATION_RAMP_EPOCHS="${CALIBRATION_RAMP_EPOCHS:-100}"
export CALIBRATION_RAMP_ZERO_AT_START=True CALIBRATION_DETACH_RANK_UNTIL_EPOCH="${CALIBRATION_DETACH_RANK_UNTIL_EPOCH:-250}"
export CALIBRATION_JOINT_GRAD_FRACTION=0.10 ENVCCC_WEIGHT=0.10 HUBER_WEIGHT=0.02 HUBER_DELTA=1.0
export LEO_VAL=True LEO_VAL_FRACTION=0.15 PROXY_VALIDATION_MODE=none
export USE_PARENT_EMBEDDINGS=False USE_DUAL_CHANNEL=False

### selection-free schedule ###
# The cosine learning-rate schedule spans min(2 x EARLY_STOP, NUM_EPOCHS) = 400 epochs.
export FULL_DATA=True
export HYBRID_BAGS="${HYBRID_BAGS:-0}"
export TRAINING_TARGETS_PATH="${TRAINING_TARGETS_PATH:-}"
export DISTILL_TARGETS_PATH="${DISTILL_TARGETS_PATH:-}" DISTILL_WEIGHT="${DISTILL_WEIGHT:-1.0}"
export NUM_EPOCHS="${NUM_EPOCHS:-401}" MIN_EPOCHS="${MIN_EPOCHS:-401}"
export CHECKPOINT_EPOCHS="${CHECKPOINT_EPOCHS:-25 50 75 100 125 150 175 200 225 250 275 300 325 350 375 400}"
# Fixed pairs, all plot replicates, shared scorer; observation only, never an epoch selector.
export DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-25}"
export DIAGNOSTICS_HYBRIDS_PER_ENV="${DIAGNOSTICS_HYBRIDS_PER_ENV:-64}"
export DIAGNOSTICS_SEED="${DIAGNOSTICS_SEED:-0}"
export BACKTEST_ASSIGNMENTS_PATH="${BACKTEST_ASSIGNMENTS_PATH:-data/results/forward_panel_cv/v1/assignments.csv.gz}"

CELLS="${CELLS:?set CELLS, e.g. CELLS=\"1 2 3\" or CELLS=\"1:fwd_2018\"}"
NGPUS=$((SLURM_NNODES * 8))
if (( GBS % NGPUS != 0 )); then
    echo "[ERROR] GBS=$GBS is not divisible by $NGPUS GPUs" >&2
    exit 2
fi
export BATCH_SIZE=$((GBS / NGPUS))

export https_proxy=http://proxy.ccs.ornl.gov:3128 http_proxy=http://proxy.ccs.ornl.gov:3128
export WANDB_HTTP_TIMEOUT=90 WANDB_INIT_TIMEOUT=300  # a fold run was lost to wandb's 90 s start-up limit
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n1) MASTER_PORT=6000
export NCCL_SOCKET_IFNAME=hsn0
export MIOPEN_USER_DB_PATH=/tmp/miopen-$SLURM_JOB_ID MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-$SLURM_JOB_ID
export MIOPEN_FIND_MODE=NORMAL
rm -rf "$MIOPEN_USER_DB_PATH" && mkdir -p "$MIOPEN_USER_DB_PATH"
mkdir -p logs/ckpt_ids logs/run_ids checkpoints data/results

echo "[INFO] cells: $CELLS | gbs=$GBS gpus=$NGPUS microbatch=$BATCH_SIZE epochs=$NUM_EPOCHS"
echo "[INFO] objective=$LOSS temperature=$RANKING_TEMPERATURE pair_huber_delta=$PAIR_HUBER_DELTA target_scale=${RANKING_TARGET_SCALE:-training_population_sd}"
echo "[INFO] code: $(git rev-parse HEAD) $(git status --porcelain --untracked-files=no | wc -l) modified tracked file(s)"
if [[ -n "${EXPECTED_CODE_COMMIT:-}" ]] && ! git diff --quiet "$EXPECTED_CODE_COMMIT" -- scripts utils; then
    echo "[ERROR] scripts/ or utils/ differ from $EXPECTED_CODE_COMMIT; not running" >&2
    exit 3
fi
if [[ -n "$TRAINING_TARGETS_PATH" ]]; then
    echo "[INFO] training targets: $TRAINING_TARGETS_PATH sha256=$(sha256sum "$TRAINING_TARGETS_PATH" | cut -d' ' -f1)"
fi
if [[ -n "$DISTILL_TARGETS_PATH" ]]; then
    echo "[INFO] distillation targets: $DISTILL_TARGETS_PATH weight=$DISTILL_WEIGHT sha256=$(sha256sum "$DISTILL_TARGETS_PATH" | cut -d' ' -f1)"
fi

common_args() {  # the model arguments train.py and eval.py share
    echo --batch_size $BATCH_SIZE --gbs $GBS --g_enc $G_ENC --e_enc $E_ENC --ld_enc $LD_ENC \
        --gxe_enc $GXE_ENC --wg $WG --full_transformer $FULL_TRANSFORMER --num_epochs $NUM_EPOCHS \
        --lr $LR --weight_decay $WEIGHT_DECAY --dropout $DROPOUT --early_stop $EARLY_STOP \
        --g_layers $G_LAYERS --ld_layers $LD_LAYERS --mlp_layers $MLP_LAYERS --gxe_layers $GXE_LAYERS \
        --heads $HEADS --emb_size $EMB_SIZE --g_input_type $G_INPUT_TYPE --snp_tokenizer $SNP_TOKENIZER \
        --env_categorical_mode $ENV_CATEGORICAL_MODE --loss $LOSS --loss_weights $LOSS_WEIGHTS \
        --ranking_temperature $RANKING_TEMPERATURE --pair_huber_delta $PAIR_HUBER_DELTA \
        --scale_targets $SCALE_TARGETS --calibration_mode $CALIBRATION_MODE
    if [[ -n "${RANKING_TARGET_SCALE:-}" ]]; then
        echo --ranking_target_scale "$RANKING_TARGET_SCALE"
    fi
}

run_cell() {  # $1 = seed, $2 = fold (empty: train on 2014-2023, score 2024)
    local seed=$1 fold=$2
    local run_key="${SLURM_JOB_ID}_s${seed}${fold:+_$fold}"
    export SEED=$seed
    if [[ -n "$fold" ]]; then
        export VAL_SCHEME=backtest BACKTEST_FOLD_ID=$fold
    else
        export VAL_SCHEME=leo
        unset BACKTEST_FOLD_ID
    fi
    export WANDB_RUN_ID_FILE="logs/run_ids/wandb_run_id_${run_key}.txt"
    export CHECKPOINT_DIR_FILE="logs/ckpt_ids/checkpoint_dir_${run_key}.txt"
    rm -f "$WANDB_RUN_ID_FILE" "$CHECKPOINT_DIR_FILE"

    srun -N ${SLURM_NNODES} -n ${NGPUS} --gpus-per-task=1 --cpu-bind=cores --export=ALL --kill-on-bad-exit=1 \
        python -u scripts/train.py $(common_args) --seed $seed --val_scheme $VAL_SCHEME \
            --leo_val $LEO_VAL --leo_val_fraction $LEO_VAL_FRACTION \
            --g_encoder_type $G_ENCODER_TYPE --moe_num_experts $MOE_NUM_EXPERTS --moe_top_k $MOE_TOP_K \
            --moe_shared_expert $MOE_SHARED_EXPERT --moe_expert_hidden_dim $MOE_EXPERT_HIDDEN_DIM \
            --moe_shared_expert_hidden_dim $MOE_SHARED_EXPERT_HIDDEN_DIM --moe_loss_weight $MOE_LOSS_WEIGHT \
            --env_stratified $ENV_STRATIFIED --min_samples_per_env $MIN_SAMPLES_PER_ENV \
            --contrastive_mode $CONTRASTIVE_MODE --contrastive_weight $CONTRASTIVE_WEIGHT \
            --contrastive_temperature $CONTRASTIVE_TEMPERATURE --contrastive_sim_type $CONTRASTIVE_SIM_TYPE \
            --contrastive_loss_type $CONTRASTIVE_LOSS_TYPE --env_contrastive_weight $ENV_CONTRASTIVE_WEIGHT \
            --env_contrastive_temperature $ENV_CONTRASTIVE_TEMPERATURE \
            --contrastive_warmup_epochs $CONTRASTIVE_WARMUP_EPOCHS --contrastive_ramp_epochs $CONTRASTIVE_RAMP_EPOCHS \
            --proxy_validation_mode $PROXY_VALIDATION_MODE \
            --calibration_start_epoch $CALIBRATION_START_EPOCH --calibration_ramp_epochs $CALIBRATION_RAMP_EPOCHS \
            --calibration_detach_rank_until_epoch $CALIBRATION_DETACH_RANK_UNTIL_EPOCH \
            --calibration_joint_grad_fraction $CALIBRATION_JOINT_GRAD_FRACTION \
            --envccc_weight $ENVCCC_WEIGHT --huber_weight $HUBER_WEIGHT \
            --use_parent_embeddings $USE_PARENT_EMBEDDINGS --use_dual_channel $USE_DUAL_CHANNEL || return 1

    [[ -n "$fold" ]] && return 0  # fold runs scored their held-out year in train.py
    local checkpoint_dir failed=0
    checkpoint_dir=$(cat "$CHECKPOINT_DIR_FILE") || return 1
    for f in "$checkpoint_dir"/epoch_*.pt; do
        echo "[INFO] scoring $(basename "$f" .pt) of $(basename "$checkpoint_dir") on 2024"
        WANDB_MODE=disabled python -u scripts/eval.py $(common_args) \
            --checkpoint_dir "$checkpoint_dir" --checkpoint_tag "$(basename "$f" .pt)" || failed=1
    done
    # Scoring runs with wandb off so a run is not re-opened once per checkpoint; the scores go up
    # in one resume at the end, as a curve over epochs on this run.
    if [[ -s "$WANDB_RUN_ID_FILE" ]]; then
        WANDB_RUN_ID=$(cat "$WANDB_RUN_ID_FILE") python -u scripts/eval.py $(common_args) \
            --checkpoint_dir "$checkpoint_dir" --publish_checkpoint_scores True || failed=1
    else
        echo "[WARNING] no wandb run id for seed $seed; 2024 scores stay in data/results only"
    fi
    return $failed
}

status=0
for cell in $CELLS; do
    IFS=: read -r seed fold <<< "$cell"
    echo "[CELL] seed=$seed${fold:+ fold=$fold} start $(date -Is)"
    if run_cell "$seed" "$fold"; then
        echo "[CELL] seed=$seed${fold:+ fold=$fold} done $(date -Is)"
    else
        echo "[CELL] seed=$seed${fold:+ fold=$fold} FAILED $(date -Is)"
        status=1
    fi
done
if [[ "$status" == 0 && -n "${ANALYSIS_FOLDS:-}" && "$CELLS" == *:* ]]; then
    read -r -a folds <<< "$ANALYSIS_FOLDS"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u scripts/average_checkpoints.py \
        --job "$SLURM_JOB_ID" --folds "${folds[@]}" --control-job "${ANALYSIS_CONTROL_JOB:?}" || status=1
fi
if [[ "$status" == 0 && "${ANALYZE_2024:-False}" == True && "$CELLS" != *:* ]]; then
    read -r -a analysis_incumbents <<< "${ANALYSIS_INCUMBENT_JOBS:-6156679 6193075}"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u scripts/average_checkpoints.py \
        --job "$SLURM_JOB_ID" --seeds $CELLS --control-job "${ANALYSIS_CONTROL_JOB:-6156679}" \
        --incumbent-jobs "${analysis_incumbents[@]}" --incumbent-seeds 1 2 3 4 5 \
        --n-boot "${ANALYSIS_N_BOOT:-10000}" --seed 0 \
        --output-dir "${ANALYSIS_OUTPUT_DIR:-data/results/checkpoint_selection_2024/objectives_20261222/${LOSS}_j${SLURM_JOB_ID}}" || status=1
fi
exit $status
