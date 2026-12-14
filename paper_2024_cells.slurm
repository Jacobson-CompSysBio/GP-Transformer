#!/bin/bash
#SBATCH -A SYB114
#SBATCH -J paper-2024-cells
#SBATCH -N 4
#SBATCH -t 24:00:00
#SBATCH -p extended
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err
#SBATCH --open-mode=truncate

# Run several (training seed, LEO seed) cells of the frozen recipe one after another in one
# 4-node allocation, each through paper_2024.slurm with its own RUN_KEY. One job instead of
# one per cell: extended runs one job per user at a time anyway, and it uses one of the
# account's submitted-job slots.
#
#   CELLS="SEED:LEO_SEED ..." picks the cells, in order. Everything else is passed through
#   (MIN_EPOCHS, CHECKPOINT_EPOCHS, EVAL_TAGS, ALIGNED_YIELD_SCORING, ...), e.g.
#     CELLS="3:1 1:3 1:1 3:3" MIN_EPOCHS=1000 CHECKPOINT_EPOCHS=25,50,100 EVAL_TAGS=best_leo,epochs \
#       sbatch --export=ALL paper_2024_cells.slurm
#   A third field names a backtest fold (BACKTEST_FOLD_ID) for recipes that train on one, e.g.
#     CELLS="1:1:fwd_2018 1:1:fwd_2020" RECIPE_FILE=configs/paper_recipe_v1_forward.env \
#       sbatch --export=ALL paper_2024_cells.slurm
#
# A failed cell is reported and the next one still runs; the job exits nonzero if any failed.

set -o pipefail
CELLS="${CELLS:?set CELLS, e.g. CELLS=\"3:1 1:3\"}"
status=0
for cell in $CELLS; do
    IFS=: read -r SEED LEO_SEED FOLD <<< "$cell"
    export SEED LEO_SEED
    if [[ -n "$FOLD" ]]; then export BACKTEST_FOLD_ID="$FOLD"; fi
    export RUN_KEY="${SLURM_JOB_ID}_s${SEED}l${LEO_SEED}${FOLD:+_$FOLD}"
    echo "[CELL] seed=$SEED leo_seed=$LEO_SEED${FOLD:+ fold=$FOLD} run_key=$RUN_KEY start $(date -Is)"
    if bash paper_2024.slurm; then
        echo "[CELL] $RUN_KEY done $(date -Is)"
    else
        echo "[CELL] $RUN_KEY FAILED $(date -Is)"
        status=1
    fi
done
exit $status
