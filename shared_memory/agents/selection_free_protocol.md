# Selection-free training and year-ahead folds (2026-12-18)

**Scope update, 2026-12-21:** The current AGENTS.md explicitly permits 2024-guided
development and requires reporting it as retrospective. The historical-first
selection policy described below is the earlier protocol, not a claim that the
subsequent work avoided 2024-based selection. The neural ensemble, tokenizer and
family-preserving blend decisions in `next_model_experiments.md` used 2024.
Fixed checkpoint averaging removes epoch selection within a run; it does not
remove recipe/ensemble selection bias. A final generalization claim requires
separate, genuinely unexamined evaluation labels and a frozen evaluation rule.

AGENTS.md names the bottleneck: neither LEO nor LYGO validation tracks 2024, so checkpoints and
recipes picked on them are picked on noise. This note describes what replaces checkpoint
selection, the validation that replaces LEO for comparing recipes, and what both have shown so far.
The experiments behind it, and the ones that failed, are in
[cv00_cohort_experiments.md](cv00_cohort_experiments.md).

## What it is

1. **No checkpoint is chosen.** Each run trains on every 2014-2023 environment (`FULL_DATA=True`:
   the LEO split stays in training and is only an in-sample monitor) to epoch 400 and saves a
   checkpoint every 25 epochs. The prediction is the equal-weight average of within-environment
   z-scored predictions over epochs 25-400 and over seeds.
2. **Recipes are compared on year-ahead folds, not on LEO.** G2F brings in a new hybrid panel every
   other year. 2018, 2020 and 2022 are 84-88% new hybrids, as 2024 is (88%). Fold `fwd_<Y>`
   trains on every year before Y and holds out all of year Y. It is scored by subset (new and known
   hybrids), as 2024 is.
3. **Every score goes through one scorer** (`utils/scoring.py`): macro env-PCC, undefined
   environments as r = 0, an environment-bootstrap interval, paired differences on the same draws.
   Every model is read against ridge + heterozygosity, not ridge. Heterozygosity alone scores 0.243
   on 2024 new hybrids.

Why: in four LEO-selected runs (the split x initialization test), 2024 new-hybrid accuracy peaked
at epoch 100-150 and fell while LEO kept rising, so LEO stopped past the peak (epochs 296-1460).
Where it stopped followed which environments LEO drew (about 300 for LEO seed 1, about 1400 for
seed 3). Trained on full data with no checkpoint chosen (job 6156679), the 5-seed average matched
the LEO-selected 3-seed ensemble on 2024: new hybrids 0.322 vs 0.314, +0.008 [0.000, 0.018];
+0.002 with seeds 1-3 only. The decline after epoch 150 did not recur. What helps is averaging
seeds: it adds 0.009-0.023 (mean 0.018) on new hybrids at every epoch. On identical data some seeds
score higher at nearly every checkpoint, and no checkpoint rule removes that.

## How to run it

```bash
# folds (once; ids and environments only, no yields)
python scripts/build_forward_folds.py --output-dir data/results/forward_panel_cv/v1
# reference baselines on 2024 and on the folds (CPU, about 1 minute)
python scripts/reference_baselines.py --skip-folds --output-dir data/results/reference_baselines/v1
python scripts/reference_baselines.py --skip-2024 --output-dir data/results/reference_baselines/forward_panel_v1

# a recipe on the folds: 3 seeds x 3 folds, about 6.5 h on 4 extended nodes
CELLS="1:fwd_2018 1:fwd_2020 1:fwd_2022 2:fwd_2018 2:fwd_2020 2:fwd_2022 3:fwd_2018 3:fwd_2020 3:fwd_2022" \
  sbatch selection_free.slurm
python scripts/average_checkpoints.py --job <job> --folds fwd_2018 fwd_2020 fwd_2022 [--control-job <job>]

# the same recipe on 2024 (retrospective report only): 5 seeds, about 8 h
CELLS="1 2 3 4 5" sbatch selection_free.slurm
python scripts/average_checkpoints.py --job <job> --seeds 1 2 3 4 5 [--control-job <job>]
```

`selection_free.slurm` holds the frozen recipe (j4227430) inline. Change one variable at a time with
`--export=ALL,NAME=value`. A recipe change is judged on the folds first. Pre-register the rule
(the margin, how many folds must agree, and what happens on each outcome) before the job runs.

## Results so far

Frozen recipe, selection-free, macro env-PCC with 95% environment-bootstrap intervals.

| 2024 (retrospective) | new hybrids | all rows | known |
|---|---|---|---|
| frozen recipe, 5 seeds x 16 checkpoints (job 6156679) | 0.322 [0.290, 0.353] | 0.403 [0.371, 0.434] | 0.624 |
| ridge + het | 0.260 | 0.324 | 0.474 |
| heterozygosity alone / ridge | 0.243 / 0.056 | 0.201 / 0.205 | 0.139 / 0.471 |

The AGENTS.md target is above 0.458 on all rows. The competition's official winner (PARaBra) scored
0.437.

| Year-ahead folds, 3 seeds (job 6180656) | 2018 | 2020 | 2022 | mean |
|---|---|---|---|---|
| new hybrids: transformer | 0.125 | 0.068 | 0.182 | 0.125 |
| new hybrids: ridge + het | 0.096 | 0.066 | 0.286 | 0.149 |
| known hybrids: transformer | 0.409 | 0.363 | 0.500 | 0.424 |
| known hybrids: ridge + het | 0.335 | 0.286 | 0.413 | 0.345 |

On new hybrids the transformer minus ridge + het is +0.030 / +0.003 / -0.103, mean -0.024
[-0.044, -0.002]. The 2024 lead over ridge + het (+0.062) does not show on past years. On known
hybrids it leads in every fold (+0.079). Within one tester's family the transformer ranks new lines
about as well as the linear models, except LH244 in 2022 (a new tester). There it ranks lines
largely by heterozygosity (0.182, het alone 0.167), and the marker models reach 0.27-0.29.

## Rules that keep 2024 honest

- 2024 is a retrospective benchmark: its labels have been read many times (385 of 450 W&B runs
  logged a 2024 score between 2025-10 and 2026-10, and the cv00-cohort work added more, listed in
  that branch's `docs/EVALUATION_SPLIT.md` §4). Nothing is chosen from a 2024 score. A recipe is chosen on
  the folds, and its 2024 run is then reported whatever it scores, stating that it was chosen first.
- Report seed-averaged numbers. Single runs of the same recipe differ by 0.02-0.05.
- Ridge centers markers on the training hybrids. Centering on all hybrids moves 2024 ridge from 0.205
  to 0.052.

## Known limits

- No past year has 2024's heterozygosity spread together with its heterozygosity effect. 2024's
  spread comes from 11 near-inbred crosses (het < 0.30). Past years 2016-2022 have 0-3 each, so no
  fold reproduces 2024's heterozygosity signal. The folds track known-hybrid accuracy and
  within-family line ranking. They do not track heterozygosity-driven ranking.
- With three folds and one noisy year (2020's same-year ceiling is 0.42), a fold rule should look
  at the mean and at how many folds agree.
- The average is rank-only (within-environment z-scores), so it says nothing about absolute-scale
  calibration (macro env-MSE), which the AGENTS.md target also asks to keep. Each run's own
  checkpoints still predict in yield units; how to average those is not settled.
