# AGENTS.md — GP-Transformer: finishing the Chapter 3 paper

This repo is dissertation Chapter 3: MERGE, a transformer over unified marker +
environment tokens for G2F maize yield (G×E) prediction. The work now is to make
the paper publishable, following the comprehensive-exam feedback in
`shared_memory/Pete_comps_feedback.pdf` (2026-08-30). This file lists every code
change still needed and the rules for doing them.

- **History, operating principles, and the append-only Decision Log** live in
  [`docs/DEVELOPMENT_PLAN.md`](docs/DEVELOPMENT_PLAN.md). Pre-register every
  experiment there (§1.1 and §4) before running it. Its old goal ("beat 0.45 on
  2024") is retired.
- **Branch.** Paper work happens on `cv00-cohort` (worktree
  `projects/phenotyping/GP-Transformer-cv00`; `data` and `.env` are symlinks into
  the main checkout). It carries the column-shift fix. Commits are local only until
  the user says otherwise.
- **Thesis text** lives in a separate paper repo (`latex/gxe-transformer-paper`),
  which is not on Frontier.

---

## 1. What the committee asked for (Chapter 3)

| # | Ask | Code items (§5) |
|---|---|---|
| C1 | Drop "third place": call it *competitive retrospective performance*, never an official submission | 16 |
| C2 | Disclose every use of 2024 labels: training, validation, checkpoint selection, model comparison, reporting | 6 (done), 14, §6 |
| C3 | Multiple seeds and bootstrap intervals across environments | 1 (done), 5 |
| C4 | Baselines: no-env, shuffled-env, tester-only, GBLUP / mixed model on the same split, constant / env-mean for MSE | 2, 3 (done), 4, 10 |
| C5 | Architecture claims: matched multi-seed ablations, or call the comparisons descriptive | 7 |
| C6 | An untouched or prospective evaluation | 13 |

**Decisions (user, 2026-11-11):**

- **Central claim:** "MERGE is competitive on 2024, with characterized limits."
  - The headline is the frozen recipe's seed mean against the references.
  - The limits section covers:
    - folds that rank models the other way;
    - dependence on heterozygosity;
    - parity with GBLUP/iRF on known hybrids;
    - MSE against the site mean;
    - the retrospective status of 2024.
- **Frozen recipe:** j4227430, the env-affine-calibrated run of record (0.42321).
  It left no checkpoint, so the recipe must be reconstructed and checked before
  any 2024 run (item 5).
- **Untouched evaluation:** the user is obtaining an external G×E dataset (item 13).

---

## 2. Rules for paper work

1. **Freeze the recipe.** The frozen recipe is j4227430's (item 5). No
   hyperparameter, architecture, or epoch choice may be made by looking at 2024
   scores, and every 2024 number for the headline uses this recipe unchanged, even
   if its 5-seed mean comes in below 0.423. A single best-of-many run is expected
   to regress.
2. **One scorer.** Every 2024 number in the paper comes from
   `scripts/score_predictions.py` (`utils/scoring.py`). Report n_seeds, the interval,
   and n_envs_defined. Undefined environments score r = 0 (`--undefined zero`), so
   every model averages over the same 22 environments.
3. **Always compare to the references.** At minimum ridge + het, het-only,
   tester-only, ridge, and collaborator GBLUP/iRF for PCC; site mean and oracle env
   mean for MSE (`data/results/reference_baselines/v1`). Heterozygosity alone scores
   0.243 on 2024 new hybrids, and the transformer's predictions correlate +0.70 with
   it, so a G×E claim needs to beat ridge + het, not ridge.
4. **Seeds.** At least 3 seeds for any paper number, 5 for headline numbers.
   `SEED` also picks the LEO validation environments (`leo_seed=args.seed` in
   `scripts/train.py`), so seeds differ in their training rows as well as their
   initialization. Say so in the methods.
5. **2024 labels are for reporting only.** Training never opens `y_test.csv`; each
   run's `data_use.json` records that, and records every evaluation (item 6).
6. **Rank-only predictions.** Transformer runs without affine calibration predict on
   a scaled axis (mean ~1.2–1.5 vs yield 10.8). Score them with `--rank-only` and
   never report their MSE.
7. **Ridge convention.** Center markers on the training hybrids
   (`reference_baselines.py --center train`). Centering on all hybrids is also
   label-free, but it moves 2024 ridge from 0.205 to 0.052. State the convention
   wherever ridge appears.
8. **Frontier.** Tests need `module load PrgEnv-gnu/8.6.0 rocm/6.3.1` first (torch
   imports amdsmi), then
   `/lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python -m pytest -q tests/`.
   Two failures are known and pre-date this plan:
   `test_decomposition_loader_never_cartesian_expands_replicates` and
   `test_proxy_same_tester_can_be_disjoint_from_leo_envs`. One failed task kills the
   whole srun step (KillOnBadExit), so nothing on the training path may raise on a
   bookkeeping error; use `utils.provenance.record_or_warn`. Single-node debug runs
   need GBS=2048 to avoid OOM.

---

## 3. Where the numbers stand (2026-11-11)

From `data/results/paper_eval/2024_existing_v1` (2024: 9,486 rows, 22 envs, 8,314
rows of new hybrids). **Every transformer number is a single seed**, so the
intervals cover environment sampling only.

| 2024 macro env-PCC [95% CI] | all rows | new hybrids | known/check |
|---|---|---|---|
| Transformer j4968492 (LEO-selected) | 0.423 [0.389, 0.456] | 0.355 | 0.612 |
| Transformer Feb, 2048 batch | 0.420 [0.383, 0.455] | 0.350 | 0.612 |
| Transformer full refit j5771023 | 0.402 [0.370, 0.434] | 0.331 | 0.582 |
| Collaborator ensemble / iRF / GBLUP | 0.383 / 0.346 / 0.330 | 0.299 / 0.271 / 0.241 | 0.635 / 0.615 / 0.599 |
| Kernel K_G+K_E / Gaussian RN / linear RN | 0.272 / 0.252 / 0.231 | 0.138 / 0.161 / 0.124 | 0.603 / 0.524 / 0.548 |
| ridge + het (rank-only) | 0.324 [0.287, 0.359] | 0.260 | 0.474 |
| ridge / het-only / tester-only | 0.205 / 0.201 / 0.194 | 0.056 / 0.243 / −0.101 | 0.471 / 0.139 / 0.532 |

- Paired with ridge + het (env bootstrap): transformer +0.099 [0.071, 0.132] on all
  rows, +0.096 on new hybrids. Collaborator GBLUP +0.006 on all rows, −0.018 on new
  hybrids. On known/check hybrids the transformer (0.612) is level with collaborator
  GBLUP/iRF (0.599/0.615) and the K_G+K_E kernel (0.603): its 2024 lead is on new
  hybrids.
- **On the CV folds the ranking reverses:** ridge + het beat the transformer on 8
  of 9 folds (Decision Log 2026-11-04: cohort fold mean 0.161 vs 0.111, known-tester
  0.173 vs 0.086, all-hybrid ridge centering; with training-hybrid centering the
  cohort ridge + het mean is 0.154). No validation scheme found so far tracks 2024
  (Decision Log 2026-11-03/04).
- **MSE references** (2024 env-MSE): grand mean 10.88, site mean 8.92, oracle env
  mean 3.38. Collaborator GBLUP/iRF 8.8 sit barely below the site mean; kernel
  linear_main is 64.1; the old baseline of record (j4227430) had 55.4, about 6x the
  site mean. Any MSE claim must be stated against the site mean.
- Official competition winner: 0.45 macro env-PCC.

### Known problems with existing results

- **Column-shift bug, 2026-05-12 to 10-28** (fixed in `d66cbdc`). In that window
  every `GxE_Dataset` run had latitude/longitude in the marker tokens (out-of-range
  ids into an unchecked embedding) and two zeroed env columns. Architecture
  comparisons from that window cannot support paper claims; re-run them (item 7).
  j4968492 (July 10) is inside the window and its branch is unrecorded. The
  February runs and j4227430 predate it. The Oct 26 refit ran from the main
  checkout, whose uncommitted `utils/dataset.py` already drops the parent columns;
  that file was last modified before the job started.
- **The baseline of record cannot be reproduced.** j4227430 (0.42321) left only a
  plot: no predictions, no checkpoint. The headline must come from the frozen
  recipe's multi-seed runs (item 5).
- **"GBLUP" in `data/results/classical_gxe/`** is a PCA-ridge proxy (its own
  docstring says so). Never call it GBLUP; it scores 0.026 / 0.154.
- **The collaborator GBLUP/iRF protocol is unknown** (training rows, tuning). The
  paper needs it, or a reproduction (item 10). The 2026-11-11 upload
  (`shared_memory/main.pdf`, the draft manuscript) does not describe it; the user's
  proposal chapter, which does, has not reached Frontier yet.
- **Leaderboard rank depends on the table.**
  - The official competition paper (Table 1, `docs/g2f_2024_official_ranking.csv`)
    ranks qualified teams' final submissions. There 0.423 falls between second
    (0.426) and third (0.414), which is the proposal's "third".
  - The draft manuscript's "sixth" (`docs/g2f_2024_leaderboard.csv`) uses the public
    EvalAI board, which includes entries later withdrawn or disqualified.
  - Use the official table, and never headline a rank (C1).
  - Competitors had 3 submissions each; this project scored hundreds of runs on 2024
    before choosing a recipe. Say so wherever a rank appears (C2).
- **The collaborator GBLUP/iRF are this group's own entry:** ORNL_CompBio, official
  rank 7 at 0.383, equal to `ensemble_best_gblup_irf` (0.383 here).
- **The competition winner (PARaBra, 0.437) used no environmental covariates:** a
  multivariate Gaussian-kernel mixed model (bWGR MegaSEM), averaging environment-specific
  predictions over each 2024 location's past environments. It is the reference the
  no-env ablation and item 10 must speak to.
- **Manuscript text to correct** (draft of 2026-07-28):
  - It says the CCC calibration weight was 0.05; j4227430 used 0.10 (wandb config and
    logged effective weight).
  - It says the checkpoint will be archived, but the checkpoint is gone.
  - Its Table 2 comparisons are single runs at different commits, so they stay
    descriptive (item 7).
  - The abstract's "calibration reduced MSE by 45.2%" (101 → 55.4) needs the
    reference point: predicting each site's historical mean gives 8.9, and the
    winning-style G-only models are near 8.8.
- **Uncommitted work in the main checkout** (`GP-Transformer`, branch `main`) is not
  on `cv00-cohort`: the full-history refit (`utils/refit.py`, `full_refit.slurm`,
  `configs/`, tests) and the dense marker fill-in pilot. Its Oct 26 refit scored
  0.402 on one seed, and its Decision Log entry is still marked PENDING there. Ask
  the user before moving or committing any of it.

---

## 4. Tools in place

```bash
# reference baselines on 2024 + every CV fold (CPU, about 1 minute)
python scripts/reference_baselines.py --output-dir data/results/reference_baselines/v1

# any set of saved 2024 predictions on the same rows, with intervals and paired differences
python scripts/score_predictions.py --output-dir data/results/paper_eval/<name> \
    --model tf 'checkpoints/<recipe>_s*/<...>_scored_predictions.csv' --rank-only tf \
    --model ridge_het data/results/reference_baselines/v1/2024/ridge_het.csv.gz --rank-only ridge_het \
    --reference ridge_het

# kernel baselines (CPU array of 3 cells; writes frozen predictions, then scores them)
./submit_kernel_baselines.sh --dry-run
```

`data/results/paper_eval/2024_existing_v1/` holds `scores.csv`, `per_env.csv`,
`paired.csv`, and `manifest.json` (input hashes + git state). The exact command is
at the top of `logs/paper_eval/score_2024_existing_v1.log`.

---

## 5. Code changes to finish the paper

Status: **done**, **todo**, or **blocked** (blocked = needs a user decision or
outside input). The order below is the suggested order. Each todo names its files
and how to know it is done.

### Done (2026-11-11, committed locally on `cv00-cohort`, not pushed)

1. **Shared scorer** — `utils/scoring.py`, `scripts/score_predictions.py`.
   Reads eval.py's scored predictions, submission files, kernel and collaborator
   files. Takes observed yields from `y_test.csv` and rejects files whose yields
   disagree. Environment × seed bootstrap; paired differences; new/known subsets.
2. **Reference baselines** — `scripts/reference_baselines.py`: grand mean, site
   mean, oracle env mean, tester mean, het-only, ridge, ridge + het, on 2024 and on
   both fold sets. Outputs per-row predictions the scorer reads.
3. **Kernel baselines ported** from `archive/target-backtest-313febb`:
   `scripts/train_kernel_gxe.py`, `scripts/score_kernel_predictions.py`,
   `kernel_baselines.slurm`, `submit_kernel_baselines.sh`, plus their 17 tests.
   They read the CSVs directly, not through `GxE_Dataset`, so the column-shift bug
   did not touch them.
6. **Data-use record** — `utils/provenance.py`. `scripts/train.py` writes
   `checkpoints/<run>/data_use.json`: git commit and dirty flag, argv, Slurm ids,
   every split's rows/envs/years, the selection rule, and whether test labels were
   read. Backtests and `scripts/eval.py` append each evaluation.
   `GxE_Dataset.source_files` records which files each split read. Tests:
   `tests/test_paper_eval.py`.

4. **Env-input ablation switch** (C4, done 2026-11-11). `ENV_INPUT_MODE=real|zero|shuffle`
   (`utils/dataset.apply_env_input_mode`), applied right after env scaling, with the
   scaler always fit on real features.
   - `zero`: every env feature at the training mean.
   - `shuffle`: each environment gets another environment's covariate vector, from a
     seeded cyclic shift that leaves no environment with its own. The mapping is the
     same on every rank and is recorded in `data_use.json`.
   - The checkpoint config stores the mode, so `scripts/eval.py` applies it to 2024
     too. Run names get `+envzero` / `+envshuffle`.
   - Tests: `EnvInputModeTests` in `tests/test_paper_eval.py`. `E_ENC=False` still does
     nothing in `FullTransformer`; use this switch.

### Todo — unlocks the GPU runs

5. **Frozen recipe (j4227430) + seed-sweep launcher** (C3).
   - **Done (2026-11-11):**
     - Recovered from wandb run `tkrp3xxb`: commit `08b0ee5`, `train.slurm` at that
       commit, best LEO epoch 158, stopped at 359. Saved under
       `data/results/recipe_fingerprint/j4227430_v1/reference_wandb_tkrp3xxb/`.
     - Written as `configs/paper_recipe_v1.env`; it rebuilds j4227430's run name
       exactly.
     - CPU equivalence via `scripts/recipe_fingerprint.py` (reference worktree
       `projects/phenotyping/GP-Transformer-08b0ee5`, detached, read-only): IDENTICAL
       for data, init, forward, losses and sampler.
     - The loop audit found three calibration-term differences, now matched (see the
       Decision Log).
     - Launcher `paper_2024.slurm` (array task id = seed; `RUN_EVAL=False` for
       training only).
   - **Next:**
     1. **Met 2026-11-16** (max Δ 0.00047, same best epoch 158; Decision Log). The
        pre-registered GPU equivalence run was:
        `sbatch --array=1 --export=ALL,RUN_EVAL=False paper_2024.slurm`, then
        `python scripts/compare_val_curves.py --run-id-file logs/run_ids/wandb_run_id_<job>_1.txt`.
        Bar: max |Δ val PCC| ≤ 1e-3 over epochs 0–149.
     2. Next: pre-register the 5-seed headline (metric: 2024 macro env-PCC seed mean
        with env × seed interval; new/known subsets; env-MSE against the site mean).
        Run `scripts/freeze_evaluation_split.py --verify`, then `sbatch paper_2024.slurm`,
        and score with the command in its header.
7. **Ablation sweep launcher** (C5). Run the frozen recipe with one change each,
   3 seeds, on 2024 *and* the cohort folds:
   - env zero, env shuffle;
   - dense FFN instead of MoE (`G_ENCODER_TYPE`);
   - contrastive off (`CONTRASTIVE_MODE=none`; inert at weight 0.1 on folds);
   - calibration on/off;
   - marker masking 0.2.

   Only components tested this way may be credited in the paper; describe the rest
   as descriptive. Pre-register in the Decision Log first. For the frozen recipe,
   "calibration off" changes the output scale, so score that arm `--rank-only`.

### Todo — evaluation and analysis

8. **Fold scoring through the shared scorer.** Fold numbers still come from
   `utils/backtest.calculate_outer_metrics` (drop policy), via
   `scripts/collect_cohort_backtests.py` and `scripts/loco_fixed_epoch.py`.
   - Add a fold mode to `score_predictions.py`: truth from `X_train`/`y_train` plus
     an assignments file, join on `row_index`.
   - Give it a fold-mean interval (bootstrap environments within each fold, then
     average over folds).
   - Run the frozen recipe on both fold sets (9 folds × 3 seeds, GPU): the existing
     fold runs used the cohort control recipe (no calibration, 400 epochs), not
     j4227430's. The limits section must show the frozen recipe's own fold behavior.
   - Done when: the frozen recipe vs ridge + het on every fold comes with paired
     intervals.
9. **One metric implementation.** Make `calculate_outer_metrics`, eval.py's
   `_safe_pcc`/`save_scoreboard`, `analyze_test_structure.macro_env_pcc`, and
   `score_kernel_predictions.py` call `utils/scoring` (`undefined="drop"` where a
   historical number must not move). The transformer defines all environments, so
   its numbers do not change; add a test that asserts that.
10. **GBLUP under the same split** (C4).
    - Re-run the kernel cells from this branch with a clean tree (the July run was
      at `deb5492`, dirty) and on the same training rows as the frozen recipe. The
      kernels refit on all of 2014–2023; the LEO transformer drops 15% of
      environments.
    - Add a variance-component GBLUP (REML) or justify kernel ridge with an
      alpha chosen on 2023 as GBLUP-equivalent.
    - Get the ORNL_CompBio GBLUP/iRF protocol (this group's own competition entry).
    - Add a winner-style G-only baseline: Gaussian-kernel genomic prediction per
      environment, averaged over each 2024 location's past environments (the
      competition winner's MegaSEM scheme, simplified). Better still, obtain the
      official top teams' 2024 prediction files (the competition paper's ensemble
      analysis used them) and score them with the shared scorer, including pairwise
      ensembles with MERGE.
    - Done when: one table row per classical model with a known protocol and the
      shared-scorer interval.
11. **Heterozygosity controls.**
    - Add `--partial-on het` to the scorer: the within-env partial correlation of
      each model with yield given het, with an interval.
    - Add a fitted ridge-with-het model (het as a covariate, not the untuned z-sum).
    - Report every model's correlation with het.
    - Done when: the paper can state how much of each model's 2024 PCC survives
      conditioning on het.
12. **Seed ensemble.** One supplementary row: the equal-weight average of the 5
    frozen-recipe seeds' predictions (within-env z-scores if any seed is rank-only).
    No weights are fitted. Under the chosen framing, classical blends stay out of the
    headline; the collaborator ensemble is reported only as their row.
    `scripts/stack_predictions.py` exists; check it fits nothing on 2024 before
    reusing it.
13. **Untouched evaluation** (C6). The user is obtaining an external G×E dataset;
    its format is not known yet.
    - The frozen model can only be applied if the new data is mapped onto its
      inputs: the same 2,224 markers (impute or lift over from the new panel; see the
      dense fill-in pilot, `scripts/dense_fillin_pilot.py` in the main checkout) and
      the same 702 env features (rebuild them from raw weather/soil with the
      preprocessing pipeline, `scripts/build_canonical_v4.py`, `utils/canonical_data.py`).
    - Before the data arrives:
      - confirm the env-feature pipeline rebuilds the existing 2024 features from
        raw inputs exactly;
      - write the loader interface;
      - write the frozen-model inference path (no training, no tuning).
    - When it arrives: pre-register, map the features, score once with the shared
      scorer and the same reference baselines (refit on G2F 2014–2023 only).
14. **Paper tables and figures.** `scripts/make_paper_tables.py` reads
    `paper_eval/*` and `reference_baselines/*` and writes LaTeX tables and figures:
    - the 2024 table with intervals;
    - per-env forest plot;
    - fold-vs-2024 ranking plot;
    - MSE vs site mean;
    - the data-use table (§6) built from the `data_use.json` files.

    Order follows the framing: the headline table first, then one figure or table
    per limit listed in §1.

### Todo — reproducibility and release

15. **Release hygiene.**
    - Export the conda environment (`pytorch-rocm`) to `environment.yml`.
    - Add a "Reproduce the paper" section to `README.md` with the exact commands
      from items 2, 5, 7 and 14.
    - Merge `fix/parent-column-shift` → `cv00-cohort` → `main` and push (ask first;
      nothing is pushed yet).
    - Keep `data/results/paper_eval/` manifests with the release.
16. **Leaderboard comparison** (C1). Use the official ranking,
    `docs/g2f_2024_official_ranking.csv` (top 10 qualified teams, competition paper
    Table 1). `docs/g2f_2024_leaderboard.csv` (public EvalAI board) is kept for
    reference only.
    Compute MERGE's retrospective position by script from the frozen-recipe seed mean
    and interval, never from a single best run. Label it retrospective in every output.

---

## 6. Data-use disclosure (frozen 2026-11-16)

The evaluation split is frozen. [`docs/EVALUATION_SPLIT.md`](docs/EVALUATION_SPLIT.md) is
the record of what serves training, validation, checkpoint selection, model comparison
and final reporting, and of every use of the 2024 labels.
[`configs/evaluation_split_v1.json`](configs/evaluation_split_v1.json) is the
machine-readable manifest.

- **Before any paper run:** `python scripts/freeze_evaluation_split.py --verify` must
  print VERIFIED.
- **Nothing is chosen on 2024 from the freeze on.** 2024 scores are reported, never used
  to pick a recipe, epoch, or weight.
- **The two disclosures the paper needs** (C1, C2):
  - 385 of the project's 450 wandb runs were scored on 2024 during development, and the
    frozen recipe ranks 2nd of them. So 2024 is a retrospective benchmark, not an
    untouched test.
  - Competition teams had three submissions.
