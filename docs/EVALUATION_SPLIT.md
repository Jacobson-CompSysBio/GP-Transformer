# Chapter 3 evaluation split (frozen 2026-11-16, v1)

This is the record of which data serve training, validation, checkpoint selection,
model comparison and final reporting, and of every use of the 2024 labels. The
machine-readable version is [`configs/evaluation_split_v1.json`](../configs/evaluation_split_v1.json),
written by `scripts/freeze_evaluation_split.py`. Re-check it at any time with
`python scripts/freeze_evaluation_split.py --verify`, which re-derives every count and
hash and fails on any difference.

Data: `data/maize_data_2014-2023_vs_2024_v2/` (G2F 2024 competition release, legacy
preprocessing; see the README in that directory).

| File | Rows | sha256 (first 16) |
|---|---|---|
| X_train.csv | 143,050 | e94c70cf57b83ba0 |
| y_train.csv | 143,050 | a5028236216d64ec |
| X_test.csv | 9,486 | 4c58ecefdc2eee3c |
| y_test.csv | 9,486 | e001b6ee4f39f775 |

## 1. Roles

| Role | Data | 2024 labels |
|---|---|---|
| **Training** | 2014–2023 rows of `X_train`/`y_train` (143,050 rows, 238 environments, 4,933 hybrids) minus the seed's LEO validation environments. The env scaler is fit on training rows only. | not read |
| **Validation** | Leave-environment-out: 35 of the 238 pre-2024 environments (15%), drawn with the run's seed (`utils.dataset.compute_leo_val_envs`). Held out of fitting entirely. | not read |
| **Checkpoint selection** | The epoch with the highest LEO macro env-PCC of the rank prediction (ties to lower validation loss); early stop after 200 epochs without improvement; at most 3,000 epochs. | not read |
| **Model comparison** (choices) | From this freeze on, only the LEO split and the CV folds (§3) inform any choice. No recipe, hyperparameter, epoch, or ensemble weight is chosen on 2024. | not read |
| **Final reporting** | 2024 benchmark (§2): `paper_recipe_v1` (= j4227430's recipe) at seeds 1–5, scored once with `scripts/score_predictions.py`, next to the reference baselines. | read once, for scoring |

Per headline seed (from the manifest; seed 1 matches the `data_use.json` of GPU run
5904681_1):

| Seed | Training rows / envs | LEO validation rows / envs |
|---|---|---|
| 1 | 119,003 / 203 | 24,047 / 35 |
| 2 | 124,399 / 203 | 18,651 / 35 |
| 3 | 122,053 / 203 | 20,997 / 35 |
| 4 | 120,205 / 203 | 22,845 / 35 |
| 5 | 123,377 / 203 | 19,673 / 35 |

The seed changes the training rows as well as the initialization. No environment is held
out by all five seeds, and 132 of the 238 are held out by at least one. The methods
section should say so.

Every training run writes `checkpoints/<run>/data_use.json`. It records the git commit,
argv, every split's rows/envs/years, the selection rule, and whether any split opened
`y_test.csv`. Each evaluation appends to it.

## 2. The 2024 benchmark

- **9,486 rows, 22 environments, 1,063 hybrids.**
  - 8,314 rows are new hybrids (absent from training) and 1,172 are known/check hybrids.
  - Testers: PHP02 5,119 rows, LH287 3,716, all others 651.
- **These are exactly the organizers' released observations** (`7_Testing_Observed_Values.csv`).
  - The competition template has 10,057 rows across 23 environments. Its 571 rows without
    a released yield were withheld by the organizers' quality control: all 385 rows of
    SCH1_2024, plus 186 rows across 13 other environments (INH1 102, NCH1 41, MIH1 11, …).
  - No filter here used 2024 yields. The draft manuscript's "our coverage filters removed
    SCH1_2024" should say the organizers released no yields for those rows.
- **Metric:**
  - macro env-PCC (uniform over the 22 environments) and macro env-MSE;
  - environments with undefined r score 0;
  - environment × seed bootstrap, 10,000 draws, 95% intervals;
  - subsets: all / new hybrids / known hybrids;
  - paired differences against ridge + het and the other references.

## 3. CV folds (comparison and limits; no 2024 data)

| Fold set | Folds (held-out rows / envs) | Assignments sha256 (first 16) |
|---|---|---|
| `cohort_cv00/v1` | 2014–15 (16,541 / 42), 2016–17 (13,588 / 47), 2018–19 (32,761 / 52), 2020–21 (25,618 / 43), 2022–23 (28,990 / 49) | 9650ac8f407e3b93 |
| `known_tester_cv00/v1` | 2014 (1,027 / 11), 2015 (2,331 / 22), 2016 (668 / 10), 2019 (3,480 / 24) | e46bf35de01864cd |

Held-out rows are new hybrids in the held-out years. Validation-design decisions
(Decision Log, 2026-10-29 to 11-04) were made on these folds only.

## 4. Every use of the 2024 labels

The 2024 yields were hidden during the competition (2024-11-15 to 2025-01-15) and released
afterwards. Every row below happened after the release, except the first.

| # | When | What | How the labels were used |
|---|---|---|---|
| 1 | 2024-11 – 2025-01 | ORNL_CompBio competition entry (GBLUP + iRF ensemble; official rank 7, 0.383) | EvalAI leaderboard feedback on at most 3 submissions; labels hidden |
| 2 | 2025-10-09 – 2026-10-27 | **Model development:** 385 of the 450 runs in wandb `jail-ai/gxe-transformer` logged a 2024 score (`scripts/eval.py` after training). These include the draft manuscript's Table 2 comparisons. | Scores seen and compared across recipes. Median 0.339; 24 runs ≥ 0.42. **j4227430 ranks 2nd of 385.** |
| 3 | 2026-07-07, 2026-08-27 | Checkpoint-selection audits: selector tracking (jobs 4950736–38; 27 rows, 19 unique snapshots) and a checkpoint sweep (job 5357197; 27 checkpoints of run 5351946) | 2024 scored at many epochs to test whether LEO selection tracks 2024; no checkpoint was chosen from them |
| 4 | 2026-02-27; 2026-07-09 to 07-15 | Transformer + GBLUP/iRF ensembles (`ensemble_*`, Feb); classical baselines: PCA-ridge proxy (`classical_gxe/`, Jul 9–10), kernel G+E and reaction-norm models (Jul 15) | Scored on 2024. Kernel fits never opened `y_test.csv` (scoring is a separate step). Whether the `ensemble_*` weights were set on 2024 is not recorded; `scripts/stack_predictions.py` fits weights on 2020–2023 out-of-fold predictions. |
| 5 | 2026-10-26 | Full-history refit j5771023 | Scored once on 2024 (0.402); not used for any choice |
| 6 | 2026-11-04 | Test-structure diagnostic (`scripts/analyze_test_structure.py`) | 2024 yields used post hoc to explain why 2024 scores high (heterozygosity); no model selected |
| 7 | 2026-11-11 | Reference baselines and re-scoring of every saved 2024 prediction with the shared scorer (`reference_baselines/v1`, `paper_eval/2024_existing_v1`) | Scoring; the oracle env-mean baseline uses 2024 yields directly as its prediction (an MSE floor, labelled as such) |
| 8 | 2026-11-11 | **Recipe freeze:** j4227430's recipe chosen as the paper's frozen recipe | Chosen knowing its 2024 score (row 2) |
| 9 | planned | Final reporting: paper_recipe_v1 seeds 1–5; no-env, shuffled-env, and late-fusion arms | Scored once each with the shared scorer; reported, not used for choices |
| 10 | 2026-12-09 | Environmental-input ablation with aligned scoring (jobs 6119749 real, 6119752 zero; seeds 1–3), scored to `paper_eval/env_ablation_aligned_v1`; post hoc diagnostics on the same predictions (additive hybrid + env decomposition, new/known PCC by seed, het tracking) | Development use. No model or checkpoint chosen. Decided from it: the ablation is provisional and is re-run after validation is aligned; development comparisons pair seeds (DEVELOPMENT_PLAN.md, 2026-12-08 entry) |
| 11 | 2026-12-09 – 12-11 | LEO split x initialization test (DEVELOPMENT_PLAN.md 2026-12-09 entry): four cells, each scored at its recipe checkpoint and at up to 17 fixed epochs; smoke jobs 6133496 and 6133600 (12- and 8-epoch throwaway models) | Development use: locates the seed spread. Nothing chosen from these scores |
| 12 | 2026-12-11 – 12-14 | LEO-free full-data test (DEVELOPMENT_PLAN.md 2026-12-11 entry): five seeds trained on every 2014-2023 environment, each scored at 22 fixed epochs, plus checkpoint/seed ensembles; smoke job 6156635 (5-epoch throwaway models) | Development use: compares a selection rule. Nothing chosen from these scores |
| 13 | 2026-08-20 (recorded 2026-12-14) | PARaBra reproduction on branch mega-sem (jobs 5319272, 5319276, 5319284, 5319286, 5319321): 0.4385 on all 2024 rows; its fixed equal-weight average with transformer 4968492: 0.4555 | Development use. With the manuscript's 0.437 and 0.458, these scores are why PARaBra is the ensemble partner tested on history in DEVELOPMENT_PLAN.md (2026-12-14, "PARaBra on the year-ahead folds"). Found while porting the code; missing from this ledger until then |
| 14 | 2026-12-17 – 12-18 | paper_recipe_v2 on 2024, retrospective (DEVELOPMENT_PLAN.md 2026-12-17 entry): five seeds (job 6193075) of the frozen recipe plus the Wide & Deep additive marker path, trained on every 2014-2023 environment, each scored at 16 fixed epochs, plus checkpoint/seed averages, the wide path alone and within-family scores; smoke job 6193046 (two throwaway checkpoints of a 5-epoch model) | Retrospective report. v2 was chosen on the 2018/2020/2022 year-ahead folds (2026-12-16 entry, outcome 2026-12-17) before any v2 model was scored on 2024. Nothing chosen from these scores |

Not label uses, but 2024 data all the same:
- 2024 markers and environmental covariates are model inputs at prediction time.
- One 2024 site with no environmental-covariate data received the mean of the other
  sites (data README).
- The target-alignment work (2026-07) and the target-weighted validation score of the
  draft's architecture pair reweighted validation toward the 2024 *site distribution*.
  That uses metadata, not yields, and the scoring code rejects 2024 metrics.

The equivalence run 5904681_1 (2026-11-11) never evaluated 2024 (`RUN_EVAL=False`).

## 5. What this means for the paper

- **Rows 2 and 8 make the 2024 result retrospective, not an untouched test.** The recipe
  was picked from near the top of 385 scored runs, so a single run's score (0.423)
  overstates what the recipe delivers. The seed-mean headline (row 9) measures the
  recipe, not the luckiest run, but the recipe choice itself still rests on 2024.
- **Competition teams had three submissions; this project scored hundreds of runs.** Say
  so wherever the official ranking appears.
- **An untouched evaluation needs data no step above has touched** (the external dataset,
  AGENTS.md item 13).
