# Experiments on branch cv00-cohort, 2026-10-28 to 2026-12-18

Branch `cv00-cohort` holds 58 commits of validation and paper-evaluation work. The PR that adds
this note brings over what worked: the two data fixes, the shared scorer and reference baselines,
full-data training with fixed checkpoints, the frozen recipe's calibration terms, and the
year-ahead folds (see [selection_free_protocol.md](selection_free_protocol.md)). Everything else is
logged here: what was tried, how it came out, and where the code is. Each experiment was
pre-registered in `docs/DEVELOPMENT_PLAN.md` on that branch (the entry date is given), which holds
the full design, numbers and run logs. Commit hashes refer to `cv00-cohort`.

Disposition follows AGENTS.md: KEEP / ITERATE / PARK / CUT.

## Validation schemes that did not track 2024

| Experiment (entry date) | Result | Disposition | Commits |
|---|---|---|---|
| Nested two-year cohort folds (5 folds, held-out cohorts of new crosses; inner LEO picks the checkpoint) (10-28) | Seed 1 (job 5784462): outer new-cross PCC peaks within ~50 epochs, then falls while inner LEO rises in 4 of 5 folds (Spearman -0.74 / +0.74 / -0.41 / -0.92 / -0.57). With 3 seeds the transformer trails ridge on the fold mean (LEO-selected 0.111 vs 0.126), the opposite of 2024. | CUT as a validation scheme; first sign that LEO selection anti-tracks new-hybrid accuracy | 08451a8, 1eba5ab |
| Novel-hybrid inner selector beside LEO (held-out parent1 groups) (10-29) | All three bars fail: novel-selected 0.113 vs LEO-selected 0.111 (bar +0.01); per-run audit gap 0.030 (bar 0.02); positive rank tracking in 3 of 5 folds (bar 4). Every epoch rule lands at 0.110-0.117 because the seed-mean outer curves are nearly flat after epoch 25. | CUT | f16f1e9, d5ad4f9, aa85a30, 38f6a91 |
| Known-tester single-year folds (11-03) | Ranked transformer vs ridge the opposite way to 2024: 0.086 vs 0.140, ahead in 1 of 4 folds | CUT; led to the selection-free path | 0a531d6, ddd4926, 5f02663 |
| Fixed epoch chosen leave-one-cohort-out (10-30) | No better than LEO selection: about 0.111 on the cohort folds, level with LEO (it picks epoch 25 in 4 of 5 folds); 0.070 vs LEO's 0.086 on the known-tester folds | CUT | 61876e1, 277cfcc |
| 2024-like practice exams: year-ahead folds plus the 2015 panel's near-inbred crosses (12-14) | Baseline gate failed on every fold: 2015 has 2024's heterozygosity spread but about half its effect per unit; no past year has both | CUT | 0f328c5, 625d124 |
| Accuracy on the line: do past years rank 26 cheap models like the next year? (12-14) | Uninformative by its rule (2020 too noisy); the informative years fail (2018 rho 0.19, 2022 0.66) | CUT | 240f4ae, 65d181a |
| Importance-weighted validation (density-ratio weights on past environments) (12-14) | Fail: weighted rho 0.19 / 0.57 vs plain 0.19 / 0.66. Classifier AUC 1.00, so inputs shift without overlap, and the change is in how accuracy depends on inputs (concept shift). Branch cov-shift-cv had already tried density-ratio weighting in March 2026. | CUT | 668e93a, b912d15, 3b73e69 |
| Genotype holdouts by name: review of past attempts (LYGO parent1 + year, cohorts, novel inner cell, known testers, the March PHP02 proxy) (12-09) | None tracked 2024 (Spearman of LYGO validation with 2024 over epochs +0.23 / -0.60 / -0.10). 2024's within-environment het SD (0.034) is above every year 2016-2023 (0.018-0.023). | CUT (no new runs) | 59c61c5 |

## Model and training changes

| Experiment (entry date) | Result | Disposition | Commits |
|---|---|---|---|
| Wide & Deep: a jointly trained linear path from additive marker codes to the output (WIDE_ADDITIVE) (12-16, 12-17) | Year-ahead folds: new hybrids +0.035 [+0.021, +0.050] over the frozen recipe, almost all from 2022 (LH244, +0.105); known +0.047. Retrospective 2024 (job 6193075 vs 6156679): new hybrids 0.312 vs 0.322, -0.009 [-0.037, +0.018]; known 0.603 vs 0.624, -0.021 [-0.042, -0.000]. Within LH287 (2024's new tester) +0.020. The gain on history does not show on 2024. | PARK: kept on cv00-cohort, not in the recipe | 9ab851d, 4b260f1, e93fbcf, 8ecd47b, f9f222a, 2587097 |
| Environmental inputs off (ENV_INPUT_MODE=zero) (12-08) | Real vs zero env inputs on 2024, LEO-selected, seeds matched: 0.368 vs 0.374, -0.006 [-0.016, +0.005]. The rank output is additive in hybrid and environment (no learned G x E). Env-MSE: real 12.3, zero 11.0, a grand-mean constant 10.9. | PARK (provisional: to be re-run under the selection-free protocol) | be3adff, 0fc39d8, 59c61c5 |
| Env-contrastive loss off (10-30) | No effect: LOCO 0.1116 vs 0.1117; trajectories match to GPU noise. The term is inert at weight 0.1. | PARK (could be removed) | 941acc9, d069443 |
| Marker masking 0.2 (10-29) | One seed, exploratory: novel-selected 0.120 vs 0.117; the curve still falls after epoch 50-75 | PARK | f16f1e9 |
| Ridge blend (within-env z-score average, w = 0.5) (10-29) | 0.148 vs ridge 0.126 and the novel-selected transformer 0.113 on the cohort folds. Not pursued: the user chose neural-only models. | CUT (scope) | f16f1e9 |
| PARaBra (competition winner) ported and run on the folds (12-14) | Its 2024 edge (0.4385 on all rows) does not recur: new hybrids 0.121 vs ridge + het 0.149 on the fold mean; ahead of ridge + het on known hybrids in 2020 and 2022. In an exploratory read, averaging it with the stronger panel models beat the better member. Part B (averaging it with the transformer) was dropped when the user chose neural-only. | CUT (scope); available as a reference | 0192494, cf8d5f2 |

## Diagnostics (no decision; findings carried forward)

- **What makes 2024 easy** (11-04): heterozygosity alone scores 0.243 on 2024 new hybrids against
  about 0.10 on the folds, and transformer predictions correlate +0.70 with it. Commit 90a6290.
- **LEO split x initialization** (12-09): in all four runs 2024 new-hybrid PCC peaks at epoch
  100-150 and falls while LEO rises, so LEO stops past the peak. The stopping epoch follows the LEO
  split. One run per cell cannot separate split from initialization. Commits 0872bec, dea2178,
  af1e58c.
- **Within-family line ranking on the folds** (12-16): in 2018 and 2020 the transformer ranks lines
  within a tester family as well as the linear models. Its year-ahead deficit is one family, LH244
  in 2022 (a new tester), where it ranks largely by heterozygosity. Commits 644ac1e, ca8caf7.

## Paper tooling left on cv00-cohort

These were built for the Chapter 3 paper, not for the 0.458 target. They work, but are left out of
this PR to keep it small:

- the kernel G x E baselines ported from `archive/target-backtest-313febb` (95a969e);
- the per-run `data_use.json` record, the frozen evaluation split, and the ledger of every 2024-label
  use (`docs/EVALUATION_SPLIT.md`) (4624c02, db9f1f1);
- the frozen recipe as a config file (`configs/paper_recipe_v1.env`) with its CPU equivalence check
  against commit 08b0ee5 (c4d19e3). The PR keeps only the calibration terms that check required,
  and puts the recipe inline in `selection_free.slurm`.

## Open item

The 5-seed headline of the frozen recipe with LEO selection (jobs 5935151 and 5935836, finished
2026-11-18) has not been scored.
