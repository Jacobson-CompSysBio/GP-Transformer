# Branch `next-model`: experiments after Wide & Deep was parked

Branch `next-model` starts from main (23f1169) and merges `selection-free-protocol`, so the
selection-free recipe, the shared scorer, the year-ahead folds and `scripts/average_checkpoints.py`
are all available here. Each experiment below is pre-registered before its job is submitted and
gets an outcome with a KEEP / ITERATE / PARK / CUT disposition, per AGENTS.md.

The control for every 2024 comparison is job **6156679**: the frozen recipe, `FULL_DATA=True`,
seeds 1-5, the average over checkpoints 25-400 and seeds. Its 2024 scores are 0.403 on all rows,
0.322 on new hybrids and 0.624 on known hybrids.

Under AGENTS.md (23f1169) 2024 is a development benchmark: decisions may use it, and each use is
logged here and reported as retrospective in the paper.

---

## 2026-12-20 - Batch size and learning rate [PRE-REGISTERED]

**Question.** The frozen recipe trains at `GBS=8192, LR=1e-4`. The only matched pair of runs on
*clean* data that differs in batch and learning rate says the smaller batch is far better, and the
recipe inherited its value from a run whose data had the column-shift bug.

| run | written | marker data | GBS / LR | 2024 all rows |
|---|---|---|---|---|
| `tf_feb_2048` | 2026-02-27 | clean (pre-f0ca98b) | 2048 / 2.5e-5 | **0.4197** |
| `tf_feb_8192` | 2026-02-27 | clean (pre-f0ca98b) | 8192 / 1e-4 | 0.3537 |
| `tf_j4968492` | 2026-07-10 | column shift present | 8192 / 1e-4 | 0.4231 |
| frozen recipe 6156679 | 2026-12-14 | clean (fixed 2a0a1d3) | 8192 / 1e-4 | 0.403 |

f0ca98b (2026-05-12) pushed latitude and longitude into the marker block; 2a0a1d3 (2026-10-28)
fixed it. So `tf_j4968492`, the run the recipe's batch size came from and the source of the
"0.423 floor", is the one run in the table trained on corrupted marker tokens, and both clean-data
runs bracket the recipe's current 0.403.

**What the gap is not.** The two Feb runs scale learning rate linearly with batch (4x and 4x), so
total movement (`LR x steps`) and the SGD noise scale (`LR/batch`) are matched between them. The
gap is therefore not a mistuned learning-rate-to-batch ratio. What differs is the number of
optimizer steps (18 per epoch at GBS 8192, 7.2k over the run; 72 and 28.8k at GBS 2048) and,
because `envwise_pcc` averages correlations over the environments present in each *per-GPU*
microbatch, how many environments each gradient sees.

**Caveat that makes this a test and not a conclusion.** Each Feb run is a single seed, and the
2024 seed SD under this recipe is 0.018-0.045, against a gap of 0.066. The node count of the Feb
runs is not recoverable locally, so their microbatch is unknown and the configuration cannot be
reproduced exactly.

**Design.** One new cell, `GBS=2048, LR=2.5e-5`, everything else the frozen recipe, 4 nodes,
seeds 1-3, through `selection_free.slurm` (which now takes `LR` as an override). Prediction =
average over checkpoints 25-400 and the 3 seeds, by `scripts/average_checkpoints.py`. Compared
against 6156679 with `scripts/score_predictions.py` (paired env x seed bootstrap).

At 4 nodes `GBS=2048` gives a microbatch of 64, so each gradient sees 2 environments rather than
the control's 8. That is a consequence of the batch size at a fixed node count, not a separate
change, but it is a confound for *why* any difference appears.

**Reads, fixed in advance.**
- **R1 (primary).** Treatment minus control on 2024 **new** hybrids. Helps if the paired mean is
  >= +0.02 and the interval excludes 0; hurts if <= -0.02 and the interval excludes 0; otherwise
  no clear difference.
- **R2 (guard).** Known hybrids must not fall by more than 0.02.
- **R3.** All rows, reported with R1.

**Pre-committed actions.**
- R1 helps: KEEP `GBS=2048, LR=2.5e-5` as the recipe's batch setting, then run the
  microbatch-matched cell (`GBS=4096` on 2 nodes, `LR=5e-5`, microbatch 256, 8 environments per
  gradient) to separate step count from environments per gradient.
- No clear difference or hurts: run that microbatch-matched cell before concluding, because a
  2-environment gradient could mask a real step-count effect. If it too shows nothing, CUT the
  batch and learning rate line and record that the Feb gap was seed variance.

**Runs.** Smoke (1 node, GBS 2048, 5 epochs) then the main job, recorded below when submitted.
