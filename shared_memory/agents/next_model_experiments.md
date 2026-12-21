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

At 4 nodes `GBS=2048` gives a microbatch of 64, so each *rank's* loss averages 2 environments
rather than the control's 8. See the amendment below: this is not the confound it first looked
like.

**Amendment, 2026-12-20, before the main job ran: environments per gradient and steps per epoch
are one knob, not two.** Measured on the real training rows (238 environments, all with at least
32 rows):

| | microbatch | distinct envs per rank | steps/epoch | envs per optimizer step | rows/epoch |
|---|---|---|---|---|---|
| GBS 8192, 4 nodes | 256 | 8 (min 7) | 18 | ~256 | 0.974 |
| GBS 2048, 4 nodes | 64 | 2 | 69 | ~64 | 0.974 |

Three facts remove the confound. The sampler keeps only whole chunks (`n // min_samples_per_env`),
so every environment in every microbatch has exactly 32 rows and each per-environment correlation
is estimated on the same 32 points in both settings. DDP all-reduces gradients across the 32 ranks
before the optimizer steps, and every rank contributes the same number of equal-sized chunks, so
the update is an unweighted mean over `GBS/32` environment terms: 64 here against the control's
256, not 2 against 8. And both settings consume the same 97.4% of rows per epoch.

So the per-GPU microbatch is a memory and throughput setting that does not change the gradient,
while `GBS` sets *both* the environments per update (`GBS/32`) and the updates per epoch
(`rows/GBS`) — inversely, by definition. No node count can separate them, which means the
"microbatch-matched" follow-up cell named below (GBS 4096 on 2 nodes) would not isolate anything:
it would simply be a third batch size, giving ~128 environments per update and 35 steps per epoch.

Revised pre-committed follow-up: if R1 helps, run `GBS=4096, LR=5e-5` as a third point on the same
curve to see whether the effect is monotone in batch size, not as a control for microbatch. If R1
shows nothing, CUT the line directly; there is no masked mechanism left to rescue it.

One minor asymmetry, in the control's disfavour: at microbatch 256 the sampler sometimes places
two chunks of the same environment on one rank (distinct envs 7 of 8 in at least one batch), which
merges them into a single 64-row correlation. At microbatch 64 the count is exactly 2 every time.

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

**Runs.** Smoke 6208553 (1 node, GBS 2048, LR 2.5e-5, 5 epochs), submitted 2026-12-20. Main job
follows it:

    CELLS="1 2 3" GBS=2048 LR=2.5e-5 sbatch -p extended -t 12:00:00 selection_free.slurm
    python scripts/average_checkpoints.py --job <job> --seeds 1 2 3

---

## 2026-12-20 - Secondary traits as auxiliary supervision [PRE-REGISTERED]

**Question.** The genotype encoder's only learning signal is yield, the noisiest trait G2F
records, and the marker-to-yield map barely transfers to new germplasm. Does supervising the
shared representation with the traits recorded beside yield improve yield ranking?

**History-only evidence** (`data/results/history_probes/v1`, year-ahead folds 2018/2020/2022, new
hybrids, within environment). A marker ridge fit on the years before the fold predicts:

| trait | 2018 | 2020 | 2022 |
|---|---|---|---|
| Pollen_DAP_days | 0.390 | 0.187 | 0.373 |
| Silk_DAP_days | 0.366 | 0.196 | 0.327 |
| Plant_Height_cm | 0.327 | 0.313 | 0.233 |
| Ear_Height_cm | 0.325 | 0.275 | 0.256 |
| Grain_Moisture | 0.241 | 0.247 | 0.294 |
| Twt_kg_m3 | 0.206 | 0.199 | 0.286 |
| **Yield_Mg_ha** | **0.064** | **0.016** | **0.275** |

So these traits are several times more predictable from markers than yield is for exactly the
hybrids the model ranks worst. The 2026-12-16 within-family diagnostic put the model's year-ahead
deficit in one place: ranking lines inside a new tester's family, where it falls back to
heterozygosity. Flowering time and plant height are what separate lines inside a family.

**Honest limit.** Used as a *direct* predictor of yield the trait signal is weak: sign-aligned
predicted flowering ranks new-hybrid yield at 0.101 / -0.011 / 0.150, and predicted stalk lodging
at 0.067 / 0.068 / 0.167, against heterozygosity's 0.044 / 0.041 / 0.163. The claim under test is
about the representation the encoder learns, not about the traits as features, and that is why the
traits enter as auxiliary targets and never as model inputs or outputs.

**Design.** `scripts/build_aux_traits.py` writes `data/results/aux_traits/v1/aux_traits.csv.gz`:
each trait averaged over a hybrid's replicate plots in an environment, then z-scored within that
environment, keyed by (Env, Hybrid). Coverage of X_train rows is 0.85-1.00 per trait and 1.00 for
at least one trait. Environment statistics use only that environment's rows and every environment
sits in one year, so nothing crosses the train/test boundary; the traits are training-side targets
and are not needed to predict any year.

A `nn.Linear(n_embd, 6)` head reads the same CLS token as the yield head and is trained under a
masked Huber loss (`utils.loss.aux_trait_loss`, delta 1.0) at weight `AUX_WEIGHT=0.3`, which puts
the auxiliary term near 14% of the total loss at initialization. An unmeasured trait contributes
no gradient. The yield head, the calibration heads and the loss on yield are unchanged, so the
auxiliary task can only act through the shared trunk.

Everything else is the frozen recipe, including `GBS=8192, LR=1e-4`. The batch and learning rate
test above is measured against the same control, so the two treatments stay independent and
neither depends on the other's outcome.

**Reads, fixed in advance.** The same as the batch test: R1 primary on 2024 new hybrids
(+/- 0.02 and an interval excluding 0), R2 known hybrids must not fall by more than 0.02, R3 all
rows reported with R1. Seeds 1-3 against control 6156679.

**Pre-committed actions.**
- R1 helps: KEEP, then test whether the gain is in within-family line ranking, where the probe says
  it should be, and whether it combines with whatever the batch test leaves.
- No clear difference: ITERATE once on the weight only (`AUX_WEIGHT` 0.1 and 1.0, one seed each as
  a range-finder before any 3-seed claim), since a null at a single weight does not test the idea.
- Hurts: PARK, and record that auxiliary trait supervision competes with the yield objective
  rather than informing it.

**Runs.** Smoke first, then:

    CELLS="1 2 3" AUX_TRAITS_PATH=data/results/aux_traits/v1/aux_traits.csv.gz \
      sbatch -p extended -t 12:00:00 selection_free.slurm
