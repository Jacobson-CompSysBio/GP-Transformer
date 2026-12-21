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

## 2026-12-20 - Batch size and learning rate [CUT]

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

### Outcome, 2026-12-21

Job **6208637** finished seeds 1-3 and all 16 checkpoint evaluations per seed. The matched
control is **6156679, seeds 1-3**, rather than its five-seed headline. All 144 checkpoint
prediction files across the control and the two treatments below have finite predictions and
the same 9,486 (Env, Hybrid) keys as the canonical 2024 truth: 22 environments, with 8,314 rows
of new hybrids.

The registered checkpoint-and-seed average scores **0.400 all / 0.320 new / 0.613 known**,
against the matched control's **0.401 / 0.315 / 0.624**. Treatment minus control:

| subset | difference | 95% environment x seed bootstrap | bootstrap SD |
|---|---:|---:|---:|
| new (primary) | +0.0051 | [-0.0208, +0.0321] | 0.0133 |
| known (guard) | -0.0111 | [-0.0269, +0.0049] | 0.0080 |
| all | -0.0012 | [-0.0192, +0.0189] | 0.0091 |

Across individual seeds, each averaged over its 16 checkpoints, new-hybrid PCC is
**0.3107 +/- 0.0157 SD** versus control **0.3031 +/- 0.0189 SD**; all-row PCC is
**0.3918 +/- 0.0091 SD** versus **0.3915 +/- 0.0134 SD**. These seed means are a different
quantity from the ensemble's PCC above.

**Disposition: CUT this batch/LR change under the amended pre-committed rule.** R1 does not
meet +0.02 with an interval excluding zero. Retain GBS 8192 / LR 1e-4. This does not establish
equivalence or prove the old February gap was seed variance. The small batch's late checkpoints
improve relative to control (at epoch 400, seed-mean new PCC 0.310 vs 0.287), but the registered
average does not show the proposed gain; choosing late checkpoints from this read would be a
new development decision. No GBS 4096 follow-up was launched.

---

## 2026-12-20 - Secondary traits as auxiliary supervision [ITERATE]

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

### Outcome, 2026-12-21

Job **6208638** finished seeds 1-3 and all 16 checkpoint evaluations per seed. At
`AUX_WEIGHT=0.3`, the registered average scores **0.391 all / 0.302 new / 0.615 known**,
against matched control **0.401 / 0.315 / 0.624**. Treatment minus control:

| subset | difference | 95% environment x seed bootstrap | bootstrap SD |
|---|---:|---:|---:|
| new (primary) | -0.0133 | [-0.0422, +0.0141] | 0.0140 |
| known (guard) | -0.0084 | [-0.0299, +0.0098] | 0.0099 |
| all | -0.0108 | [-0.0318, +0.0089] | 0.0098 |

Across individual seeds, each averaged over checkpoints, new PCC is **0.2901 +/- 0.0180 SD**
and all-row PCC is **0.3802 +/- 0.0108 SD**. All three seeds score below their same-numbered
control seed on new hybrids. This is a negative direction, not established harm under the
registered rule: the primary difference does not reach -0.02 and its interval includes zero.
There is no demonstrated gain in yield ranking from the more predictable auxiliary traits.

**Disposition: ITERATE once on weight, as pre-committed for no clear difference.** Keep the
current recipe. The next planned read is weights 0.1 and 1.0, one seed each as exploratory
range-finders; a winning single seed would still need three-seed confirmation. No follow-up
training was launched by this analysis.

### Scoring, uncertainty and calibration limits for both outcomes

Outputs are in
`data/results/checkpoint_selection_2024/next_model_20261221/` (the data directory is shared
with the main checkout). `bs2048/` and `auxtrait/` contain the existing
`scripts/average_checkpoints.py` output. Its paired intervals resample environments for the
already fixed ensemble: new-hybrid differences are +0.005 [-0.002, +0.012] and
-0.013 [-0.023, -0.004], respectively. They omit variation from which seeds were trained.

The intervals reported above, in `ensemble_env_seed_scores.csv` and
`ensemble_env_seed_paired.csv`, use 10,000 bootstrap draws (seed 0), resample environments
jointly and seeds independently for each recipe, and recompute the prediction ensemble before
its PCC. All 27 ordered resamples of three seeds are enumerated. Balanced-seed point estimates
agree with the existing averaging script within 1e-12 on every subset. This keeps the estimand
as ensemble performance. `seed_mean_scores.csv`, `seed_mean_paired.csv` and
`per_seed_scores.csv` separately report mean seed performance using the shared scorer, with
the same substantive outcome. Manifests record the code state, schedule and checks.

The rank-normalized ensemble has no yield-scale MSE. As a descriptive check only, averaging
raw checkpoint predictions instead gives all-row env-MSE **26.40 control / 27.29 batch /
29.78 auxiliary**, versus **10.88** for the training grand-mean baseline; that average mixes
checkpoints from before calibration starts with calibrated checkpoints. It is not an adopted
calibration rule. At epoch 400 alone, mean env-MSE across seeds is **12.93 +/- 1.10 SD /
12.54 +/- 0.39 SD / 14.11 +/- 1.27 SD**, respectively. No calibration improvement is established.
The target above 0.458 with preserved calibration remains unmet.

These are retrospective 2024 development results. They do not provide an untouched generalization
test or establish a change in learned G x E interactions. Historical transfer of these two new
treatments has not been measured.

## 2026-12-21 - Literature-guided neural ensemble check [KEEP as an ensemble component]

**Purpose and label use.** The user asked for literature-based next steps to hill-climb 2024
PCC. This is an exploratory 2024 development read, performed after that request, not a
pre-registered generalization experiment. No new training ran. The objective here is all-row
macro env-PCC; new/known splits remain diagnostics. The earlier new-hybrid +/-0.02 decision
rules above are not the selection rule for this new objective.

**Finding.** Wide & Deep was parked as a standalone replacement. Its value as an ensemble
component is different: an equal-weight average of the separately within-environment z-scored
five-seed control (6156679) and five-seed Wide & Deep (6193075) gives:

| recipe | all | new | known |
|---|---:|---:|---:|
| frozen control, 5 seeds | 0.40286 | 0.32175 | 0.62372 |
| Wide & Deep, 5 seeds | 0.39427 | 0.31230 | 0.60288 |
| 50/50 neural ensemble | **0.42098** | **0.34470** | **0.62369** |

Paired improvement with 10,000 environment x seed bootstrap draws (seed 0), recomputing the
ensembles: **all +0.01813 [0.00859, 0.03104], bootstrap SD 0.00573; new +0.02295
[0.00775, 0.04167], SD 0.00871; known -0.00003 [-0.01436, 0.01253], SD 0.00684**.
The ensemble improves 16/22 environments overall and 17/22 on new hybrids. Across the five
same-numbered seed-pair blends, all-row PCC is **0.41629 +/- 0.00605 SD**, new
**0.33894 +/- 0.00861 SD**, known **0.62114 +/- 0.00697 SD**.

The grid of Wide & Deep weights {0, 0.1, 0.25, 0.5, 0.75, 1} gives all-row PCC
{0.40286, 0.40974, 0.41730, 0.42098, 0.41273, 0.39427}. When each environment is omitted
from choosing the weight in turn, every one of the 22 training subsets still chooses 0.5.
This is a development stability check, not an untouched test. The bootstrap is conditional
on the chosen blend and does not adjust for model/weight search.

Mean within-environment prediction correlation with control is 0.792 for Wide & Deep,
0.984 for the new batch treatment and 0.978 for auxiliary traits. The same weight grid for
the batch model tops out at 0.40343 (weight 0.25); auxiliary traits and heterozygosity alone
add nothing at the tested nonnegative weights. Low prediction correlation alone is not a
selection rule; measured ensemble improvement is.

**Disposition: KEEP Wide & Deep for neural ensembling.** Its standalone PARK result remains
valid. Use 0.42098 as the provisional ranking reference for new candidates, and keep scoring
each candidate both alone and as an addition to the incumbent ensemble. Calibration of the
rank-normalized blend remains unresolved. No architecture or follow-up training was changed.

Outputs, predictions and a bootstrap manifest are in
`data/results/checkpoint_selection_2024/next_model_20261221/wide_blend/`.
Both recipe ensembles were reconstructed from all five per-seed prediction files and matched
the saved ensembles within 1e-10. The moment-based bootstrap's balanced-seed PCC agrees with
the shared scorer within 1e-12 on all subsets. A bootstrap draw reuses the sampled control
seeds inside its corresponding blend, preserving their dependence.

**Proposed next tests, in priority order; not submitted.**

1. Build on the confirmed two-recipe ensemble, using a small global weight grid and testing
   additional neural candidates for their incremental all-row PCC. Avoid environment-specific
   fitted weights with only 22 environments.
2. A feature-specific SNP tokenizer in the existing transformer: learned locus-specific
   dosage weights/biases, preserving the rest of the recipe. The current tokenizer shares the
   genotype-state embedding and uses sinusoidal position encodings. This differs from the
   failed shared additive/dominance projection and parent-token experiment.
3. A TabM neural candidate on the same historical rows and raw marker/environment inputs,
   with its own small learning-rate search. Assess both standalone performance and addition
   to the two-recipe ensemble. Raw SNPs first; SNP PCA is not the default.
4. Complete the already planned auxiliary weights 0.1 and 1.0 as exploratory probes, rather
   than making multitask training the main campaign. Any apparent winner needs >=3 seeds.
5. Treat explicit global heterozygosity and compact physiological weather features as
   controlled representation ablations. A plain post-hoc heterozygosity blend did not help,
   and prior parent/dominance tokens, FiLM rank adapters and expert rank adapters already
   failed under older protocols. Do not call an unchanged rerun of those ideas a new design.

All advances should be compared with the incumbent using matched scoring rows, >=3 seeds,
paired environment-bootstrap uncertainty and reported seed SD. Keep historical transfer as
a diagnostic and record every 2024-driven choice as retrospective development.

**Literature read for this recommendation.** These papers motivate tests; they do not imply
that an architecture will attain 0.458 on this dataset.

- Caruana et al. (ICML 2004), [Ensemble Selection from Libraries of Models](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf): select additions by the ensemble's target metric.
- Gorishniy et al. (ICLR 2025), [TabM](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html): parameter-efficient MLP ensembles are strong tabular baselines; not a maize-specific result.
- Gorishniy et al. (NeurIPS 2021), [Revisiting Deep Learning Models for Tabular Data](https://proceedings.neurips.cc/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html): feature-specific tokenization and a strong residual MLP baseline.
- Roth et al. (Genetics 2022), [Inbreeding and nonadditive effects in maize hybrids](https://pubmed.ncbi.nlm.nih.gov/35150258/): explicit inbreeding/directional-dominance modeling improved prediction in two admixed maize populations; it is distinct from merely supplying dominance codes.
- Kusmec, Negus and Yu (G3 2026), [Critical evaluation of feed-forward neural networks for genomic prediction](https://pubmed.ncbi.nlm.nih.gov/41442545/): maize-specific evidence against assuming generic network complexity or SNP PCA improves genomic prediction.
- Fernandes et al. (TAG 2024), [Combining genetic and environmental data for maize grain yield prediction](https://link.springer.com/article/10.1007/s00122-024-04687-w): engineered environmental inputs can help G2F prediction; their tested model is LightGBM, so using the representation in a neural model is a proposed transfer of the idea.

## 2026-12-21 - Feature-specific SNP tokenizer [RUNNING]

The user selected this experiment after the literature review. Branch `snp-tokenizer` adds
`SNP_TOKENIZER=feature_affine` to the existing FullTransformer. Each locus j gets its own
learned vectors w_j and b_j: token_j = (dosage_j - 1) * w_j + b_j. Dataset tokens already
encode dosage 0/1/2, so this adds no fitted preprocessing. We initialize w_j ~ N(0, 0.02)
and b_j = 0. The shared genotype-state embedding remains the default for old recipes and
old checkpoints. The feature count must agree with the checkpoint's ordered marker block.

This is one architecture change. Environmental tokens, sinusoidal positional encoding,
markers, training rows, GBS 8192, LR 1e-4, loss, calibration and all other frozen-recipe
settings are unchanged. There is no auxiliary-trait target or wide path in this treatment.
The option is saved in the checkpoint config and W&B config and tagged `snpaff` in run names.

**Design.** A one-node, five-epoch GPU smoke through the existing `debug.slurm`, then seeds
1-3 on four extended nodes through `selection_free.slurm`, 401 epochs, with all sixteen
checkpoints at epochs 25-400 evaluated. The registered prediction is the same equal-weight
checkpoint-and-seed average as before. Use control 6156679 seeds 1-3 for the matched
standalone comparison. Also report the candidate's contribution to the five-seed control /
five-seed Wide & Deep ensemble (0.42098), testing candidate weights {0, 0.1, 0.25, 0.5}.

**Primary read.** All-row 2024 macro env-PCC. KEEP as an ensemble component if the ensemble
increment is at least +0.003 with a positive paired 95% environment x seed bootstrap interval.
If no positive candidate weight improves the ensemble and the standalone model loses to its
matched control, CUT this representation. Otherwise ITERATE once on a clearly specified
single setting before another multi-seed claim. New/known and tester-level scores diagnose
the gain; there is no inherited +0.02 new-hybrid gate. Intervals for weights selected on 2024
remain conditional development uncertainty, not an untouched generalization assessment.
Raw-yield calibration is assessed separately from the normalized ranking ensemble.

**Verification before submission.** Model tests cover locus-specific dosage embeddings,
end-to-end gradients, incompatible inputs, and evaluation of both new and legacy checkpoints.
Logging tests verify the canonical historical scalar fields and that the main summary uses
the final checkpoint rather than the best 2024 checkpoint. The ROCm-enabled test suite had
43 passes and two failures before these changes, and 48 passes with the same two failures
afterward. Pre-existing failures: `test_decomposition_loader_never_cartesian_expands_replicates`
and `test_proxy_same_tester_can_be_disjoint_from_leo_envs`. Neither code path is used by this
full-data FullTransformer run. Logs: `logs/snp_tokenizer_tests_before.log` and
`logs/snp_tokenizer_tests_after.log`. A final focused check passed all six tokenizer,
logging and CLI tests. With the default shared tokenizer, every parameter and the predictions
are bit-identical to the pre-change model under the same seed.

**W&B compatibility.** Checkpoint publication now logs the same `test/env_avg_pearson`,
`test/env_avg_pearson_weighted`, `test/env_avg_mse`, `test/pearson`, `test/mse`, and slope /
intercept fields as historical single-checkpoint evaluation, against `test/epoch`. Existing
`test2024/*` fields remain aliases. The main summary is the final scored checkpoint;
checkpoint means and descriptive maxima have separate explicit names. The six completed
main runs from jobs 6208637 and 6208638 were backfilled from their 96 saved checkpoint
metric CSVs; no re-evaluation or training is needed. The backfill plan and receipt are under
`data/results/checkpoint_selection_2024/next_model_20261221/wandb_field_backfill_*.json`.

**Runs.** Implementation commit **1668f0c**. GPU smoke **6210705** (`debug.slurm`, one node,
five epochs, fixed checkpoints 2 and 4, evaluation of checkpoint 4); W&B run
[obgnh1wt](https://wandb.ai/jail-ai/gxe-transformer/runs/obgnh1wt).
Main job **6210745** (`selection_free.slurm`, four extended nodes, seeds 1-3, 401 epochs),
submitted with `afterok:6210705`. Explicit overrides: SNP_TOKENIZER=feature_affine,
GBS=8192, LR=1e-4, MIN_EPOCHS=401, CHECKPOINT_EPOCHS=25..400 every 25, no auxiliary traits.
Main log: `logs/snp-affine-main-6210745.out`. After completion:

    python scripts/average_checkpoints.py --job 6210745 --control-job 6156679 --seeds 1 2 3

The W&B backfill was verified remotely: all six runs remain finished, each has all sixteen
checkpoint epochs under the historical fields, and each final scalar summary agrees with its
saved epoch-400 metrics.

Smoke 6210705 **COMPLETED, exit 0**, in 6m13s: five finite training epochs, training loss
0.88924 -> 0.83507, both fixed checkpoints written, valid checkpoint manifest, checkpoint 4
reloaded and evaluated successfully with canonical `test/*` W&B fields. This is a functional
smoke result, not a multi-seed performance claim. Main 6210745 started at 11:27 EST on four
nodes (32 GPUs), from commit **81fb16c**, with zero modified tracked files; its startup log
confirms GBS 8192, microbatch 256, seeds 1-3 and 401 epochs.
