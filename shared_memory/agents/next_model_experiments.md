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

## 2026-12-21 - Feature-specific SNP tokenizer [ITERATE: incomplete experiment]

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

### Run audit and partial outcome, 2026-12-21

**Job 6210745 FAILED, exit 1, at 15:12:27 EST; it did not complete three seeds.**
The two W&B training runs do not mean two complete training-and-evaluation cells:

- **Seed 1**, W&B `87jm4k7m`: trained through epoch 400, saved all sixteen fixed
  checkpoints, evaluated all sixteen on 2024 and published the checkpoint curve.
- **Seed 2**, W&B `6rku6let`: trained through epoch 400 and saved all sixteen fixed
  checkpoints, but its distributed training step subsequently failed. Slurm reports
  `Bus error` on tasks 8-15 of `frontier10307`, then cancellation of step 6210745.1
  at 15:11:19. The launcher returned before any seed-2 evaluation or publication.
  Its W&B training summary has epoch 400 but no `test/*` results from this job.
- **Seed 3**: failed at startup in `utils.dataset -> sklearn -> scipy.interpolate`
  with `ImportError: cannot import name '_ppoly' from partially initialized module`.
  There is no seed-3 checkpoint directory, fixed checkpoint, evaluation or W&B run ID.
  This is a failed training startup, not a completed seed with missing telemetry.

Evidence: `sacct -j 6210745`, `logs/snp-affine-main-6210745.out` and `.err`, the
per-seed files in `logs/ckpt_ids/` and `logs/run_ids/`, saved fixed checkpoints and
the local W&B summaries. These observations do not establish the root cause of
either runtime failure.

The epoch-400 validation PCC (0.43810 for seed 2) is an **in-sample monitor**:
`FULL_DATA=True` trains on those LEO environments. It is not 2024 performance.
W&B's final checkpoint score, the descriptive maximum, the mean of checkpoint
scores, and the score of averaged checkpoint predictions are different quantities.
Use the registered average of predictions for the experiment's ranking read.

**Recovery.** Job **6212700**, submitted through
`logs/snpaff_recover_seed2.slurm`, evaluates seed 2's sixteen saved checkpoints on
one batch/debug node using the unchanged `scripts/eval.py`. It performs no training
and disables W&B writes. The evaluation gap can be recovered without retraining
seed 2; seed 3 still requires a training run. Operational disposition is **ITERATE
to complete the evidence**; the registered three-seed architecture/ensemble gate
cannot yet be applied. The frozen recipe and incumbent neural ensemble are retained.

Recovery 6212700 **COMPLETED, exit 0**, in **6m15s**. All 32 prediction files
(two seeds x sixteen checkpoints) have finite predictions and labels, no duplicate
keys, and exactly the canonical 9,486 (Env, Hybrid) pairs in 22 environments,
including 8,314 new-hybrid rows. Labels match canonical truth within 1e-12.
Seed 2's recovered metrics are local only; its W&B `test/*` curve was not backfilled.

**Provisional ranking read: seeds 1-2 only.** All recipe predictions use the
registered equal-weight average of within-environment z-scored predictions from
epochs 25-400. Match standalone control 6156679 to the same two seeds; the
incumbent remains its original five-seed control / five-seed Wide & Deep blend.

| recipe | all | new | known |
|---|---:|---:|---:|
| feature-affine tokenizer, seeds 1-2 | 0.38959 | 0.30161 | 0.62206 |
| frozen control, seeds 1-2 | 0.39799 | 0.31316 | 0.62036 |
| incumbent neural ensemble, 5 + 5 seeds | 0.42098 | 0.34470 | 0.62369 |

Tokenizer minus matched control, with 10,000 environment x seed bootstrap draws
(random seed 0), recomputing prediction ensembles:

| subset | difference | 95% interval | bootstrap SD |
|---|---:|---:|---:|
| all (primary) | -0.00839 | [-0.04024, +0.02634] | 0.01730 |
| new | -0.01155 | [-0.05482, +0.03666] | 0.02375 |
| known | +0.00170 | [-0.01887, +0.02537] | 0.01138 |

Across individual seeds, all-row PCC is **0.38394 +/- 0.00457 seed SD** versus
control **0.38930 +/- 0.01820**; new-hybrid PCC is **0.29446 +/- 0.01107** versus
**0.30274 +/- 0.02672**. Seed 1 loses to its matched control on all/new hybrids,
whereas seed 2 improves on both. The ensemble scores and these seed means are
different estimands. Two seeds cannot establish the registered multi-seed claim;
the negative standalone point estimate does not establish harm.

**Exploratory tester diagnostic, outside the registered decision rule.** Among
new hybrids within LH287, PCC is **0.29432 vs 0.24674**, difference **+0.04758
[+0.01357, +0.09067]**, bootstrap SD 0.01918 (3,716 rows, 13 environments).
Within PHP02 it is **0.31147 vs 0.29844**, difference **+0.01303
[-0.02614, +0.05595]**, SD 0.02072 (4,598 rows, 15 environments). These intervals
also resample environments and the two seeds, and remain exploratory partial
evidence. Within-tester ranking improves in point estimate despite lower aggregate
new-hybrid PCC. In the **six** environments containing both testers among new
hybrids, the actual LH287 mean yield exceeds PHP02 by 0.74-2.07 Mg/ha. The control
predicts that direction in 6/6, but the tokenizer in 2/6; the tokenizer's predicted
mean gaps are near zero. This suggests weakened separation between tester families
may offset better ranking within them; it is not a confirmed mechanism. See
`tester_paired.csv` and `new_tester_mean_gaps.csv`; the latter contains only the
six shared environments, not all 22 environments.

**Incremental ensemble read.** Separately z-score the full incumbent and candidate
recipe average within each complete environment, then mix at the registered weights:

| candidate weight | all | new | known |
|---|---:|---:|---:|
| 0 | 0.42098 | 0.34470 | 0.62369 |
| 0.1 | 0.42106 | 0.34460 | 0.62516 |
| 0.25 | 0.41981 | 0.34279 | 0.62660 |
| 0.5 | 0.41402 | 0.33497 | 0.62711 |

The best tested all-row weight, 0.1, adds **+0.00007 [-0.00185, +0.00209]**,
bootstrap SD **0.00100**, compared with the pre-registered KEEP threshold of
at least +0.003 and a positive interval. This provisional read does not meet it.
A positive tested weight very slightly improves the point estimate, so the literal
CUT condition (no improving positive weight, plus a standalone loss) is not met
either. Retain the incumbent at weight zero; make no new tokenizer-setting choice
from this incomplete experiment. Weight uncertainty is conditional on this 2024
development search and is not adjusted for choosing the weight.

**Calibration and checkpoint diagnostic.** At epoch 400, raw-yield macro env-MSE
across the two seeds is **11.0368 +/- 0.4959 seed SD**, compared with control
**13.4128 +/- 0.9991**. This is a descriptive checkpoint diagnostic, not calibration
of the registered normalized ensemble, which has no yield-scale MSE. Both trained
tokenizer seeds have their descriptive maximum 2024 all-row checkpoint score at
epoch 50 (0.40573 / 0.41050); their final epoch-400 scores are 0.36545 / 0.36491.
Choosing an early checkpoint using this read would be a new retrospective 2024
development decision. The registered average above was kept unchanged.

Outputs: `data/results/checkpoint_selection_2024/next_model_20261221/snpaff_partial/`.
`scores.csv`, `paired.csv`, `per_seed_scores.csv`, `per_tester.csv` and
`epoch400_calibration.csv` contain the partial result. `manifest.json` describes
the averaging, blend and bootstrap; `prediction_validation.json` records all 32
file checks. All eighteen balanced-seed moment-based PCC estimates agree with the
shared scorer within 1e-12, and the reconstructed incumbent agrees with its saved
prediction file within 1e-10. Bootstrap seeds are resampled independently within
each recipe, with shared environment draws; each blend reuses its corresponding
incumbent draws. The earlier seed-1-only snapshot is in `snpaff_partial_seed1/`.

**Next required evidence:** train and evaluate the missing seed 3 under the same
recipe, then recompute the three-seed standalone and ensemble reads before an
architecture disposition. No seed-3 retraining or further model search was launched.
Historical transfer has not been tested. All performance reported here is
retrospective 2024 development performance; the >0.458 goal remains unmet.

## 2026-12-21 - Follow-up diagnosis: preserve predicted family means [ITERATE]

The user asked what to do next given the recent architecture results. Before
recommending another backbone, test whether the existing tokenizer's improved
within-family rankings can contribute when the incumbent retains responsibility
for separation between families. This is a **new exploratory 2024 development
read after inspecting tester diagnostics**, outside the tokenizer's original
registered global-blend design. No model was trained or changed.

Normalize the incumbent and two-seed tokenizer ensemble separately within each
complete environment. For each (Env, tester), retain the incumbent's predicted
group mean and blend the two models' centered prediction residuals. Test weights
{0, 0.1, 0.25, 0.5, 0.75, 1}. A second variant first rescales the candidate's
residual SD to the incumbent's residual SD within that group. All means and scales
come from predictions, never from group yield labels. The output is rank-only;
it does not establish a calibrated yield prediction.

| construction, candidate weight 0.25 | all | new | known |
|---|---:|---:|---:|
| incumbent | 0.42098 | 0.34470 | 0.62369 |
| preserve incumbent family means | 0.42381 | 0.34897 | 0.62441 |
| also match family residual SD | 0.42410 | 0.34915 | 0.62494 |

For the SD-matched variant, differences versus incumbent are **all +0.00311
[+0.00022, +0.00567], bootstrap SD 0.00142; new +0.00445
[+0.00047, +0.00812], SD 0.00196; known +0.00125
[-0.00114, +0.00308], SD 0.00106**. The mean-only variant adds +0.00282
[+0.00006, +0.00560], SD 0.00145, on all rows. Both variants peak at weight
0.25 on the tested all-row grid. These are **partial two-seed, conditional,
unadjusted development intervals** after searching variants and weights; they
do not satisfy the project's three-seed verification rule or retrospectively
pass a pre-registered KEEP gate. Retain 0.42098 as the incumbent until confirmation.

Uncertainty uses 10,000 bootstrap draws (seed 0), jointly resampling environments
and independently resampling seeds in control, Wide & Deep and tokenizer recipes.
Every draw recomputes all environment and family normalizations and reuses its
incumbent in the paired blend. All thirty balanced-seed nonzero-weight PCCs agree
with the initial shared-scorer grid within 1e-12. Family means are preserved
within 1e-12. Outputs in `snpaff_partial/`:
`family_preserving_blend_grid.csv`, `family_preserving_blend_paired.csv` and
`family_preserving_blend_manifest.json`.

**Recommended order; not submitted.**

1. Complete missing tokenizer seed 3 after a fresh-allocation import smoke, then
   evaluate the original registered comparison and this explicitly exploratory
   family-preserving blend. Use three seeds and environment x seed uncertainty;
   a new seed does not make 2024 an untouched evaluation year.
2. If a tokenizer follow-up is pursued, make one controlled representation change:
   preserve the baseline's shared three-state genotype embedding and add a
   zero-initialized locus-specific dosage/bias correction. The tested affine
   replacement removes the independent genotype-state lookup: at each locus,
   token(1) is the midpoint of token(0) and token(2). The nonlinear transformer
   can still learn nonadditive effects, so this is a hypothesis about a useful
   input representation, not proof that dominance cannot be represented. Keeping
   the lookup directly preserves its separate heterozygous-state embedding.
   This differs from the previous shared additive/dominance replacement and
   parent-token tests. Keep loss, schedule, data and calibration fixed.
3. Keep the original control / Wide & Deep ensemble as the reference and judge
   candidates by incremental all-row performance. Defer a broad architecture or
   auxiliary-weight search. The current evidence does not show that capacity is
   the limiting factor. Before committing to environmental representation work,
   recheck ranking sensitivity to environmental inputs under the current recipe;
   the older zero-environment comparison did not establish a gain from them.

## 2026-12-21 - Seed 3 retry and shared-state locus correction [ITERATE]

The user authorized resubmitting the missing feature-affine seed 3 and implementing
the shared genotype embedding plus locus-specific correction while that run trains.

**Original experiment continuation.** Job **6212956**, `snpaff-seed3`, uses four
extended nodes and the unchanged `feature_affine` recipe: seed 3, GBS 8192,
LR 1e-4, 401 epochs and all sixteen fixed checkpoints 25-400. It runs from a
detached local source clone pinned to **81fb16c**, the same code revision as
6210745, at
`/lustre/orion/syb111/proj-shared/Personal/krusepi/runtime/gxe-snpaff-seed3-20261221-81fb16c`.
This is a frozen runtime copy, not the feature-development checkout; data, logs,
checkpoints and W&B directories link to the existing project locations. Changes
on branch `snp-locus-correction` cannot change its training or subsequent evaluation.

Launcher: `logs/snpaff_seed3.slurm`; output `logs/snpaff-seed3-6212956.out` and `.err`.
All four allocated nodes passed imports of torch, scipy.interpolate._ppoly,
sklearn and the pinned dataset module, with CUDA available. Training then started
with 32 ranks, microbatch 256, zero modified source files and W&B run
[uvozvdwo](https://wandb.ai/jail-ai/gxe-transformer/runs/uvozvdwo).
Its run/checkpoint ID files use suffix `6212956_s3`; seeds 1-2 retain suffixes
`6210745_s1` and `6210745_s2`. Combine these explicit run IDs for the final
three-seed analysis; do not mistake job 6210745 alone for a complete experiment.
The explicit run map is saved as `snpaff_partial/seed_job_map.json` under the
existing `next_model_20261221` results directory.

**Correction implementation.** `SNP_TOKENIZER=shared_feature_affine` (CLI
`--snp_tokenizer shared_feature_affine`) computes, at ordered locus j,

    token_j = shared_genotype_embedding[dosage_j] + (dosage_j - 1) * w_j + b_j

Both w_j and b_j are initialized to zero. The original independent genotype-state
lookup, including its heterozygous state, stays trainable. Zero initialization
consumes no extra random draws, so the common model parameters and initial
predictions match the shared-tokenizer baseline exactly under the same seed.
Only token dosage inputs are supported; GRM and dual-channel combinations fail
explicitly. The default shared tokenizer and the original feature-affine replacement
remain available, and saved checkpoint config controls evaluation. Run names use
`snpres` to distinguish the correction from `snpaff` replacement runs. No loss,
training data, calibration rule or full-training schedule was changed.

**Verification.** Before the model change, `pytest tests/` had **48 passes and two
pre-existing failures**; afterward it has **51 passes and the same two failures**:
`test_decomposition_loader_never_cartesian_expands_replicates` and
`test_proxy_same_tester_can_be_disjoint_from_leo_envs`. These concern other dataset
paths, not full-data FullTransformer training. Logs are
`logs/locus_correction_tests_before.log` and `logs/locus_correction_tests_after.log`.
Tests cover identical baseline initialization and predictions with dense/MoE trunks
and both calibration modes, learned locus corrections added to the genotype-state
lookup, end-to-end gradients to both paths, invalid inputs, CLI/run naming, and
checkpoint restoration with nonzero learned correction weights and biases.

Both existing tokenizer modes (`shared` and `feature_affine`) were also compared
directly with pinned source 81fb16c: every parameter and prediction is bit-identical.
See `logs/locus_correction_compatibility.log`.

**GPU smoke 6213006 COMPLETED, exit 0, in 6m19s**, from implementation commit
**5c3b381** on branch `snp-locus-correction`. It used the existing `debug.slurm`,
one node / eight ranks, GBS 2048, LR 1e-4, full-data training, five epochs and
fixed checkpoints 2 and 4, with evaluation explicitly reloading checkpoint 4.
All training losses and checkpoint tensors were finite; loss fell from
**0.83718 to 0.75131**. Both correction tensors learned nonzero values (weight
norm 7.05864, bias norm 7.34602), while the original three-state embedding remained
present and trainable. The checkpoint manifest's alias targets exist, both fixed
checkpoints exist, saved config restores `shared_feature_affine` / `env_affine`,
and the checkpoint reload evaluated all 9,486 test rows successfully. W&B run
[sy8nn76x](https://wandb.ai/jail-ai/gxe-transformer/runs/sy8nn76x).

Logs: `logs/locus-correction-smoke-6213006.out` and `.err`; validation receipt:
`logs/locus_correction_smoke_validation.json`. This confirms functional training
and interoperability, not a multi-seed ranking gain. The user requested
implementation alongside the existing seed-3 run; a full multi-seed correction
campaign has not been submitted.

## 2026-12-21 - Shared embedding plus locus correction, full three-seed run [ITERATE: awaiting results]

The user authorized full training of `shared_feature_affine`, seeds 1-3. The
training source is commit **755b19b**, with the same model/training code as the
successful GPU smoke at **5c3b381**. Submit the existing `selection_free.slurm`
with `CELLS="1 2 3"`, `SNP_TOKENIZER=shared_feature_affine`, GBS 8192, LR 1e-4,
401 epochs and fixed checkpoints 25-400 every 25 epochs, on four extended nodes.
Auxiliary traits remain disabled. This changes only the SNP representation
relative to control 6156679: shared genotype-state embeddings plus zero-initialized
locus dosage/bias corrections. The earlier smoke and compatibility checks apply;
no model, data, loss or training code was changed for this submission.

**Read fixed before this run.** Reuse the registered equal-weight average of
within-environment z-scored predictions across all sixteen checkpoints and all
three seeds. Compare standalone with control 6156679 seeds 1-3, and incremental
all-row 2024 macro env-PCC with the original five-plus-five control/Wide & Deep
incumbent (0.4209847891). Reuse global candidate weights {0, 0.1, 0.25, 0.5}:
KEEP as an ensemble component requires at least +0.003 and a positive 95%
environment x seed bootstrap interval. If no positive weight improves and the
standalone candidate loses, CUT; otherwise ITERATE. Report new/known-hybrid
diagnostics, seed SD and 10,000 environment x independently resampled recipe-seed
bootstrap draws. Check raw epoch-400 env-MSE descriptively; normalized rank
ensembles do not establish calibration. The family-mean-preserving, residual-SD
matched blend at candidate weight 0.25 is a separate exploratory comparison,
specified now after inspecting the earlier tokenizer experiment; do not treat
it as an untouched confirmatory test or extend the weight search silently.

**Evaluation limits.** This run is explicitly 2024 development work. It supplies
no untouched generalization result. `FULL_DATA=True` trains on the LEO monitor
environments, so logged `val_loss/*` is in-sample, and should not be described as
held-out validation. Fixed checkpoint averaging avoids selecting an epoch from
that monitor; it does not remove adaptive recipe selection on 2024. Historical
forward-year comparisons and a genuinely unexamined final dataset are distinct
requirements for a generalization claim. No extra historical or model-search
jobs are authorized by this launch record.

**Submission.** Job **6214022**, `snpres-main`, submitted at **20:53:26 EST**
on 2026-12-21 through the existing `selection_free.slurm`, with the settings
above and inherited auxiliary-trait/W&B-run overrides explicitly removed.
Initial state: **PENDING (Priority)**. Submission receipt:
`logs/shared_locus_three_seed_submission_6214022.json`; expected output:
`logs/snpres-main-6214022.out` and `.err`. `bash -n selection_free.slurm`
passed. The previous smoke already verified model gradients, checkpoint
restoration and 2024 evaluation; no further source changes required retesting.

### Training-monitor review and intended deployment, 2026-12-21

The user specified the task as **ranking new hybrids in future environments with
full-season weather available**. They identified a potentially untouched CBI
poplar genotype/environment/phenotype dataset, but do not yet have access to it
or its phenotype/experimental-design metadata. Treat it as a possible future
external evaluation, not as a secured final test. No CBI phenotypes were read.
A poplar study would test a separately fitted implementation of the method;
it would not directly validate future-maize accuracy of the fitted maize model.

The current full-data launcher puts the LEO monitor rows into training. Also,
the epoch training metric is computed using
`ceil(len(val_loader) / world_size)` batches per GPU from the current training
sampler. For the recent 32-rank tokenizer run, 20,997 monitor rows imply three
validation batches per rank and one training-monitor batch per rank: at most
8,192 sampled training rows out of 143,050, with the sampled rows changing by
epoch. The optimizer-step `train_loss` additionally includes regularizers and
the time-varying contrastive/calibration weights; the printed epoch
`train_loss` is the evaluated rank-loss component. These are distinct metrics.
Neither sampled training loss nor the in-sample LEO monitor is an estimator of
accuracy on a future year with new genotypes.

The saved curves confirm that the original feature-affine tokenizer fits the
training side better while losing 2024 accuracy. Across seeds 1-3, mean +/-
seed SD at epochs 50 and 400:

| metric | epoch 50 | epoch 400 |
|---|---:|---:|
| sampled training rank loss, lower is better | 0.67669 +/- 0.00730 | 0.62895 +/- 0.02589 |
| in-sample LEO macro env-PCC | 0.36802 +/- 0.00397 | 0.41520 +/- 0.02092 |
| 2024 checkpoint macro env-PCC | 0.40939 +/- 0.00325 | 0.36785 +/- 0.00462 |

The last row is **mean seed checkpoint performance**, not the score of the
registered checkpoint/seed prediction ensemble. Its epoch-400 minus epoch-50
change is **-0.04155 +/- 0.00783 bootstrap SD**, 95% interval
**[-0.05757, -0.02702]**, using 10,000 paired environment x seed bootstrap
draws, seed 0; seed draws are shared across epochs. This is a post-hoc
checkpoint diagnostic, not an architecture comparison or a new epoch-selection
rule. Epoch 100 already scores 0.38026, before calibration starts at epoch 150.
The environmental contrastive term ramps between 50 and 100, but this timing
does not establish causality or distinguish regularization effects from ordinary
overfitting. Any loss ablation must be a separate controlled experiment.

Outputs: `data/results/checkpoint_selection_2024/next_model_20261221/`
`training_monitor_review/` contains the 96 matched checkpoint observations,
mean/SD summary, bootstrap diagnostic and limitations manifest. No training
loop was altered during this review.

**Recommended process.** Separate fixed-sample, shared-scorer training diagnostics
from genuinely held-out forward-year/new-hybrid evaluation. Reuse the historical
2018/2020/2022 panel as development/transfer evidence, reporting between-year
variation and novelty relative to each fold's training years. Judge a proposed
monitor across recipe changes as well as across epochs; serial checkpoint
correlation alone does not demonstrate a useful model-selection proxy. Fit any
checkpoint, ensemble or hyperparameter rule inside the training side of an
outer evaluation, and report prior adaptive use of historical folds too. Do not
choose validation splits merely to maximize their agreement with already-used
2024 labels. All 2024-driven model/weight choices remain retrospective even
after adding seeds or bootstrap intervals. Reserve genuinely unexamined final
labels before any future external study's model-selection process.

## 2026-12-21 - Fixed training diagnostics [KEEP instrumentation; forecasting unvalidated]

The user requested work on reliable training diagnostics and strategies not
already tried. The experiment inventory in `cv00_cohort_experiments.md` rules
out presenting LEO, LYGO/parent/cohort holdouts, known-tester folds, importance
weighting, leave-one-cohort checkpoint selection, or environmental-contrastive
loss removal as new ideas. PCGrad and gradient-conflict logging also already
exist on branch `pcgrad`. Label-free checkpoint drift/reference agreement was
examined in `diagnose_split_init.py` on cv00-cohort. The work here adds stable
measurement and longitudinal capability decomposition, not another claimed
2024-like selector.

**Protect the active experiment.** Pending job 6214022 was held, then replaced
by **6214071**, with identical settings and a detached source snapshot pinned
to **755b19b**, at
`/lustre/orion/syb111/proj-shared/Personal/krusepi/runtime/gxe-snpres-20261221-755b19b`.
Job 6214022 was canceled before any training. Runtime data/log/checkpoint/W&B
paths link to the existing project directories. The new training diagnostics
are developed on branch **training-diagnostics**, and cannot alter that full
three-seed job. Updated receipts are in
`logs/shared_locus_three_seed_submission_6214022.json` and
`logs/shared_locus_three_seed_submission_6214071.json`.

**Implemented.** `utils/diagnostics.py` selects up to 64 hybrid/environment
pairs per environment with an independent, fixed seed (default 0), without
using labels, retaining all physical plot replicates of each chosen pair.
It records exact physical rows and hashes. Unpadded DDP shards collect each
row exactly once; collection preserves PyTorch RNG, module modes and gradients.
Both prediction heads use the shared pair-averaging scorer, undefined
environments count as zero with counts reported, and rank-head MSE is omitted.
Actual training-pair overlap and genetic novelty are explicit. In full-data
training, both train and LEO panels are marked in-sample.

Beyond all/new/known-hybrid and new-parent/tester diagnostics, scores decompose
each environment's PCC numerator into within-tester and between-tester
contributions, normalized by the original total prediction/actual SD product.
These contributions sum exactly to the ordinary PCC. Family-centered PCC is
also reported to measure within-family ranking separately. Centering observed
labels is only part of the metric, never a prediction rule. Bootstrap SD uses
1,000 environment resamples (seed 0), conditional on that single run/panel.
It does not account for training seeds or model selection.

`scripts/train.py` enables the panels with `DIAGNOSTICS_INTERVAL`; zero keeps
them off. `selection_free.slurm` defaults to 25 and evaluates on the fixed
checkpoint epochs too. CSVs under `checkpoints/<run>/diagnostics/` hold panel
manifests, raw predictions, summary scores and per-environment components.
W&B keys begin `diagnostics/`. No diagnostic feeds a loss, early stopping or
checkpoint selection. `scripts/score_predictions.py --diagnostics` also scores
saved prediction files, separately per source, with the same measurements.

**Verification.** With ROCm loaded, the test baseline was **51 passes and two
pre-existing failures**; afterward it is **55 passes and the same two failures**
(`test_decomposition_loader_never_cartesian_expands_replicates` and
`test_proxy_same_tester_can_be_disjoint_from_leo_envs`). New tests cover
label/order-independent selection with replicate retention, known-family
shortcuts with reversed within-family rankings, exact covariance decomposition,
novelty/overlap and undefined cases, and an unchanged next optimizer update
after collection (RNG, modes and gradients preserved). Logs:
`logs/training_diagnostics_tests_before_rocm.log` and
`logs/training_diagnostics_tests_after_verified.log`.

GPU smoke **6214121 COMPLETED, exit 0, in 5m11s**, one node/eight ranks, three
epochs, shared-feature-affine model, with a shortened calibration schedule for
functional coverage and W&B offline. It saved checkpoints 1/2 and successfully
reloaded/evaluated checkpoint 2. Fixed panels contain **3,136 train plot rows
(1,904 pairs)** and **467 LEO plot rows (280 pairs)** at all three epochs.
All row orders are identical across epochs, predictions finite, roles explicitly
in-sample, both heads agree with the shared scorer after CSV roundtrip within
5e-9, component sums hold within 1e-12 and rank MSE is blank. Receipt:
`logs/training_diagnostics_smoke_validation.json`. This is functional evidence,
not a three-seed performance claim or proof of predictive diagnostic value.

**Retrospective first use.** Applied the shared diagnostic scorer to 96 existing
prediction files (control and feature-affine tokenizer, three seeds each,
sixteen epochs), without new training or a new checkpoint choice. Results:
`data/results/checkpoint_selection_2024/next_model_20261221/diagnostic_decomposition/`.
The tokenizer's epoch-400 minus epoch-50 mean-seed PCC change is
**-0.04155 +/- 0.00783 bootstrap SD**, with the between-tester contribution
changing **-0.03509 +/- 0.00882**, 95% interval **[-0.05347, -0.01908]**.
The within-tester contribution changes -0.00645 +/- 0.00446, interval
[-0.01442, +0.00322]. Family-centered PCC falls 0.30758 -> 0.28140, difference
**-0.02617 +/- 0.00657**, interval **[-0.03919, -0.01311]**. These are distinct
metrics: the within component is affected by variance allocation as well as
residual ranking. Their paired bootstrap uses 10,000 environment x seed draws,
seed 0, sharing seed draws across epochs. It describes where correlation is
lost; it does not identify a causal training mechanism or validate a forecast.

**Next unvalidated strategies.** A direct interaction diagnostic on observed
two-genotype/two-environment rectangles would cancel additive genotype and
environment main effects via a difference of differences. Use additive and
planted-interaction controls, account for dependence among shared rectangles,
and never use unsupported environment substitutions as if they were accuracy
measurements. A training-only memorization/learning control can separately test
whether the model/optimizer learns an attainable target on a fixed small panel.
These are proposed diagnostics, not launched training campaigns. Predictive
usefulness of any new monitor must be evaluated across recipe changes and
historical years, beyond correlation among serial checkpoints.

## 2026-12-21 - Direct interactions and controlled learning [ITERATE: implementation verification]

The user authorized implementing and exercising both proposed diagnostics.
Before the first full controlled suite, fix data seed **20261221**, training
seeds **1-3**, **400** optimizer steps, AdamW LR **0.003**, weight decay zero,
gradient clipping 1, and final-step evaluation only. Cases are additive,
planted interaction, and independently shuffled labels within each disjoint
evaluation role. Both isolated MSE and env-PCC losses are tested. The learner
is the actual FullTransformer/MoE/shared-feature-affine implementation at a
small size (8 SNP tokens, one environment feature, width 32, four heads,
one block, eight experts plus shared expert, no dropout or calibration).
Auxiliary terms are disabled to isolate learnability. These tests do not
reproduce the production sequence length or full regularized objective.

The feature grid has 36 unique genotypes and 12 environments. Identifier-only
roles separate training, held-out pairs, new genotypes, new environments, and
both new. Target normalization and analytical additive/bilinear reference fits
use training rows only. Before any optimizer step, `protocol.json` records
the source, rows, configuration and criteria: positive-case MSE skill against
the training mean at least 0.90 (MSE objective), new-both macro env-PCC at least
0.90 (env-PCC objective), and planted-interaction contrast correlation at least
0.80. Shuffled-label results are flagged for investigation if the new-both PCC
interval's lower bound exceeds 0.25. A failed criterion is a reported result,
not a reason to choose another checkpoint or silently extend the budget.
Single-seed/one-step unit exercises are explicitly functional verification.

The direct diagnostic freezes observed rectangles by identifiers only,
averages plot replicates, rejects missing corners, and records crossovers
separately from raw nonadditivity. Its correlation uses both signs of every
contrast, making arbitrary ID orientation irrelevant. Environment pairs get
equal total weight. Diagnostic bootstrap draws share endpoint multiplicities
for reused environments/hybrids and resample training seeds, rather than
pretending rectangles are IID. These nonlinear, dependent-contrast intervals
are approximate and conditional on observed coverage, not validated population
confidence intervals. They omit uncertainty from model selection and genetic
relatedness beyond reused hybrid IDs. Observed contrasts also include phenotype
noise. Rank-only inputs have no yield-scale contrast error/skill claim.

The full correction campaign remains isolated at source 755b19b in job 6214071.

### Controlled-suite outcome and interaction verification

**Controlled job 6214293 COMPLETED, exit 0, in 2m12s.** All eighteen fits
(three cases x two objectives x three seeds) ran exactly 400 steps. Additive
controls pass with both losses. The planted-interaction MSE control passes;
the env-PCC control **FAILS** its predeclared new-both criterion. Neither
shuffled-label control triggers the predeclared investigation threshold.
No budget, checkpoint, seed or threshold was changed to rescue the failure.

Final new-genotype/new-environment macro env-PCC, mean +/- environment x seed
bootstrap SD (1,000 draws, seed 0; four synthetic held-out environments):

| case | isolated MSE | isolated env-PCC |
|---|---:|---:|
| additive | 0.99990 +/- 0.00005 | 0.99979 +/- 0.00006 |
| planted interaction | 0.99816 +/- 0.00145 | 0.66854 +/- 0.33713 |
| independently shuffled | 0.04796 +/- 0.18173 | 0.03795 +/- 0.13463 |

On the planted interaction, all three env-PCC runs have final training PCC
0.99998-0.99999, while seeds 2/3 reverse ranking in held-out **E05** (PCC
-0.97766 / -0.99908); seed 1 scores +0.99971 there. The true genetic-effect
slope in that environment is weakly positive; it lies between observed
training environments around the true sign-change boundary. MSE learns the
planted signal in all three seeds. This isolates a reproducible failure in
this small, noise-free setting; it is not proof of the cause of the maize
failure or grounds for adopting MSE in the full recipe without a separate
experiment. Pure env-PCC has no calibrated contrast RMSE/skill claim.

Results: `data/results/controlled_learning_6214293/` contains the protocol,
features, targets/roles, checkpoints, learning curves, predictions, shared
scores, direct interaction scores, outcomes and `learning_diagnostics.png`.
Validation receipt `logs/controlled_learning_6214293_validation.json` checks
all eighteen checkpoints/prediction sets and train-only normalization; a
checkpoint reloaded on CPU matches the GPU predictions within 1.1e-6.

**Direct retrospective application.** Twelve existing prediction files
(control/tokenizer, epochs 50/400, three seeds each) were scored on fixed
designs for all/new/known hybrids, with all/within-tester scopes. All-row
design: 4,224 rectangles, 64 environment pairs, all 22 environments. At epoch
400, mean-seed contrast correlation is control **-0.05412 +/- 0.11873** and
tokenizer **-0.03601 +/- 0.13566** diagnostic bootstrap SD. Both intervals
include zero; crossover balanced accuracy is approximately 0.50. This does not
demonstrate predictive interaction skill on these noisy observed contrasts.
These are conditional retrospective diagnostics, not a biological claim that
GxE is absent. Outputs:
`data/results/checkpoint_selection_2024/next_model_20261221/direct_interactions/`.

**Coverage correction.** Initial eight-GPU integration smoke **6214314**
completed in 4m25s and verified both heads at both epochs, but exposed only
**one** validation rectangle when corners were sought inside independently
sampled base panels. The corrected collector freezes rectangles from the
partition's full observed metadata, adds every required physical replicate
to inference, and retains the original base panel for ordinary PCC scoring.
Collection manifests and prediction files are separate from the base panel.
Fewer than three environments/hybrids/environment-pairs or six rectangles
now yields `insufficient_coverage`, no contrast correlation and no bootstrap
interval. This minimal guard is not a claim of statistical sufficiency.
The analytical/control and full 2024 designs exceed it. Unit tests explicitly
verify the sparse case and unchanged base panels.

Before this implementation the ROCm-loaded suite had **55 passes and the
same two pre-existing failures**; after the coverage correction it has
**63 passes and those same two failures**. Logs:
`logs/interaction_controls_tests_before.log` and
`logs/interaction_controls_tests_after_coverage.log`.
The direct scoring and controlled learning implementations are in
`utils/diagnostics.py` and `utils/diagnostic_controls.py`; existing
`scripts/train.py`, `scripts/score_predictions.py` and `debug.slurm` expose
the workflows. No full-production model, loss or input recipe was changed.

**Corrected end-to-end verification:** eight-GPU smoke **6214384 COMPLETED,
exit 0, in 4m27s**. Base PCC panels stay at 3,136/467 physical rows. Joint
collection uses 6,224/2,713 rows, supporting **3,595 training and 3,987 LEO
monitor rectangles**. Every required row appears once; both heads and both
scopes at both epochs reconstruct independently from saved predictions,
including coverage flags and omission of rank-only contrast error/skill.
Checkpoint 1 was saved and reloaded/evaluated successfully. Receipt:
`logs/interaction_coverage_6214384_validation.json`. The earlier sparse-panel
run remains documented as the reason for correcting collection coverage.
Minimum-coverage guard behavior is unit-tested separately.

Job **6214071 is now RUNNING**, with finite training steps, from its unchanged
755b19b runtime snapshot. These diagnostic/control changes do not enter it.
Disposition: **KEEP the diagnostic instrumentation; ITERATE on the isolated
env-PCC controlled-learning failure**. No production loss change was launched.

## 2026-12-22 - Diagnostic conclusions and guidance [KEEP diagnostics; ITERATE objective/transfer]

The user requested a synthesis of the completed GxE diagnostics and durable
guidance. Rechecked the saved control outcomes, per-environment predictions,
interaction summaries, verification receipts and SLURM accounting. Jobs
**6214293** (controlled learning), **6214384** (corrected interaction collection)
and **6214071** (full shared-state/locus-correction campaign) all completed with
exit **0:0**. The earlier sections describe their protocols and implementation.
This section records what their results support and how to use them.

**1. Pure env-PCC has a reproducible transfer failure on a learnable interaction.**
All eighteen prescribed synthetic fits finished their original 400 steps.
New-genotype/new-environment macro env-PCC, mean +/- environment x training-seed
bootstrap SD (three training seeds, 1,000 draws, four held-out environments):

| synthetic target | isolated MSE | isolated env-PCC |
|---|---:|---:|
| additive | 0.99990 +/- 0.00005 | 0.99979 +/- 0.00006 |
| planted GxE interaction | 0.99816 +/- 0.00145 | 0.66854 +/- 0.33713 |
| independently shuffled by evaluation role | 0.04796 +/- 0.18173 | 0.03795 +/- 0.13463 |

The env-PCC interaction control fails its predeclared criterion, despite final
training PCC of 0.99998-0.99999. Seeds 2/3 reverse rankings in held-out E05
(-0.97766/-0.99908); seed 1 gets +0.99971. E05 is an interpolation environment
near the planted change in the sign of the genetic effect. The MSE runs learn
the interaction in every seed. Thus this small actual FullTransformer/MoE can
represent and learn the signal, while optimizing training correlation alone
can leave its transfer unreliable. Successful additive controls and null-like
held-out shuffled controls help localize the failure; they do not prove the
absence of every possible leakage or implementation issue.

A useful mechanism to test is that within-environment correlation does not
identify the magnitude of genetic effects, allowing a misplaced sign-change
boundary between training environments. This is a hypothesis about the failure,
not an identified cause of production maize behavior. The toy control has eight
SNP tokens, no dropout/calibration/auxiliary terms and a different optimizer
budget from production. Do not infer that pure PCC can never learn GxE, that
production capacity is sufficient, or that replacing its loss with MSE is already
validated. Sources: `data/results/controlled_learning_6214293/{outcomes,scores,`
`interaction_per_environment,learning_curves}.csv` and `protocol.json`.

**2. Existing field predictions do not establish interaction-prediction skill.**
The retrospective 2024 observed-rectangle diagnostic removes additive genotype
and environment main effects. On the fixed all-row design (4,224 rectangles,
64 environment pairs, 22 environments), epoch-400 contrast PCC is control
**-0.05412 +/- 0.11873**, original feature-affine tokenizer
**-0.03601 +/- 0.13566** diagnostic bootstrap SD. Both 95% intervals include
zero, and crossover balanced accuracy is about 0.50. These measurements concern
the original `snpaff` replacement and control, not the later `snpres` correction.
Observed phenotypic contrasts contain noise; shared rectangles are dependent.
The intervals resample reused hybrid/environment endpoints and training seeds
and remain approximate, conditional diagnostics. Do not claim biological GxE
is absent or interpret ordinary yield PCC as evidence of learned interactions.
Source: `data/results/checkpoint_selection_2024/next_model_20261221/`
`direct_interactions/interaction_scores.csv`.

**3. Better training fit is not a validated deployment monitor.** The earlier
three-seed tokenizer trajectory improves sampled training fit and in-sample LEO
PCC while 2024 checkpoint PCC drops 0.40939 -> 0.36785 from epoch 50 to 400.
The covariance decomposition attributes most of this drop to the between-tester
component; family-centered PCC also declines. This localizes lost correlation,
without identifying a causal loss term. Keep family/main-effect transfer and
direct interaction skill as separate measurements. `FULL_DATA=True` includes
the LEO rows in training, so neither that monitor nor a fixed training panel
estimates future-year/new-hybrid accuracy.

**Operating guidance for subsequent work:**

- **KEEP** fixed, identifier-selected panels and separate rank/total-head scores,
  family decomposition and direct observed-rectangle diagnostics. Preserve all
  required observed corners/replicates. The corrected smoke supports 3,595 train
  and 3,987 LEO rectangles with ordinary PCC panels unchanged. Sparse designs
  must return `insufficient_coverage`; successful smoke tests establish collection
  correctness, not predictive diagnostic value.
- **ITERATE** first on the bounded synthetic env-PCC failure. A next controlled
  comparison can test one scale-sensitive supervision term while retaining the
  original splits, seeds, budget, final-step rule and failure thresholds. Inspect
  held-out effect signs near the crossover boundary as well as aggregate PCC.
  Specify any expanded protocol before training; do not silently tune seeds,
  checkpoints, thresholds or training duration to turn this failure into a pass.
- Treat any subsequent production objective change as a separate experiment.
  Preserve monotonic positive-scale calibration, training-only fitted statistics,
  the fixed checkpoint rule and one-change-at-a-time discipline. Keep reporting
  raw-yield env-MSE separately from rank-normalized ensemble scores.
- Assess transfer on genuine forward-year/new-hybrid holdouts across recipe
  changes, with >=3 seeds and environment-level uncertainty. Fixed panels improve
  measurement stability; they have not been validated as forecasting or selection
  rules. Reuse of historical folds and every 2024-driven choice must be disclosed;
  reserve unexamined labels for final prospective assessment.

No additional training was launched and no production model/loss was changed
during this synthesis.

### Overnight shared-state/locus-correction result [ITERATE; retain incumbent]

Job **6214071** finished all three seeds and sixteen fixed checkpoints per seed
at **03:00:57 EST on 2026-12-22** (5h05m47s), from unchanged source **755b19b**.
Applied the registered equal-weight checkpoint average and global candidate
weights {0, 0.1, 0.25, 0.5}. This is a representation experiment separate from
the diagnostic control suite.

| fixed rank ensemble | all rows | new hybrids | known hybrids |
|---|---:|---:|---:|
| matched control, seeds 1-3 | 0.40149 | 0.31506 | 0.62389 |
| shared-state/locus correction, seeds 1-3 | 0.38855 | 0.29656 | 0.62933 |
| existing five-plus-five control/Wide & Deep incumbent | 0.42098 | 0.34470 | 0.62369 |
| incumbent plus correction at weight 0.1 | 0.42170 | 0.34499 | 0.62603 |

The candidate's all-row standalone difference is **-0.01294 +/- 0.01321**
bootstrap SD, 95% interval **[-0.03800, +0.01397]**. Across its three seed
checkpoint averages, all-row PCC SD is **0.01573** (new **0.01610**, known
**0.01095**). The weight-0.1 global addition gives **+0.00072 +/- 0.00087**,
interval **[-0.00071, +0.00268]**, relative to the incumbent. All-row scores at
weights 0.25/0.5 are 0.42115/0.41568. Thus no registered global addition meets
the KEEP gate (+0.003 and a positive interval); positive point increments at
0.1/0.25 also mean the literal CUT condition is unmet. **ITERATE** is the
registered disposition, with no automatic follow-up launch. Retain **0.42098**
as the incumbent; the observed 0.42170 is an unadopted development comparison.

The separately specified exploratory weight-0.25 family-preserving variant,
matching residual SD within each full environment/tester group, scores
**0.42098 all / 0.34510 new / 0.62507 known**. Its all-row increment is
**-0.000007 +/- 0.001720**, interval **[-0.003035, +0.003701]**; it supplies
no clear gain. Family means/scales use predictions only and are recomputed for
every resampled ensemble. This variant does not alter the global decision rule.

As a separate descriptive calibration check, epoch-400 raw-yield env-MSE is
**10.94210 +/- 0.49393 seed SD** for the correction versus
**12.92691 +/- 1.09886** for matched control. This single fixed epoch's scale
behavior does not establish calibration of the registered rank ensemble or a
joint ranking/calibration improvement.

These uncertainty estimates use 10,000 bootstrap draws, seed 0, shared
environment draws and independently resampled seeds within each recipe, with
ensemble normalizations/PCC recomputed. Balanced-seed scores reconstruct the
existing incumbent and agree with the shared scorer and existing checkpoint
averager within 1e-10. All 48 candidate prediction files pass finite-value,
canonical-row alignment and label-agreement checks. The checkpoint averager's
original intervals condition on the fixed trained ensemble; use the additional
`ensemble_env_seed_*` files for the seed-inclusive read above. Intervals remain
conditional on retrospective 2024 recipe/weight search. Rank ensembles have no
yield-scale MSE and this run has no measured forward-year transfer.

Outputs: `data/results/checkpoint_selection_2024/next_model_20261222/snpres/`,
including the original fixed-ensemble scores, seed-inclusive scores/differences,
per-environment metrics, prediction-validation receipt and bootstrap manifest.

## 2026-12-22 - Crossover transfer investigation and alternative objectives [ITERATE]

**User evidence and preference.** The user reports that previous joint PCC/MSE
training performed worse, and emphasizes that replacing PCC with MSE does not
ensure the desired ranking behavior. Treat this as an existing negative result;
its exact weights/protocol were not recovered in this review. Do not present
another generic PCC+MSE blend as a new solution. Keep macro environment Pearson
as the deciding metric while investigating alternative training objectives.

**New investigation: existing checkpoints, no new training.** Reloaded all six
planted-interaction checkpoints from job 6214293 on CPU, verified predictions
against their saved files within 3e-6, and swept 801 synthetic environment
feature values from -1 to +1 for the same 36 genotype feature vectors. Separately
regressed predictions against the causal first-marker dosage for known/new
genotypes at each environment. These are controlled synthetic probes; do not
interpret unsupported environment substitutions on field data as accuracy tests.

The true target is `y = (0.2 + 1.5*e)*g + 0.1*e`, with genetic-effect crossover
at **e = -0.13333**. The closest training environments on either side are
**-0.27273 and +0.09091**. Held-out E05 is **-0.09091**, where the true genetic
effect is weakly positive. Measured zero crossings of the learned genetic-effect
slope for new genotypes (linear interpolation on the dense grid):

| objective | seed 1 | seed 2 | seed 3 |
|---|---:|---:|---:|
| MSE | -0.12791 | -0.13209 | -0.13071 |
| env-PCC | -0.13043 | -0.02238 | +0.05020 |

Every model has one measured slope crossing in the training bracket. Known
genotypes have nearly the same crossings as new genotypes, so the failed
ranking at E05 appears on both genotype groups. This localizes this failure to
environmental crossover placement; novel genotype identity alone does not
explain it. These per-seed checkpoint properties are descriptive, not confidence
intervals for future environments. The original three-seed held-out PCC and its
environment x seed uncertainty remain the performance evidence above.

**The training criterion leaves the crossover location ambiguous in this toy.**
Evaluated the analytical family `f_c(g,e) = 1.5*(e-c)*g + 0.1*e`, varying only
the crossover `c`, on the original training rows. Every `c` strictly inside the
training bracket gives **training PCC = 1 and zero strict pair-order errors**
in each training environment. Yet `c=-0.05` or `c=0` gives new-both macro PCC
**0.5**, whereas the true crossover gives **1**. These are exact properties of
this noise-free target/family, not results of newly trained alternative models.
Finite-precision/epsilon terms in the implementation slightly perturb ideal
correlation invariance without providing meaningful observed gap supervision.

Consequently a different optimizer or a purely ordinal loss cannot make these
training order labels uniquely identify the correct crossover. Hard pairwise
logistic/margin losses can change the inductive bias and gradients, but their
underlying order information still admits the same incorrect boundaries. The
analytical result supports the earlier magnitude-identification hypothesis in
this synthetic setting; it does not identify a cause of the production maize
failure or establish that any proposed loss improves field transfer.

**Objective candidates, in priority order for a bounded follow-up:**

1. **Soft-target pairwise or ListNet-style listwise cross-entropy.** Within each
   training environment, turn the observed yield gaps/scores into soft targets
   using one fixed temperature and a training-only global yield scale. Fit the
   corresponding distribution of predicted score differences. This preserves
   order and the strength of differences while removing sensitivity to an
   additive environment mean. Near-equal yields produce weak preferences.
   Explicitly retain gap information: labels made only from ordinal ranks do
   not address the demonstrated ambiguity. Such soft preferences are supervision
   targets, not calibrated biological preference probabilities without a noise
   model. A ListNet-style KL objective on the analytical family is minimized
   at the true crossover, unlike ideal per-environment PCC; this is an objective
   geometry check, not trained performance evidence.
2. **Within-environment pair-difference Huber.** Compare predicted and observed
   hybrid yield differences, macro-averaging environments. It supervises genetic
   contrasts without asking the rank trunk to fit each site's mean yield, and
   retains relative effect sizes across environments. Its analytical loss also
   identifies the true crossover. The squared all-pairs version is proportional
   to environment-centered MSE, so do not claim it is fundamentally unrelated
   to regression; Huber changes sensitivity to large/noisy gaps. Its benefit
   over the user's previous mixed loss is untested.
3. **Hard-label pairwise logistic (RankNet) as a ranking baseline.** It directly
   penalizes misordered pairs and supplies a useful comparison of optimization
   behavior. It does not supply the missing observed gap magnitudes and is not
   a guaranteed solution to the crossover ambiguity. Pairwise ordering and
   Pearson are different targets; success on one does not establish the other.

Average loss within environments and then across environments, rather than
letting environments with more pairs dominate. Fix temperature/Huber delta,
training-only normalization, pair/replicate treatment, seeds, budget and final
evaluation rule before a trained comparison. Preserve the additive, planted
interaction and independently shuffled controls and report both PCC and direct
interaction behavior. Check the learned crossover/effect curve as a mechanism
diagnostic. A result on the original now-examined toy is development evidence;
new target functions/crossover locations need their own predeclared controls
before claiming broad robustness.

Spearman and hinge ranking are already available in `utils/loss.py`; their
availability is not evidence that they were evaluated successfully. Rank-only
objectives retain the order-information limitation. Standardizing both targets
and predictions separately within each environment before squared error gives
`2*(1-PCC)` (population variance convention), so that transformation does not
resolve the ambiguity either. Environment-wise CCC is already implemented and
used by the production calibration path; it is not an unexplored loss family
and again combines mean/scale agreement with correlation. Avoid a broad loss
sweep or treating a new objective name as a transfer guarantee.

Primary sources motivating the candidates, without maize-performance claims:
[RankNet, Burges et al. 2005](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf)
uses pairwise probabilistic cross-entropy, including soft target probabilities;
[ListNet, Cao et al. 2007](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-2007-40.pdf)
maps score lists to distributions and fits their cross-entropy. Temperature and
continuous yield-based target choices here are proposed adaptations.

Artifacts: `data/results/controlled_learning_6214293/transfer_review_20261222/`
contains `crossover_locations.csv`, dense-grid summaries,
`analytical_crossover_objective_landscape.csv`, `transfer_failure.png` and a
source/checkpoint provenance manifest. This review changed documentation only;
no production objective or model implementation was modified and no alternative
objective training campaign was launched.

## 2026-12-22 - Alternative-objective controlled comparison [ITERATE: registered before training]

The user authorized implementing and testing every proposed alternative. Work
is on branch `alternative-objectives`, preserving the earlier diagnostic memory
changes. Add four isolated objectives through the existing loss builder:
`envpairsoft`, `envlistnet`, `envpairhuber`, and hard-label control `envpairhard`.
The existing MSE and env-PCC objectives remain the comparison baselines.

**Protocol fixed before the first full fit.** Reuse data seed **20261221**, the
original 432 feature-grid rows and five evaluation roles, actual small
FullTransformer/MoE/shared-feature-affine model, training seeds **1, 2, 3**,
**400 optimizer steps**, AdamW LR **0.003**, zero weight decay, clip norm 1,
and final-step evaluation. No dropout, calibration or auxiliary terms. Refit
only the original training-partition target mean/std for each case and use that
same scale for every objective. **Temperature=1, Huber delta=1** in those
training-standardized target units, fixed without a weight/temperature search.
There are **54 fits**: three cases (additive, planted interaction, independently
shuffled within role) x six isolated objectives x three training seeds.

Each comparison objective uses all unordered within-environment pairs equally,
then averages valid environments equally; ListNet instead uses the environment's
entire score vector. Ties have probability 0.5 for both pairwise probability
losses. Soft targets are sigmoid(observed gap / temperature); predicted logits
use the same temperature. ListNet uses softmax targets and log-softmax predictions.
Huber compares predicted and observed gaps. No held-out or per-environment target
variance is used to fit a scale. The synthetic data has exactly one row per
genotype/environment pair. Production replicate handling is not claimed tested
by this suite.

**Reads/criteria unchanged.** Positive MSE cases require new-both MSE skill >=0.90.
Every other positive case requires new-both macro env-PCC >=0.90. The interaction
case additionally requires observed-rectangle contrast PCC >=0.80. Shuffled cases
trigger investigation only if their new-both PCC interval lower bound exceeds
0.25. Report all final scores, failures and 1,000 environment x seed bootstrap
SDs/intervals. Compare paired differences using the same fixed environments and
matched seed IDs descriptively. Neither a failed criterion nor a particular
seed may change the budget, checkpoint, threshold or temperature. Rank objectives
have no yield-scale MSE/contrast error claim.

Fixed-grid genetic-effect curves and crossover locations are mechanism
diagnostics, never selectors. Reusing the already-examined toy makes this a
development comparison; a passing result alone does not establish robustness
to new target functions or future field environments. KEEP an objective for
further study only if both positive cases pass and its shuffled control has no
investigation flag; otherwise ITERATE/PARK according to the recorded failure.
This disposition concerns the synthetic control, not adoption in production.

**Verification plan.** ROCm-loaded baseline: **63 passes, two pre-existing
dataset failures**, in `logs/alternative_objectives_tests_before.log`. Add
behavior tests for gap/scale identification, environment-mean invariance, equal
environment weighting, row permutation, ties, singleton fallback, extreme-logit
gradients, invalid settings, Huber's centered-MSE identity and control output
semantics. Run the full suite afterward. Use existing `debug.slurm` for a
two-step/one-seed GPU integration smoke of the four new objectives, then the
unchanged full 54-fit protocol. Smoke learning criteria are not performance
evidence. Do not launch a full maize training campaign from these toy results.

**Implementation and functional verification.** All four objectives are exposed
by `utils/loss.py:build_loss`, the normal training CLI and controlled-learning
path. Temperature/delta are recorded in training/checkpoint configuration.
The controlled runner also saves training objective values, per-environment
scores and fixed-grid causal-effect curves/crossovers. No production recipe
default was changed. ROCm-loaded unit suite: **72 passes and the same two
pre-existing failures**, `logs/alternative_objectives_tests_after_verified.log`.
The first post-change run caught a broadcast shape mismatch in newly added MSE
objective-value logging; fixed before GPU submission and covered by a numeric
prediction/metric agreement assertion. The optimizer's training MSE was not
affected. The verified run has only the existing scalar-conversion warning.

GPU smoke **6217149 COMPLETED, exit 0:0, in 49s**: all twelve fits (four new
objectives x three cases x one seed), exactly two steps each. All checkpoints
reload on CPU; maximum GPU/CPU prediction difference **7.45e-8**. Independent
NumPy recomputation of the four losses on saved training predictions agrees
with GPU logs within **2.39e-7**. Verified fixed features/roles, training-only
normalization, loss settings, omitted rank-only error claims, saved crossover
curves and unchanged submitted source hashes. Receipt:
`logs/alternative_objectives_smoke_6217149_validation.json`.

Full registered job **6217166**, `objective-controls`, submitted through existing
`debug.slurm`, one node/one GPU task, 15-minute allocation, with all six
objectives, seeds 1-3, 400 steps and temperature/delta 1. Submission receipt
and source hashes: `logs/alternative_objectives_submission_6217166.json`.
Output: `data/results/controlled_learning_6217166/`. Criteria, seeds and budget
are unchanged from the registration above.

### Full comparison outcome, 2026-12-22 [KEEP three alternatives for further study]

Job **6217166 COMPLETED, exit 0:0, in 6m13s**. All **54 fits** finished exactly
400 steps, with the registered data, training seeds, optimizer and temperature/
delta settings. No thresholds, budgets or checkpoint choices changed after
seeing results. Scores below are new-genotype/new-environment macro env-PCC,
mean +/- environment x training-seed bootstrap SD (three seeds, 1,000 draws,
four held-out environments):

| objective | additive | planted interaction | independently shuffled | disposition on this control |
|---|---:|---:|---:|---|
| MSE baseline | 0.99990 +/- 0.00005 | 0.99816 +/- 0.00145 | +0.04796 +/- 0.18173 | KEEP attainability reference |
| env-PCC baseline | 0.99980 +/- 0.00007 | 0.66814 +/- 0.33756 | -0.02224 +/- 0.11150 | PARK as a solution to this failure; retain baseline |
| soft-target pairwise CE (`envpairsoft`) | 0.99980 +/- 0.00015 | 0.99114 +/- 0.00941 | -0.11216 +/- 0.12197 | KEEP for further study |
| ListNet-style CE (`envlistnet`) | 0.99985 +/- 0.00010 | 0.99886 +/- 0.00062 | -0.10734 +/- 0.13101 | KEEP for further study |
| pair-difference Huber (`envpairhuber`) | 0.99991 +/- 0.00006 | 0.99306 +/- 0.00743 | -0.13072 +/- 0.12625 | KEEP for further study |
| hard-label pairwise CE (`envpairhard`) | 0.99993 +/- 0.00005 | 0.66670 +/- 0.30179 | -0.13090 +/- 0.13200 | PARK as a solution to this failure |

All six additive controls pass. MSE and the three magnitude-sensitive
alternatives pass both positive controls; env-PCC and hard-label pairwise fail
the predeclared interaction new-both PCC criterion. No shuffled control triggers
the predeclared investigation threshold, and all shuffled PCC intervals include
zero. This is compatible with the null; it is not proof against every leakage
mechanism. The original MSE baseline is reproduced exactly on this score; the
env-PCC baseline reproduces its transfer failure with small numerical trajectory
variation. As in the original suite, MSE is a global row-mean baseline. The new
comparison losses and env-PCC macro-average environments; the generic
`comparison_policy` metadata describes the new comparison objectives.

On the interaction target, direct contrast PCC is **0.99926 +/- 0.00041** for
soft pairwise, **0.99789 +/- 0.00307** for ListNet, and
**0.99928 +/- 0.00073** for pair Huber; all exceed the registered 0.80 gate.
However, env-PCC and hard pairwise also have contrast PCC point estimates
0.88433 +/- 0.43530 and 0.92293 +/- 0.24599 despite poor ordinary held-out PCC.
Keep both criteria: difference-of-differences removes the genotype main effect,
which is needed to locate a ranking crossover. Direct interaction correlation
alone cannot certify correct within-environment rankings.

**Mechanism read.** E05's new-genotype PCC is positive for every seed of all
three alternatives (soft pairwise 0.92677/0.96853/0.99912; ListNet
0.99506/0.99805/0.99853; pair Huber 0.98706/0.93951/0.99276). Env-PCC seeds
2/3 are -0.98288/-0.99874; hard pairwise seeds 2/3 are -0.21054/-0.95481.
ListNet has the highest point PCC among the alternatives; this is not an
established ranking of their generalization ability. Paired differences versus
MSE all have intervals containing zero, and the few-environment paired intervals
versus env-PCC also include zero. Do not replace these intervals with claims of
statistical superiority based solely on the large mean difference.

**Passing the held-out rows does not recover the whole unseen response curve.**
The true crossover is -0.13333. Pair Huber's new-genotype crossings are
**-0.13038/-0.13386/-0.12913**, closest as a group to the true value. ListNet's
are **-0.16020/-0.13952/-0.17695**, although its held-out PCC is highest.
Soft pairwise seeds 2/3 cross at -0.13514/-0.13807; seed 1 has **three** measured
crossings (-0.14800, -0.12846, -0.11441), reflecting a local discontinuity in
the learned effect curve. The failure is improved on the observed test design,
not eliminated for arbitrary unobserved environments. Preserve these curves
and multiple crossings in the report rather than selecting one preferred root.

**Independent verification and numerical limits.** All 54 checkpoints contain
finite state, correct step counts and loss settings. Canonical features, roles,
training-only normalization and all 17 learning observations per fit are intact.
Every saved per-environment PCC reconstructs from predictions within 1e-10;
all eighteen outcome statuses were independently reproduced. New-objective
losses recomputed in NumPy match GPU logs within **2.80e-7**. All rank-objective
MSE and contrast-error fields remain blank. Submitted source hashes are unchanged.

All models reload on CPU. **50/54** satisfy the initial absolute prediction
tolerance of 2e-5. Four hard-pairwise fits exceed it (maximum about **2.00e-4**);
these remain explicit numerical flags, not silently widened passing tolerances.
Rescoring the hard-pairwise CPU predictions preserves its PASS/FAIL/null
dispositions; interaction PCC is 0.666706 versus GPU 0.666703. Separately, the
existing env-PCC baseline's FP32 sufficient-statistic loss differs from the
float64 PCC calculation on shuffled fits by up to **2.93e-4**. This baseline
precision/stabilization read is recorded separately from new-loss verification;
its implementation was not changed. Performance tables use the original GPU
predictions and the shared scorer, not CPU reload substitutions.

**Guidance.** KEEP `envpairsoft`, `envlistnet` and `envpairhuber` as implemented
candidates for subsequent controlled study. Hard-label ranking alone did not
resolve this crossover failure. Retain ListNet's distributional objective and
pair Huber's effect-curve fidelity as distinct promising reads; do not select a
production loss from this single already-examined noise-free target. A broader
test should predeclare new crossover locations/functions and phenotype noise
before examining their outcomes. No full maize objective campaign was launched,
no 2024/field labels were read for these controls, and no production loss default
was changed.

Full results: `data/results/controlled_learning_6217166/`, including
`comparison_summary.csv`, `per_seed_scores.csv`, `paired_objective_differences.csv`,
`dispositions.csv`, `objective_comparison.png`, `effect_curve_comparison.png`,
all raw predictions/checkpoints and numerical-check receipts. The paired
diagnostic uses 1,000 draws, seed 0, shared environments and matched training
seed IDs. Full validation: `logs/alternative_objectives_6217166_validation.json`;
run/analysis limits: `comparison_manifest.json`. Unit result remains **72 passes,
the same two pre-existing dataset failures**; no further loss/model/data code
was changed after that verified test run.

## 2026-12-22 - Full 2024 objective comparison [ITERATE: registered before submission]

**Authorization.** The user now explicitly requested testing the promising
objectives on the 2024 development benchmark. This authorizes the maize campaign
below; the earlier statement that no field campaign had been launched describes
the preceding synthetic-only work. Test `envpairsoft`, `envlistnet` and
`envpairhuber`; the hard-label control failed the synthetic transfer test and is
not promoted in this campaign.

**Fixed design.** Three training seeds **1-3 per objective**, nine full fits.
Use the original shared SNP tokenizer, standard FullTransformer/MoE trunk,
2014-2023 full training data, raw-yield calibration targets, original regularizer/
calibration schedules, GBS **8192**, LR **1e-4**, four nodes/32 GPU ranks,
microbatch **256**, dropout **0.15**, **401 epochs**, and the registered
checkpoints **25-400 every 25 epochs**. Auxiliary traits, parent tokens and the
Wide & Deep path remain disabled. Change only the primary rank objective
relative to control **6156679**, not the SNP representation or regularizers.
The environmental contrastive term, MoE load balancing, positive-scale affine
calibration and its scheduled gradient contribution retain the control settings.
LEO is an in-sample monitor under FULL_DATA=True and does not choose checkpoints.

**Objective units and sampler integration.** Fit one population target SD on
the actual training partition only. Inside each comparison objective divide
both predictions and targets by that same SD; use **temperature=1 and Huber
delta=1** in the resulting units. Do not standardize environments independently.
This carries over the synthetic objective definitions while preserving raw-yield
units for model outputs and calibration. Persist the resolved SD in checkpoints
and W&B configuration. The direct loss builder still defaults to scale 1;
normal training resolves the training-only scale unless explicitly overridden.
Extend the trainer's environment-stratified sampler gate to all environment
objectives: it previously checked only the literal envpcc loss name. All three
candidates must use the same 32-row environment chunks as the control. Training
losses operate on the original plot rows, including replicates, just as the
control does; this is not a simultaneous training-aggregation ablation. The
shared evaluation scorer continues to average observed hybrid/environment pairs.

**Read fixed before training.** Equal-weight average of within-environment
z-scored predictions over all sixteen checkpoints and all three seeds.
Standalone comparisons use control 6156679 seeds 1-3. The current ranking
incumbent is the five-seed control/five-seed Wide & Deep equal blend,
**0.4209847891** macro env-PCC. Also test global candidate weights
**{0, 0.1, 0.25, 0.5}** against that same incumbent. No family-specific weight
or checkpoint search is authorized by this registration. Primary metric:
all-row 2024 macro env-PCC. New/known-hybrid scores and genetic-interaction
diagnostics are explanatory reads.

Use **10,000 environment x independently resampled recipe-seed bootstrap draws,
seed 0**, sharing environment draws and recomputing recipe/incumbent prediction
normalizations after seed resampling. Report seed variation and mean +/-
bootstrap SD plus 95% intervals. **KEEP for ranking study** requires a standalone
or registered ensemble increment over the incumbent of at least **+0.003** with
a positive paired 95% interval. **CUT** if the standalone model loses to matched
control and no positive candidate weight improves the incumbent's point score;
otherwise **ITERATE**. These are conditional development dispositions, not
selection-adjusted evidence across the three objectives/weight grid. Retain the
incumbent unless a registered comparison meets the gate. Report raw epoch-400
env-MSE separately against matched control; a normalized rank ensemble has no
yield-scale calibration claim. A ranking KEEP is not a joint ranking/calibration
adoption decision.

**Execution/verification.** Extend existing `selection_free.slurm` rather than
adding launchers. First exercise each objective through the full-feature DDP
pipeline on one node/eight ranks, three epochs and checkpoints 1/2. These
functional smokes use GBS 2048, short calibration start/ramp/detach schedules
and offline W&B so both ranking and raw-scale calibration paths execute. Their
2024 outputs check finite evaluation only and do not choose temperature,
schedule or production checkpoints. Then launch the three four-node jobs from
one immutable source snapshot. Each full job automatically evaluates every
registered checkpoint and runs the existing checkpoint averaging script with
seed-inclusive incumbent comparisons. Source, scale, sampler, saved-config
restoration, checkpoint coverage and analysis arithmetic must be verified.
Baseline unit suite before integration: **72 passes, the same two pre-existing
dataset failures**, `logs/objectives_2024_tests_before.log`.

The 2024 outcomes will guide development as requested; they remain retrospective.
No untouched generalization claim or historical transfer measurement follows
from this campaign. Do not extend budgets or tune losses/temperatures after a
poor 2024 read; a subsequent change needs its own explicit experiment record.

**Integration checks.** Full unit suite now has **77 passes and the same two
pre-existing dataset failures**, `logs/objectives_2024_tests_after.log`.
New tests verify global-unit equivalence, training-only population-SD resolution,
sampler eligibility for comparison losses, full-environment normalization when
scoring new/known subsets, and missing-prediction rejection. The automatic
analysis was exercised on already-examined job 6214071, using only 128 draws for
functional verification: all/new/known candidate, matched-control, incumbent
and positive-weight point scores reproduce the prior independent analysis
within 1e-10, 96 candidate/control raw prediction files align, and zero-weight
paired point/interval/SD are zero within 1e-12. Receipt:
`logs/objective_analysis_smoke_validation.json`. Production analysis retains
10,000 draws; the functional intervals are not experimental evidence.

The training-only raw-yield population SD independently checks as
**3.1289295679943887 Mg/ha** on **143,050** 2014-2023 rows. The first maize DDP
smoke, soft pairwise **6217343**, completed exit 0:0 in **7m27s**. Both saved
checkpoints reload/evaluate on GPU, all 9,486 physical 2024 rows/labels agree
with the canonical control, and rank/total per-environment PCC differs by at
most **5.68e-8**. The resolved training scale matches within 1e-12, the objective
monitor decreases and calibration-head parameters update. Receipt:
`logs/objectives_2024_smoke_6217343_validation.json`.

The debug QoS permits only one submitted job per user, so smoke jobs run
sequentially. ListNet smoke **6217399** is next; pair Huber follows it. Each full
objective job may start after its own smoke passes, while the other independent
smokes continue. All full runs will use the same immutable source snapshot.

### All maize smokes verified; nine full fits submitted [ITERATE: awaiting 2024 results]

All three one-node/eight-rank maize smokes completed successfully and passed
saved-config, finite-state, checkpoint reload, canonical prediction-row,
training-scale, sampler and raw-calibration checks:

| objective | smoke job | elapsed | maximum rank/total env-PCC difference |
|---|---:|---:|---:|
| soft pairwise | 6217343 | 7m27s | 5.68e-8 |
| ListNet | 6217399 | 7m53s | 3.99e-8 |
| pair Huber | 6217439 | 7m19s | 1.84e-8 |

All use the independently checked training-only SD **3.1289295679943896** and
show calibration-head updates. Individual receipts are
`logs/objectives_2024_smoke_<job>_validation.json`.

**Use fixed panels to check optimization.** The immutable 24,345-row training
panel covers all 238 training environments. Its primary rank-objective values
at epochs 0 -> 2 decrease for every candidate: soft pairwise
**0.692961 -> 0.691239**, ListNet **4.589481 -> 4.585266**, pair Huber
**0.345956 -> 0.339550**. Pair Huber's ordinary changing-sample epoch monitor
instead reads 0.34931 -> 0.35313. Preserve that apparent increase in the record;
do not interpret it as failure to optimize or extend the smoke budget to force
it down. Validation uses the same identifier-frozen training panel for all
three objectives, not metric selection from 2024. Full row/label identity across
epochs is checked in `logs/objectives_2024_fixed_panel_loss_verification.csv`.
No smoke budget, loss temperature or production checkpoint rule was changed.

**Source isolation.** Implementation commit **a9b29c9**, on
`alternative-objectives`, is checked out detached in
`/lustre/orion/syb111/proj-shared/Personal/krusepi/runtime/gxe-objectives-20261222-a9b29c9`.
All full jobs run from that clean source snapshot, with shared canonical data,
checkpoint, log and W&B directories. Module resolution for loss, dataset and
model points inside the snapshot; no inherited PYTHONPATH redirects imports.
Subsequent source edits in the development checkout cannot change these jobs.
This is a runtime source copy, not a separate development worktree.

| objective | full job | seeds | registered output directory suffix |
|---|---:|---|---|
| soft pairwise | **6217422** | 1, 2, 3 | `envpairsoft_j6217422` |
| ListNet | **6217448** | 1, 2, 3 | `envlistnet_j6217448` |
| pair Huber | **6217504** | 1, 2, 3 | `envpairhuber_j6217504` |

Each full allocation is four nodes/32 ranks, normal QoS in **extended**, with
an **8-hour walltime reservation**. This retains margin over the preceding
approximately five-hour three-seed campaign; optimizer/epoch budgets remain
exactly as registered. Site submission policy limits standard **batch** jobs
to **120 minutes**, despite the larger native partition MaxTime displayed by
`sinfo`; full three-seed jobs therefore belong in extended. Do not move long
jobs into batch using `scontrol` to bypass the site submission validator.
The debug QoS also permits only one submitted job per user. These are scheduling
constraints, not reasons to shorten or select training runs based on 2024.

All three full jobs were **PENDING (Priority)** at final submission review.
Slurm estimated soft pairwise at **2026-12-23 23:48 EST** and ListNet/pair Huber
at **2026-12-24 02:18 EST**; these are scheduler estimates and can move with
backfill. The full 2024 objective results do not yet exist. The three-epoch smoke
scores are functional evidence and must not be presented as campaign outcomes.

**Automatic results and next read.** Once allocated, each job trains/evaluates
all three seeds and sixteen registered checkpoints, then runs the seed-inclusive
checkpoint/ensemble analysis automatically. Results will be under
`data/results/checkpoint_selection_2024/objectives_20261222/<suffix>/` from the
table above. Read `ensemble_env_seed_scores.csv` and
`ensemble_env_seed_paired.csv` for the primary all/new/known ranking comparison,
`raw_epoch400_scores.csv` for the separate raw-yield calibration check, and
`ensemble_bootstrap_manifest.json` for the registered disposition and limits.
The original `scores.csv` conditions on the fixed trained ensemble and should
not replace the seed-inclusive uncertainty. No rank-normalized ensemble gets
a yield-scale MSE claim. Submission/settings/source receipts:
`logs/objectives_2024_campaign.json` and `logs/objectives_2024_smoke_submissions.json`.

### 2026-12-22 | Soft pairwise on 2024 [ITERATE, retain incumbent]

At 21:02 EST only **6217422** had finished all three seeds and the registered
analysis (exit 0:0, 5h00m29s). **6217448** (ListNet) was evaluating seed 2 and
**6217504** (pair Huber) was queued. Defer both dispositions until their full
results exist. These jobs run from the frozen a9b29c9 snapshot.

**Decision.** Keep the equal control/Wide & Deep ensemble as the ranking
reference. Its 0.42098 leaves 0.02902 to the requested 0.45 milestone and
0.03702 to the repo's 0.458 threshold. These are retrospective 2024 results.
All 96 candidate and matched-control files passed alignment and finiteness
checks on 9,486 rows in 22 environments. The table uses fixed checkpoints
25–400 every 25 epochs and reports macro env-PCC ± bootstrap SD. The 10,000
draws resample environments and recipe seeds as registered. Intervals are
conditional on the choices examined on 2024.

| Rank ensemble | All | New | Known | New, centered by tester |
|---|---:|---:|---:|---:|
| Matched control 6156679, seeds 1–3 | 0.40148 ± 0.01721 | 0.31506 ± 0.01911 | 0.62389 ± 0.03271 | 0.28306 ± 0.01794 |
| Soft pairwise 6217422, seeds 1–3 | 0.40513 ± 0.02072 | 0.32930 ± 0.02405 | 0.62588 ± 0.03243 | 0.30045 ± 0.02530 |
| Incumbent 6156679 + 6193075, five seeds each | 0.42098 ± 0.01896 | 0.34470 ± 0.01998 | 0.62369 ± 0.03331 | 0.32186 ± 0.02036 |
| 75% incumbent + 25% soft pairwise | 0.42243 ± 0.01864 | 0.34683 ± 0.01975 | 0.62798 ± 0.03259 | 0.32218 ± 0.02003 |

Soft pairwise beats matched control by +0.00364 ± 0.01484, paired 95%
interval [−0.02869, +0.02903]. Its three individual checkpoint averages
score 0.37887, 0.41219 and 0.37109 (seed SD 0.02183). New-hybrid gain over
matched control is +0.01424 ± 0.01937 [−0.02607, +0.04784]. The fixed-ensemble
interval in `paired.csv` excludes zero here, but allowing for training seeds
changes that conclusion. Candidate weights 0.1, 0.25 and 0.5 give 0.42198,
0.42243 and 0.42025. The largest increment over the incumbent is +0.00144
± 0.00282 [−0.00426, +0.00652], positive in 13/22 environments. It misses
both KEEP criteria. Within-tester new-hybrid PCC at that weight changes by
only +0.00032 ± 0.00389 [−0.00720, +0.00760].

**Calibration and interaction checks.** At raw epoch 400, mean macro env-MSE
across seeds is 10.70334 for soft pairwise vs 12.92691 for matched control
(seed SDs 1.08861 and 1.09886). The paired difference is −2.22357 ± 1.16856
[−4.84689, −0.20551] using shared environments and independent recipe seeds.
The normalized rank blend has no yield-scale MSE. On 4,224 observed new-hybrid
rectangles at epoch 400, soft pairwise contrast PCC is 0.00542 ± 0.06770
[−0.13614, +0.13380] and crossover balanced accuracy is 0.49889 ± 0.01332.
The endpoint/seed bootstrap is approximate. These noisy field contrasts give
little evidence that the synthetic crossover improvement transferred.

**What to test next.** New hybrids account for 8,314 rows (87.6%). PHP02
accounts for 4,598 and LH287 for 3,716. LH287 never appears as a tester in
training. Keep the between-family ranking signal while improving the order
of new lines inside families. Grouping by tester *and* novelty in each
environment decomposes the incumbent's PCC into 0.20566 ± 0.01296 between
groups, 0.20505 ± 0.01408 within new groups and 0.01028 ± 0.00207 within
known groups. Each term uses the full environment's PCC denominator.
For a uniform increase in new-hybrid family-centered PCC, the multiplier is
the product of the two new-group residual norms divided by that denominator,
averaging 0.63394 ± 0.01364. Holding norms, group means and known rankings
fixed, closing 0.02902 requires about **+0.0458** centered PCC (0.322 to
0.368). This sensitivity calculation describes one path to 0.45.

**Superseded proposal.** The history review below parks the proposed
auxiliary rank loss. It would have centered predictions and targets within
each training (environment, tester) group with four or more distinct hybrids
and added pooled residual PCC per environment to the primary rank objective.
Replaying the existing sampler at epochs
0/200/400 for seeds 1–3 gives eligible groups for 79.0% of plot draws and
99.4% of local environment batches. This
proposal used 2024 outcomes. No training change or additional run was made.

**Local outputs and verification.** Under
`data/results/checkpoint_selection_2024/objectives_20261222/`, the original
`envpairsoft_j6217422/` is unchanged. The reanalysis in
`review_j6217422/ensemble/` adds `new_within_tester` after the three registered
subsets. Normalization still uses the full environment, and only all-row
scores determine disposition. All original score, difference and per-env
rows reproduced exactly. Four centered scores agreed with the separate
diagnostic scorer within 1.2e-16. See `review_j6217422/verification.json`,
`epoch400/interaction_scores.csv`, `incumbent_sensitivity_and_raw_mse.csv`,
`training_trajectory.csv` and `training_tester_support.csv` under that review.

**W&B [KEEP].** Five training runs had 476 diagnostic keys each, including
352 interaction fields. Replay of all 85 saved panel epochs yields 12 keys
per full-data run and matches the retained final W&B values. A separate
offline W&B run verified the epoch axis and final summary. New-hybrid PCC
adds one key on validation panels containing new hybrids. Full local files
remain available. Existing and queued jobs retain their snapshot's logging.
See `logs/gxe_review_wandb_{replay,offline}.log`. The suite before and after
had 77 passes and the same two failures in the decomposition loader and
proxy-split scaler fixture, recorded in
`logs/gxe_diagnostics_review_{before,after}_rocm.log`.

### 2026-12-22 | Prior attempts and new directions for 0.45

**PARK the family-centered auxiliary as the next experiment.** The exact
pooled residual formula was absent from the history I checked, but its
mechanism overlaps with three previous tests. Job 4969466 added a softmax
over tester-group losses (PHP02, LH287, other) to the weather model. The
W10004 BLUE experiment centered a correction by environment and tester on
top of a frozen predictor (5053219, evaluation 5053966). The later
family-preserving SNP blend also tested this division of labor. The recovered
three-seed result is **0.42379 ± 0.01883**, paired gain **+0.00280 ± 0.00123**
[+0.00050, +0.00527] over the incumbent. It was exploratory and below the
+0.003 margin. See `next_model_20261221/snpaff_3seed_latest/{manifest.json,paired.csv,scores.csv}`
under `data/results/checkpoint_selection_2024/`.

**History checked.** The 424 commits reachable from local and remote-tracking
refs through aa89638, the two checkouts' logs and the shared results tree
include more attempts than the current training flags suggest. Older screens
span different input versions, stopping rules and seed counts. Their presence
establishes prior work, and their scores cannot all be compared directly.

| Area | Already attempted or screened | Where to check |
|---|---|---|
| Genetics and families | Parent/dominance tokens, tester conditioning, GCA/SCA, parental reconstruction, GRMs, physical and locus tokenizers, Wide & Deep | 313febb decision log, `parental_decomposition/`, `w10004_parent_gate_campaigns/`, December results above |
| Environment and interaction | Reaction norms, SINN decomposition, weather sidecars, site tokens, soil, factorized G×E, environment residuals, FiLM and MoE rank adapters, marker crosses, environment-set ranking | 313febb, `rank_adapter/`, `env_residual/`, `soilgrids_rootzone/`, `neural_rank/`, jobs 5117602/3 |
| Architecture and supervision | Marker patches, dual cross-attention, Mamba, Perceiver, attentive pooling, multitrait pretraining, secondary losses, local/global PCC, MSE, contrastive and subgroup losses, soft pairwise | `architecture_rank/`, `perceiver_eval/`, 5154886, 6208638, 6217422 |
| Data and evaluation | Replicate means, balanced validation, spatial BLUE, external traits and founders, ridge/heterozygosity, kernels, LightGBM, PARaBra, LEO/LYGO/cohort and forward validation, reweighting and fixed checkpoint blends | `dataset_ablations/`, `public_feature_neural/`, `kernel_baselines/`, `cv00_cohort_experiments.md`, cv00-cohort decision log |

Tester conditioning 4962905 timed out before 2024 scoring. Dense-marker
pilot files document feasibility work. TabM and masked-marker pretraining
appear in proposals, with no completed field comparison found here. Hard
pairwise was screened synthetically. ListNet 6217448 and pair Huber 6217504
already belong to the current field campaign.

**First choice for a distinct experiment.** Train on observed changes in yield
gaps. For two hybrids A/B grown in two environments E/F, match the predicted
and observed values of `(A−B in E) − (A−B in F)`. This removes additive
hybrid and environment effects. The February consistency code (5eb3edd)
favored similar predictions in similar environments. The December pairwise
losses compare hybrids inside a single environment. Commit 363eb5f introduced
the four-observation contrast for diagnostics. I found no training run using
the measured contrast as the supervision target.

**Training-only feasibility check [KEEP as a diagnostic].** On 2014–2023
data I split replicated plots in each hybrid/environment cell into disjoint
halves by shuffling with seeds 1, 2, 3 and assigning alternate rows. Restrict
each same-season environment pair to hybrids in their first recorded year
with at least two plots per cell and require at least 12 such shared hybrids.
This leaves 3,218 hybrids in 1,037 environment pairs across 145 environments.
Correlation between halves is **0.469 ± 0.034** for mean gaps and
**0.248 ± 0.032** [0.186, 0.309] for gap changes. Limiting comparisons to
same-tester hybrids gives **0.179 ± 0.034** [0.113, 0.245] for changes across
1,000 eligible environment pairs. I averaged sign-symmetric second moments
over hybrid pairs, splits and then environment pairs, with equal weight per
environment pair. SD and intervals use 10,000 environment endpoint bootstrap
draws (seed 0), conditional on these hybrids and partitions. Split seeds are
plot assignments. There were no fitted models. Shared field effects can
contribute to agreement, and transfer to new hybrids remains untested.

Existing local batches contain even one such first-year rectangle in only
38.4% of batches **before** requiring replication (seeds 1–3, epochs 0/200/400,
32 ranks). A sampler comparison should come first. Match two environments
on observed hybrids with fixed optimizer budget and ordinary env-PCC, then
compare the same batches with the additional contrast term on the rank
output. Keep calibration fixed. Evaluate macro env-PCC, new-hybrid contrast
skill and raw env-MSE separately. Receipts are in
`logs/gxe_history_replicate_firstyear.log` and `logs/gxe_history_batch_rectangles.csv`.

**Independent second option.** A neural predictor could read earlier trial
records at inference. Learn to weight historical hybrids' environment-centered
yields from marker and environment similarities. Prior genotype kNN probes,
kernel regressions and the unlabeled candidate-set ranker are relevant
comparators. Hold out the query season and all query hybrids from the
historical context during training and evaluation. Use shuffled historical
yields as a negative control. Neither proposal has been launched.

### 2026-12-23 | ListNet and pair Huber on 2024 [CUT both for ranking]

Both remaining jobs of the registered campaign finished from the frozen a9b29c9
snapshot: **6217448** (ListNet, exit 0:0, 4h56m08s, ended 22:48:56 on 12-22) and
**6217504** (pair Huber, exit 0:0, 4h54m08s, ended 03:43:36 on 12-23). Each ran
all three seeds and all sixteen registered checkpoints, and each ran the
automatic seed-inclusive analysis. All 96 candidate and matched-control
prediction files per job passed alignment and finiteness checks on the canonical
9,486 rows in 22 environments. The registered read is the equal-weight average of
within-environment z-scored predictions over checkpoints 25-400 and seeds 1-3,
with 10,000 environment x recipe-seed bootstrap draws, seed 0.

| rank ensemble | all | new | known |
|---|---:|---:|---:|
| matched control 6156679, seeds 1-3 | 0.40148 | 0.31506 | 0.62389 |
| soft pairwise 6217422 | 0.40513 | 0.32930 | 0.62588 |
| **ListNet 6217448** | **0.37640** | **0.32563** | **0.58240** |
| **pair Huber 6217504** | **0.39058** | **0.31267** | **0.61182** |
| incumbent 6156679 + 6193075, five seeds each | 0.42098 | 0.34470 | 0.62369 |

Candidate minus matched control, all rows: ListNet **-0.02508
[-0.04950, +0.00196]**, bootstrap SD 0.01291; pair Huber **-0.01091
[-0.03016, +0.01084]**, SD 0.01002. Neither reaches -0.02 with an interval
excluding zero, so neither establishes harm under the registered rule, but
neither comes near the +0.003 KEEP gate. Per-seed checkpoint averages are
0.36394/0.37837/0.35562 (ListNet) and 0.38702/0.37764/0.37099 (pair Huber).

Registered global candidate weights against the incumbent give, on all rows,
ListNet 0.42168/0.42063/0.41288 and pair Huber 0.42077/0.41927/0.41355 at
0.1/0.25/0.5. The best increment is ListNet at weight 0.1, **+0.00070
[-0.00143, +0.00317]**, SD 0.00116. Both miss the gate. Pair Huber's analysis
printed CUT, because no positive weight improves the incumbent's point score and
its standalone model loses to matched control. ListNet keeps positive point
increments at 0.1 and 0.25, so the literal CUT condition is unmet for it; we CUT
it anyway on the ranking question, for the reason below, and record that as a
judgement rather than the registered arithmetic.

**ListNet's shape is the informative part.** It is the only run in this campaign
that gains on new hybrids (**+0.01058 [-0.01269, +0.03970]**) while losing
clearly on known hybrids (**-0.04149 [-0.07266, -0.01221]**, the only interval in
the campaign that excludes zero). New hybrids are 87.6% of rows, yet the
all-row score still falls, because known hybrids carry 0.62 PCC against the new
hybrids' 0.33. A distributional objective over each environment's whole score
vector appears to spend known-hybrid separation on new-hybrid ranking. That
trade is not the one this benchmark rewards.

At raw epoch 400, macro env-MSE is 12.73934 +/- 0.73780 seed SD for ListNet and
12.33954 +/- 1.18081 for pair Huber, against matched control 12.92691 +/-
1.09886; soft pairwise remains the only objective with a clear scale gain
(10.70334, paired -2.22357 [-4.84689, -0.20551]). The rank-normalized ensembles
have no yield-scale MSE. Outputs:
`data/results/checkpoint_selection_2024/objectives_20261222/{envlistnet_j6217448,envpairhuber_j6217504}/`.

**Campaign disposition.** All three magnitude-sensitive objectives passed the
synthetic planted-interaction transfer control and none of them transfers to
2024. Keep the three losses implemented; do not promote any of them into the
recipe. The incumbent stays **0.42098**. Treat the synthetic crossover suite as
a diagnostic of pure env-PCC, not as a screen that predicts 2024 ranking.

### 2026-12-23 | The ensemble route is exhausted [CUT ensembling as a path to 0.45]

Exploratory 2024 development read, after the user asked for next steps toward
0.45; no training ran and no recipe changed. Rebuilt the checkpoint-and-seed
averaged rank predictions of all eight trained recipes from their saved files and
reproduced every logged standalone all-row score exactly; the reconstructed
incumbent agrees with its registered value to 1.4e-4. Scripts and output:
`data/results/checkpoint_selection_2024/ensemble_ceiling_20261223/`.

| construction | all | new | known |
|---|---:|---:|---:|
| incumbent, control + Wide & Deep | 0.42112 | 0.34250 | 0.62551 |
| equal weight over all eight recipes | 0.41558 | 0.33824 | 0.62843 |
| greedy forward selection with replacement, 12 picks on 2024 | 0.42345 | 0.34664 | 0.63139 |
| greedy re-selected without the scored environment (leave-one-env-out) | **0.42104** | | |
| **NNLS weights fit on the 2024 labels themselves** | **0.42325** | 0.34812 | |

The greedy selection picks wide_deep x4, control x3, softpair x2, snpres x2,
listnet x1 and gains +0.0023 over the incumbent. When the same greedy procedure
re-runs for each environment without that environment in its objective, the
macro score is 0.42104, which is the two-model incumbent. That gain is selection
noise, not an ensemble effect.

The NNLS row is the decisive one. Fitting non-negative weights directly against
the within-environment z-scored 2024 yields is an overfit upper bound on *any*
non-negative weighting of these members, and it reaches only 0.42325. Adding
the non-neural references (ridge, ridge+het, heterozygosity alone, tester mean)
as candidate members leaves that bound unchanged to five decimals and NNLS gives
every one of them exactly zero weight: the neural models already carry that
information. A fixed blend of the incumbent with any of them at weights
0.1/0.25/0.5 only loses (best 0.41943, het-only at 0.1). Equal weighting of all
eight is worse than the incumbent, because the weak members are not independent
enough to pay for their error.

Mean within-environment prediction correlation with the control explains why:
wide_deep 0.785, snpres 0.839, listnet 0.902, softpair 0.959, pairhuber 0.960,
bs2048 0.982, auxtrait 0.984. Every blend in the top eight pairs contains
wide_deep. The only diversity this project has generated came from adding an
additive linear path over the same markers, not from any loss or tokenizer
change.

**Disposition: CUT ensembling of existing recipes as a route to the target.**
Keep the incumbent as the reporting reference. A new candidate is worth training
only if it is expected to be decorrelated from the control for a structural
reason, and its ensemble increment should be reported, but no reweighting or
member-selection search over what is already trained can close the remaining
0.029. These are retrospective 2024 development numbers; the bound is specific
to these members and this metric.

**Context for the target.** Nine one-change treatments now sit between -0.025
and +0.004 of matched control on all rows, with paired interval half-widths near
+/-0.026, so the campaign cannot resolve an effect the size of the gap it is
chasing. `selection_free_protocol.md` records that the competition's official
winner (PARaBra) scored 0.437 and that 385 of 450 W&B runs logged a 2024 score
between 2025-10 and 2026-10. The 0.458 target therefore sits above any published
result on this benchmark, and the incumbent 0.42098 is the running maximum of a
search that has read 2024 hundreds of times, so its expected value on untouched
data is lower. The year-ahead folds say the transformer trails ridge+het on new
hybrids by -0.024 [-0.044, -0.002]. Any further pursuit of 0.45 should be
reported with that framing, and a candidate should have to agree on the forward
folds and 2024 before it is believed.

## 2026-12-23 - Where 0.458 came from, and a blend that reaches it [ITERATE: needs registration]

The user asked whether any untried avenue in the literature could reach 0.45. Two
findings change the framing of the target itself. Both are exploratory 2024
development reads taken after that request; no training ran and no recipe changed.

**1. The 0.458 target is a post-competition two-model ensemble, not a model.**
`shared_memory/human/Manuscript_G2F_Competition.pdf` is the 2024 competition
manuscript (the user is an author; ORNL_CompBio placed 7th at 0.383). Its
leaderboard is PARaBra 0.437, The Cornquerors 0.426, GxE4GoodY 0.414, LisbonBio
0.414, G2Amours 0.405, UFEED 0.403, then 0.383/0.379/0.371/0.370. The organizers
then built every pairwise average of the final leaderboard: over 1,000 ensembles,
of which 27 beat the winner. **The best was the first-place and third-place
models at r = 0.458**, which is where AGENTS.md's threshold comes from. The
decisive detail is why that pair worked: the first and second place models have
*error* correlation **+0.927** and their ensemble does not beat first place alone,
while the first and third have error correlation **-0.363** and their
methodologies are "substantially different." A separate 11th-plus-12th pair gained
nearly 0.05 over its better member at error correlation 0.153.

So the target was never a single-model number. It is what two methodologically
different, error-decorrelated models produced. That is exactly the axis on which
this project's eight recipes are degenerate: their within-environment *error*
correlation with the incumbent is +0.953 (control), +0.952 (Wide & Deep), +0.943
(soft pairwise). Measured against the competition's own diversity statistic, our
whole model pool is one model.

**2. The neural incumbent blended with our ported PARaBra reaches 0.456 on 2024.**
PARaBra was ported in August (`utils/parabra.py`, ledger row 13) and its 2024
predictions are saved at
`data/results/parabra/parabra-python-zsemf-j5319321/parabra_scored_predictions.csv`.
Its error correlation with the incumbent is **+0.806**, the lowest of anything we
have. Equal-weight blend of within-environment z-scored predictions:

| construction | all | new | known |
|---|---:|---:|---:|
| neural incumbent (control + Wide & Deep) | 0.42112 | 0.34250 | 0.62551 |
| PARaBra alone | 0.43850 | 0.37624 | 0.56746 |
| **incumbent 50 / PARaBra 50** | **0.45593** | **0.38061** | 0.62990 |
| incumbent 40 / PARaBra 60 | 0.45669 | 0.38290 | 0.62402 |
| control + Wide & Deep + PARaBra, equal thirds | 0.45044 | 0.37365 | 0.63379 |

Paired environment bootstrap, 10,000 draws, seed 0, against the incumbent at the
equal weight: all **+0.03481 [+0.01933, +0.05250]**, improving 19/22 environments;
new **+0.03811 [+0.02230, +0.05639]**, 20/22; known +0.00438 [-0.01011, +0.01930].
The weight curve is flat between 0.33 and 0.75 (0.4496 to 0.4536), so the result
does not hinge on a knife-edge weight chosen on 2024. This bootstrap resamples
environments only; it does not resample training seeds, and the weight grid was
searched on 2024.

**Historical check, the same blend on the year-ahead folds (history only, no 2024
labels).** Transformer job 6180656 with the ported PARaBra on fwd_2018/2020/2022,
against the pre-registered Part B rule (mean over folds of blend minus better
member >= -0.005, no fold below -0.03):

| fold | transformer | PARaBra | ridge+het | blend 50/50 |
|---|---:|---:|---:|---:|
| fwd_2018 all | 0.1660 | 0.1026 | 0.1234 | 0.1534 |
| fwd_2020 all | 0.1059 | 0.1188 | 0.0852 | 0.1267 |
| fwd_2022 all | 0.2668 | 0.2967 | 0.3121 | 0.3111 |
| fwd_2018 new | 0.1254 | 0.0759 | 0.0957 | 0.1176 |
| fwd_2020 new | 0.0685 | 0.0412 | 0.0659 | 0.0598 |
| fwd_2022 new | 0.1824 | 0.2456 | 0.2856 | 0.2391 |

On all rows the blend beats its better member in 2 of 3 folds, mean **+0.0032**:
**PASS**. On new hybrids it loses slightly in all three, mean **-0.0077**: **FAIL**.
So the averaging effect itself replicates on all rows, which is the subset the
target is defined on, but the large 2024 new-hybrid gain does not recur. That is
the same pattern as everything else here: 2024's new-hybrid structure, with its
unusual within-environment heterozygosity spread, is not represented in any past
year. Report the 2024 figure as retrospective and the fold result beside it; do
not present +0.038 on new hybrids as a demonstrated generalization gain.

**Status.** This is not a registered result. It needs a pre-registration with
seed-inclusive uncertainty (resampling the five control and five Wide & Deep
seeds, and PARaBra's own fit), a fixed weight chosen without reference to 2024
(0.5 is the natural prior and sits inside the flat region), and an explicit
statement that AGENTS.md's 0.458 is itself an ensemble number. The 2026-12-14
decision to stay neural-only was taken before the target's provenance was
understood and is what currently excludes this construction; reversing it is the
user's call, and the manuscript's framing is that a neural-only model cannot be
compared like-for-like with an ensemble threshold.

### Literature review for the remaining avenues, 2026-12-23

Searched for work not already in the inventory above. Full notes with links are in
the session record; the substantive findings:

- **Architecture, and the one published number at our level.** MixINN (Potze, van
  Eeuwijk, Athanasiadis, arXiv 2605.04744, 2026-05) fits a factor-analytic mixed
  model first, derives explicit genotype, environment and interaction targets by
  removing marginal means from the corrected yield, trains a genotype MLP and an
  environment MLP on the marginals, then trains a two-tower dot-product model on
  the interaction residual, initialized from those encoders, and sums the three.
  On the G2F 2022 challenge with 2022 held out, 94% of test rows being new
  genotypes in new-weather environments, it reports within-environment Pearson
  averaged over environments (our macro env-PCC) of **0.41**, against SINN 0.38,
  G x EBLUP 0.38, GBLUP 0.26 and a G2F DNN 0.25, with competition entries CLAC
  0.36, CGM 0.35, UCD_MegaLMM 0.34. It uses plain MSE on the decomposed targets
  and no ranking loss. This matters twice over: 0.41 on a held-out year is the
  best published neural result on this benchmark, which puts our 0.42 incumbent at
  the state of the art rather than behind it; and its interaction target is a
  mixed-model-smoothed version of the gap-change supervision our own log proposed,
  whose raw same-tester split-half reliability was only 0.179. SINN already exists
  here (`scripts/train_sinn.py`), so the untried part is the mixed-model target and
  the marginal-pretraining-then-fuse schedule, not the two-tower idea.
- **Hyperparameter optimization: not the lever.** A 2026 crop benchmark across
  maize, rice, wheat and foxtail millet found Bayesian search stable but with
  broadly overlapping confidence intervals and no strategy consistently superior,
  and the G3 feed-forward evaluation already in our notes (Kusmec et al.) found
  networks consistently below classical models across five prediction problems
  *after* extensive Bayesian tuning. Our own batch/LR test reached the same place.
- **Pre-training and fine-tuning: real but aimed elsewhere.** Masked-token
  pretraining on genotypes is established (SNPBERT, Nucleic Acids Research 2026,
  485,923 UK Biobank participants, 30% of rsID tokens masked; a swine transformer
  in Animals 2025 pretrained on masked 6-mers then fine-tuned on phenotypes;
  SNP2Vec earlier). These learn population structure and transfer to ancestry and
  risk tasks. Our constraint is not representation of genotype but that the
  marker-to-yield map does not transfer to new germplasm, so pretraining on
  markers alone does not obviously address it. TrG2P transfers across traits for
  crop yield and is closer to our aux-trait line.
- **Hybrid mixed-model and network designs.** Several 2025 studies fit GBLUP or a
  kernel first and a network on the residual, or embed GBLUP inside a network
  (NN-GBLUP in sheep raised residual feed intake accuracy from 0.25 to 0.37). The
  pattern is consistently "linear genetic model first, network second," which is
  the same structural lesson as our Wide & Deep result and MixINN.
- **Retrieval.** TabR (ICLR 2024) and Modern NCA (ICLR 2025) are the current
  retrieval-augmented tabular baselines and support the second proposal in the
  previous section.
- **Multi-objective optimization: low value here.** PCGrad, CAGrad and MGDA have
  no crop genomic-prediction evidence, a 2022 NeurIPS analysis questions their
  Pareto convergence, and `pcgrad` already exists as a branch in this repo.
- **Crop growth models as a diversity source.** The competition manuscript's own
  discussion points to integrating crop growth models or deep learning for
  nonlinear G x E, and CGM entries scored 0.35 in MixINN's table. APSIM-plus-ML
  hybrids report large gains over APSIM alone in regional maize studies. As an
  ensemble member a crop-growth-model entry is attractive precisely because its
  errors would be structurally unlike ours.

**Recommended order.** Register and report the incumbent-plus-PARaBra ensemble
first, since it meets the user's 0.45 milestone today and the target is an
ensemble number. Then, for a stronger single model, test MixINN's decomposition:
mixed-model interaction targets with marginal pretraining, one change at a time
against control 6156679, scored on both the folds and 2024. Treat further loss,
tokenizer, hyperparameter and multi-objective work as closed unless a specific
result reopens it.

## 2026-12-23 | Overnight experiments [ITERATE, registered before submission]

The user requested both runs. The neural-only decision stays in effect. The
retrospective 2024 objective results motivated the calibration check. The
limited gain from reweighting existing neural recipes motivated the subset test.

**Forward calibration.** Run envpairsoft (temperature 1, scale fitted to each
training partition) with seeds 1–3 on each of fwd_2018, fwd_2020 and fwd_2022.
Use only years before the held-out year. Compare to 6180656 on identical rows.
Primary measure is raw epoch-400 macro env-MSE averaged across seeds, then
equally across folds. KEEP for calibration study if the paired mean difference
has a negative 95% upper bound and at least two folds improve. CUT for this
purpose if the mean is nonnegative. Otherwise ITERATE. Report fixed-checkpoint
macro env-PCC on all, new and known hybrids separately. A scale gain by itself
does not replace the ranking recipe.

**2024 subset ensemble.** Use the frozen envpcc transformer. Randomly order
historical hybrids with random state 0, sort by first year and tester with ties
in that random order, then assign cyclically to eight groups. Seed s in 1–3
excludes group s (one-based) across all plots and years. Exclude before any
scaler fit and remove the same hybrids from the in-sample LEO monitor. Maintain
18 steps per epoch per rank by reusing shuffled batches from the retained rows.
Keep the same canonical 2024 truth and novelty definitions for every comparison.
This pilot estimates the combined effect of subset and initialization variation.
It cannot separate them. Compare to seeds 1–3 of 6156679 and to the five-seed
6156679/6193075 equal ensemble. Use the December 22 weights 0, .1, .25, .5
and the same KEEP/ITERATE/CUT rules (+.003 or more with a positive paired 95%
interval for KEEP). Check raw epoch-400 MSE separately.

Both jobs use four nodes, 32 ranks, GBS 8192, LR 1e-4, env_affine, 401 epochs
and fixed rank averages over 25–400 every 25. Use 10,000 bootstrap draws with
shared environments and independent seed resampling for scale and 2024 ensemble
comparisons. The forward rank table conditions on the trained ensemble.
Short one-node checks use GBS 2048, three epochs, calibration from epoch 1 and
checkpoints 1 and 2. These verify execution only. No training uses 2024 yields.

## 2026-12-24 - PARaBra component ablation [ITERATE: registered before running]

The user asked for this run. It is a diagnostic: no neural training runs, and the
neural-only decision stays in effect. PARaBra is taken apart to decide which of its
choices a neural model should copy, not to add it to the model.

**Why.** A 2024 development read on 2026-12-24 (saved under
`data/results/checkpoint_selection_2024/hybrid_bagging_20261224/diagnostics_20261224/`)
put the July exact-kernel Gaussian ridge at 0.3818 all / 0.2771 new / 0.5966 known on
2024, against 0.4385 / 0.3762 / 0.5675 for the ported PARaBra, which is built on the
same kind of kernel. With NNLS on 2024 labels, adding the three exact kernels to the
neural pool raises the bound from 0.4226 to 0.4287, and adding PARaBra raises it to
0.4602. So about 0.05 of PARaBra's 2024 score comes from what it builds on top of the
kernel. On history that edge is absent: in the year-ahead panel (v1) the RBF kernel
ridge `rbf_t1` matches or beats PARaBra in 5 of 6 years.

**What runs.** The August port, `utils/parabra.py` at commit 0192494 on `cv00-cohort`
(the code behind `data/results/parabra_year_ahead/v1`), read from git and used
unchanged. Three of its choices are switched off one at a time:

| choice | as published | switched off |
|---|---|---|
| coupling | first-stage fitted values -> SVD -> a second ridge per environment | first-stage ridge per environment only |
| aggregation | mean over the training environments in the target's state (all-environment mean where the state has none) | mean over every fitted environment |
| training scope | environments in the target year's states | environments in every state |

Two fits per target, one per training scope, produce every cell. The first-stage
predictions are recorded inside the same fit by wrapping the module's dual ridge
solver, so the second-stage predictions are the unmodified `fit_full_rank_megasem`
output.

Primary cells, as proposed to the user: as published, all-environment mean, first
stage only, and every state, each compared with as published. Secondary cells, added
because the same two fits produce them at no extra cost and not part of the approved
four: first stage with the all-environment mean (completes the 2x2); second stage with
the all-environment mean and every state; and all three switched off (a
per-environment Gaussian ridge averaged over all history, the cell closest to a pooled
kernel model). First stage with the state mean and every state equals first stage
only by construction, because each first-stage fit sees only its own environment. It
is kept as a check.

**Targets.** 2024: fit on 2014-2023, predict the 2024 template, and score on the
canonical 2024 truth (`next_model_20261221/snpaff_partial/truth.csv.gz`, 22
environments, its `novel_hybrid` flag). History: fwd_2018, fwd_2020 and fwd_2022,
each fit on the years before it. Truth is `forward_panel_v1/forward_panel/ridge_het.csv.gz`
averaged to pairs. A hybrid is new when no earlier year has it, using the flag saved
in `parabra_year_ahead/v1`. The history targets read no 2024 yields.

**Reproduction gates.** Before anything is scored, as published must match the August
2024 submission (j5319272) and the v1 fold predictions within the port's own
tolerances (max |difference| <= 0.005, lowest within-environment r >= 0.99999). Its
2024 score must also match 0.4385 / 0.3762 / 0.5675 within 0.0005. If a gate fails,
nothing is scored.

**Scoring and uncertainty.** Macro env-PCC from `utils/scoring.py` (pairs, undefined
environments scored 0) on all, new and known hybrids. Each cell minus as published
gets a paired environment bootstrap, 10,000 draws, seed 0. For the mean over the three
folds, environments are resampled within each fold and the three fold means averaged.
The fit is deterministic apart from BLAS thread order (about 1e-3 in a prediction), so
there are no seeds to resample.

**Rule (all rows primary; new and known reported).**
- A choice is **active on 2024** if switching it off lowers 2024 by at least 0.010 and
  the paired 95% interval lies below zero.
- It **holds on history** if switching it off also lowers the fold mean by at least
  0.010 with the interval below zero.
- Pre-committed next step for each active choice, one change on the control recipe:
  state aggregation -> predict a new environment from its state's training
  environments (for example, a per-environment output head whose value for a new
  environment is the mean of its state's heads); coupling -> train on MegaSEM
  second-stage fitted values (MixINN-style denoised targets); training scope ->
  restrict or upweight target-state environments.
- A choice active on 2024 but not on history may still be ported for the 2024 goal. Its
  result is then reported as retrospective, with the history result beside it.
- If no single choice is active, the all-switched-off cell is compared with the July
  Gaussian kernel (0.3818). If it stays near PARaBra, the edge sits in the
  per-environment z-scored variance ridge itself, and a follow-up is registered
  separately.

Outputs go to `data/results/parabra_ablation/v1/`, with the driver saved beside them.

### Outcome, 2026-12-24 [ITERATE: coupling is active on 2024 only; CUT aggregation and training scope as neural directions]

The scored run took 76 s on login03 (OpenBLAS, 64 threads). An earlier attempt stopped
before scoring; see the deviation below. The driver and every output are in
`data/results/parabra_ablation/v1/`: `parabra_ablation.py`, `scores.csv`,
`per_env_pcc.csv.gz`, `predictions.csv.gz`, `fits.csv`, `rule.json`, `reproduction.json`
and `manifest.json` (port blob, input hashes, worktree head be29c6f).

**Gates: all passed.** As published matches the August 2024 submission to max
|difference| 0.00081 (lowest within-environment r 0.999999891). It matches the v1 fold
predictions to 0.00064 / 0.00042 / 0.00063 for 2018 / 2020 / 2022 (lowest r 0.999999854).
Its 2024 score reproduces at 0.43850 / 0.37623 / 0.56745. Every fit converged.

**Deviation: the identity check was misstated in the registration.** The registration
said first stage with the state mean under every state equals first stage only by
construction. That holds only for rows whose state has training environments. In
fwd_2018 the 386 South Carolina pairs have none, so the published rule gives them the
mean over every fitted environment, and that mean depends on the scope (max difference
0.134). The first attempt checked every row and stopped before scoring anything
(`attempt1_stopped_at_identity_check.log`). The check was then restricted to rows with a
state mean, where the difference is exactly 0 on every target, and the run was repeated
with nothing else changed. The fallback rows are part of the published method, so every
cell keeps them.

Macro env-PCC. "Folds" is the mean of fwd_2018, fwd_2020 and fwd_2022.

| cell | 2024 all | 2024 new | 2024 known | folds all | folds new | folds known |
|---|---:|---:|---:|---:|---:|---:|
| as published | 0.4385 | 0.3762 | 0.5675 | 0.1727 | 0.1209 | 0.4128 |
| all-environment mean | 0.4269 | 0.3777 | 0.5462 | 0.1740 | 0.1423 | 0.3630 |
| first stage only | 0.4152 | 0.3666 | 0.5020 | 0.1630 | 0.1142 | 0.3734 |
| every state | 0.4385 | 0.3764 | 0.5672 | 0.1761 | 0.1229 | 0.4182 |
| *secondary:* first stage, all-environment mean | 0.4112 | 0.3711 | 0.4964 | 0.1759 | 0.1489 | 0.3310 |
| *secondary:* second stage, all-environment mean, every state | 0.4266 | 0.3778 | 0.5451 | 0.1775 | 0.1421 | 0.3735 |
| *secondary:* all three switched off | 0.4108 | 0.3712 | 0.4949 | 0.1757 | 0.1464 | 0.3375 |

Each choice switched off, minus as published, with the paired 95% interval (10,000
environment draws, seed 0):

| switched off | 2024 all | 2024 new | 2024 known | folds all | folds new | folds known |
|---|---:|---:|---:|---:|---:|---:|
| coupling | **-0.0233** [-0.0305, -0.0164] | -0.0096 [-0.0157, -0.0035] | -0.0654 [-0.0802, -0.0517] | -0.0097 [-0.0165, -0.0031] | -0.0067 [-0.0149, +0.0005] | -0.0394 [-0.0515, -0.0275] |
| state aggregation | -0.0116 [-0.0286, +0.0030] | +0.0015 [-0.0069, +0.0104] | -0.0212 [-0.0555, +0.0113] | +0.0013 [-0.0213, +0.0255] | +0.0215 [-0.0072, +0.0592] | -0.0498 [-0.0759, -0.0248] |
| target-state training | -0.0000 [-0.0002, +0.0002] | +0.0001 [-0.0002, +0.0005] | -0.0003 [-0.0007, +0.0001] | +0.0034 [+0.0010, +0.0062] | +0.0020 [-0.0009, +0.0054] | +0.0055 [+0.0027, +0.0081] |

**Verdicts under the registered rule (all rows):**
- **Coupling is active on 2024.** Without it, 2024 drops by 0.0233, and 20 of 22
  environments get worse. On history it drops by 0.0097 with the interval below zero.
  That is short of the registered 0.010, so it **does not hold on history** by the rule.
  By fold, 2018 is -0.0012 and 2020 -0.0087 (both intervals cross zero), and 2022 is
  -0.0192 [-0.0263, -0.0124]; 2022 carries the history effect. Most of the coupling's
  value is on known hybrids (-0.065 on 2024, -0.039 on the folds). On new hybrids it is
  -0.0096 on 2024 and -0.0067 on the folds (interval crosses zero).
- **State aggregation is not active.** Its 2024 interval crosses zero. It helps known
  hybrids (folds -0.050 without it, interval below zero). On new hybrids the
  all-environment mean is no worse on 2024 (+0.0015) and better on the folds (+0.0215,
  interval crosses zero).
- **Target-state training is not active.** Restricting to the target year's states moves
  2024 by less than 0.0003, and on history it costs a little: training on every state is
  +0.0034 [+0.0010, +0.0062].
- Descriptive, not part of the rule: on 2024, starting from the all-switched-off cell,
  coupling alone adds +0.0158, state means alone +0.0044, and both together +0.0277, so
  the two work together. On history the pair adds nothing on all rows (0.1757 with
  neither, 0.1761 with both), coupling alone adds +0.0018, and state means without
  coupling cost 0.0131 (0.1626).

**Pre-committed next step.** The coupling is the one active choice, so the next
experiment trains the neural model on MegaSEM second-stage fitted values
(MixINN-style denoised targets), as one change on control 6156679. Because the effect
is active on 2024 but not on history, its result is reported as retrospective, with the
fold result beside it. It needs its own registration first, and nothing is submitted
here. The targets would come from PARaBra's fit. The model stays neural, as MixINN's
does with its mixed-model targets, but whether that fits the neural-only decision is
the user's call.

**Secondary, not registered: what lies under the three choices.** With all three
switched off, the port is a variance ridge per environment on the author kernel
(exp(-distance / mean distance) on Euclidean marker distance, used through K Kᵀ). It
is averaged with equal weight over every history environment, so it gives each hybrid
one value, the same in every 2024 environment. It scores 0.4108 / 0.3712 / 0.4949 on
2024. On new hybrids that is within 0.005 of PARaBra (0.3762) and above the neural
incumbent (0.3425), the July pooled Gaussian kernel (0.2771) and ridge+het (0.2596,
scored here with `utils/scoring.py`). So PARaBra's structure earns its 2024 edge mostly
on known hybrids (0.4949 -> 0.5675). Its new-hybrid strength is already present in a
genotype-only main effect.

The July kernel differs from this cell in several ways at once: a squared-exponential
kernel on 2,224 markers, one pooled fit on replicate-weighted within-environment
z-scores, a GCV ridge, and a fit without the 15% LEO environments. This run cannot say
which of those differences matters. On history the cell does not stand out: its
fold-mean score on new hybrids is 0.1464, against 0.1491 for ridge+het and 0.1254 for
transformer 6180656. Like PARaBra's own edge, its 2024 new-hybrid strength is not
visible in past years. This is a 2024 development read and a candidate for its own
registration, not a result.

## 2026-12-24 - MegaSEM fitted values as training targets [ITERATE: registered before submission]

This is the step the PARaBra ablation pre-committed for its one active choice, the
coupling. The user asked for the run and approved PARaBra-derived targets for it. The
model stays neural and nothing else in the recipe changes; PARaBra only supplies the
targets. The question is whether the neural model can absorb MegaSEM's coupled genetic
values when they replace observed yields as its training targets.

**The one change.** Each training row's yield is replaced by MegaSEM's second-stage
fitted value for its (Env, Hybrid) pair, mapped back to that environment's yield scale
with the mean and SD the port z-scored it by. The targets are
`data/results/megasem_targets/v1/megasem_targets.csv.gz` (sha256 5049e25e...b3858), built
by `build_megasem_targets.py` beside it from the port at 0192494, used unchanged.
- **Fit:** raw 2014-2023 plot yields of every state, second stage. This is the
  ablation's every-state fit: its 2024 state means equal that cell (0.4385 on 2024) to
  1.8e-15. It uses every state rather than the target year's states because scope was
  inactive on 2024 (-0.0000), training on every state was slightly better on history
  (+0.0034), and the neural model trains on every state.
- **Coverage:** 141,728 of 143,050 training rows (99.08%), which is 93,282 pairs in 228
  of 238 environments. The 10 environments under the port's 100-hybrid minimum (1,322
  rows: IAH1c_2014, NEH3_2017, NEH4_2017, GAH2_2016, GAH2_2017, COH1_2021-2023,
  NYS1_2020, NYS1_2021) keep their observed yields. Every plot of a pair gets the pair's
  value.
- **The targets are shrunken genetic values, not yields.** Their median
  within-environment r with the observed pair means is 0.42, and their median
  within-environment SD is 0.34 of the observed one.
- **Training split only.** The in-sample LEO monitor, the fixed-panel diagnostics and
  every scored split keep the observed yields (`y_data`). The builder never reads 2024
  yields.
- **Code:** `TRAINING_TARGETS_PATH` -> `GxE_Dataset(training_targets_path=...)` ->
  `replace_training_targets`. The run name gets `fittedtarget+`, and the file's path,
  hash and replaced-row count go into the W&B config and the checkpoint config. The new
  test is `test_training_targets_replace_listed_pairs_in_training_split_only`. Suite: 80
  passed, plus the 2 known failures.

**Runs.** `selection_free.slurm` with the frozen recipe otherwise unchanged (envpcc,
env_affine, GBS 8192, LR 1e-4, 401 epochs, four nodes, 32 ranks), seeds 1-3. The
prediction averages checkpoints 25-400 every 25, each scored on 2024 by
`scripts/eval.py`, and `ANALYZE_2024` compares it with control 6156679 and the
five-seed 6156679/6193075 incumbent. `EXPECTED_CODE_COMMIT` is set to this commit, so a
queued job stops if `scripts/` or `utils/` change before it starts. A one-node smoke
runs first (GBS 2048, three epochs, calibration from epoch 1, checkpoints 1 and 2) to
check execution and the replaced-row count. It verifies execution only.

**Rule, as in the December 22 objective campaign.** Compare with seeds 1-3 of 6156679 on
the same 2024 rows.
- **KEEP** if the all-row standalone gain is at least +0.003 with a positive paired 95%
  interval (10,000 draws resampling environments and seeds, seed 0).
- **CUT** if the standalone loses to matched control and no weight in {0.1, 0.25, 0.5}
  in a blend with the five-seed incumbent improves the incumbent.
- **ITERATE** otherwise.

New and known hybrids are reported separately. Raw epoch-400 env-MSE is reported
separately and is not part of the rule; the targets are shrunken, so the calibrated
scale is expected to change. Also descriptive: within-environment prediction and error
correlation with PARaBra's every-state predictions, to see whether the model has become
a copy of MegaSEM. The ablation found coupling active on 2024 but not on history, so any
gain is reported as retrospective beside the ablation's history result (-0.0097). A
generalization claim would need fold runs with fold-specific fits, which are not part of
this registration.

### Smoke and submission, 2026-12-24 [ITERATE: main run queued]

- First smoke **6227195** (debug QoS, 30 minutes) timed out before training finished.
  Lustre metadata was slow that morning: the eight ranks spent about 26 minutes
  importing Python from the shared environment, and `import torch` on a login node did
  not finish in five minutes. Before the limit it printed the registered replaced-row
  count, 141,728 of 143,050 training rows (0.9908). Its W&B run `iticitd7` is a crashed
  smoke, not a result.
- Rerun **6227298**, the same settings with a two-hour limit, completed exit 0:0 in
  8m41s at code 34d79f7 with no modified tracked files. Every rank replaced 141,728
  rows, the three epochs had finite losses, and both checkpoints were scored on 2024 and
  published (W&B `jiuzkrf6`). Its three-epoch scores check execution only.
- Main **6227197** (`megasem-target-2024`, seeds 1-3, `ANALYZE_2024=True`, output
  `data/results/checkpoint_selection_2024/megasem_targets_20261224/analysis`) was
  submitted with `afterok` on 6227195 and repointed to `afterok` on 6227298. It waits
  behind pairsoft-fwd 6225818, because the extended QoS runs one job per user.

The recipe, the targets file and the rule are unchanged.

### Outcome, 2026-12-27 [ITERATE: new hybrids +0.036 and known −0.050; the standalone misses the registered rule and the blend meets the December 22 ensemble criterion; the targets carried an environment-level offset]

**Run.** **6227197** completed 0:0 in 4h50m34s (12-24 22:58 to 12-25 03:49) at c92e64d,
whose `scripts/` and `utils/` equal 34d79f7, with no modified tracked files and the
registered targets hash. Every rank replaced 141,728 of 143,050 training rows. All 96
candidate and matched-control prediction files aligned to the 9,486 rows in 22
environments and were finite. At the user's request it ran before pairsoft-fwd (nice
45,000 on 6225818, which started 37 s after this job ended).

**Ranking, 2024 retrospective.** Rank ensembles over checkpoints 25–400 every 25, macro
env-PCC ± bootstrap SD (10,000 draws resampling environments and seeds, seed 0).

| Rank ensemble | All | New | Known | New, centered by tester |
|---|---:|---:|---:|---:|
| Matched control 6156679, seeds 1–3 | 0.40148 ± 0.01721 | 0.31506 ± 0.01911 | 0.62389 ± 0.03271 | 0.28306 ± 0.01794 |
| MegaSEM targets 6227197, seeds 1–3 | 0.41775 ± 0.01854 | 0.35060 ± 0.02154 | 0.57425 ± 0.03066 | 0.30582 ± 0.01716 |
| Incumbent 6156679 + 6193075, five seeds each | 0.42098 ± 0.01896 | 0.34470 ± 0.01998 | 0.62369 ± 0.03331 | 0.32186 ± 0.02036 |
| 50% incumbent + 50% MegaSEM targets | 0.43497 ± 0.01851 | 0.36245 ± 0.02086 | 0.61481 ± 0.03186 | 0.32527 ± 0.01890 |

On the same rows and novelty definition, PARaBra's every-state predictions score 0.43848
all, 0.37635 new and 0.56716 known.
- Against matched control: all +0.01626 [−0.00411, +0.04582], new +0.03554
  [+0.01391, +0.06938], known −0.04964 [−0.07895, −0.02581], new within tester
  +0.02276 [+0.00556, +0.04798].
- Against the incumbent: standalone −0.00324 [−0.02698, +0.01995]. Blend weights 0.1,
  0.25 and 0.5 give +0.00505 [+0.00256, +0.00812], +0.01067 [+0.00437, +0.01823] and
  +0.01398 [+0.00148, +0.02815]. At 0.5 the blend gains on new hybrids (+0.01775
  [+0.00394, +0.03471]) and gives up a little on known (−0.00888 [−0.01928, +0.00016]).
- Seed checkpoint averages score 0.40623, 0.41652 and 0.41244 on all rows.

**Disposition.** The 12-24 KEEP sentence requires the standalone all-row gain over
matched control to be at least +0.003 with a positive paired interval. The gain is
+0.01626, but its interval includes zero. The standalone does not lose to matched
control, so it is not CUT: **ITERATE**. The registration also says the rule is "as in
the December 22 objective campaign". That rule, which `average_checkpoints.py` applies
unchanged, also counts "a registered ensemble increment over the incumbent of at least
+0.003 with a positive paired 95% interval". All three blend weights meet it, so the
script printed KEEP for ranking study. I left that clause out when writing the 12-24
sentence. The disposition follows the stricter sentence as written; under the cited
December 22 rule the blend is KEEP for ranking study. Both readings are retrospective
2024 development results, conditional on the choices examined on 2024, and the ablation
found the coupling inactive on history (−0.0097).

**Calibration, descriptive.** Raw epoch-400 macro env-MSE is 65.861 (seed SD 4.520)
against 12.927 (1.099) for matched control. Split per environment, the mean squared
bias is 62.542 against 9.118 and the within-environment part 3.319 against 3.808. The
model predicts 2024 environments 6.83 Mg/ha too high on average (control −0.61), and
its within-environment spread is 0.73 of the observed (control 0.97).

**Defect: the targets carried an environment-level offset.** In the port's second stage
(`fit_variance_ridge_primal`, 0192494), the latent features are centered on the
observed hybrids for fitting, but predictions use the uncentered features (`predict @
coefficients + intercept`). Each environment's fitted values therefore carry their own
constant. Env-PCC ignores it, and so did the builder's gate, its median
within-environment r (0.42) and its SD ratio (0.34). Over the 228 fitted environments
the mean fitted z is 5.12 (SD 4.10, range −5.71 to +15.80). That puts target means
9.04 Mg/ha above the observed environment means on average (SD 7.51, range −10.55 to
+31.16). The registered formula, environment mean plus SD times fitted z, was applied
as stated, but its premise that fitted z is centered within each environment was false.
The ranking loss is invariant to a constant per environment, so the within-environment
structure the model learned is MegaSEM's. The offsets entered through env_affine
calibration (from epoch 150), within-environment CCC (0.10) and Huber (0.02), whose
gradient reaches the shared trunk at 10% after epoch 250. The calibration above is
therefore invalid, and the ranking result carries a confound this run cannot size.

**Similarity to PARaBra, registered descriptive.** Mean over 22 environments of the
within-environment correlation with PARaBra's every-state predictions. Errors are
z-scored predictions minus z-scored observed pair means.

| Model | Prediction r | Error r | Error r, known hybrids |
|---|---:|---:|---:|
| Matched control, seeds 1–3 | 0.741 | 0.773 | 0.630 |
| Wide & Deep 6193075, five seeds | 0.739 | 0.772 | 0.678 |
| Incumbent | 0.783 | 0.805 | 0.667 |
| MegaSEM targets, seeds 1–3 | 0.867 | 0.883 | 0.847 |
| 50% blend | 0.855 | 0.868 | 0.776 |

The model moved toward MegaSEM without becoming a copy. It stays below its teacher on
all rows (0.418 against 0.438) and new hybrids (0.351 against 0.376), and reaches the
teacher's level on known hybrids (0.574 against 0.567), where its errors now follow the
teacher's (0.630 to 0.847).

**Reading.** Fitted values carry MegaSEM's new-hybrid structure into a neural model.
Among the December treatments compared with this control, it is the first whose
new-hybrid gain on 2024 excludes zero. It also inherits MegaSEM's known-hybrid
weakness, likely because each training hybrid's own record is replaced by its fitted
value. The 50% blend gains because the two recipes are complementary: observed yields
serve known hybrids and fitted values serve new ones. Distillation alone stays below its
teacher, so a single model that beats PARaBra needs both signals.

**Next, not registered.**
1. Rebuild the targets with each environment's fitted values centered on the hybrids it
   was fit on. Gate: within-environment r = 1 with v1, and target means equal to the
   observed means.
2. Rerun the same three seeds to size the offset's effect on ranking and to recheck
   calibration.
3. Register a two-target run: envpcc on observed yields plus envpcc toward the
   corrected fitted values.

A generalization claim still needs forward folds with fold-specific fits. Outputs are in
`data/results/checkpoint_selection_2024/megasem_targets_20261224/analysis/` and
`.../parabra_similarity/` (`compare_with_parabra.py`, `similarity.csv`,
`similarity_per_env.csv`, `calibration_epoch400.csv`, `target_env_offsets.csv`,
`run.log`). The rebuilt ensembles reproduce the analysis env-PCC to 5.1e-5.

### Outcome of the 2026-12-23 overnight runs, logged 2026-12-27 [bag8 CUT; soft pairwise forward KEEP for calibration study, not a ranking recipe]

Logged from each job's own analysis output. The session that registered them (848497f)
had not logged them.

**2024 subset ensemble, bag8-2024 6225824.** Completed 0:0 in 4h47m10s (12-24 00:13 to
05:00) at 5a3fb79 with no modified tracked files. It scores 0.39190 on all rows against
0.40148 for matched control.
- Against matched control: all −0.00958 [−0.03825, +0.01280], new −0.00529
  [−0.04424, +0.02755], known −0.01073 [−0.04116, +0.00611].
- Against the incumbent: −0.02908 [−0.06002, −0.01404]. Every blend weight lowers its
  point score (−0.00019, −0.00159 and −0.00705 at 0.1, 0.25 and 0.5).

Both CUT conditions hold, and the script printed CUT: **CUT**. Bagging decorrelated the
members a little: their within-environment error r fell from 0.939 to 0.921, and the
averaging gain rose from +0.010 to +0.013. That is less than each member lost to the
smaller training set (seed-paired differences −0.0185, −0.0184 and −0.0011). Raw
epoch-400 env-MSE is 12.423 (seed SD 0.902) against 12.927 (1.099), descriptive.
Diagnostics are in `data/results/checkpoint_selection_2024/hybrid_bagging_20261224/`.

**Forward calibration, pairsoft-fwd 6225818.** Completed 0:0 in 6h52m19s (12-25 03:49
to 10:42) from the frozen snapshot `runtime/gxe-pairfwd-20261224-d9a5236` at d9a5236,
with all nine cells done. Raw epoch-400 macro env-MSE, averaged over seeds and then
equally over folds, is 10.816 against 12.978 for 6180656: −2.162 ± 0.936 [−4.171,
−0.478]. By fold: fwd_2018 −1.033 [−2.950, +0.473], fwd_2020 −1.945 [−5.679, +1.118]
and fwd_2022 −3.509 [−8.001, −0.207]. The upper bound is negative and all three folds
improve: **KEEP for calibration study**.

Ranking moves the other way. Fixed-checkpoint macro env-PCC against 6180656, fold mean
with an environment bootstrap conditional on the trained ensembles: all −0.008 [−0.012,
−0.004], new −0.004 [−0.009, +0.002], known −0.013 [−0.021, −0.005]. The all-row
difference is below zero in every fold (−0.006, −0.012 and −0.006). As registered, the
scale gain does not replace the ranking recipe. On history it reproduces the 12-22
calibration result on 2024 (−2.224 [−4.847, −0.206]). Output is in
`data/results/average_checkpoints/6225818_vs_6180656_folds/`.

## 2026-12-27 - Centered MegaSEM targets, and one model trained on both targets [ITERATE: registered before submission]

The user approved the target rebuild and both runs on 12-27. The model stays neural. As
in the 12-24 registration, the PARaBra port only supplies training targets, and nothing
from it runs at prediction time.

**Corrected targets, v2.** `data/results/megasem_targets/v2/megasem_targets.csv.gz`
(sha256 4ecd18f4...6a9c) is built by the `build_megasem_targets.py` beside it. It uses
the same port (0192494) and the same fit as v1: every state, second stage, phi 1.0,
100-hybrid minimum.

The one change: each environment's fitted z values are shifted by a constant. After
the shift, their mean over the hybrids the environment was fit on equals the response
mean over those hybrids. That mean is not exactly 0, because the port z-scores over
every hybrid with complete plots before it keeps the genotyped ones; its largest
absolute value is 0.060. The removed constants over the 262 fitted environments have
mean 5.143 z, SD 4.047 and range -5.710 to +15.803.

Gates (all passed; the build stops if one fails):
- **Fit reproduces the ablation's every-state cell:** 1.8e-15 (limit 1e-4). z
  recompute: 0.0.
- **Centered fitted mean vs response mean,** per environment: at most 1.5e-15.
- **Target mean vs observed mean** over each environment's fitted hybrids: at most
  5.3e-15 (limit 1e-6).
- **v2 minus v1 is constant within each environment:** spread at most 2.5e-14 (limit
  1e-6), with identical pair coverage. Within-environment order, and so env-PCC toward
  the targets, is unchanged.

Over the training pairs, each environment's mean target now sits within 0.0079 Mg/ha
(median; largest 0.167) of its mean observed pair yield. For v1 the gap averaged 9.04
Mg/ha. Everything else matches v1:
- coverage: 141,728 of 143,050 rows, 93,282 pairs, 228 of 238 environments;
- median within-environment r with observed pair means: 0.419;
- median SD ratio: 0.342;
- the same 10 small environments keep observed yields.

The ablation and v1 were built on login03 with 64 OpenBLAS threads, and so was v2
(27 s). A first attempt on a debug compute node (srun 6240306, 56 threads, 15 min)
failed the ablation gate at 8.0e-4: the port's float32 kernel gives machine- and
thread-dependent results at that level. Both logs are filed beside the targets.

**Code: a masked second target.**
- `DISTILL_TARGETS_PATH` -> `GxE_Dataset(distill_targets_path=...)` gives each
  training row a second target, `y_distill`, scaled with the main target's label scaler,
  and a `distill_mask` marking the rows the file lists.
- `masked_ranking_term` (`utils/loss.py`) applies the run's ranking loss to the masked
  rows only. Like the main term, each rank uses its own batch statistics. `train.py`
  adds it, weighted by `DISTILL_WEIGHT`, right after the main ranking term.
- The main target, the label scaler, the env_affine calibration terms (CCC and Huber),
  the monitors and every scored split keep observed yields. Non-training splits refuse
  the file.
- The run name gets `distill+`. The file's path, hash, covered rows and weight go into
  the W&B config and the checkpoint config.
- New tests: `test_masked_ranking_term_scores_only_rows_with_the_second_target` and
  `test_distill_targets_add_a_masked_second_target_in_training_split_only`. Suite: 82
  passed, plus the 2 known failures.

**Run A, centered rerun (`megasem-centered-2024`).** This is 6227197's recipe with
`TRAINING_TARGETS_PATH` set to the v2 file; nothing else changes.
- **What the change touches.** Env-PCC cannot see a per-environment constant, so the
  ranking term is 6227197's. The change reaches the model only through the label
  scaler, env_affine calibration from epoch 150, and the 10% joint gradient into the
  trunk after epoch 250.
- **Question.** How much of 6227197's result came from the offset, and what
  calibration the corrected targets give.
- **Reported, descriptive:**
  - the paired difference against 6227197 (`average_checkpoints.py --control-job
    6227197`, separate output directory; the disposition comes from the analysis
    against 6156679);
  - raw epoch-400 env-MSE, split into its bias and within-environment parts, against
    matched control and 6227197;
  - similarity to PARaBra.

**Run B, two targets (`twotarget-2024`).** This is the control recipe (6156679) with
`DISTILL_TARGETS_PATH` set to the v2 file and `DISTILL_WEIGHT=1.0`.
- **The loss** is env-PCC toward observed yields on every row, plus 1.0 times env-PCC
  toward the v2 targets on the 141,728 rows they cover. The recipe's contrastive,
  calibration and MoE terms are unchanged. The main target stays the observed yield,
  so this is the one change against matched control.
- **Target version.** v1 and v2 differ by a constant per environment, so they would
  give the same second term. v2 is used because it is the corrected file.
- **Weight.** 1.0 puts both terms on an equal footing. It was not tuned.
- **Question.** Can one model trained on both signals keep control's known-hybrid
  accuracy and gain MegaSEM's new-hybrid structure? The 50% blend did both (0.43497),
  but with two model families.
- **Reported, descriptive:**
  - against Run A (the same targets as the only target vs as a second one);
  - against PARaBra's every-state predictions (0.43848 all, 0.37635 new, 0.56716
    known), paired over the 22 environments with 10,000 draws resampling environments
    and Run B's seeds (seed 0). This comparison is descriptive and not a disposition;
  - new and known hybrids separately;
  - raw epoch-400 env-MSE against matched control;
  - similarity to PARaBra.

**Rule: the December 22 rule as `scripts/average_checkpoints.py` applies it (unchanged
since 9f1951c).** Each run is compared with seeds 1-3 of 6156679 (matched control) and
with the five-seed 6156679 + 6193075 incumbent, on the same 2024 rows. The intervals
come from 10,000 draws resampling environments and seeds (seed 0).
- **KEEP for ranking study** if the standalone, or a registered ensemble, improves on
  the incumbent by at least +0.003 with a positive paired 95% interval. The registered
  ensembles are the blends with the incumbent at weight 0.1, 0.25 and 0.5.
- **CUT** if the standalone loses to matched control and no positive weight improves
  the incumbent's point score.
- **ITERATE** otherwise.

Reporting:
- The standalone and ensemble criteria are reported separately, and the disposition is
  the one the script prints.
- The standalone against matched control is also reported, as a descriptive result.
- A ranking KEEP is not a calibration claim; raw epoch-400 env-MSE is reported
  separately.

This states the rule in full. The 12-24 sentence compared the standalone with matched
control instead of the incumbent and left out the ensemble clause.

**Expectations, written before any result.**
- **Run A:** all-row ranking within about 0.01 of 6227197 (0.41775), because the
  ranking term is unchanged and calibration reaches the trunk only at 10% after epoch
  250. Raw epoch-400 env-MSE near matched control's 12.9 rather than 65.9, with the
  bias part near control's 9.1.
- **Run B:** known hybrids near control (0.62), new hybrids between control (0.315)
  and 6227197 (0.351), and all rows between 0.40 and the blend's 0.435. A standalone
  at or above the blend would mean one model holds both signals. Beating PARaBra
  (0.4385) on all rows is the goal, but I do not expect this run to do it.

**Execution.**
- **Code.** The commit that adds this entry. Both jobs set `EXPECTED_CODE_COMMIT` to
  it, and `scripts/` and `utils/` stay unchanged until both finish.
- **Smoke.** A one-node debug smoke of Run B runs first (GBS 2048, three epochs,
  calibration from epoch 1, checkpoints 1 and 2). It checks that every rank reports the
  second target on 141,728 of 143,050 rows and that `distill` appears among finite
  loss parts. It verifies execution only.
- **Main jobs.** Both run on four nodes in the extended QoS, seeds 1-3, with
  `ANALYZE_2024=True`, and wait for the smoke (`afterok`). The extended QoS runs one job
  per user, so Run B goes first and Run A follows it (`after`). Each takes about 5 h.
- **Outputs:**
  - `data/results/checkpoint_selection_2024/megasem_targets_v2_20261227/analysis/`
  - `data/results/checkpoint_selection_2024/two_target_20261227/analysis/`

**Scope.** Both runs give retrospective 2024 development results, conditional on the
choices examined on 2024. The ablation found the coupling inactive on history
(-0.0097). A generalization claim needs forward folds with fold-specific fits, which
this entry does not register.

### Smoke and submission, 2026-12-27 [ITERATE: main runs queued]

- **Smoke 6240403** (Run B settings, debug QoS) completed 0:0 in 7m13s at 5a2cba3 with no
  modified tracked files and the registered targets hash.
  - All eight ranks reported the second target on 141,728 of 143,050 training rows
    (0.9908). No row was replaced in the main target.
  - The run name carries `distill+`. The W&B config (`v4o9y2rj`) records the path, hash,
    covered rows and weight 1.0.
  - The three epochs had finite losses. In the last logged step, `train_loss/distill`
    was 0.401 against 0.789 for the main env-PCC term, and the total equals the sum of
    the logged terms.
  - Both checkpoints were scored on 2024. These three-epoch scores check execution
    only.
- **Run B, 6240404** (`twotarget-2024`). Submitted with `afterok` on the smoke; started
  22:57 at 5a2cba3. Output: `data/results/checkpoint_selection_2024/two_target_20261227/analysis`.
- **Run A, 6240405** (`megasem-centered-2024`). Submitted with `afterok` on the smoke and
  `after` on 6240404. It waits for the extended QoS's one-job-per-user slot. Output:
  `data/results/checkpoint_selection_2024/megasem_targets_v2_20261227/analysis`.

The recipe, the targets file and the rule are as registered.

### Outcome, 2026-12-30 [Run A KEEP for ranking study by the ensemble clause; it ranks exactly like 6227197 and its calibration is repaired. Run B KEEP for ranking study by the ensemble clause; it interpolates between its parents. Neither single model reaches PARaBra]

**Runs.**
- **Run B, 6240404**, completed 0:0 in 4h52m37s (12-27 22:57 to 12-28 03:50) at
  5a2cba3, with no modified tracked files and the registered targets hash. All 96
  rank-seed lines reported the second target on 141,728 of 143,050 rows.
- **Run A, 6240405**, completed 0:0 in 4h47m52s (12-28 03:50 to 08:38) at ca21703,
  whose `scripts/` and `utils/` equal 5a2cba3. All 96 lines replaced 141,728 rows.

**Ranking, 2024 retrospective.** Rank ensembles over checkpoints 25-400 every 25. Macro
env-PCC ± bootstrap SD (10,000 draws resampling environments and seeds, seed 0).

| Rank ensemble | All | New | Known |
|---|---:|---:|---:|
| Matched control 6156679, seeds 1-3 | 0.40148 ± 0.01721 | 0.31506 ± 0.01911 | 0.62389 ± 0.03271 |
| v1 targets 6227197, seeds 1-3 | 0.41775 ± 0.01854 | 0.35060 ± 0.02154 | 0.57425 ± 0.03066 |
| Run A 6240405, seeds 1-3 | 0.41779 ± 0.01864 | 0.35024 ± 0.02156 | 0.57498 ± 0.03065 |
| Run B 6240404, seeds 1-3 | 0.41938 ± 0.01776 | 0.34208 ± 0.02004 | 0.60368 ± 0.03119 |
| Incumbent 6156679 + 6193075, five seeds each | 0.42098 ± 0.01896 | 0.34470 ± 0.01998 | 0.62369 ± 0.03331 |
| 50% incumbent + 50% Run A | 0.43512 ± 0.01856 | 0.36248 ± 0.02092 | 0.61513 ± 0.03186 |
| 50% incumbent + 50% Run B | 0.42982 ± 0.01793 | 0.35288 ± 0.01960 | 0.62219 ± 0.03197 |
| PARaBra every-state (one fit) | 0.43848 | 0.37635 | 0.56716 |

Run B's seeds score 0.42394, 0.41250 and 0.39986 on all rows.

**Disposition, the December 22 rule as the script applies it.**
- **Run A.** Standalone against the incumbent: −0.00320 [−0.02718, +0.02043]. The
  blends at 0.1, 0.25 and 0.5 give +0.00510 [+0.00255, +0.00828], +0.01078
  [+0.00434, +0.01861] and +0.01414 [+0.00144, +0.02875]. All three meet the ensemble
  criterion, and the script printed **KEEP for ranking study**. Standalone against
  matched control, descriptive: all +0.01630 [−0.00425, +0.04594], new +0.03518
  [+0.01353, +0.06896], known −0.04891 [−0.07790, −0.02510].
- **Run B.** Standalone against the incumbent: −0.00161 [−0.02371, +0.01822]. The
  blends give +0.00322 [+0.00121, +0.00577], +0.00674 [+0.00164, +0.01293] and
  +0.00884 [−0.00168, +0.02054]. Weights 0.1 and 0.25 meet the ensemble criterion, and
  the script printed **KEEP for ranking study**. Standalone against matched control,
  descriptive: all +0.01789 [−0.00169, +0.04314], new +0.02703 [+0.00538, +0.05763],
  known −0.02020 [−0.04285, +0.00268].

Neither standalone meets the standalone criterion. Both are retrospective 2024
development results.

**Registered descriptive results.** Paired differences between two jobs use
`average_checkpoints.py --control-job` with an environment bootstrap, conditional on
the trained ensembles. Outputs: `megasem_targets_v2_20261227/vs_6227197/` and
`two_target_20261227/vs_6240405/`.
- **Run A against 6227197:** all +0.00004 [−0.00063, +0.00072], new −0.00036
  [−0.00112, +0.00036], known +0.00073 [−0.00026, +0.00186]. The v1 offset had no
  effect on ranking. The 12-24 ranking result stands, and only its calibration was
  invalid.
- **Run B against Run A:** all +0.00159 [−0.00671, +0.00896], new −0.00815 [−0.01687,
  +0.00035], known +0.02871 [+0.02195, +0.03615].
- **Against PARaBra's every-state predictions,** resampling environments and the run's
  seeds:
  - Run B: all −0.01909 [−0.04513, −0.00093], new −0.03427 [−0.06213, −0.01275],
    known +0.03654 [+0.00345, +0.06628]. It is ahead in 6 of 22 environments on all
    rows.
  - Run A: all −0.02072 [−0.03924, −0.00724], new −0.02612 [−0.04936, −0.00852], known
    +0.00777 [−0.02303, +0.03451].
- **Raw epoch-400 env-MSE,** mean over seeds (seed SD), split per environment:

| Job | Env-MSE | Bias² | Within | Mean bias (Mg/ha) | SD ratio |
|---|---:|---:|---:|---:|---:|
| Matched control 6156679 | 12.927 (1.099) | 9.118 | 3.808 | −0.61 | 0.97 |
| v1 targets 6227197 | 65.861 (4.520) | 62.542 | 3.319 | +6.83 | 0.73 |
| Run A 6240405 | 12.014 (0.135) | 9.111 | 2.903 | −0.61 | 0.54 |
| Run B 6240404 | 12.580 (0.126) | 9.192 | 3.388 | −0.65 | 0.87 |

  Centering restored the environment-level calibration to control's. Run A's
  within-environment error is lower because its predictions are shrunken like its
  targets (SD ratio 0.54).
- **Similarity to PARaBra,** mean within-environment r over 22 environments:
  prediction r is 0.741 for control, 0.841 for Run B and 0.867 for Run A (v1: 0.867);
  error r is 0.773, 0.858 and 0.883.

Also computed, not registered: an equal average of control and Run A (three seeds
each) scores 0.42300 all, 0.34440 new and 0.61690 known. The rebuilt ensembles
reproduce the analyses' env-PCC to 4.5e-5. Script and outputs:
`two_target_20261227/descriptive/` (`compare_12_27.py`, `similarity.csv`,
`versus_parabra.csv`, `calibration_epoch400.csv`, `run.log`).

**Expectations against results.**
- **Run A:** ranking within 0.01 of 6227197 (observed +0.00004). Env-MSE near 12.9
  (12.0), with bias² near 9.1 (9.11). As expected.
- **Run B:** new hybrids between 0.315 and 0.351 (0.342), and all rows between 0.40
  and 0.435 (0.419), as expected. Known hybrids came in below the expected 0.62
  (0.604). It did not reach the blend (0.435).

**Reading.**
- **The offset was a calibration defect only.** The MegaSEM-target ranking result
  (new +0.035, known −0.049) is what fitted values do.
- **One model with both targets interpolates rather than combines.** Against Run A it
  wins back 0.029 on known hybrids, loses 0.008 on new ones, and ties on all rows. With
  one training run it comes within 0.004 of averaging its two parents (0.419 against
  0.423).
- **The 0.435 blend comes mostly from the incumbent's ten-model ensemble, not from
  combining targets.**
- **The gap to PARaBra is new hybrids.** Every neural model is ahead on known hybrids
  and behind on new ones (Run B −0.034), and none reaches the teacher on new hybrids
  (best 0.3625, the blend). The student trains on teacher values only for the 4,933
  training hybrids. 959 of the 1,063 hybrids in the 2024 template are not among them,
  although the fit already gives the teacher's values for every genotyped hybrid in
  every fitted environment.

**Next, not registered.**
1. Add teacher values for unobserved genotyped pairs (including the 2024 hybrids in
   the training environments) as second-target-only rows. This uses test genotypes
   but no 2024 yields, as the kernel methods do. It needs a user decision, because it
   moves the student closer to a copy of PARaBra.
2. Forward folds with fold-specific fits, for any generalization claim. The ablation
   found the coupling inactive on history (−0.0097).
