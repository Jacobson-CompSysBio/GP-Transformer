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
