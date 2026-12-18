# GP-Transformer development plan and Decision Log (code repo)

> **Status (2026-11-11).** Moved here from the repo-root `AGENTS.md`. The plan of
> record is now the publication plan in [`/AGENTS.md`](../AGENTS.md); the 0.45 goal
> below was retired by the 2026-11-04 pre-registered decision. This file still holds
> the operating principles (§1) and the **append-only Decision Log (§4)**: keep
> pre-registering experiments in §4.
>
> **Scope.** This was the development plan of record for the **code** repo
> (`research/phenotyping/gp-transformer`). It is *not* the paper-repo reconciliation
> file (`latex/gxe-transformer-paper/AGENTS.md`), which governs the thesis chapter.
> This file supersedes the earlier scale-fix / attention-pool / uncertainty-weighting
> phased plan: the scale problem is now handled by the affine-calibration head, and
> mean-pooling has already been replaced by CLS pooling. The remaining objective is
> the headline metric.
>
> **Goal.** Surpass the competition-winning **0.45** macro env-PCC on the G2F 2024
> test set (currently 6th), and tighten absolute-scale RMSE as a secondary metric.
> **Baseline of record:** env-avg PCC **0.42321**, env-MSE **55.42457**, run
> `…_j4227430` on `origin/affine-shift`.
>
> **Canonical best config (do not lose this).** FullTransformer, unified sequence
> `CLS + 2024 markers + 702 env = 2727` tokens; 1 transformer block, 4 heads, 256d;
> MoE 8 experts / top-2 + shared, aux 0.01; env-contrastive `mode=e`, w 0.1, τ 0.5;
> affine calibration (`calibration_mode=env_affine`); `envpcc` loss; LEO val 15%;
> env-stratified batching `MIN_SAMPLES_PER_ENV=32`; GBS 8192 / microbatch 256 over
> 4×8 GPUs; AdamW lr 1e-4→1e-5 cosine (warmup ~5 ep, horizon ~400 ep), wd 1e-5,
> dropout 0.15, seed 1.

---

## 0. Ground truth the plan must respect

Two diagnostics from this repo condition everything below. Re-read
`scripts/analyze_holdout_strategies.py`, `scripts/analyze_val_failure.py`, and
`scripts/fit_decomposition.py` before proposing changes.

1. **The test is a novel-cross + novel-year problem.** 2024 is ~90% novel hybrids
   (novel parent1 × *known* tester, mostly PHP02 / LH287) in 100% novel environments.
   Clearing 0.45 requires (a) parental **combining ability** that transfers to unseen
   crosses and (b) weather generalization to a new year — not raw capacity. The fact
   that the best model is **one block deep** is the strongest evidence that we are
   input/objective-bound, not parameter-bound.

2. **No current validation scheme tracks 2024.** LEO measures spatial interpolation
   with *known* hybrids; a 2023 holdout measures temporal extrapolation with *known*
   hybrids. Neither measures novel-hybrid × novel-year. **Until this is fixed, a flat
   result is unmeasurable, not negative.** This is why Phase 0 gates the plan.

---

## 1. Operating principles — *what we do when a change doesn't work*

The honest answer to "should changes that don't work just be dropped?" is **no, not
by default.** The right action depends on *why* it failed and *what kind of change*
it was. Dropping everything that doesn't immediately move 0.42→0.45 would discard
correctness fixes, throw away informative null results, and overfit the roadmap to a
metric we currently can't even measure reliably.

### 1.1 Pre-register every experiment

Before running, write three things into the **Decision Log** (§4):

- **Metric & estimator** — which number, measured on which split, averaged over how
  many seeds/folds (never a single seed; see §1.4).
- **Success bar** — the delta that counts as a win, stated *before* seeing results.
  Default bar: **+0.005 env-PCC over baseline, exceeding the seed-ensemble's ±1σ
  band.** A change inside the noise band is not a win, no matter how principled.
- **Pre-committed action for each outcome** — what KEEP / ITERATE / PARK / CUT means
  for *this* change (definitions below). This prevents post-hoc rationalization
  against a noisy validation signal.

### 1.2 Classify the change — different classes have different bars

| Class | Examples in this plan | Bar to keep | Default if it fails the bar |
|---|---|---|---|
| **Correctness fix** | cross-GPU env-PCC stats; per-feature tokenizer (identity currently lives only in positional code) | *Principled correctness alone.* Keep even if headline is flat. | **KEEP** — do not revert to a known-worse implementation because a noisy metric didn't reward it. Log as variance-reduction. |
| **Additive-information feature** | temporal weather / envirotyping; parent embeddings; dual additive+dominance channel | Clears the success bar | **PARK behind a flag** + document the null. Do not delete. May only pay off once a later phase can use it (e.g. weather needs depth to exploit). |
| **Architecture-family swap** | Perceiver latent bottleneck; Mamba tracks; factorized cross-attention G×E | Clears the bar *and* the gain justifies added complexity/compute/maintenance | **CUT.** Complexity must earn its keep; unrewarded architecture is debt. |
| **Pretraining scheme** | marker MLM; cross-modal CLIP | Improves the *fine-tuned* metric, not just the pretext loss | **PARK** the recipe, keep the checkpoint if cheap to retain; revisit if the encoder is reused. |

### 1.3 The four decisions

- **KEEP** — meets its bar (or is a correctness fix). Merge behind a documented flag;
  set as a default only after it survives a re-run on a second seed set.
- **ITERATE** — partial signal, or a plausible implementation bug, or the success bar
  was nearly met. Allowed **at most two** iteration rounds before it must resolve to
  KEEP / PARK / CUT. This cap exists to stop infinite tuning against noise.
- **PARK** — properly measured, genuine null/regression, but the idea may interact
  with later phases. Keep the code behind a flag, write the null result in §4, move
  on. Parked items are re-evaluated once at the end of the phase that could unlock
  them.
- **CUT** — measured null/regression with no plausible future interaction, *or* a
  positive that isn't worth its complexity. Remove from the trunk; the Decision Log
  entry is the record.

### 1.4 Separate signal from noise *before* deciding

Because the validation signal is weak (§0.2), no decision is made on a single run.

- **Always seed-ensemble** (≥3 seeds) and report mean ± σ. The success bar is defined
  relative to this band.
- **Change one thing at a time.** Composite changes that move the metric must be
  decomposed by ablation before any component is credited.
- **Inconclusive ≠ negative.** If a change lands inside the noise band *and* Phase 0
  validation still doesn't track 2024, the result is **inconclusive** — you learned
  nothing about the change, only about the measurement. Do not KEEP or CUT on an
  inconclusive result; fix measurement or escalate to the ensemble (§Phase 5) and
  re-test.

### 1.5 Negative results are results

Every PARK/CUT gets a one-paragraph Decision Log entry: hypothesis, what was built,
how measured, outcome, and *why* (mechanistic guess). These entries are thesis
material — a rigorous account of what does **not** move G×E prediction on this
dataset is a legitimate contribution, and it is the backbone of the fallback in §3.

### 1.6 Risk ordering of the roadmap

The phases are deliberately ordered **cheap/high-confidence first, expensive/
speculative last.** If the compute or calendar budget runs out mid-plan, the safe
wins (turn on parent embeddings, fix the tokenizer, fix the env-PCC gradient) are
already banked, and only the speculative architecture work is lost.

---

## 2. Development plan (phased)

Each phase states a **hypothesis**, what to **build**, the **pre-registered bar**,
**if it fails**, and the **keep/cut default**. Phases are gated: do not start *n+1*
until *n*'s decisions are logged.

### Phase 0 — Make the result measurable (PREREQUISITE; blocks everything)

- **Hypothesis.** A validation scheme that mimics 2024 (novel parent1 × known tester,
  novel year) will rank configs more faithfully than LEO, and a seed/fold ensemble
  harness will let us read small deltas through the noise.
- **Build.** (1) **Cross-Tester / Leave-Year-and-Genotype-Out (LYGO)** validation:
  hold out hybrids whose parent1 is unseen but whose tester is in {PHP02, LH287}, in a
  held-out year — the only split that matches the 2024 genetic+temporal task (see
  Strategy D in `analyze_holdout_strategies.py`). (2) A **seed-ensemble + fold harness**
  that reports mean ± σ for any config in one command. (3) Keep LEO as a secondary
  diagnostic, not the selector.
- **Bar.** Validation–test rank correlation across a handful of known runs visibly
  better than LEO's; harness produces ±σ bands automatically.
- **If it fails.** If no holdout tracks 2024 (a real possibility per the diagnostics),
  fall through to **ensemble-over-configs** as the selection-free strategy (Phase 5)
  and treat all single-config deltas as inconclusive.
- **Default.** KEEP (this is infrastructure; it stays regardless of headline).

### Phase 1 — Feature signal (highest expected value)

- **Hypothesis.** The 0.42→0.45 gap is dominated by *missing input signal*: season-
  aggregated covariates destroy timing-of-stress (the physical basis of G×E), and the
  most test-relevant feature — parental identity — is currently disabled.
- **Build.**
  1. **Temporal weather / envirotyping encoder.** Pull raw daily weather per
     environment from NASA POWER by (lat, lon, planting→harvest) — coordinates already
     exist in preprocessing. Compute biologically-meaningful series (GDD, VPD, ET0,
     P−ETP, FRUE; cf. EnvRtype) and encode the `(T_days, n_vars)` sequence (small
     temporal transformer or 1D-conv/SSM) into an env-temporal embedding concatenated
     with — or replacing — the aggregated covariates. **This is the single change most
     likely to clear 0.45 because it adds new information.** See §5.1.
  2. **Per-feature tokenizer (FT-Transformer style).** Replace the shared
     `nn.Linear(1, n_embd)` env projection and shared `vocab=3` marker embedding so
     feature/locus identity lives in *content*, not only in the sinusoidal code. See
     §5.2. *(Correctness fix — keep on principle.)*
  3. **Enable existing features.** Turn on `use_parent_embeddings` (P1/P2 GCA tokens —
     directly targets novel-cross transfer) and `use_dual_channel` (additive +
     dominance — dominance is hybrid vigor). Both are implemented and off in the best
     run; ablate each.
- **Bar.** Per change, +0.005 env-PCC over baseline beyond the ±σ band, on the Phase 0
  selector.
- **If it fails.** Weather null → **PARK** behind a flag (re-test after Phase 4 depth;
  a 1-block model may be unable to exploit a rich temporal embedding). Parent/dual-
  channel null → PARK + document (suggests GCA is already implicit in the marker
  tokens). Tokenizer is a correctness fix → **KEEP** regardless.
- **Default.** KEEP tokenizer; KEEP features that clear the bar, else PARK.

### Phase 2 — Objective & optimization (cheap, stabilizing)

- **Hypothesis.** The env-PCC gradient is computed on too-small effective batches and
  the auxiliary "contrastive" loss is weak; fixing both lowers gradient variance and
  sharpens within-env ranking.
- **Build.**
  1. **Differentiable cross-GPU env-PCC.** `utils/loss.py:envwise_pcc` uses *local*
     sufficient statistics ("no all-reduce to preserve gradients"); with microbatch
     256 and 32/env, each `r_e` is over ~32 samples on ~8 envs/GPU. All-gather the
     per-env stats `(count, Σx, Σy, Σxx, Σyy, Σxy)` with `torch.distributed.nn` (the
     gather is differentiable) and form `r_e` over the full 8192 batch. See §5.3.
     *(Correctness fix.)*
  2. **Fisher-z training ablation.** Keep plain macro-r for *reporting* (matches the
     metric), but test a Fisher-z'd *training* loss so a few near-±1 environments
     don't dominate the gradient.
  3. **Soft-rank auxiliary.** Add a small `envspearman` / ListMLE term (already have
     differentiable soft ranks) to the env-PCC objective.
- **Bar.** Lower run-to-run σ for (1); +0.005 for (2)/(3).
- **If it fails.** (1) KEEP regardless (correct gradient over a larger sample is the
  right computation). (2)/(3) CUT if flat — these are objective tweaks, not
  information.
- **Default.** KEEP (1); KEEP (2)/(3) only if they clear the bar.

### Phase 3 — Representation pretraining (leverages the full dataset)

- **Hypothesis.** The encoders are under-trained by a 0.42-PCC supervised signal;
  self-/cross-supervision on the *full* panel (incl. unlabeled inbreds) yields better
  initializations.
- **Build.**
  1. **Marker MLM.** BERT-style masked-dosage modeling (mask ~15% of loci, predict
     from context) on all genotypes, learning LD structure; fine-tune on yield. Uses
     data the supervised loss currently ignores — the "massive dataset" lever.
  2. **Cross-modal CLIP (G↔E).** Replace the current intra-modal kernel alignment with
     a genuine cross-modal InfoNCE: an observed plot `(genotype, environment)` is a
     positive pair; mismatched (genotype, env) pairs are negatives. This learns the
     G×E manifold directly (which genotypes thrive where). See §5.4. Pretrain encoders,
     then fine-tune.
- **Bar.** Improvement in the **fine-tuned** metric, not the pretext loss.
- **If it fails.** PARK the recipe; retain a checkpoint if cheap. A CLIP null is
  informative (the batch may lack enough shared genotypes across envs for useful
  negatives) — log it.
- **Default.** PARK unless fine-tuned metric clears the bar.

### Phase 4 — Architecture for depth (speculative; do last)

- **Hypothesis.** One block wins today because 2727 flat tokens under O(n²) attention
  make depth unaffordable/unstable; reducing the token burden unlocks depth that can
  finally exploit Phase 1–3 signal.
- **Build.**
  1. **Perceiver latent bottleneck.** Cross-attend 2727 inputs into 32–64 latents,
     run a deep stack on the latents, read out from a learned latent. Buys many layers
     of G×E mixing cheaply.
  2. **Factorized G×E.** Encode G and E separately; model interaction explicitly via
     cross-attention / FiLM (E modulates G) — mirrors `y = μ + E + G + G×E` from
     `fit_decomposition.py` and makes the interaction inspectable.
  3. **Mamba/SSM on the *ordered* tracks only.** Use selective SSMs on the **marker
     sequence** (real 1D order → LD; linear-time, enables depth over all 2024 markers)
     and on the **temporal weather** stream (§1). *Not* on the unordered env-feature
     set — SSMs exploit order the env tokens don't have.
- **Bar.** Clears +0.005 *and* the complexity is justified vs. the simplest config
  that matches it.
- **If it fails.** **CUT.** Architecture that doesn't pay for its complexity is debt.
- **Default.** CUT unless clearly justified.

### Phase 5 — Classical floor + blend (also the honest fallback)

- **Hypothesis.** A reaction-norm/GBLUP model captures linear G+E+G×E signal the
  transformer may under-fit; blending recovers a reliable fraction of a point and
  sidesteps config-selection.
- **Build.** A GBLUP / reaction-norm baseline (Jarquín-style EC×marker covariance,
  optionally enviromic kernels from EnvRtype) and an **ensemble** of the best
  transformer configs + the GBLUP, weighted on the Phase 0 selector (or simple
  averaging if nothing tracks). This is the selection-free strategy flagged as
  "Strategy F" in `analyze_holdout_strategies.py`.
- **Bar.** Ensemble env-PCC ≥ best single model + its σ.
- **If it fails.** Ensembling rarely *hurts* macro-PCC; if it does, fall back to the
  single best calibrated model.
- **Default.** KEEP the blend as the submission artifact.

---

## 3. If the full plan does not reach 0.45

The plan is built to be **robust to its own failure.** Two backstops:

1. **A reliable floor.** Phase 5 (ensemble + GBLUP blend) almost always recovers a
   fraction of a point over any single model, and the affine-calibration head already
   secures competitive RMSE independently of PCC. So the *downside* is bounded near
   the current 0.42, not below it.

2. **A defensible thesis result either way.** If 0.45 proves out of reach after the
   roadmap, the contribution becomes a **rigorous characterization of why** — the
   validation–test structural mismatch (§0.2) and the novel-cross combining-ability
   ceiling (§0.1), backed by `analyze_holdout_strategies.py` /
   `analyze_val_failure.py` and the full Decision Log of measured nulls (§1.5). "Here
   is the barrier and what it would take to break it" is a legitimate, publishable
   outcome, and the literature (§6) supports that combining-ability + high-resolution
   envirotyping is the established lever. Hitting the number is the goal; explaining
   the number is the fallback — and both are wins.

**What is *not* an acceptable response to failure:** silently deleting parked
features, tuning hyperparameters against a non-tracking validation set until the
metric happens to move (that is fitting noise), or reporting a single lucky seed.

---

## 4. Decision Log (append-only)

> One entry per experiment. Template:
>
> ```
> ### YYYY-MM-DD — <short name>  [KEEP | ITERATE | PARK | CUT]
> Class:        correctness-fix | additive-feature | arch-swap | pretraining
> Hypothesis:   …
> Built:        … (commit / flag)
> Measured:     split, #seeds, mean ± σ vs baseline 0.42321
> Outcome:      Δenv-PCC = …  (in/out of noise band)
> Decision +    KEEP/ITERATE/PARK/CUT because …
>   rationale:  (mechanistic guess if null)
> ```

### 2026-10-29 — Phase 0: novel-hybrid inner selector vs LEO on cohort CV00  [PRE-REGISTERED]
Class:        correctness-fix (measurement)
Hypothesis:   LEO picks checkpoints that memorize known hybrids. A second inner cell made of
              held-out hybrids (whole parent1 groups) in held-out envs, carved from each fold's
              training pool, tracks outer new-cross accuracy and picks better checkpoints.
Built:        branch `cv00-cohort` (VAL_SCHEME=backtest, INNER_HOLDOUT_PARENT1_FRAC=0.15, inner
              LEO 15% of envs). Both selectors are tracked on one trajectory, so the comparison
              is paired; outer audit every 25 epochs (never a selector).
Already seen: job 5784462 (seed 1, plain LEO): outer new-cross PCC fell while LEO rose in 4/5
              folds. That motivated this entry and does not count toward it.
Measured:     cohort CV00 v1 folds (data/results/cohort_cv00/v1), control recipe, seeds 1-3
              (15 runs). Metric: macro env-PCC on outer new hybrids at each selector's checkpoint,
              averaged over seeds, then uniformly over the 5 folds. 2024 is not scored.
Success bar:  "Selection is functioning" requires all three:
              1. novel-selected mean >= LEO-selected mean + 0.01, and novel >= LEO in >= 4/5
                 folds (seed means);
              2. mean gap from novel-selected to best audited outer checkpoint <= 0.02;
              3. seed-mean Spearman(inner novel, outer) over audit points > 0 in >= 4/5 folds.
Actions:      all met -> KEEP the novel selector as the backtest default and for picking the final
              2024 model's epoch; start the architecture phase, judged on novel-selected CV00 plus
              audit-curve shape. Bar 1 met, 2 or 3 not -> ITERATE (max 2 rounds), e.g. a
              year-block inner holdout. Bar 1 not met -> an inner split alone cannot fix selection;
              architecture work still proceeds, with recipes compared at fixed epoch budgets chosen
              leave-one-cohort-out.
Side reads:   - Marker-mask pilot (MARKER_MASK_PROB=0.2, seed 1, 5 folds) is exploratory: no
                KEEP/CUT from one seed. Read whether the outer curve still falls after ~50
                epochs, and its novel-selected score vs control seed 1.
              - Ridge blend on the 15 control runs (within-env z-scores, w = 0.5, untuned): if it
                beats both novel-selected transformer and ridge by >= 0.01 on the fold mean, the
                ridge-anchored design goes first in the architecture phase.
Outcome:      (2026-10-29, 14/15 control runs: cohort_2014_2015 seed 3 hung at startup on a bad node,
              RSMI mutex; rerun job 5794956. No bar can flip on that run.)
              Final, 15/15 (adds rerun 5794956): novel-selected 0.1132 vs LEO-selected 0.1107, per-run
              audit-best 0.1432 (gap 0.030), blend w = 0.5 0.1484. Verdicts unchanged.
              Bar 1 FAIL: novel-selected 0.1117 vs LEO-selected 0.1100 (+0.002; bar +0.01); novel >= LEO
              in 4/5 folds.
              Bar 2 FAIL: per-run audit-best 0.1421, gap 0.030 (bar <= 0.02).
              Bar 3 FAIL: seed-mean Spearman(novel, outer) > 0 in 3/5 folds (0.66, 0.01, 0.19, -0.17,
              -0.45).
              Why: seed-mean outer curves are nearly flat after epoch 25 (each fold moves 0.01-0.045
              from epoch 25 to 400: down in 2014-15, 2020-21, 2022-23; up in 2016-17). Every epoch rule
              lands at 0.110-0.117: LEO 0.110, novel 0.112, LOCO fixed epoch 0.111 (picks 25 in 4/5
              folds), fixed epoch 25 0.117. The seed-mean-curve oracle is 0.130; the per-run audit max adds
              ~0.012 of max-over-noise, so bar 2's reference was biased high. Rank-tracking a near-flat
              curve (bar 3) mostly measures noise.
              Side reads: ridge blend w = 0.5 is 0.1475 vs ridge 0.1261 and novel-selected 0.1117, beating
              both in 4/5 folds -> TRIGGERED. Mask 0.2 vs control, seed 1 paired: novel-selected 0.1202 vs
              0.1167; outer fold mean +0.013 at epoch 50 (up in 5/5 folds), but the curve still falls after
              epoch 50-75; blend 0.1540 vs 0.1509. Exploratory only.
Decision +    Per pre-registration (bar 1 not met): the novel selector is not adopted; it stays logged.
  rationale:  The architecture phase compares recipes at a fixed epoch budget chosen leave-one-cohort-out,
              ridge-anchored design first (blend side read). Selection is not the bottleneck: the best
              possible epoch choice adds ~0.018 over any selector, the untuned blend adds +0.036. Open
              confound: the outer peak (epoch 25-50) comes before the contrastive loss switches on
              (CONTRASTIVE_WARMUP_EPOCHS=50), so the later decline may be the contrastive term rather than
              memorization.

### 2026-10-30 — Diagnostic: env-contrastive loss off on cohort CV00  [PRE-REGISTERED]
Class:        diagnostic (objective ablation)
Hypothesis:   The env-contrastive term (on at epoch 50, full weight by 100) causes the outer decline
              after the epoch 25-50 peak. Without it, outer new-cross PCC holds or rises through the run.
Built:        no model change: CONTRASTIVE_MODE=none on cohort_backtest.slurm. 400 epochs with
              EARLY_STOP=400 keep the control's 400-epoch cosine horizon. Scored with
              scripts/loco_fixed_epoch.py.
Measured:     cohort CV00 v1, seeds 1-3 (15 runs) vs the 15 Phase 0 control runs on the same epochs
              (0-375, same LR schedule). The seed also sets the inner split, so seeds pair. 2024 is not
              scored.
Reference:    control LOCO fixed-epoch score 0.1117 (per seed 0.124 / 0.099 / 0.112); fold-mean outer
              change from epoch 50 to 375 is -0.010 (down in 4/5 folds).
Reads:        1. Decline: fold-mean outer change 50 -> 375 >= 0, and >= 0 in >= 4/5 folds -> the
                 contrastive term drives the decline.
              2. Level: LOCO score >= control + 0.005, with all 3 paired per-seed differences > 0 ->
                 removing the term helps new-cross accuracy. (With 3 seeds, the per-seed rule stands in
                 for the ±σ band.)
              3. Descriptive: does inner novel still rise after epoch 25 while outer stays flat?
Actions:      Read 2 met -> KEEP contrastive off as the CV00 control for the architecture phase.
              Read 1 met, 2 not -> PARK: the decline is contrastive-driven but the fixed-epoch score does
              not move; the control stays as is. Neither -> the contrastive term is not the issue; the
              ridge-anchored work targets memorization and year-specific learning.
Outcome:      (2026-11-03, 14/15 runs: cohort_2016_2017 seed 3 died at epoch 106 on an NCCL broadcast
              timeout, rank 0 stalled; rerun job 5842367. Paired on the 14 shared (fold, seed) runs.)
              Final, 15/15 (adds rerun 5842367): LOCO 0.1116 vs control 0.1117 (-0.0002; per seed -0.0001 /
              +0.0000 / -0.0004). Verdicts unchanged.
              Read 1 FAIL: outer change 50 -> 375 is -0.012 (>= 0 in 1/5 folds); control on the same runs
              -0.012.
              Read 2 FAIL: LOCO 0.1099 vs control 0.1101 (-0.0002; per seed -0.0001 / +0.0000 / -0.0005).
              Read 3: novel still rises 0.206 -> 0.242 from epoch 25 to 175 while outer goes 0.116 ->
              0.113 -> 0.104 by 375, as in the control.
              Also: the trajectories match the control to GPU nondeterminism before epoch 50 (max per-run
              |d outer| 0.0004 at epoch 25), and the fold-mean outer curves never differ by more than
              0.001 after the term switches on. At weight 0.1 the env-contrastive term is effectively
              inert. Because the two recipes are near-identical, this pair cannot test whether val_novel
              ranks recipes.
Decision +    Neither read met: the contrastive term is not the cause of the post-epoch-25 plateau or
  rationale:  decline. Control unchanged (dropping the term would be equivalent). The ridge-anchored work
              targets memorization and year-specific learning.

### 2026-11-03 — Do known-tester single-year folds rank transformer vs ridge like 2024?  [PRE-REGISTERED]
Class:        measurement (validation design)
Why:          Two-year cohorts rank models opposite to 2024: ridge 0.126 > transformer 0.113 on the
              cohorts, but transformer 0.423 >> ridge 0.04 on 2024 (novel-only 0.355 vs -0.08; earlier
              probe, same ridge recipe). The cohorts mostly hide the tester (median train rows of the
              new hybrid's tester: 608 / 8 / 4,276 / 487 / 0), while 2024 is new parent1 x well-known
              tester (median 8,937; PHP02 54%, LH287 39%). The ridge-anchored plan is withdrawn until a
              validation scheme agrees with 2024 on this comparison.
Hypothesis:   Single-year folds restricted to new hybrids whose tester has >= 1,000 train rows
              reproduce 2024's ranking (transformer >> ridge).
Built:        build_cohort_folds.py --cohorts 2014-2014,2015-2015,2016-2016,2019-2019
              --min-tester-train-rows 1000 -> data/results/known_tester_cv00/v1 (year_2014: 11 envs,
              year_2015: 22, year_2016: 10, year_2019: 24; 7,506 held-out rows). Later years have almost
              no new hybrids (hybrids are grown two years running). Ridge: cohort_ridge_baseline.py.
              Transformer: control recipe, 400 epochs, seeds 1-3 (12 runs).
Known gap:    parent1 is seen in training for 25-77% of these held-out rows vs 19% in 2024, so these
              folds are easier on the parent1 side.
Measured:     macro env-PCC on held-out new hybrids, seed means, uniform over the 4 folds.
              Primary: transformer at its LEO-selected checkpoint (how the 0.423 baseline was selected).
              Also reported: novel-selected, and LOCO fixed epoch (leave-one-fold-out over 4 folds).
              Descriptive: the same comparison on rows whose parent1 is unseen in training.
              2024 is not scored.
Bar:          "Ranks like 2024" = transformer (LEO-selected) fold mean >= ridge + 0.05 AND transformer >
              ridge in >= 3/4 folds. (2024's gap is +0.38; this asks for a fraction of it.)
Actions:      Met -> first validation that agrees with 2024 on a known comparison. Next: check rank
              agreement on past configs with known 2024 scores (AGENTS Phase 0 bar) before using these
              folds for model decisions. Not met (including a gap in (0, 0.05) or 2/4 folds) -> no
              2024-like validation exists in this data: switch to the selection-free path (Phase 5:
              robust defaults + ensemble over configs), the external dataset for generalization claims,
              and a paper framed around the validation-test mismatch.
Outcome:      (2026-11-04, 12/12 runs.) Bar FAIL: transformer LEO-selected 0.0857 vs ridge 0.1401 (-0.054;
              bar +0.05); transformer > ridge in 1/4 folds (2014 0.066 vs 0.083; 2015 0.130 vs 0.165;
              2016 -0.006 vs 0.205; 2019 0.153 vs 0.107). Also novel-selected 0.0897, LOCO fixed epoch
              0.0700. Without the thin 2016 fold (10 envs) it is a tie, 0.116 vs 0.118 (post hoc), not
              2024's dominance.
              Descriptive, unseen-parent1 rows: LEO-selected 0.123, novel-selected 0.134, ridge 0.157;
              transformer ahead only in 2019 (0.281 vs 0.223).
              Curves match the cohorts: outer peaks at epoch 25 (0.099), then 0.085 while LEO keeps
              rising.
              Already known, not new scoring: the past selector audit (jobs 4950736-38, older affcal
              recipe trained around LYGO holdouts) has 2024 at 0.28-0.29 after one epoch and 0.29-0.35
              later. On the folds, one epoch gives 0.04-0.06 and training reaches 0.10-0.12. So most of
              the gap to 2024 exists before the model has trained: something about 2024 is easy in a way
              these folds are not. Those runs also sit well below the 0.423 baseline of record, a single
              run on a branch that predates the column-shift bug (same v2 data). Current code has not
              been scored on 2024.
Decision +    Per pre-registration: not met. No 2024-like validation found in this data. Do not use
  rationale:  two-year cohorts or known-tester years to choose models for 2024. Ridge-anchored plan stays
              withdrawn. Move to the selection-free path, the external dataset for generalization claims,
              and a paper framed around the mismatch. Open question: what makes 2024 score 0.28 after one
              epoch.

### 2026-11-04 — Diagnostic: what makes 2024 easy?  [EXPLORATORY; uses 2024 yields, no model selected]
Class:        diagnostic (test-set structure). Found by looking at 2024, so post hoc throughout.
Built:        scripts/analyze_test_structure.py -> data/results/test_structure/ (test_structure.csv,
              per_year.csv). Heterozygosity (het) = genome-wide share of heterozygous markers.
Correction:   Additive ridge on 2024 is 0.205 on all rows and 0.056 on new hybrids with current code, not
              the 0.04 / -0.08 of an earlier probe whose code is gone. The entries above that cite 0.04
              are wrong on that number. On new hybrids, the like-for-like comparison with the folds, the
              transformer still leads (0.285-0.350 vs 0.056), so the known-tester bar result stands.
              Non-additive classical models are not behind on 2024: iRF 0.346, collaborator GBLUP 0.330.
Findings:     1. Rows the folds exclude: known/check hybrids (12% of 2024 rows) add +0.07 to the
                 transformer (0.350 -> 0.420) and +0.15 to ridge.
              2. Heterozygosity: het alone, nothing fitted, scores 0.243 on 2024 new hybrids vs a mean of
                 0.10 on the folds (-0.04 to 0.20). Its sign is positive in every training set. Within-env
                 het SD is 0.034 in 2024 vs 0.018-0.023 in 2016-2023. Transformer predictions correlate
                 +0.70 with het on 2024 new hybrids. Across the 10 held-out sets the transformer's score
                 tracks pcc_het (Spearman 0.72) and ridge's does not (-0.08), which is a plausible reason
                 the transformer-vs-ridge ranking flips between sets (folds overlap; descriptive only).
              3. Unexplained: beyond het, the transformer's partial correlation with yield is 0.16-0.25 on
                 2024 new hybrids vs a mean of 0.07 on the folds. Hybrid ranking repeatability is not the
                 reason: pairwise env r on 2024 new hybrids is 0.226, within the folds' 0.099-0.284.
              4. New reference: ridge + het (untuned within-env z-score sum, no training) scores 0.324 on
                 all 2024 rows (0.243 on new hybrids) and beats the transformer on 8/9 folds (fold means
                 0.161 vs 0.111 on cohorts, 0.173 vs 0.086 on known-tester years).
              Whether het acts as heterosis or as a proxy for relatedness to the tester is untested.
Decision:     None pre-committed. Use ridge + het as the reference a model must beat on the folds.

### 2026-11-11 — Shared scorer and reference baselines  [REPORTING; uses 2024 yields, no model selected]
Class:        measurement (paper evaluation infrastructure; comps feedback, Chapter 3)
Built:        utils/scoring.py + scripts/score_predictions.py (one macro env-PCC / env-MSE, undefined
              envs scored r = 0, env x seed bootstrap, paired differences); scripts/reference_baselines.py
              (grand/site/oracle env means, tester mean, het-only, ridge, ridge + het on 2024 and all 9
              folds) -> data/results/reference_baselines/v1; existing saved 2024 predictions re-scored ->
              data/results/paper_eval/2024_existing_v1. Every previously recorded 2024 number reproduces.
Findings:     1. Ridge centering is a label-free choice that moves 2024 ridge from 0.205 (center on training
                 hybrids) to 0.052 (center on all hybrids; new hybrids 0.056 -> -0.069). Folds barely move
                 (cohort mean 0.121 vs 0.126). Default is now training-hybrid centering; ridge + het on 2024
                 is 0.324 all / 0.260 new (z-scores over all rows of each env; the 0.243 recorded above for
                 new hybrids standardized within the new-hybrid subset).
              2. Tester identity alone (tester_mean) scores 0.194 on all 2024 rows and 0.532 on known/check
                 hybrids, but -0.101 on new hybrids (defined in only 6/22 envs).
              3. MSE references on 2024: grand mean 10.88, site mean 8.92, oracle env mean 3.38. Collaborator
                 GBLUP/iRF 8.83/8.76 (barely below site mean); kernel linear_main 64.1; the j4227430
                 baseline-of-record env-MSE 55.4 is ~6x the site mean. Uncalibrated transformer outputs are
                 not on the yield scale (mean ~1.2-1.5 vs 10.8) and get no MSE.
              4. Paired, single seed, env bootstrap only: transformer j4968492 - ridge + het = +0.099
                 [0.071, 0.132] on all rows (21/22 envs), +0.096 [0.063, 0.133] on new hybrids (20/22).
                 Collaborator GBLUP - ridge + het on new hybrids -0.018 [-0.085, 0.056]. On folds ridge + het
                 still beats the transformer (Decision Log 2026-11-04), so the mismatch stands.
              5. j4227430 (0.42321, the baseline of record) has no saved predictions or checkpoint: it cannot
                 be re-scored or given an interval. j4968492 (0.42312) can, but ran inside the column-shift
                 bug window (2026-05-12 to 10-28) from an unrecorded branch.
Decision:     None pre-committed. Paper numbers come from scripts/score_predictions.py from now on; the
              publication plan and its open items are in /AGENTS.md.

### 2026-11-11 — Frozen recipe j4227430: reconstruction and CPU equivalence  [DONE]
Class:        correctness (reproducibility of the frozen recipe)
Source:       wandb run tkrp3xxb (j4227430), created 2026-03-21, git commit 08b0ee5 (branch affine-shift),
              launcher train.slurm@08b0ee5. Best LEO epoch 158 (val rank env-PCC 0.31793); early stop at 359;
              15 optimizer steps/epoch. Effective CCC weight peaked at 0.10: the draft manuscript's "0.05"
              is wrong. Saved under data/results/recipe_fingerprint/j4227430_v1/reference_wandb_tkrp3xxb/.
Built:        configs/paper_recipe_v1.env (every launcher variable), paper_2024.slurm,
              scripts/recipe_fingerprint.py, scripts/compare_val_curves.py. The recipe rebuilds j4227430's
              run name exactly on this branch.
CPU check:    scripts/recipe_fingerprint.py on 08b0ee5 vs cv00-cohort (worktree GP-Transformer-08b0ee5):
              IDENTICAL. Same LEO validation envs for seed 1; bit-identical train/val/test marker tokens,
              scaled env features, targets, env ids and row order; same parameter layout and seed-1 init;
              bit-identical rank/calibrated predictions and env embeddings, and equal envpcc, env-similarity,
              CCC, Huber and MoE losses on a fixed batch with shared weights; same first 15 sampler batches.
              Loop audit (code reading): LR schedule, AdamW, clipping, selection rule (max LEO rank env-PCC,
              ties to lower val loss), early stop (>200 epochs), contrastive ramp and seeding all match.
Differences:  all in the calibration terms (on from epoch 150; the frozen checkpoint is epoch 158).
              1. Ramp: cv00 reached each weight one epoch earlier. Fixed behind
                 CALIBRATION_RAMP_ZERO_AT_START (default off; on in the recipe).
              2. Loss order: cv00 added calibration before the contrastive term. Now after, as in 08b0ee5.
              3. Huber: cv00 used smooth_l1_loss; now F.huber_loss(delta=HUBER_DELTA), the 08b0ee5 call.
              4. Kept: cv00's CCC adds 1e-8 to its denominator (rounding level; equal to 8 decimals here).
              After the changes the fingerprint is still IDENTICAL.

### 2026-11-11 — Frozen recipe: GPU validation-curve equivalence  [PRE-REGISTERED]
Class:        correctness (reproducibility)
Hypothesis:   paper_recipe_v1 on cv00-cohort at seed 1 retraces j4227430's LEO validation curve.
Run:          sbatch --array=1 --export=ALL,RUN_EVAL=False paper_2024.slurm (training only; 2024 is not
              evaluated). Compared with scripts/compare_val_curves.py against the saved wandb history.
Metric:       max |val_loss/env_avg_pearson difference| over epochs 0-149 (before calibration starts);
              also reported: the epoch-0 difference, epochs 150-359, the best epoch and its value.
Bar:          equivalent if max |diff| over epochs 0-149 <= 1e-3. (The manuscript's two same-commit runs
              agreed to 4e-6 in final PCC, so 1e-3 allows GPU nondeterminism to compound.)
Actions:      Met -> the recipe is reproduced on this branch; pre-register and launch the 5-seed headline
              (paper_2024.slurm, seeds 1-5). Not met -> do not run 2024; bisect the loop (the CPU check
              already rules out data, model, init, losses and sampler), fix, and re-run this check. A best
              epoch different from 158 is reported but is not by itself a failure.
Outcome:      (2026-11-16; job 5904681_1, 57 min, wandb v4krz9xj, commit 5f12344 clean.) BAR MET.
              Max |diff| over epochs 0-149 = 0.00047 (first exceeds 1e-4 at epoch 16); epoch-0 diff 2e-6;
              epochs 150-359 max 0.00053. Same best epoch 158 (0.317960 vs 0.317932) and same stop epoch
              359. Per-epoch comparison: data/results/recipe_fingerprint/j4227430_v1/gpu_equivalence_5904681_1.csv.
Decision:     KEEP. This branch reproduces j4227430's training. Next: pre-register and launch the 5-seed
              headline.

### 2026-11-16 — Evaluation split frozen (v1)  [DONE]
Class:        measurement (paper disclosure; comps C1/C2)
Built:        scripts/freeze_evaluation_split.py -> configs/evaluation_split_v1.json (file hashes, LEO
              environments and counts for seeds 1-5, 2024 benchmark composition, fold hashes, protocol);
              docs/EVALUATION_SPLIT.md (roles and the ledger of every 2024-label use);
              scripts/list_2024_scored_runs.py -> data/results/evaluation_split_v1/wandb_runs_with_2024_scores.csv.
Facts:        The 9,486 benchmark rows equal the organizers' released observations; the 571 template rows
              without a released yield (all of SCH1_2024 plus 186 across 13 envs) were withheld by them, not
              filtered here. 385 of 450 wandb runs logged a 2024 score (2025-10-09 to 2026-10-27); j4227430
              ranks 2nd of 385 (median 0.339). Seed-1 LEO envs and counts match GPU run 5904681_1.
Rule:         From now on nothing is chosen on 2024. `freeze_evaluation_split.py --verify` must pass before
              any paper run.

### 2026-11-16 — Headline: frozen recipe on 2024, seeds 1-5  [PRE-REGISTERED]
Class:        final reporting (comps C3)
Run:          sbatch paper_2024.slurm (configs/paper_recipe_v1.env = j4227430's recipe; array tasks 1-5 =
              seeds 1-5; each trains, selects best_leo.pt on LEO, then scores 2024 once). Split verified
              against configs/evaluation_split_v1.json before submission.
Metric:       scripts/score_predictions.py on the 9,486 benchmark rows (22 envs): macro env-PCC seed mean
              with an env x seed 95% bootstrap interval (10,000 draws; undefined r = 0), seed SD and per-seed
              values; subsets all / new hybrids / known hybrids; env-MSE against site mean (8.92) and oracle
              env mean (3.38); paired differences vs ridge + het, het-only, tester-only, ridge, ORNL GBLUP,
              iRF and their ensemble, and the K_G+K_E kernel.
Reporting:    The result is reported whatever it is. Nothing is re-run, re-tuned or dropped because of a 2024
              score. A seed that fails for infrastructure reasons (node fault, NCCL timeout, walltime) is
              rerun with the same seed; that is decided from logs, before its 2024 score is looked at. If a
              seed cannot be completed, the headline states n_seeds.
Expectation:  stated before any result. j4227430 (seed 1, 0.42321) ranked 2nd of 385 scored runs, so the
              seed mean is expected to come in below it. Seed 1 here retraces j4227430 (validation curve
              within 0.00047), so its 2024 score also checks that the reported number reproduces.
Rank:         The retrospective position is computed from the seed mean and interval against
              docs/g2f_2024_official_ranking.csv, labelled retrospective, with the three-submission caveat.
Run log:      (2026-11-16, written from the training logs before any 2024 score was opened.)
              Job 5935151: all five tasks passed scripts/check_run_against_split.py (commit 2f01a98 clean,
              frozen LEO envs and row counts, y_test unread). No NaN, NCCL, OOM or traceback in any log.
              - Seeds 1 and 3 early-stopped and were evaluated: seed 1 best epoch 151 (LEO 0.31790,
                stopped 351; j4227430 picked 158 at 0.31793, a near-tie decided by GPU nondeterminism),
                seed 3 best epoch 357 (0.32286, stopped 557). Their 2024 files exist and stay unopened
                until all five seeds are in.
              - Seeds 2, 4 and 5 hit the 2 h walltime while still improving (best epochs 758, 725, 761 at
                ~117 min; ~9.2 s/epoch). Infrastructure failure under the rule above: rerun with the same
                seed. Their partial runs never reached evaluation, so no 2024 score exists for them.
              - 4-node jobs on the batch partition are capped at 2 h, and the node count is part of the
                recipe (global batch 8192), so paper_2024.slurm now asks for the extended partition with
                10 h (3000 epochs worst case is ~7.7 h). Extended runs one job per user at a time, so the
                three reruns go one after another. Nothing else in the launcher or recipe changed.

### 2026-12-08 — Environmental input ablation with aligned scoring [PRE-REGISTERED]

Compare `paper_recipe_v1` with real environmental features against the same
recipe with standardized environmental features set to zero. Run seeds 1–3
in both arms on the extended partition, using the frozen seed-specific LEO
splits. Each task selects its checkpoint by the highest LEO macro PCC of the
yield prediction, breaking ties by the lower validation loss, and then scores
2024 once. `ALIGNED_YIELD_SCORING=True` enables this checkpoint rule on both arms.

Use one mean yield pair per hybrid and environment, equal environment weighting,
and zero for undefined Pearson correlations. Report real-minus-zero PCC and
MSE differences on the full 2024 benchmark and on new and known hybrids, with
matched seeds and environment bootstrap uncertainty. Include ridge plus
heterozygosity as a ranking reference and the site mean for MSE. This is a
retrospective development comparison of the contribution of environmental
inputs to ranking and calibration. Report all completed seeds.

Submitted to `extended` on 2026-12-08 as Slurm arrays `6119749` (real) and
`6119752` (zero), seeds 1–3, four nodes and ten hours per task. The frozen
split verified before submission. The source commit and applied patch at
submission are in `logs/2024-env-ablation-aligned-20261208/`.

Run log:      (2026-12-09, from the training logs before any 2024 score was opened.) All six tasks
              completed with no NaN, NCCL, OOM or traceback lines. Seeds 1 and 3 early-stopped (best
              epoch real 300 / 718, zero 227 / 1415). Seed 2 reached the 3000-epoch cap in both arms
              (best epoch 2972 / 2997) within walltime. LEO macro PCC at the selected checkpoint,
              real / zero: 0.324 / 0.324, 0.371 / 0.364, 0.328 / 0.336.
Outcome:      (2026-12-09; scripts/score_predictions.py with seed pairing, align-val working tree ->
              data/results/paper_eval/env_ablation_aligned_v1.) 3 of 3 seeds per arm.
              2024 macro env-PCC, seed mean [env x seed 95% interval], real vs zero:
                all     0.368 [0.320, 0.415] vs 0.374 [0.322, 0.427]
                new     0.284 vs 0.291        known   0.597 vs 0.605
              Real - zero, seeds matched: all -0.006 [-0.016, +0.005], per seed -0.014 / -0.002 /
              -0.004, real better in 11/22 envs; new -0.006 [-0.020, +0.007]; known -0.008 [-0.023,
              +0.008]. Ridge + het: 0.324 all, 0.260 new, 0.474 known.
              Env-MSE: real 12.31, zero 10.99; grand mean 10.88, site mean 8.92, oracle env mean 3.38.
              Real - zero +1.32 (per seed +0.49 / +2.04 / +1.44). LEO env-MSE at the selected
              checkpoint shows no environmental benefit either (real / zero 14.3 / 13.7, 10.2 / 10.6,
              10.4 / 9.8).
              Read: environmental inputs add nothing to within-environment ranking, on 2024 or on LEO,
              and they make 2024 environment means worse than a constant prediction.
Diagnostics:  (post hoc; 2024 yields; no model selected; EVALUATION_SPLIT.md §4 row 10.)
              1. The rank output is additive in hybrid and environment. A two-way additive fit to each
                 real-arm RankPred leaves 3e-6 (s1) and 5e-6 (s3) of the within-env variance as hybrid x
                 env interaction. s2 (3000 epochs) leaves 6.5%, and removing it moves s2's score
                 0.367 -> 0.369. Zero-arm predictions are one value per hybrid by construction. With or
                 without environmental inputs, the model ranks hybrids with a per-hybrid genetic score.
              2. LEO validation measures only known-hybrid ranking: 99.8-99.9% of each seed's LEO
                 hybrid x env pairs have the hybrid in training, against 12.4% in 2024.
              3. The seed sets the 2024 score, and only through new hybrids. Known-hybrid PCC is
                 0.590-0.613 for every seed and arm. New-hybrid PCC is 0.33-0.35 / 0.29 / 0.23 for
                 seeds 1 / 2 / 3 in both arms. Within env, same-seed real and zero predictions
                 correlate 0.97-0.98 (s1, s3; 0.89 for s2), against about 0.8 across seeds. The seed
                 fixes the LEO environments (and so the training data), the initialization and the
                 batch order. These runs cannot separate the three (train.py passes leo_seed=args.seed).
              4. Better seeds track het more and also carry more signal beyond it. On 2024 new hybrids,
                 corr(prediction, het) is 0.72 / 0.58-0.66 / 0.60 for seeds 1 / 2 / 3, and the
                 het-residualized PCC is 0.21-0.24 / 0.16-0.17 / 0.10.
              5. The scorer's paired difference drew each model's seeds independently, which put the
                 real - zero interval at [-0.066, +0.051]. Matching seeds narrows it to
                 [-0.016, +0.005].
Decision +    1. This result is provisional. LEO chose its checkpoints, and LEO scores known-hybrid
  rationale:     ranking, where the seeds agree. It does not see new-hybrid ranking, which is where
                 the 2024 spread lies. The environmental-input ablation is the result the paper will
                 use, so it is re-run (same arms, matched seeds) once validation and 2024 are aligned.
                 The re-run uses the checkpoint rule that comes out of that alignment.
              2. Development comparisons pair seeds. Each configuration runs on the same seeds as its
                 comparator and is scored with seed_pairing = matched. score_predictions.py on
                 align-val now matches seeds by run name and reports per-seed differences; it warns
                 when two multi-seed models cannot be matched. Seed-to-seed spread (SD 0.04 on 2024,
                 0.05-0.06 on new hybrids) is reported with every mean and treated as a quantity to
                 explain, not noise to average away.

### 2026-12-09 — Genotype holdouts vs 2024: review of past attempts  [REVIEW; no new runs]
Why:          The 12-08 ablation shows the model ranks with a per-hybrid score, while LEO holds out
              only environments. That points toward holding out genotypes, which has been tried
              several times. Every attempt in the logs failed to track 2024:
              - LYGO parent1 + year holdouts for 2019 / 2020 / 2022 (selector audit, jobs 4950736-38,
                2024 scored every 50 epochs): Spearman(LYGO val, 2024) over epochs was +0.23 / -0.60 /
                -0.10. LYGO 2020 and 2022 fell during training (0.049 -> 0.030, 0.155 -> 0.042), while
                2024 held or rose (0.287 -> 0.295, 0.289 -> 0.320).
              - Cohort CV00, new hybrids in held-out two-year cohorts (2026-10-28 to 11-03): it ranks
                transformer vs ridge opposite to 2024. On the cohorts ridge leads, 0.126 vs 0.113; on
                2024 new hybrids the transformer leads, 0.29-0.35 vs 0.056.
              - Novel inner cell, whole parent1 groups held out inside each fold (2026-10-29 entry):
                the selector gate failed all three bars. The cell kept rising (0.206 -> 0.242) while
                outer new-cross accuracy fell.
              - Known-tester single-year folds, new hybrids whose tester has >= 1,000 training rows
                (2026-11-03 entry): transformer 0.086 vs ridge 0.140, again the opposite of 2024.
              - PHP02 same-tester proxy and hybval runs (March 2026): 5 runs scored on 2024
                (0.346-0.412), but no tracking test was recorded.
              Common pattern:
              - Held-out historical new hybrids mostly score 0.03-0.15 (LYGO 2019 is the exception,
                at 0.31), and in most folds they peak early in training.
              - 2024 new hybrids score 0.23-0.35, and het alone scores 0.24 on them, against about
                0.10 on the folds.
              - 2024's within-env het SD (0.034) exceeds that of every year from 2016 to 2023
                (0.018-0.023).
Conclusion:   Holdouts defined by name (parent1, tester, cohort, year) do not reproduce what drives
              2024 new-hybrid ranking, so alignment needs a different approach. That question is
              open. The environmental-input ablation waits for it (12-08 entry, decision 1).

### 2026-12-09 — Where the seed spread comes from: LEO split x initialization  [PRE-REGISTERED]
Class:        diagnostic (validation design)
Why:          In the 12-08 ablation the seed set 2024 new-hybrid PCC (0.33-0.35 / 0.29 / 0.23 for
              seeds 1 / 2 / 3, the same in both arms) while known-hybrid PCC stayed at 0.59-0.61.
              The training seed fixes three things at once:
              - the LEO environments, which set both the training data and the validation set
                that picks the checkpoint and the stop;
              - the initialization and dropout;
              - the batch order.
              This test separates the LEO split from the initialization. It also separates the
              split's effect through the training data from its effect through the stopping epoch.
              Batch order stays tied to the training seed; it cannot be held fixed across splits
              anyway, because the training rows differ.
Design:       paper_recipe_v1, real environmental inputs, ALIGNED_YIELD_SCORING=True (as in
              6119749). Four cells (training seed : LEO seed): 3:1, 1:3, 1:1, 3:3, one run each, run in
              that order in one 4-node extended allocation (paper_2024_cells.slurm). Cells 1:1 and
              3:3 repeat 6119750 (s1) and 6119749 (s3).
              - LEO_SEED sets the LEO split apart from the training seed.
              - MIN_EPOCHS=1000: when early stopping fires (patience 200), best_leo.pt is frozen at
                the recipe's choice and training continues to epoch 1000. If early stopping fires
                later than 1000, the run stops there, as the recipe would.
              - CHECKPOINT_EPOCHS = 25, 50, 100, 150, 200, 300, 400, 500, 600, 700, 800, 900, 1000,
                1250, 1500, 2000, 2500. Every cell has the epochs up to 1000.
              - 2024 is scored once for best_leo.pt (the recipe checkpoint, the only score logged to
                W&B) and once for each fixed-epoch checkpoint. LEO is logged every epoch, as before.
              - The learning-rate schedule is unchanged: its cosine spans min(2 x patience,
                NUM_EPOCHS) = 400 epochs. Training past the trigger runs at the floor rate and
                changes nothing before the trigger.
              - Each run logs a SHA-256 of its initial weights. No layer is sized from the training
                data, so cells with the same training seed should match.
Metric:       Macro env-PCC on 2024 new hybrids (primary) and on all rows, from
              scripts/score_predictions.py (one mean pair per Env x Hybrid, undefined r = 0). Known
              hybrids are reported, not read.
Checks (R0):  Before any 2024 score is read:
              a. check_run_against_split.py passes for each cell: LEO environments and row counts
                 match the frozen split for its LEO seed, clean commit, y_test unread in training.
              b. Initial-weight fingerprints match within each training seed (3:1 = 1:1, 1:3 = 3:3).
              c. Reproduction: 1:1 and 3:3 select the epoch 6119750 / 6119749 selected (300 / 718),
                 or one whose LEO score is within 1e-3 of it. Their 2024 new-hybrid PCC is within
                 0.02 of 0.332 / 0.234.
              If (a) or (b) fails, the design does not separate what it claims: report it, read
              nothing. If (c) fails, report both runs of each corner and read the 2x2 from the new
              runs.
Reads:        New-hybrid PCC. Effects are differences of 2x2 means, compared by size (either sign).
              Reference gap (seed 1 - seed 3) about 0.10; noise floor about 0.02 (same-seed real vs
              zero pairs differed by up to 0.018). scripts/analyze_split_init.py computes R0(b,c)
              and R1-R3; it is committed with this entry, before any run.
              R1, at the recipe checkpoint: split effect = mean over init of (LEO 1 - LEO 3); init
                 effect = mean over split of (init 1 - init 3).
                 - Split: split effect >= 0.04 and >= 2 x |init effect|.
                 - Init: init effect >= 0.04 and >= 2 x |split effect|.
                 - Both: both >= 0.04 and neither at least double the other.
                 - Neither: both < 0.04; the seed gap does not repeat in this design.
              R2, at matched epochs: the same two effects at each fixed epoch from 100 to 1000,
                 reported per epoch and as their mean over those 11 epochs. If R1 reads split (or
                 both): a matched-epoch split effect below half the recipe-checkpoint split effect
                 means the split acts mainly through the stopping epoch; half or more means it acts
                 mainly through the training data.
              R3, descriptive: within each run, Spearman over the fixed epochs between LEO and 2024
                 new-hybrid PCC, and the best fixed epoch for 2024 new hybrids against the recipe's
                 epoch.
Actions:      Nothing is chosen from these scores.
              - Split, through stopping: the alignment target is the stopping rule. Next, test
                epoch rules that do not depend on LEO (fixed epoch chosen on history, checkpoint
                averaging) against 2024.
              - Split, through data: which environments are held out shapes new-hybrid accuracy.
                Next, a full-data refit at a fixed epoch, and what the split-1 and split-3 held-out
                environments remove from training.
              - Init: optimization variance. No validation set can be expected to pick seeds; move
                to seed ensembles and ask validation only to rank recipes.
              - Neither: report it; the seed gap is not stable under this design.
              In every case the environmental-input ablation keeps waiting for alignment (12-08
              entry, decision 1).
Cost:         Four runs to at least 1000 epochs on 4 nodes: about 2.6 h each at 9.2 s/epoch, up to
              7.7 h if early stopping fires late. Plus about 17 sequential 2024 evaluations per run.
              One 24 h extended allocation. If walltime cuts the last cell (3:3), R1 uses 6119749
              for that corner and R2 is read on the three cells with fixed epochs.
2024 labels:  Up to 4 x 18 scorings, EVALUATION_SPLIT.md §4 row 11. Smoke jobs 6133496 (12 epochs)
              and 6133600 (8 epochs, early stopping forced at patience 0 to test training on past it),
              one node each, also scored 2024 for throwaway models.

Submitted 2026-12-09 as job `6135835` (extended, 4 nodes, commit 0872bec, clean tree). It ran
2026-12-10 13:35 to 12-11 04:11 (14.6 h).

Run log:      (2026-12-11, from the training logs and records before any 2024 score was opened.)
              All four cells completed: no NaN, NCCL, OOM, traceback or failed-eval lines, 60 of 60
              2024 evaluations written.
              - R0(a) passes for all four cells (check_run_against_split.py OK, commit 0872bec, clean,
                y_test unread in training).
              - R0(b) passes: initial weights 55d4598c... in both seed-1 cells, e0d2076b... in both
                seed-3 cells.
              - Selected epoch (LEO macro PCC) / epoch early stopping fired:
                  3:1  296 (0.3242) / 497        1:1  300 (0.3240) / 501
                  1:3  1460 (0.3402) / 1661      3:3  1415 (0.3368) / 1616
                Fixed-epoch checkpoints 25-1000 exist in every cell; 1250 and 1500 also in 1:3 and 3:3.
              - R0(c), training half: 1:1 reproduces 6119749_1 (epoch 300, LEO 0.3240 vs 0.3239; no
                epoch differs by more than 1e-3). 3:3 does not: its LEO curve tracks 6119749_3 closely
                (mean |difference| 0.0014, max 0.0036 over the 919 shared epochs; run-to-run GPU
                nondeterminism), but it found LEO gains at epochs 790-870 that the original did not
                (best 0.3296 at 818 vs 0.3281 at 718), so patience restarted and it selected 1415
                instead of 718. The zero-env arm's seed 3 (6119752_3) also selected 1415. Per the plan,
                both runs of the 3:3 corner are reported and the 2x2 is read from the new runs.
              - Seen before any 2024 score: the stopping epoch follows the LEO split, not the
                initialization (LEO seed 1: 296 / 300 for both inits; LEO seed 3: 1460 / 1415). And
                with patience 200 on a flat LEO curve, a 0.0015 LEO difference moved the seed-3
                stopping epoch by 700.
Outcome:      (2026-12-11; scripts/analyze_split_init.py --job 6135835 ->
              data/results/split_init/6135835.) 2024 macro env-PCC on new hybrids, one run per cell:

                cell (seed:LEO)   ep 100  ep 150  ep 300  ep 600  ep 1000  recipe checkpoint
                1:1               0.317   0.348   0.331   0.316   0.311    0.331 (ep 300)
                3:1               0.326   0.337   0.283   0.285   0.284    0.305 (ep 296)
                1:3               0.319   0.314   0.294   0.289   0.282    0.275 (ep 1460)
                3:3               0.275   0.310   0.226   0.228   0.206    0.252 (ep 1415)
                LEO, 4-cell mean  0.311   0.317   0.323   0.326   0.326

              - R0(c), 2024 half: 1:1 0.331 vs 0.332 (pass); 3:3 0.252 at epoch 1415 vs 0.234 at 718
                (fail, as the training half already showed).
              - R1 (recipe checkpoint): split effect +0.055, init effect +0.024, interaction +0.004
                -> "split". The margin over the rule (split >= 2 x init = 0.048) is 0.007.
              - R2 (11 matched epochs 100-1000): split +0.042, init +0.044 -> by the rule (0.042 is
                at least half of 0.055), "through the training data". But the init effect is as large
                as the split effect, and the interaction runs -0.02 to -0.05 at 9 of 11 epochs: the
                gap at matched epochs is mostly one cell (3:3) sitting low.
              - R3: the best fixed epoch for 2024 new hybrids is 150 in three cells and 100 in the
                fourth (1:3; 0.319 vs 0.314 at 150), against recipe epochs 296-1460. Spearman(LEO,
                2024 new) over the fixed epochs: 1:1 +0.23, 3:1 -0.15, 1:3 -0.34, 3:3 -0.45.
              - From epoch 150 to 1000 every cell loses new-hybrid PCC (-0.037, -0.053, -0.032,
                -0.104) while LEO rises; known hybrids move -0.034 to +0.003. The cells' new-hybrid
                SD is 0.018 at epoch 150, 0.043 at 300 and 0.045 at 1000 (recipe checkpoints 0.034).
              - Noise: the repeated 3:3 run scored 0.205 at epoch 700, the original 0.234 at 718, on
                LEO curves within 0.004. Checkpoint-to-checkpoint wobble late in a run is 0.01-0.03.
                With one run per cell, a 2x2 effect has a standard error near that size, so the R1
                and R2 effects (0.04-0.055) are about two standard errors.
Read:         The pre-registered rules give "split, through the training data", but neither call
              clears the noise: the attribution between split and initialization is not settled by
              one run per cell. What does hold in all four runs:
              1. LEO points the wrong way after epoch ~150. New-hybrid accuracy on 2024 peaks at
                 epoch 100-150 and falls while LEO keeps rising, so LEO-based stopping lands past the
                 peak (epochs 296-1460).
              2. Most of the seed spread is made after epoch 150 (SD 0.018 there, 0.034-0.045 later).
              3. The stopping epoch follows the LEO split (LEO seed 1: ~300, LEO seed 3: ~1400 with
                 either init) and is fragile (a 0.0015 LEO difference moved it by 700 epochs).
              Possible mechanism, not tested: the recipe's env-affine calibration starts at epoch 150
              (CALIBRATION_START_EPOCH; ramp 100 epochs; its heads read the env-token embeddings that
              the rank path shares, and from epoch 250 10% of its gradient reaches the rank output).
              Two cells drop sharply between 150 and 200 (-0.066, -0.048), two barely (-0.004). The
              cohort fold runs had the same shape without calibration (2026-10-29 / 10-30 entries:
              outer new-cross PCC peaked at epoch 25-50 and fell 0.012 by 375 in 4/5 folds while LEO
              and the inner novel cell rose; the env-contrastive term was ruled out), so calibration
              cannot be the whole story.
              Epoch 150 was seen on 2024 and is not chosen from here: any epoch rule must come from
              somewhere else, and the paper must disclose that this curve was seen (row 11).
Decision:     (user, 2026-12-11) Record this; run two label-free CPU checks (what LEO splits 1 and 3
              remove from training; how predictions relate to heterozygosity over epochs); and run
              the LEO-free full-data test (next entry). The environmental-input ablation keeps
              waiting.
Diagnostics:  (2026-12-11, label-free: scripts/diagnose_split_init.py --job 6135835 ->
              data/results/split_init/6135835/diagnostics. Part A reads ids only; Part B compares
              predictions with reference predictions, never with 2024 yields.)
              A. What the LEO splits remove. 2024's 959 new hybrids come from 507 lines and 2 testers;
                 every line keeps training rows under every split. LEO seed 1 removes more 2024-related
                 data than seed 3, not less: 32.7% vs 24.4% of the two testers' training rows, 16.6% vs
                 16.2% of the lines' rows, 20,683 vs 16,195 rows at 2024 sites, 7 vs 2 environments from
                 2022-2023. Yet the LEO-seed-1 cells score higher on 2024 new hybrids, so the split does
                 not act by withholding 2024-related data. What differs is where it stops training
                 (~300 vs ~1400).
              B. How the predictions change. On 2024 new hybrids the predictions correlate 0.56-0.75
                 within environments with heterozygosity and -0.04 to +0.13 with additive marker ridge
                 (known hybrids: 0.20-0.34 and 0.50-0.73). After epoch 150 the new-hybrid predictions
                 keep moving while the known-hybrid ones settle (correlation of epoch 1000 with the same
                 run's epoch 150: new 0.76-0.93, known 0.93-0.98), and the runs move apart on new hybrids
                 only (mean correlation between runs: new 0.95 at epoch 50, 0.91 at 150, 0.79 at 1000;
                 known 0.94-0.98 throughout). LEO, ~100% known hybrids, cannot see this.
                 Correlation with heterozygosity tracks a run's 2024 new-hybrid PCC across its
                 checkpoints in 3:3 (Spearman +0.95) and 3:1 (+0.55) but not in 1:1 (-0.27) or 1:3
                 (-0.09); it is not a general signal, and heterozygosity is unusually predictive on 2024
                 (0.243 new vs ~0.10 on the folds), so it is not one to select on. Agreement between runs
                 on unlabelled new genotypes needs no labels and tracks the 4-run mean new-hybrid PCC over
                 epochs (Spearman +0.69, 13 epochs); the next test records it as R4.

### 2026-12-11 — LEO-free full-data training: no held-out split, no selected checkpoint  [PRE-REGISTERED]
Class:        diagnostic (selection rule); development use of 2024 (EVALUATION_SPLIT.md §4 row 12).
Question:     The split x init test found that LEO-based stopping lands past the 2024 new-hybrid peak
              and that most of the seed spread is made after it. Does a recipe with no LEO holdout and
              no selected checkpoint (train on every 2014-2023 environment; average predictions over a
              fixed window of checkpoints and over seeds) do as well or better on 2024 new hybrids than
              LEO-selected checkpoints, with less spread?
Design:       paper_recipe_v1 with configs/paper_recipe_v1_fulldata.env on top:
              - FULL_DATA=True: the seed's LEO environments stay in training and are scored only as an
                in-sample monitor. best_leo.pt is still written and is not used.
              - NUM_EPOCHS=1001 and MIN_EPOCHS=1001: no run ends before epoch 1000. The learning-rate
                schedule is the recipe's (cosine over min(2 x 200, 1001) = 400 epochs).
              - CHECKPOINT_EPOCHS every 25 epochs from 25 to 400 and every 100 from 500 to 1000 (22),
                each scored on 2024 (EVAL_TAGS=epochs). Real environmental inputs,
                ALIGNED_YIELD_SCORING=True.
              - Seeds 1-5 (training seed = LEO seed), run in order in one 4-node extended allocation
                (paper_2024_cells.slurm, CELLS 1:1 2:2 3:3 4:4 5:5).
              The averaging window, epochs 25-400, is the recipe's own learning-rate horizon, fixed
              before this test; it is not the 2024 peak (150). The 2024 curve of the split x init test
              was seen before this choice, and the paper must say so.
Metric:       2024 macro env-PCC on new hybrids (primary); all rows and known hybrids reported. Scored
              by scripts/score_predictions.py (undefined r = 0). Ensembles are equal-weight averages
              of within-environment z-scored predictions (rank-only).
Checks (R0):  Before any 2024 score is read:
              a. check_run_against_split.py passes with full data: training rows = all 143,050
                 2014-2023 rows, LEO environments as frozen for the seed, clean commit, y_test unread.
              b. All 22 fixed checkpoints are scored for every run.
              c. Seeds 1 and 3 start from the initial weights of job 6135835 (55d4598c..., e0d2076b...).
              If (a) or (c) fails, report it and read nothing.
Reads:        scripts/analyze_full_data.py, committed with this entry, computes R0 and R1-R4.
              R1 (primary): A = checkpoint-and-seed average (epochs 25-400 every 25, seeds 1-5: 80
                 prediction sets). B = LEO-selected seed ensemble of the aligned real-env runs (6119749
                 seeds 1-3 at their recipe checkpoints). Difference A - B on new hybrids with the paired
                 environment-bootstrap 95% interval.
                 - LEO-free better: difference >= +0.02 and interval above 0.
                 - LEO-free worse: difference <= -0.02 and interval below 0.
                 - Otherwise no clear difference.
                 Also with the full-data seeds 1-3 only (matched seeds). A averages 80 prediction sets
                 and B 3, so part of any gain is ensembling; B is the closest LEO-selected comparison
                 available without new runs.
              R2: SD over the 5 seeds of single-checkpoint new-hybrid PCC at epochs 150, 300 and 1000,
                 against the split x init cells (0.018, 0.043, 0.045). SD at 1000 <= 0.022: removing the
                 LEO split removed most of the late spread. Above: the spread comes from optimization.
              R3: each seed's best fixed epoch and its change from 150 to 1000. The decline replicates if
                 at least 4 of 5 seeds lose >= 0.02.
              R4 (descriptive, label-free): agreement between seeds on 2024 new hybrids, and correlation
                 with heterozygosity, at each epoch; Spearman of each with the seed-mean 2024 new-hybrid
                 PCC over the 22 epochs (split x init runs: +0.69 for agreement).
Actions:      Nothing is chosen from these scores.
              - R1 better: LEO-based selection costs new-hybrid accuracy. Next, test the same LEO-free
                rule on history (the frozen recipe on the cohort folds, AGENTS.md item 8) before it can
                replace the frozen recipe's selection. The headline stays the frozen recipe unless the
                user decides otherwise.
              - R1 no clear difference: the LEO-free rule matches LEO selection with no selection signal;
                prefer it if R2 shows less spread.
              - R1 worse: holding out and selecting on LEO helps; return to the validation design.
              - R3 decline replicates: the post-peak decline is a property of training, not of LEO.
                Next, a matched calibration-off arm (the env-affine calibration starts at epoch 150).
              - The environmental-input ablation keeps waiting.
Cost:         Five runs to epoch 1000 on 4 nodes, about 3 h each (17% more training rows than the LEO
              runs), plus 22 evaluations each (~1.2 min): about 17.5 h in one 24 h extended
              allocation. If walltime cuts seed 5, R1 reads seeds 1-4; the matched seeds 1-3
              comparison is unaffected.
2024 labels:  5 x 22 scorings, EVALUATION_SPLIT.md §4 row 12. Smoke job 6156635 (5 epochs, one node,
              seeds 1 and 3) also scored 2024 for throwaway models.

Submitted 2026-12-11 as job `6156679` (extended, 4 nodes, commit d822160, clean tree). It ran
2026-12-12 11:07 to 12-13 04:37 (17.5 h; about 3 h 04 min of training per seed).

Run log:      (2026-12-14, from the training logs and records before any 2024 score was opened.)
              All five runs completed and trained to epoch 1000: no NaN, NCCL, OOM, traceback or
              failed-eval lines (stderr holds only the amdsmi initialization warning), 110 of 110 2024
              evaluations written.
              - R0(a) passes for all five (check_run_against_split.py OK: 143,050 training rows in 238
                environments, LEO environments as frozen, commit d822160 clean, y_test unread).
              - R0(b) passes: 22 fixed checkpoints (25-1000) scored for every run.
              - R0(c) passes: seed 1 starts from 55d4598c..., seed 3 from e0d2076b..., as in 6135835.
              - The in-sample monitor at epoch 1000 reads 0.345 / 0.365 / 0.374 / 0.362 / 0.345 (seeds
                1-5). Being in training, it says nothing about generalization; its early-stop trigger
                fired only for seed 1 (epoch 550), which MIN_EPOCHS overrode as designed.
Outcome:      (2026-12-14; scripts/analyze_full_data.py --job 6156679 -> data/results/full_data/6156679.)
              2024 macro env-PCC [95% environment-bootstrap interval]:

                                                   new                    all                    known
                full-data average (5 seeds x 16)   0.322 [0.290, 0.353]   0.403 [0.371, 0.434]   0.624
                full-data average, seeds 1-3       0.315                  0.401                  0.624
                LEO-selected ensemble (6119749)    0.314 [0.281, 0.345]   0.396 [0.365, 0.425]   0.615
                LEO-selected single runs, mean     0.284                  0.368                  0.597
                ridge + het / het only             0.260 / 0.243          0.324 / 0.201          0.474 / 0.139

              - R1: full-data average - LEO-selected ensemble on new hybrids +0.008 [+0.000, +0.018],
                better in 12 of 22 environments -> no clear difference (the bar was +0.02). Seeds 1-3
                only: +0.002 [-0.008, +0.011]. All rows +0.007 [+0.000, +0.014]; known +0.009
                [-0.002, +0.021].
              - R2: seed SD of single-checkpoint new-hybrid PCC 0.031 / 0.022 / 0.016 at epochs 150 /
                300 / 1000 (split x init cells 0.018 / 0.043 / 0.045) -> by the rule, removing the LEO
                split removed most of the late spread. Not at epoch 150, and an SD over five runs is
                itself uncertain by about a third.
              - R3: the seed-mean new-hybrid PCC rises to 0.309 by epoch 125 and stays at 0.297-0.310
                through epoch 1000 (150 -> 1000: -0.011). Per seed -0.050, +0.028, -0.026, -0.006,
                -0.001 -> 2 of 5 lose >= 0.02: the decline does not replicate. Best fixed epochs 100,
                700, 125, 250, 275.
              - R4: Spearman over epochs with the seed-mean new-hybrid PCC: agreement between seeds
                -0.27 (+0.69 on the split x init runs), heterozygosity -0.50. Neither label-free signal
                holds up.
              - Descriptive: averaging the five seeds adds 0.009-0.023 (mean 0.018) on new hybrids at
                every epoch, and the LEO-selected ensemble beats its own single runs by 0.029. On the
                same data the seeds differ persistently: from epoch 200 on, seed 2 is lowest at 93% of
                checkpoints (mean 0.278) and seed 4 highest at 93% (mean 0.325).
Read:         Trained on every environment with no checkpoint selected, the recipe matches the
              LEO-selected checkpoints on 2024 to within 0.01 on every subset, once both are averaged
              over seeds: LEO's choice of epoch adds nothing measurable. The steep post-150 decline of
              the split x init runs does not recur with full data, so it is not a general property of
              training, and the calibration-off follow-up is not triggered. What remains is run-level
              variance: on identical data some seeds are better at every checkpoint. No checkpoint
              rule removes that, and seed averaging does.
              For alignment: validation is not needed to pick checkpoints, and cannot pick seeds. What
              is left for it is ranking recipes, and any recipe comparison needs seed-averaged results,
              because single runs differ by 0.02-0.05 from run variance alone.
              Per the Actions (R1 no clear difference, R2 less late spread): prefer the LEO-free rule
              for development comparisons. The headline stays the frozen recipe unless the user
              decides otherwise.

### 2026-12-14 — Year-ahead new-panel folds: construction and reference baselines  [DIAGNOSTIC; no 2024 yields, no model]
Class:        measurement (validation design). Step 1 of aligning validation with 2024 (Read of
              the 2026-12-11 entry: validation is still needed to rank recipes on held-out data).
Motivation:   The existing folds were never year-ahead. Cohort CV00 trains on earlier and later
              years and validates on new hybrids only; known-tester folds train on all other years.
              LEO validation is ~100% known hybrids. 2024 is a later year with 88% new hybrids.
              G2F brings in a new hybrid panel every other year, so three past years share that
              shape. Share of rows whose hybrid is unseen in any earlier year:
              2015 0.71, 2016 0.76, 2017 0.04, 2018 0.88, 2019 0.20, 2020 0.84, 2021 0.00,
              2022 0.87, 2023 0.00, 2024 0.88.
Built:        scripts/build_forward_folds.py -> data/results/forward_panel_cv/v1 (assignments.csv.gz,
              folds.csv, manifest.json; ids and environments only). For Y in {2018, 2020, 2022}, fold
              fwd_Y trains on every row from years < Y and validates on every row of year Y; later
              years are left out. scripts/reference_baselines.py now also scores new/known subsets
              for any fold that holds out both, as it does for 2024 (cohort and known-tester outputs
              are unchanged) -> data/results/reference_baselines/forward_panel_v1.
              A fwd_2015 fold was not built: it would train on 2014 alone (9,673 rows).
Fold shape:   (label-free; the last column is the 2024 task, described the same way)

                                        fwd_2018        fwd_2020           fwd_2022     2024
                training rows / envs    42,509 / 89     79,001 / 141       109,712/187  143,050 / 238
                validation rows / envs  18,855 / 27     13,728 / 22        16,148 / 25  9,486 / 22
                new-hybrid row share    0.875           0.843              0.868        0.876
                new hybrids' testers    LH195, PHT69    PHZ51, PHP02, PHK76  LH244      PHP02, LH287
                ... tester seen before  0.64            1.00               0.00         0.55
                ... line seen before    0.04            0.08               0.19         0.08
                validation sites seen   0.87            0.96               1.00         0.96
                within-env het SD, new  0.018           0.018              0.023        0.034

Findings:     Macro env-PCC [95% environment-bootstrap interval]. The 2024 column repeats the
              2026-11-11 numbers; nothing on 2024 was rescored.

                new hybrids        fwd_2018              fwd_2020              fwd_2022              2024
                  ridge + het      0.096 [0.06, 0.13]    0.066 [0.02, 0.11]    0.286 [0.24, 0.33]    0.260
                  ridge            0.090 [0.05, 0.13]    0.027 [-0.01, 0.06]   0.272 [0.23, 0.32]    0.056
                  het only         0.044 [-0.02, 0.10]   0.063 [0.01, 0.13]    0.167 [0.13, 0.20]    0.243
                  tester mean      -0.059                0.019                 0 (one tester)        -0.101
                known hybrids
                  tester mean      0.315                 0.385                 0.474                 0.532
                  ridge            0.325                 0.294                 0.432                 0.471
                  ridge + het      0.335                 0.286                 0.413                 0.474
                  het only         0.050                 0.065                 0.152                 0.139
                all rows
                  ridge + het      0.123                 0.085                 0.312                 0.324

              1. Matched: the new-hybrid share (0.84-0.88 vs 0.88); the gap between new and known
                 hybrids for the genomic baselines; tester identity carrying the known hybrids (tester
                 mean >= ridge on known, useless on new) in every fold, as on 2024.
              2. Not matched: heterozygosity. On 2024 new hybrids het alone scores 0.243 and beats
                 ridge by 0.19; on the folds it scores 0.04-0.17 and beats ridge only in 2020 (by
                 0.04). 2024's new hybrids are more varied in het: within-env het SD 0.034 vs
                 0.018-0.023, and 1.2% fall below the 5th percentile of earlier hybrids (0.1-0.6% in
                 the folds). Of the past years only 2015 is as varied (0.033), and that year's
                 known-tester fold is also where het alone scores highest (0.200). Het spread is a
                 genotype property, so it can be read off 2024 without yields.
              3. The folds differ from each other in ways 2024 combines: 2018 has the smallest
                 training set and a partly unseen tester; 2020's testers were all seen before and
                 ridge fails on new hybrids as on 2024 (0.027 vs 0.056); 2022 has one entirely unseen
                 tester (LH244), so tester-level signal is undefined, and its genomic baselines are
                 strongest (ridge 0.272).
Read:         The folds reproduce 2024's task shape (later year, mostly new hybrids, known hybrids
              carried by the tester) but not 2024's het spread, which no year-ahead fold has. Any part
              of a recipe's 2024 score that comes from het will be smaller on the folds. They can
              rank recipes on the shared structure; they cannot be expected to reproduce 2024's
              level. Whether recipe contrasts carry over is the step 2 question.
Next:         Step 2, not yet pre-registered: the frozen recipe under the LEO-free rule on each fwd
              fold, three seeds, validation scored at fixed epochs. It asks whether contrasts already
              measured on 2024 recur on the folds: transformer vs ridge + het on new hybrids, the
              seed-averaging gain, and the shape of the epoch curve.

### 2026-12-14 — 2024-like practice exams: year-ahead folds plus the 2015 panel  [PRE-REGISTERED; CPU, no 2024 yields]
Class:        validation design. Steps 1-3 of the plan agreed with the user on 2026-12-14
              (step 4, the environmental-input ablation on these exams, follows the outcome).
Why:          Every earlier holdout, including the composition-matched 2018/2020 check of
              2026-11-30, missed 2024's heterozygosity signal (2026-12-09 review). Label-free
              findings since then:
              - 2024's het spread comes from 11 near-inbred new hybrids (het < 0.30, as low as
                0.06; lines nearly identical to tester PHP02 or LH287), present in all 22
                environments. 2016-2022 have 0-3 such hybrids per year. Without het < 0.36 rows,
                2024's within-family het SD is 0.015, the folds' 0.009-0.013.
              - Only 2014 (211) and 2015 (25) have many. In those years (training yields) they
                yield below their family (within-env z -0.36 and -1.11) and raise het's
                within-family r with yield (0.068 -> 0.194 and 0.111 -> 0.155).
              - Genomic closeness of new hybrids to earlier hybrids is already matched: median
                top-5 r 0.52 in 2024 vs 0.48 / 0.51 / 0.39 (2018 / 2020 / 2022).
Design:       (label-free; built before this entry was committed)
              - Step 1: fwd_2018 / 2020 / 2022 as in the entry above. Their layout already matches
                2024: only one tester family has >= 25% of an environment's new hybrids in 74% / 77% /
                100% of environments (2024: 73%), so no rows are filtered.
              - Step 2: every fold also holds out 2015's new panel (822 hybrids first seen in
                2015). All their rows leave training, in every year; their 2015 rows are validated
                as part "near_inbred_2015". Near-inbred hybrids are subsampled (seed 0) to their
                share among 2024's new hybrids (11 of 959, 1.15%): 9 of 25 validated; the other
                16 are neither trained on nor validated.
              - Change from the plan as agreed in conversation, which named only 2015's LH195 and
                LH198 families: those hold 83 hybrids, 23 of them near-inbred (28%); at 2024's
                share that leaves about one near-inbred hybrid, so the whole panel is used.
              Built: scripts/build_forward_folds.py --near-inbred-year 2015 ->
              data/results/forward_panel_cv/v2 (v1 rebuilds byte-identical).

                                     fwd_2018        fwd_2020        fwd_2022        2024
                training rows, v2 (v1)           31,829 (42,509) 68,210 (79,001) 98,103 (109,712) 143,050
                year part: envs / new hybrids    27 / 929        22 / 1,146      25 / 513        22 / 959
                2015 part: envs / new hybrids    22 / 806 (same rows in every fold)
                near-inbred share of new hybrids, year / 2015 part   0.001 / 0.011   0 / 0.011   0.006 / 0.011   0.0115
                within-env het SD, new, year / 2015 part             0.018 / 0.030   0.018 / 0.030   0.023 / 0.030   0.034
                tester seen, new, year / 2015 part                   0.64 / 1.00     0.64 / 1.00     0.03 / 1.00     0.55
                line seen, new, year / 2015 part                     0.04 / 0.52     0.10 / 0.53     0.14 / 0.54     0.08

Known gaps:   (fixed before scoring)
              - Lines: 52% of the 2015 part's rows have a line seen in training (crossed to another
                tester), vs 8% in 2024. Holding those lines out would remove 54% of fwd_2018's
                training and 119 of 2014's 211 near-inbred crosses, the only ones left to learn
                from. Expected to favour ridge on the 2015 part, i.e. against the rule below.
              - The 2015 part has about 13 testers per environment (2024: 1-2), and its
                environments are partly in training through 2015's other hybrids.
              - Only the 2015 part's environments hold near-inbred crosses; in 2024 all do.
              - Removing the panel takes about 10.7k training rows from every fold, makes PHP02 an
                unseen tester in fwd_2020 (year part 0.996 -> 0.643 seen), and turns 2015-panel
                hybrids that recur in later years (mostly checks) into new hybrids.
Measure:      scripts/reference_baselines.py --skip-2024 --fold-set forward_panel_v2=<v2
              assignments> -> data/results/reference_baselines/forward_panel_v2. Macro env-PCC on
              each fold's new hybrids, both parts together; each part separately is descriptive.
Rule:         Compared with 2024's recorded baselines (2026-11-11 entry); nothing new is scored on
              2024. A fold behaves like 2024 if, on its new hybrids,
                (a) het only - ridge > 0                 (2024: +0.188)
                (b) ridge + het - ridge >= 0.10          (2024: +0.204)
              PASS: (a) and (b) hold in all three folds. PARTIAL: they hold on the mean of the
              three folds but not in each. FAIL: otherwise.
Expectation:  (stated before scoring) FAIL or PARTIAL is likelier. The v1 year parts gave (b) =
              0.006 / 0.039 / 0.014, so (b) needs a gain of roughly 0.15-0.2 from the 2015 part.
Actions:      PASS: step 4 runs on v2.
              PARTIAL: report; the user chooses v1 or v2 for step 4.
              FAIL: near-inbred crosses at 2024's share, as history supplies them, do not make the
              exams behave like 2024. Step 4 runs on v1 under the all-three-folds rule, and the
              2024 report split with and without its 11 near-inbred crosses (needs the user's
              approval: it reads 2024 yields) becomes the account of the gap.
Outcome:      (2026-12-14, after commit 0f328c5; data/results/reference_baselines/forward_panel_v2.)
              FAIL: neither condition holds in any fold, nor on the mean.

                new hybrids              fwd_2018   fwd_2020   fwd_2022   mean     2024
                (a) het only - ridge     -0.039     -0.026     -0.080     -0.048   +0.188
                (b) ridge + het - ridge  +0.016     +0.019     +0.023     +0.020   +0.204

              - The 2015 part, near-inbred crosses at 2024's share: het only 0.104 [0.07, 0.14],
                ridge 0.187-0.193, ridge + het 0.200-0.212, tester mean 0.07.
              - Het's score per unit of within-env het SD is about 3.5 on the 2015 part (0.104 /
                0.030) and about 7 on both 2024 (0.243 / 0.034) and fwd_2022's year part (0.154 /
                0.023); about 2-2.5 on the 2018 and 2020 year parts. A rough, linear reading.
              - Taking the 2015 panel out of training lowered ridge on the year parts' new hybrids
                (v1 -> v2: 0.090 -> 0.048, 0.027 -> 0.005, 0.272 -> 0.226).
Read:         Near-inbred crosses at 2024's share do not reproduce 2024's het signal: the 2015
              panel has 2024's het spread but about half its het effect per unit of spread, and
              2022 has 2024's effect per unit but not its spread. No past year has both, and the
              strength of the het-yield relationship in a year cannot be matched without that
              year's yields. Per the Actions: step 4 runs on v1 under the all-three-folds rule;
              the split of 2024 with and without its 11 near-inbred crosses awaits the user.

### 2026-12-14 — Can past years track a new year? Accuracy on the line across past years  [PRE-REGISTERED; CPU, history only]
Class:        validation design, feasibility test. Step 1 of the literature-based plan agreed with
              the user on 2026-12-14; methods we had not tried.
Why:          The practice exams failed (entry above), and environment inputs do not predict how
              strongly yield follows het in a held-out year (2026-12-14 check, history only:
              out-of-year r about 0). Before building yet another validation set, test whether any
              validation drawn from past years can track a new year at all. Miller et al. (ICML
              2021, "Accuracy on the Line") show that across many models, accuracy on one
              distribution often predicts accuracy on a shifted one, and that this fails for some
              shifts. Here: does a model panel's ranking on earlier years predict its ranking on
              the next new-panel year? Our earlier comparisons used four baselines and no formal
              test.
Design:       scripts/year_ahead_panel.py. Reads X_train and y_train only.
              - Year-ahead folds for every past year with >= 100 new hybrids: train on every year
                before Y, score year Y. New-panel years (>= half of the rows from hybrids first seen
                that year; 2024: 88%) are 2015, 2016, 2018, 2020 and 2022; 2019 (20%) is scored
                as a partial-panel year, descriptive only. 2018 / 2020 / 2022 are the v1 forward
                folds.
              - Panel of 26 cheap models, fixed here:
                - Genotype only: het only, tester mean, GCA (shrunken tester + line means), additive
                  marker ridge (lambda 0.01-100), additive + dominance ridge (2), ridge + het
                  z-sums (w 0.5 / 1 / 2), genotype kNN (k 10 / 100), Gaussian-kernel ridge (2),
                  gradient boosting on 20 genotype PCs + het (2).
                - With environment inputs, each with a twin without them: reaction-norm ridge
                  (ridge + genotype-PC x env-PC terms on its residuals, Jarquin et al. 2014; 2),
                  ridge on hybrid means weighted by env-input similarity to each held-out env (2),
                  ridge with same-site environments weighted 5x, gradient boosting plus 10 env PCs
                  (2). These seven pairs are the cheap analogue of the env-input ablation.
              - Score: macro env-PCC on each year's new hybrids, as 2024 is reported (undefined r
                counts as 0); all hybrids descriptive.
              - Validation for pseudo-test year Y: each model's mean score over the earlier
                new-panel years, as a 2024 analyst would have it. Pseudo-test years are the
                new-panel years with >= 2 earlier ones: 2018 (validated on 2015 + 2016), 2020
                (+ 2018), 2022 (+ 2020).
              - Ceiling: the same statistics between random halves of a pseudo-test year's
                environments (median of 200 splits): what a validation from the same year achieves.
                Validation's shortfall from the ceiling is the cost of the change of year.
              - Check: the panel's copies of het only, tester mean, ridge and ridge + het must
                reproduce the recorded v1 forward-fold scores within 1e-6, or the run stops.
Measure:      python scripts/year_ahead_panel.py --output-dir data/results/year_ahead_panel/v1
Rule:         On new hybrids, for each pseudo-test year Y in 2018, 2020, 2022:
                rho_Y   Spearman rho over the 26 models between validation and year Y
                ceil_Y  the same-year split-half rho
                env     sign agreement, validation vs year Y, of the 7 env-input differences
                        (21 cases over the three years; a coin flip passes >= 16 with p ~ 0.01)
              UNINFORMATIVE if ceil_Y < 0.7 in any year: the panel's differences are within one
              year's noise there. Otherwise
              PASS     rho_Y >= 0.7 in all three years, and env agrees in >= 16 of 21 cases.
              PARTIAL  rho_Y >= 0.7 in all three years; env agrees in < 16 of 21.
              FAIL     rho_Y < 0.7 in any year.
              Reported, not ruled on: bootstrap intervals for rho_Y (environments resampled), the
              same-year ceiling for the env agreement, Pearson r and the fitted line (Miller's
              diagnostic), the model validation would choose and its rank and regret in year Y,
              rho with only the previous new-panel year as validation, rho with 2019 added, and
              rho between every pair of scored years.
Known limits: - Cheap models are not transformers. Tracking within this panel is necessary, not
                sufficient, evidence that past years can rank transformer recipes.
              - The three pseudo-test years share validation years (2015 and 2016 validate all
                three), so they are not independent tests.
              - Nothing here touches 2024 (no X_test, no y_test); no ledger row is needed.
Expectation:  (stated before scoring) PARTIAL is likeliest. In the four v1 baselines the order of
              model families held across years except het vs ridge, which flipped. The
              env-input differences are probably small and may sit within one year's noise.
Actions:      PASS: step 2. Importance-weighted validation (Sugiyama et al. 2007; weights from a
              classifier separating the target year's rows from history, Pan et al. 2020) and
              distance-matched folds (kNNDM, Linnenbrink et al. 2024), each judged on these same
              pseudo-test years; a scheme is kept only if it matches or beats plain past-year
              validation here. 2024 is scored once, at the end.
              PARTIAL: past years can rank model families but cannot validate env-input choices
              for a new year. The env-input ablation is reported as an expected effect over years
              (mean and spread across year-ahead folds), not as a prediction for 2024. Step 2 is
              tried only for the env contrasts (kNNDM in env-input space). If the env ceiling is
              also below 16 of 21, env-input effects are within one year's noise and no validation
              can settle them in a single year, 2024 included.
              FAIL: plain past-year validation does not track a new year's ranking. Validation is
              reported as expected performance over years with its spread, and 2024 as one year.
              Step 2 is tried only if a classifier two-sample test (Rabanser et al. 2019) shows
              the failing years differ from their history in their inputs, the only kind of
              change that reweighting can repair (Ben-David et al. 2010).
              UNINFORMATIVE: widen the panel before drawing any conclusion.
Outcome:      (2026-12-14, after commit 240f4ae; data/results/year_ahead_panel/v1.) UNINFORMATIVE
              by the rule: 2020's same-year ceiling is 0.42. The panel's copies of the four
              reference baselines reproduce the record (largest gap 2.7e-15).

                new hybrids                      2018                2020                2022
                validation years                 2015-16             2015-16, 2018       2015-16, 2018, 2020
                rho [95% env bootstrap]          0.19 [-0.02, 0.35]  0.15 [-0.11, 0.59]  0.66 [0.61, 0.73]
                same-year ceiling                0.83                0.42                0.97
                env contrasts agreeing           4 / 7               0 / 7               7 / 7
                validation's pick: rank, regret  10th, 0.071         3rd, 0.018          2nd, 0.008
                rho, previous panel year only    0.21                0.14                0.06

              - Env contrasts: 11 of 21 agree (a coin flip); between halves of the same year, 17.
                In 2020 validation favoured env inputs in all 7 pairs and the year disfavoured all 7.
              - In 2020 every model scores <= 0.09 on new hybrids (ridge 0.027): the year cannot
                rank them.
              - All hybrids (descriptive): rho 0.53 / 0.49 / 0.59, ceilings 0.81 / 0.77 / 0.92.
                Informative in every year, below 0.7 in every year.
              - Year-to-year rho on new hybrids, all 15 pairs of scored years: -0.11 to 0.72.
                2018 agrees with no other year above 0.28.
              - Settings do not carry over. The best ridge penalty is 1 in 2015 / 2016 / 2019 / 2020,
                0.1 in 2018 and 10 in 2022. The best het weight is 0.5, 1 or 2 depending on the year.
              - Exploratory (after seeing results; not ruled on):
                - Without the 4 boosting models: rho 0.52 / 0.20 / 0.71. Boosting ranks 1st-3rd in
                  2018 and 15th-22nd in 2016 and 2019.
                - Without the five weakest models (tester mean, GCA, kNN 100, ridge lambda 100, het
                  only; listed after seeing results): rho -0.45 / 0.18 / 0.51. Among competitive
                  models, 2018 reverses the earlier years' order.
Read:         The rule's call is UNINFORMATIVE, and its action is to widen the panel.
              Flaw in the rule's ordering: one year that cannot rank models (2020) vetoes the call,
              although both years that can rank them fall below 0.7: 2018 far below (0.19 against a
              ceiling of 0.83), 2022 just below (0.66 against 0.97). A rule that set uninformative
              years aside and decided on the rest would read FAIL. This is noted, not used to
              relabel.
              A wider panel could raise 2020's ceiling only by adding models that differ more,
              which raises rho as well. It cannot change 2018.
              What the history shows:
              (1) On new hybrids, model rankings are largely specific to the year. Past years
                  predicted the next year's ranking in none of three tries, and 2022 came closest.
              (2) Env-input effects can be resolved within a year, but their direction does not
                  carry over to the next year. The env-input ablation cannot be validated on past
                  years as a prediction for one new year.
              (3) Among competitive models, the order can reverse (2018), as LEO selection did for
                  transformers (4 of 5 cohort folds).
              The next step awaits the user.
Correction:   (2026-12-14, same day) "Env contrasts ... a coin flip" holds for the 21 cases
              together, but not year by year. Same-year ceilings for the 7 env contrasts are 7 /
              5 / 6 (2018 / 2020 / 2022). In the two years that can rank models, the contrasts
              agree 11 of 14 across years. The failure is 2020: it reverses all 7, while its
              halves agree on 5.

### 2026-12-14 — Reweighting past environments toward the new year  [PRE-REGISTERED; CPU, history only]
Class:        validation design. Step 2a of the literature-based plan, approved by the user on
              2026-12-14 after the outcome above.
Why:          Plain past-year validation fell short in both years that can rank models (2018 rho
              0.19, 2022 0.66). Importance-weighted validation (Sugiyama, Krauledat & Mueller,
              JMLR 2007) corrects validation for differences in the inputs between validation and
              test: it weights each validation case by how much more likely its inputs are under
              the test distribution. It cannot correct a change in how yield depends on the inputs
              (Ben-David et al. 2010). If it lifts tracking, the step-1 shortfall was input shift
              and can be repaired; if not, the shortfall is the kind no unlabelled method repairs.
              We have matched composition by hand before (2026-11-30 gate, the v2 practice exams).
              A density ratio estimated from all of these features together is new.
Design:       scripts/reweighted_validation.py, on step 1's per-environment scores
              (data/results/year_ahead_panel/v1).
              - Unit: an environment of an earlier new-panel year (the step-1 validation pool).
              - Features, label-free:
                - weather and soil: the first 5 PCs of the 702 inputs, over the pool and target
                  environments;
                - the environment's new hybrids (unseen before its own year): number, mean and SD
                  of het, share with a tester seen before, share with a line seen before, number of
                  testers, and closeness to earlier hybrids (median over new hybrids of the mean
                  of their top 5 marker correlations).
              - Weights: w = P(target | x) / P(pool | x) x n_pool / n_target. P comes from an L2
                logistic regression (C = 1, standardized features), out-of-fold over 5 folds, so no
                environment is weighted by a classifier that saw it (Bickel et al. 2007; Pan et al.
                2020, adversarial validation).
              - Weighted validation: sum w^lam r_e / sum w^lam, with r_e the model's PCC on
                environment e's new hybrids. lam = 0.5 is ruled. 0 (plain mean over environments),
                0.25 and 1 (full weighting) are reported. Flattening trades bias for variance
                (Shimodaira 2000; Sugiyama et al. 2007).
              - Label-free properties, known before scoring (the weights use no yields):
                - the classifier separates every target year from its pool perfectly (out-of-fold
                  AUC 1.00), i.e. a classifier two-sample test (Rabanser et al. 2019) finds a
                  clear input shift each time, led by tester makeup;
                - effective environments at lam 0.5: 33.8 of 44 (2018), 49.8 of 71 (2020), 45.1 of
                  93 (2022);
                - weight share for 2022: 2018 envs 0.47, 2015 0.21, 2016 0.19, 2020 0.13.
                Separation is perfect, so the target lies outside the pool's support. The weights
                are then an extrapolation by the logistic model, and IWCV's guarantee (support
                overlap) does not hold.
Measure:      python scripts/reweighted_validation.py --output-dir data/results/reweighted_validation/v1
Rule:         Decided on the informative pseudo-test years, those with step-1 same-year ceiling
              >= 0.7: 2018 and 2022. This fixes step 1's ordering flaw by stating, before scoring,
              that 2020 (ceiling 0.42) is reported, not ruled on.
              PASS  for 2018 and 2022: weighted rho >= 0.7 and effective environments >= 5; and
                    env contrasts agree in >= 11 of 14 cases (>= 0.75). Plain validation already
                    gave 11 of 14.
              FAIL  otherwise.
              Reported, not ruled on: rho for every lam, a bootstrap interval for rho (target
              environments resampled), 2020, the model validation picks with its rank and regret,
              and the weight share per pool year.
Expectation:  (stated before scoring) FAIL is likelier. The weights are fairly flat and move weight
              between whole years. 2018 needs rho to rise from 0.19 to 0.7, and step 1 found the
              order of competitive models reversed there. 2022 could cross (0.66 plain; 0.71 with
              2019 added).
Actions:      PASS: importance weighting makes past years track a new year. Weights for 2024 come
              from 2024's inputs (label-free, X_test genotypes and env inputs; a label-free use,
              no ledger row). The transformer recipes are compared on weighted year-ahead
              validation. 2024 is scored once, at the end.
              FAIL: neither plain nor importance-weighted past-year validation predicts a new
              year's model ranking for this panel. kNNDM, also a matching method for input
              shift, is not run. The paper reports performance as expected over years (mean and
              spread across year-ahead folds), 2024 as one more year, and the env-input ablation
              as an effect that varies by year, citing this test and Ben-David et al. 2010 for
              why no validation is claimed to predict 2024.
Outcome:      (2026-12-14, after commit 668e93a; data/results/reweighted_validation/v1.) FAIL:
              weighted rho is below 0.7 in both informative years. Weighting leaves 2018 unchanged
              and lowers 2022.

                new hybrids                        2018                 2020 (reported)      2022
                rho, plain year mean (step 1)      0.19                 0.15                 0.66
                rho, weighted lam 0.5 [bootstrap]  0.19 [-0.13, 0.38]   0.07 [-0.23, 0.42]   0.57 [0.50, 0.63]
                rho at lam 0 / 0.25 / 1            0.19 / 0.18 / 0.04   0.24 / 0.16 / -0.15  0.64 / 0.65 / 0.31
                env contrasts agreeing             5 / 7                1 / 7                6 / 7
                validation's pick: rank, regret    10th, 0.071          10th, 0.037          1st, 0.000

              - Env contrasts on the informative years: 11 of 14, which meets its condition. Rank
                tracking fails.
              - Fuller weighting tracks worse in every year (lam 1: 0.04 / -0.15 / 0.31).
              - Exploratory (after seeing results): an environment's weight does not predict how
                well it ranks the models like the target year. The Spearman r between weight and
                that agreement is -0.22 / -0.04 / +0.01. The 10 most weighted environments agree
                less than the rest: 0.03 vs 0.16 (2018) and 0.08 vs 0.25 (2022).
              - For 2022 the weights favour 2018 (0.47) and 2020 (0.13). Those environments agree
                with 2022 least (mean 0.14 and 0.08); 2016's agree most (0.42) and get 0.19.
Read:         The input shift between years is real: each year is perfectly separable from its
              history. But moving validation toward the environments whose inputs look most like
              the new year does not move it toward the new year's model ranking; it moves it away.
              What changes between years is how the models' accuracy depends on the inputs, not
              only the inputs. Ben-David et al. (2010) show that no unlabelled reweighting can
              correct that kind of change. With step 1, neither plain nor importance-weighted
              past-year validation predicts a new year's model ranking on new hybrids in the
              history. Per the Actions: kNNDM is not run. The paper reports expected performance
              over years with its spread, 2024 as one more year, and the env-input ablation as an
              effect that varies by year. How to present this is the user's call.
Correction:   (2026-12-14, same day) This was not an untried method. Branch cov-shift-cv
              (2026-03-05 to 03-09, commits 2569f7e, 2e6a26b, 9cb0d9f, 17bc74a "doesn't work")
              already weighted 2023 validation environments toward 2024. It used kernel similarity
              and logistic density-ratio weights on environment fingerprints, then added
              genotype-diversity weighting, for transformer training and selection. This entry's
              claim that a density ratio over these features "is new" is wrong. What is new here
              is only the history-only judgement (cheap panel, pseudo-test years) and the
              new-hybrid makeup features. The conclusion agrees with the March attempt. The prior
              attempt was missed because only the cv00 branch's history was searched; every
              branch and the archived AGENTS.md must be searched before calling a method untried.

### 2026-12-14 — PARaBra on the year-ahead folds, and a fixed equal-weight ensemble rule  [PRE-REGISTERED; history only]
Class:        model comparison on history (Part A, CPU) and ensemble design (Part B, ruled once
              the transformer's year-ahead runs exist). Approved by the user on 2026-12-14 after
              the two outcomes above.
Why:          No validation built from past years predicts a new year's model ranking (the two
              entries above), so a recipe cannot be justified by choosing on validation. A fixed
              equal-weight average of two different kinds of model involves no choice: nothing is
              fitted. Equal weights are the standard answer when the best single model changes
              between periods and combination weights cannot be estimated reliably (the forecast
              combination puzzle: Clemen 1989; Smith & Wallis 2009). Step 1 found the best model
              family changing by year (boosting in 2018; kernel ridge and ridge + het in 2016 and
              2022). In the 2024 competition (draft manuscript) the best pair of entries, averaged,
              scored 0.458 against 0.437 for the best entry; the pair's errors correlated -0.36.
              PARaBra, the winner, is MegaSEM: each environment a trait, a Gaussian marker
              kernel, no environment inputs, and a new environment predicted from the past
              environments of its state. It differs from the transformer in what it uses (no
              weather) and how it borrows across environments (a genetic covariance).
Prior use:    In August 2026 (branch mega-sem) PARaBra was reproduced in Python and scored on 2024:
              0.4385 on all rows; its fixed equal-weight average with transformer 4968492 scored
              0.4555. Those scores and the manuscript's are why PARaBra is the partner, a choice
              informed by 2024 (EVALUATION_SPLIT.md §4 row 13, added with this entry). This entry
              uses history only. 2024 is scored once, at the end, if Part B passes.
Port:         utils/parabra.py (the model code of mega-sem 04c9054, committed there unreviewed;
              unchanged here), scripts/parabra_year_ahead.py, tests/test_parabra.py.
              - The 2024 recipe with year Y in place of 2024. Fit on the raw plot yields of every
                year before Y, in the states of Y's environments. Plot yields are averaged per
                hybrid and environment; a cell with a missing plot stays missing. Environments
                need more than 100 hybrids and are z-scored. Kernel exp(-D / mean D) over all 5,899
                genotyped hybrids (marker data only, as in the 2024 run). A row is predicted by
                its hybrid's mean fitted score over its state's training environments.
              - One addition that 2024 never needed: a state with no earlier environment gets the
                mean over all fitted environments. This affects 2015 (KS, OH, SD: 3 environments,
                1,401 rows), 2016 (AR, MI: 3, 1,383) and 2018 (SC: 1, 494). None in 2019-2022.
              - Scored as the step-1 panel: the same rows (X_train / y_train of year Y), the same
                new / all / known subsets, the same scorer (score_fold: per-environment PCC,
                plot replicates averaged, undefined r = 0).
              - Label-free facts, known before scoring. Training environments / fitted hybrids:
                2015 20 / 851, 2016 43 / 1,676, 2018 91 / 2,161, 2019 113 / 3,071,
                2020 103 / 3,286, 2022 179 / 4,432. Every fit converges.
R0:           Before any year is scored, and with no 2024 yields read, the port fitted on
              2014-2023 must reproduce August's 2024 predictions (j5319272 parabra_submission.csv):
              within-environment r >= 0.99999 in every 2024 environment and largest absolute
              difference <= 0.005 (prediction SD 1.9). Result: 247 environments, 4,939 hybrids and
              99,347 cells as in August; largest difference 0.0011; lowest r 0.9999999. Passes.
              Disclosed: the code behind August's run (utils/parabra.py hash 3b00f46...) is not
              the code committed four days later (b325da9...), and it is lost. The tolerance first
              coded, largest difference <= 1e-4, failed at 0.0011. The port differs from itself by
              0.00097 between 1 and 8 BLAS threads (float32 kernel), so the check was restated as
              above before any year was scored. A smoke run with yields shuffled within each
              environment scored about 0 in every year.
Part A:       PARaBra on the year-ahead folds. Nothing is chosen from it.
              python scripts/parabra_year_ahead.py --output-dir data/results/parabra_year_ahead/v1
              - Primary years 2018, 2020 and 2022: the forward folds fwd_Y, which the transformer
                runs also use. 2015, 2016 and 2019 are reported.
              - Reads per year, for new, all and known hybrids: macro env-PCC with a 95%
                environment-bootstrap interval. Paired difference (environment bootstrap) vs
                ridge + het (ridge_het_w1), ridge (ridge_l1) and Gaussian-kernel ridge (rbf_t1,
                its closest single-environment relative). Rank among the 27 models.
                First-stage h2 per environment.
              - Expectation (before scoring). On new hybrids PARaBra is close to rbf_t1, within
                0.03 in each primary year: an unseen hybrid's prediction comes from the same kind
                of kernel. Borrowing across environments and state averaging should help most
                where the hybrid or its relatives were tested. Expected: above ridge + het on all
                rows in all three primary years, and on new hybrids in two of three. On 2024 (all
                rows) PARaBra scored 0.4385 vs ridge + het 0.324 (row 7). That gap should be
                smaller on the folds, which lack 2024's het spread.
Part B:       Ruled once the transformer runs exist (step 2, GPU, not yet submitted).
              - Members, per fold fwd_Y (Y = 2018, 2020, 2022):
                P = PARaBra from Part A;
                T = the frozen recipe under the LEO-free rule (2026-12-11 entry), trained on the
                    years before Y: mean prediction over epochs 25-400 every 25 and seeds 1-3.
              - Ensemble E = 0.5 z(P) + 0.5 z(T), z taken within each environment over the scored
                rows. Equal weights, fixed now; nothing is fitted.
              - Measured on new hybrids and on all rows (the 2024 target, 0.458, is on all rows).
                best_Y = max(P_Y, T_Y), the member that wins fold Y, known only after scoring.
              - PASS on a subset: the mean over the three folds of E_Y - best_Y is >= -0.005,
                and E_Y - best_Y >= -0.03 in every fold. The fixed average then does as well as
                knowing in advance which member wins each year. FAIL otherwise.
              - Reported: E - P and E - T per fold with paired environment-bootstrap intervals;
                the correlation of the members' within-environment errors; the environments
                where E beats both members.
              - Expectation: PASS is likelier on all rows than on new hybrids. In 2020 every
                panel model scored <= 0.09 on new hybrids; if one member collapses there, the
                average can lose more than 0.03 to the other.
Actions:      - PASS on both subsets: the equal-weight ensemble, with T trained on all of
                2014-2023, is scored on 2024 once (new ledger row) and frozen for the prospective
                test. The frozen recipe alone is reported beside it.
              - PASS on one subset only: reported; the user decides.
              - FAIL: the members are reported separately; the frozen recipe stays the headline.
              - Framing: a PASS makes the headline an ensemble of the transformer and PARaBra,
                not the transformer alone. The neural-only plan drafted on branch mega-sem in
                August (never adopted on main) ruled out blends with non-neural models. The
                current AGENTS.md allows ensemble decisions. How to present it is the user's call.
Cost:         Part A about 1 min on CPU. Part B needs the step-2 runs (three folds x three seeds of
              the frozen recipe), which this entry does not submit.
Outcome A:    (2026-12-14, after commit 0192494; data/results/parabra_year_ahead/v1; R0 passed
              again in the run.) Macro env-PCC [95% environment-bootstrap interval]; differences
              are PARaBra minus the model, paired by environment.

                                         fwd_2018              fwd_2020              fwd_2022              mean
                new hybrids
                  PARaBra                0.076 [0.03, 0.12]    0.041 [-0.01, 0.10]   0.246 [0.20, 0.30]    0.121
                  rank of 27             18                    12                    13
                  - ridge + het          -0.020 [-0.05, 0.02]  -0.025 [-0.11, 0.05]  -0.040 [-0.07, -0.02]
                  - ridge                -0.014                +0.014                -0.027 [-0.05, -0.00]
                  - Gaussian-kernel      -0.030                -0.029                -0.049 [-0.07, -0.02]
                all rows
                  PARaBra                0.103 [0.06, 0.14]    0.119 [0.05, 0.18]    0.297 [0.25, 0.35]    0.173
                  rank of 27             22                    4                     14
                  - ridge + het          -0.021                +0.034                -0.015
                known hybrids
                  PARaBra (rank)         0.328 (18)            0.410 (1)             0.501 (4)
                  - ridge + het          -0.008                +0.124 [0.06, 0.20]   +0.087 [0.02, 0.16]

              - Forward-fold means for comparison: new hybrids ridge + het 0.149, ridge 0.130,
                Gaussian-kernel ridge 0.157; all rows 0.174, 0.173, 0.208.
              - Reported years 2015 / 2016 / 2019: new hybrids 0.168 (5th) / 0.217 (14th) /
                0.136 (14th); all rows 0.201 / 0.225 / 0.181.
              - Expectations: within 0.03 of the Gaussian-kernel ridge on new hybrids in 2018
                (-0.030) and 2020 (-0.029), not in 2022 (-0.049). Above ridge + het on all rows in
                1 of 3 primary years (expected 3), and on new hybrids in 0 of 3 (expected 2). The
                gap to ridge + het on all rows is +0.11 on 2024 and -0.001 on the fold mean:
                smaller, as expected, but gone rather than reduced.
              - On known hybrids PARaBra's rank rises with years of history: 22nd, 22nd, 18th,
                6th, 1st and 4th of 27 from 2015 to 2022.
              - Median first-stage h2 over the training environments: 0.23 (2018), 0.15 (2020),
                0.15 (2022); range 0.01-0.59.
              - Exploratory, after the above: Part B's rule applied with each of the 26 panel
                models in place of the transformer (exploratory_pairs.py / .csv in the output
                directory). Averaging with PARaBra met the rule for 25 of 26 partners on new
                hybrids and 23 of 26 on all rows. With the strongest partners the average beat
                the better member on the fold mean: with the Gaussian-kernel ridge by +0.003 (new)
                and +0.008 (all), with ridge + het by +0.007 and +0.016, and with the
                environment-input boosting model (hgb_env_l15) by +0.001 and +0.001. The
                failures are partners much weaker than PARaBra (ridge at lambda 0.01 on new; ridge
                at lambda 100, het alone and 100-NN on all rows). The panel models are not the
                transformer, so this does not stand in for Part B.
Read A:       PARaBra's 2024 strength does not show in past years. Over history it is a middle
              model of the panel on new hybrids, below ridge + het in every primary year. On all
              rows it is level with ridge + het; on 2024 it beat it by 0.11. As with the panel in
              step 1, a model's standing on 2024 does not follow from its standing over history.
              Where PARaBra is strong is known hybrids once there are many years behind them
              (2020: best of 27). That fits its design: it borrows a tested hybrid's results
              across environments.
              A weaker model can still add to an average: the exploratory pairs met Part B's rule
              with nearly every partner. Part B stays as pre-registered; this makes a PASS
              plausible but does not replace it. Next: the transformer runs on fwd_2018,
              fwd_2020 and fwd_2022 (step 2: frozen recipe, LEO-free rule, three seeds; GPU), which
              need the user's approval.

### 2026-12-14 — The frozen recipe on the year-ahead folds  [PRE-REGISTERED; GPU; history only]
Class:        measurement: the paper recipe's accuracy across years (step 2 of the forward-fold
              plan). Approved by the user on 2026-12-14.
Decision:     (user, 2026-12-14) The model stays neural-only. Part B of the entry above (the
              PARaBra + transformer average) is withdrawn. PARaBra is reported as a non-neural
              reference.
Why:          No past-year validation predicts a new year's model ranking (the reweighting and
              accuracy-on-the-line entries), so the paper reports each model across years under
              one protocol, with 2024 as one more year. The frozen recipe is the one model without
              year-ahead scores. PARaBra's 2024 edge over ridge + het did not show on past years
              (entry above). Whether the transformer's does is open: on 2024 new hybrids the
              full-data average of seeds 1-3 scored 0.315 against ridge + het 0.260 (+0.055).
Design:       configs/paper_recipe_v1_forward.env on top of the frozen recipe, run in one 4-node
              extended job by paper_2024_cells.slurm.
              - Folds fwd_2018, fwd_2020, fwd_2022 (data/results/forward_panel_cv/v1): train on
                every row of the years before Y; score every row of year Y.
              - Seeds 1-3 (training seed = LEO seed), in seed-major order, so a walltime cut
                loses whole seeds, not folds: CELLS="1:1:fwd_2018 1:1:fwd_2020 1:1:fwd_2022
                2:2:fwd_2018 ... 3:3:fwd_2022".
              - The LEO-free rule of the 2026-12-11 entry. FULL_DATA=True keeps each fold's inner
                LEO environments in training as an in-sample monitor; no checkpoint is selected.
                Training ends at epoch 400 (NUM_EPOCHS = MIN_EPOCHS = 401). The averaging window,
                25-400, is the recipe's cosine horizon, min(2 x 200, 401) = 400, as in the full-data
                runs. Real environmental inputs; ALIGNED_YIELD_SCORING=True as in job 6156679.
              - After training, each of the 16 fixed-epoch checkpoints is scored on the fold's year
                (backtest/outer_oof_predictions_epoch_XXXX.csv). 2024 is never scored
                (RUN_EVAL=False).
              - Code changes leave every earlier configuration's behaviour unchanged:
                - utils/dataset.py applies full-data training to the backtest inner split; the
                  outer fold stays held out, and a new test checks it;
                - scripts/train.py allows FULL_DATA with VAL_SCHEME=backtest and scores the
                  fixed-epoch checkpoints on the outer fold;
                - paper_2024_cells.slurm takes an optional fold per cell.
              - A smoke job runs first: 1 node, 3 epochs, fwd_2018, seed 1. The main job depends on
                it.
Metric:       Macro env-PCC on the year's new hybrids (primary); all rows and known hybrids are
              reported. Scored exactly as the step-1 panel and PARaBra (score_fold), so the
              per-environment scores pair with theirs. T = the equal-weight average of
              within-environment z-scored predictions over epochs 25-400 x seeds 1-3 (48 sets), as
              in the 2026-12-11 full-data average.
Reads:        scripts/analyze_forward_runs.py --job <job>, committed with this entry.
              R0  Before any fold score is read, each of the nine runs must have:
                  - trained full-data on exactly its fold's training rows (42,509 / 79,001 /
                    109,712);
                  - come from a clean commit and reached epoch 400;
                  - read no 2024 yields;
                  - all 16 epochs scored on its fold.
                  If any check fails, report it and read nothing.
              R1  Primary. T minus ridge + het on new hybrids, per fold, with a paired
                  environment-bootstrap interval:
                  - edge recurs: the three-fold mean is >= +0.02 and T is ahead in at least 2 of
                    3 folds;
                  - reversed: the mean is <= -0.02 and T is behind in at least 2 of 3 folds;
                  - otherwise, no clear difference.
                  Reported the same way: T against ridge, the Gaussian-kernel ridge, het alone
                  and PARaBra, on new, all and known hybrids.
              R2  Seed-averaging gain: T minus the mean of the three single-seed checkpoint
                  averages. It recurs if positive in all three folds (2024: about +0.02).
              R3  Seed-mean single-checkpoint new-hybrid PCC by epoch, and the best epoch per fold.
                  Also T minus the best fixed-epoch seed average: what averaging costs against an
                  epoch picked after the fact. On 2024 the curve rose to about 0.31 by epoch 125
                  and stayed flat.
              R4  T's rank among the 26 panel models and PARaBra, per fold. The across-years table
                  (2018, 2020, 2022, 2024) for T, ridge + het, ridge, het alone and PARaBra.
Expectation:  (stated before any run) R1 "no clear difference" is likelier than "recurs". Step 1
              found no model whose 2024-like advantage held across years, and the folds lack
              2024's het spread. R2 should recur: averaging is generic.
Actions:      Nothing is chosen from these scores.
              - R4's across-years table is the paper's main comparison. 2024 is one more year,
                reported as retrospective.
              - R1 recurs: the paper can state that the transformer's advantage over ridge + het
                holds across years.
              - R1 no clear difference or reversed: the paper states that the 2024 advantage is
                not seen in past years, as for PARaBra.
              - Later neural changes are judged the same way: each is pre-registered with its rule
                on the three-fold mean, and 2024 is reported as retrospective.
Cost:         One 4-node extended job running the nine runs in order. 400 epochs on all 143,050
              rows took 73 min in job 6156679. Scaled by training rows, that is about 22 / 40 /
              56 min per fold and seed, plus scoring: about 6.5 h. The smoke job uses one node for
              about 20 min. No 2024 labels are used, so there is no ledger row.

Run log:      Smoke job 6180655 passed: 3 epochs, 42,509 training rows (full data), all 18,855 rows
              of 2018 scored at both checkpoints. Running the analysis on its outputs found a
              display bug in R4's table, fixed in 0843c61 before the main job started.
              Job 6180656 ran 2026-12-15 00:02-06:40 (6 h 39 min) at commit 0843c61, with no
              traceback, NaN or OOM lines. R0 passed for all nine runs.
Outcome:      (2026-12-16; scripts/analyze_forward_runs.py --job 6180656 ->
              data/results/forward_runs/6180656.) Macro env-PCC; T = the checkpoint-and-seed average.
              The 2024 column repeats earlier numbers (T: 2026-12-11 entry, seeds 1-3; PARaBra:
              ledger row 13); nothing on 2024 was rescored.

                                        fwd_2018   fwd_2020   fwd_2022   fold mean   2024
                new hybrids
                  T                     0.125      0.068      0.182      0.125       0.315
                  ridge + het           0.096      0.066      0.286      0.149       0.260
                  Gaussian-kernel ridge 0.106      0.071      0.294      0.157
                  PARaBra               0.076      0.041      0.246      0.121
                  het alone             0.044      0.063      0.167      0.091       0.243
                  T's rank of 28        6          4          21
                all rows
                  T                     0.166      0.106      0.267      0.180       0.401
                  ridge + het           0.123      0.085      0.312      0.174       0.324
                  PARaBra               0.103      0.119      0.297      0.173       0.4385
                known hybrids
                  T                     0.409      0.363      0.500      0.424       0.624
                  ridge + het           0.335      0.286      0.413      0.345       0.474

              - R1: T minus ridge + het on new hybrids is +0.030 [-0.015, +0.080], +0.003
                [-0.032, +0.040] and -0.103 [-0.122, -0.083]. The mean is -0.024 [-0.044, -0.002],
                but T is behind in only 1 of 3 folds, so by the rule: no clear difference (as
                expected). All rows: +0.006 [-0.015, +0.028]. Known hybrids: +0.079 [+0.046,
                +0.111], ahead in all three folds.
              - R2: the seed-averaging gain on new hybrids is +0.006 / +0.003 / +0.011, so it
                recurs, but it is smaller than on 2024.
              - R3: the seed-mean single-checkpoint new-hybrid PCC peaks at epoch 50 (2018) and 25
                (2020 and 2022, the first checkpoint), then falls by epoch 400 by 0.032 / 0.026 /
                0.044. Every seed in every fold ends below its peak. T minus the best fixed-epoch
                seed average is -0.018 / -0.011 / -0.024. On 2024 the same curve rose to epoch 125
                and stayed flat, so the shape does not carry over.
              - R4: T ranks 6th / 4th / 21st of 28 models on new hybrids, 6th / 7th / 19th on all
                rows, and 4th / 11th / 5th on known hybrids.
              - Exploratory, after the above:
                - Over the same epochs known-hybrid accuracy rises (seed mean 0.338 -> 0.405 in
                  2018; 0.351 -> 0.369 in 2020 after a dip; 0.444 -> 0.500 in 2022) while
                  new-hybrid accuracy falls. Longer training fits hybrids seen in training at the
                  expense of new ones.
                - [CORRECTED 2026-12-16, next entry: this table counted environments holding only
                  2 hybrids of a family, where r is +1 or -1. PHK76 is wrong as printed: with at
                  least 10 per environment T is 0.069 and PARaBra 0.057. The conclusion that T's
                  new-hybrid score comes partly from ranking families against each other does not
                  hold; the gap below is a weighting difference.]
                  Per tester family: within-environment PCC among the new crosses of one tester
                  (families of 30 or more hybrids), T vs PARaBra:

                    2018   LH195 (tester seen before)   0.134 vs 0.050
                           PHT69 (new tester)           0.025 vs 0.080
                    2020   PHK76 (seen)                -0.053 vs 0.304
                           PHP02 (seen)                 0.105 vs 0.122
                           PHZ51 (seen)                -0.005 vs 0.010
                    2022   LH244 (new tester)           0.182 vs 0.246

                  Hybrid-weighted within-family: T 0.074 / 0.016 / 0.182, PARaBra 0.067 / 0.146 /
                  0.246. T's score over all new hybrids is above its within-family score in 2018
                  (0.125) and 2020 (0.068): part of its new-hybrid accuracy comes from ranking
                  tester families against each other, not from ranking new lines.
                - 2020's new-hybrid scores rest on a few hybrids: the 3 new hybrids with a new
                  tester (47 rows in 8 environments). One of them, PHJ40/PHAJ0, yields 1.3 SD
                  below its environment mean, and both models rank it lowest. Without the 3,
                  T falls from 0.068 to 0.008 and PARaBra from 0.041 to 0.014.
Read:         Across past years the frozen recipe is a middle model on new hybrids, as PARaBra
              is: ahead of ridge + het in 2018, level in 2020, far behind in 2022. Its 2024 edge
              on new hybrids (+0.055) is not seen in past years. Over the four years (three folds
              and 2024) its new-hybrid mean is 0.173 against ridge + het 0.177, and its all-rows
              mean 0.235 against 0.211. Its consistent strength is known hybrids, +0.08 over
              ridge + het in every fold. Its weakness is ranking new lines within a tester family,
              worst when the tester is new (PHT69 in 2018, LH244 in 2022). [CORRECTED 2026-12-16,
              next entry: within families T is level with the linear models in 2018 and 2020;
              its deficit is the LH244 family in 2022. The 2024 reading below loses the
              between-family support it cited.] Training past 25-50
              epochs makes that worse on history while known-hybrid accuracy keeps rising.
              One reading, exploratory and from three folds: 2024 rewards differences between
              groups of new hybrids (its het spread, the near-inbred crosses), which the
              transformer captures; past years reward ranking lines within a family, which it
              does poorly. That would explain why 2024 and history disagree for this model.
              Per the Actions: the across-years table is the paper's main comparison, and the
              paper states that the 2024 advantage on new hybrids is not seen in past years.

---

### 2026-12-16 — Within-family line ranking on the year-ahead folds  [DIAGNOSTIC; CPU; history only]

Question:     The fold runs' exploratory check (entry above) found the transformer ranks new
              lines within a tester family worse than PARaBra, and suggested that its new-hybrid
              accuracy comes partly from ranking families against each other. Is that true when
              set against the linear models, and is it something training does?
Design:       scripts/diagnose_tester_families.py, output
              data/results/tester_family_diagnostic/v1. Folds fwd_2018, fwd_2020, fwd_2022, new
              hybrids only (not seen in any earlier year), one row per (environment, hybrid)
              with plot replicates averaged, as the shared scorer does. A family is one tester's
              new crosses; families with at least 30 new hybrids are scored.
              Models: T (job 6180656, the LEO-free average over checkpoints and seeds), PARaBra
              (parabra_year_ahead/v1), and from the step-1 panel, recomputed year-ahead row by
              row: ridge (ridge_l1), ridge + het (ridge_het_w1), Gaussian-kernel ridge (rbf_t1),
              het alone, tester mean.
              - D1 within-family accuracy: macro env-PCC among one family's new crosses, over
                environments with at least 10 of them; hybrid-weighted over families.
              - D2 between-family accuracy (2018 and 2020; 2022 has one family): env-PCC over
                all new hybrids when each prediction is replaced by its family's mean prediction
                in that environment.
              - D3 where predictions vary (2018 and 2020): the share of the within-environment
                variance of each model's predictions that lies between families, beside the same
                share for the observed yields.
              - D4 agreement: mean within-(environment, family) Pearson r between T and ridge, T
                and PARaBra, ridge and PARaBra, and each of T and ridge with het alone.
              - D5 training: hybrid-weighted within-family PCC of the seed average at each fixed
                epoch, 25 to 400.
How to read:  Written before any panel model or the epoch curves were scored within families.
              The T and PARaBra D1 numbers were already seen in the exploratory check.
              - T under-uses line differences if its D1 is below ridge's in at least 2 of 3 folds
                and its D3 share is above both ridge's and the observed yields'.
              - T varies on the wrong signal if D3 is close to ridge's (within 0.05) but D4
                agreement between T and ridge is low (below 0.5).
              - Training erodes line ranking if D5 at epoch 400 is below its value at epoch 25-50
                in every fold.
              - D2 above D1 for every model would mean that across past years most of the
                attainable new-hybrid signal is between families, for all models alike.
              Nothing is chosen from this; it describes what the next neural change would need
              to fix. No 2024 data.
Run log:      2026-12-16 on login09, CPU, 96 s, at 018135e. The first run (644ac1e) stopped
              before writing or printing any result: the per-family table was built with
              pd.DataFrame on a list of frames; 018135e concatenates them.
Outcome:      Families scored: 2018 LH195 (seen tester, 411 new hybrids) and PHT69 (new, 494);
              2020 PHK76, PHP02, PHZ51 (all seen, 372-376 each); 2022 LH244 (new, 504).

              D1 within-family PCC        T      PARaBra  ridge  ridge+het  Gauss.  het
                2018 LH195               0.118   0.107   0.075   0.117    0.080   0.089
                2018 PHT69               0.025   0.080   0.022   0.042    0.013   0.022
                2020 PHK76               0.069   0.057   0.067   0.065    0.074   0.031
                2020 PHP02               0.105   0.122   0.010   0.099    0.045   0.114
                2020 PHZ51              -0.007   0.014   0.028  -0.007    0.058  -0.033
                2022 LH244               0.182   0.246   0.272   0.286    0.294   0.167
              hybrid-weighted 2018       0.067   0.092   0.046   0.076    0.044   0.052
                              2020       0.056   0.065   0.035   0.053    0.059   0.038
                              2022       0.182   0.246   0.272   0.286    0.294   0.167

              D2 between-family PCC: T 0.044 / 0.076, ridge 0.044 / 0.008, ridge + het
              -0.070 / 0.083, PARaBra -0.025 / 0.029 (2018 / 2020).
              D3 between-family share: observed yields 0.033 / 0.107; T 0.122 / 0.128, ridge
              0.135 / 0.150, ridge + het 0.008 / 0.101, Gaussian-kernel ridge 0.216 / 0.222,
              PARaBra 0.089 / 0.317.
              D4 within-family agreement (2018 / 2020 / 2022): T ~ ridge 0.376 / 0.110 / 0.411;
              T ~ PARaBra 0.492 / 0.589 / 0.588; T ~ het 0.357 / 0.397 / 0.571; ridge ~ PARaBra
              0.231 / 0.036 / 0.447; ridge ~ het -0.155 / -0.118 / 0.130.
              D5 T within-family PCC by epoch (25, 50, 175, 400): 2018 0.061, 0.095, 0.062,
              0.055; 2020 0.045, 0.053, 0.058, 0.053; 2022 0.206, 0.185, 0.171, 0.172.

              - Under-uses line differences: not met. T's D1 is below ridge's in 1 of 3 folds
                (2022), and its D3 share is below ridge's. (Against ridge + het it is below in
                2018 and 2022.)
              - Varies on the wrong signal: met as stated. D3 is within 0.05 of ridge's in both
                folds (0.013, 0.022) and T ~ ridge is below 0.5 in all three. Qualifier: ridge
                and PARaBra also disagree within families (0.04-0.45) while being about as
                accurate, so low agreement is common when every model is near zero. T's
                within-family ranking follows het and PARaBra more than ridge.
              - Training erodes line ranking: not met in every fold. Epoch 400 is below epoch
                25-50 in 2018 (0.055 vs 0.095) and 2022 (0.172 vs 0.206) but not in 2020 (0.053
                vs 0.053 at epoch 50; the curve is flat).
              - D2 above D1 for every model: not met.
              - Measurement caveat found when reading: the families are mostly grown in different
                environments. Only 7 of 27 environments in 2018 and 4 of 22 in 2020 hold two
                scored families with 10 or more hybrids each, so D2 and D3 rest on a few
                environments and are 0 or near 0 elsewhere by construction.
              - Exploratory, after the above: the fold-run entry's per-tester table counted
                environments with only 2 hybrids of a family (2020 PHK76: 5 such environments, r
                = +1 or -1), and the gap between T's new-hybrid score in 2018 (0.125) and its
                hybrid-weighted within-family score (0.067) is weighting: the env-macro score
                averages 27 environments, 22 of them LH195 (T 0.118), while PHT69 (T 0.025) has
                the most hybrids but 12 environments. Scored only on the families' own hybrids,
                pooled within environment, T is 0.127 (2018), 0.072 (2020), 0.182 (2022).
Read:         Across past years the new-hybrid score is line ranking within a tester family,
              because families are rarely grown in the same environment. There, in 2018 and
              2020, every model is near zero and T is level with the linear models (above ridge,
              level with ridge + het, a little below PARaBra). T's year-ahead deficit is one
              family, LH244 in 2022, a new tester: the marker models reach 0.27-0.29 and T 0.18,
              close to het alone (0.167), and T's within-family predictions correlate 0.57 with
              het. In that family T ranks lines largely by heterozygosity rather than by marker
              effects. Longer training lowers within-family ranking in 2018 and 2022, not 2020.
              The fold-run entry's claim that T gains by ranking families against each other is
              withdrawn (corrected there). For a neural change, what would need to improve is
              additive marker signal within a family for a new tester, without losing the
              known-hybrid strength.

---

### 2026-12-16 — Prior work on an additive marker path in the network  [SEARCH; no run]

Question:     Has a direct additive (linear) path from markers to the output, trained with the
              network, been tried in this project, and what does the literature say?
Searched:     commit messages and code on every local and remote branch, the archived AGENTS.md
              (archive/target-backtest-313febb), this log, shared_memory.
Related work already done here (none is the same design):
              - `gcasca16` neural GCA/SCA head (archive, 2026-07-10, CUT): GCA read from the
                transformer's pooled representation, not from raw markers; a linear term on raw
                dominance codes; tester embeddings; low-rank SCA and GxE. One seed; 2024 0.214,
                novel 0.081 (old LEO protocol).
              - `adddom-parent` (archive, 2026-07-10, PARK): additive and dominance codes as input
                tokens plus parent tokens. Kept known-hybrid rank (0.391), lost novel (0.020).
                Still in the code as `use_dual_channel` / `use_parent_embeddings`.
              - SINN staged training (branch sinn, 2026-03): genotype encoder pretrained on
                per-hybrid mean yields; last commit "still overfitting", no recorded outcome.
              - Residual models (train_residual.py): environment-mean head plus residual head.
              - GRM input and GRM-contrastive loss (branch grm, 2026-02).
              - Marker masking 0.2 (2026-10-29 side read, one seed): +0.013 at epoch 50, curve
                still falls.
              - "Ridge-anchored design" (2026-10-29): named after an untuned ridge blend triggered;
                never specified or built; withdrawn 2026-11-03.
              - Classical PCA ridge, kernel and OOF-blend ladders (archive): not neural.
Not tried:    a linear layer from raw additive marker codes to the rank output, trained jointly
              with the network (no branch has it; no linear-skip, wide-and-deep, deepGBLUP or
              ridge-teacher code anywhere).
Literature:   - Cheng et al. 2016, Wide & Deep: a linear model and a deep network trained jointly
                on one output; the linear side memorizes, the deep side generalizes.
              - Lemhadri et al. 2021 (JMLR 22), LassoNet: a network with a linear skip connection;
                a feature enters hidden units only if its linear weight is active.
              - Lee et al. 2023 (Genet Sel Evol), deepGBLUP: network value plus additive,
                dominance and epistatic GBLUP values, summed. Cattle and simulation only; the
                GBLUP parts are mixed-model fits, not network layers.
              - Simchoni & Rosset 2023 (JMLR 24), LMMNN: random effects inside a network via a
                Gaussian likelihood; a kinship random effect would be the mixed-model form.
              - Kusmec, Negus & Yu 2026 (G3 16:jkaf314): on a maize multi-environment hybrid
                dataset, feed-forward networks persistently fail to beat RKHS/GBLUP, are less
                stable across initializations, and SNP PCs degrade accuracy; they recommend
                grounding network designs in quantitative genetics.
              - Montesinos-Lopez et al. 2025 (Front Genet): deep learning vs GBLUP over 14 plant
                datasets; neither is consistently better.
              - Schopp et al. 2017 (G3): across-family accuracy is ~40-60% below within-family and
                depends on relatedness to the predicted family.
              No published GBLUP-as-teacher distillation was found.
Read:         The direct additive path is untried here and has literature support (Wide & Deep,
              LassoNet, deepGBLUP's additive term). It is neural-only when it is a layer trained
              with the network. A separately fitted GBLUP offset (deepGBLUP as published) or a
              ridge teacher would put a non-neural fit into the model or its targets; that is
              the user's call under the neural-only decision. Expected tension: additive ridge
              helps within-family ranking in 2022 (0.272) but is weak on 2024 new hybrids (0.056).

---

### 2026-12-16 — Wide & Deep additive marker path on the year-ahead folds  [PRE-REGISTERED; GPU; history only]

Class:        architecture change: one change to the frozen recipe. The user chose it on
              2026-12-16 ("let's implement the wide and deep architecture first").
Why:          On past years the transformer's new-hybrid deficit is line ranking within one
              family with a new tester (LH244, 2022), where it ranks by heterozygosity and the
              marker models lead it by about 0.09 (diagnostic entry above). A jointly trained
              linear marker path is untried here (search entry above).
Built:        - FullTransformer, WIDE_ADDITIVE=True: wide_weight (1 x 2,224) maps additive codes
                (dosage token minus 1: -1, 0, 1) straight to the rank output, added to the CLS
                head. It is trained with the rest of the network by the same losses and optimizer
                (AdamW, lr 1e-4, weight decay 1e-5), as in Cheng et al. 2016.
              - Zero-initialised without drawing random numbers, so for a given seed every other
                initial weight equals the control's.
              - Shrinkage is input dropout at the recipe's rate, 0.15. On a linear map, dropout
                acts as an L2 penalty that scales with the prediction (Wager, Wang & Liang 2013).
                An explicit L2 term is not used: under the scale-free env-PCC loss the rest of the
                output can rescale around it. By that correspondence 0.15 is roughly ridge lambda
                = p/(1-p) x n_hybrids/n_markers, about 0.2-0.35 in the panel's units, between
                ridge_l0.1 and ridge_l1. Not tuned.
              - configs/paper_recipe_v1_forward_wide.env; run names gain "wide+". Checkpoints
                store the switch, and scripts/eval.py rebuilds it.
              - The existing suite still passes (96, plus the 2 known failures). No unit test
                for the path was added: an edit adding them was stopped by the session's safety
                check. The smoke job is the end-to-end check.
Design:       As the fold-run entry (2026-12-14): folds fwd_2018 / fwd_2020 / fwd_2022 x seeds
              1-3 in seed-major order, one 4-node extended job, the LEO-free rule (full data, no
              selected checkpoint, epochs 25-400). Each run pairs with job 6180656's run of the
              same fold and seed: same training rows, seed, LEO-free rule and code apart from the
              switch. W is the treatment's average over epochs 25-400 x seeds 1-3; T the
              control's.
              Smoke job first: 1 node, 3 epochs, fwd_2018, seed 1, compared with the control's
              smoke job 6180655 at epochs 1 and 2. The main job is submitted only after it passes.
Reads:        scripts/compare_forward_runs.py --job <job>, committed with this entry.
              R0  As the fold-run entry, for the nine treatment runs. If any check fails, report
                  it and read nothing.
              W1  Primary. W minus T on new hybrids per fold, paired environment bootstrap:
                  - helps: the three-fold mean is >= +0.02 and W is ahead in at least 2 of 3 folds;
                  - hurts: the mean is <= -0.02 and W is behind in at least 2 of 3 folds;
                  - otherwise, no clear difference.
              W2  Mechanism. Within-family PCC, hybrid-weighted (the diagnostic's definitions:
                  families of 30+ new hybrids, environments with 10+ of them) for W, T, ridge and
                  ridge + het. The path does what it was built for if W's within-family PCC is
                  above T's for LH244 in 2022.
              W3  Guard. W minus T on known hybrids: fails if the three-fold mean is below -0.02.
              W4  W minus ridge + het on new hybrids, read as R1 of the fold-run entry.
              W5  Descriptive. The wide path alone (codes times each checkpoint's learned
                  weights, averaged as W), beside ridge, on new, all and known hybrids.
Expectation:  (stated before any run) If the path helps, the gain is in 2022, where every marker
              model leads T within the LH244 family; in 2018 and 2020 every model is near zero
              within families. W1 "helps" needs W ahead in 2 of 3 folds, so "no clear
              difference" is the likelier read even if 2022 improves. Known hybrids should hold
              or rise.
Actions:      Nothing here is judged on 2024.
              - W1 helps and W3 holds: KEEP. The path becomes the candidate recipe
                (paper_recipe_v2). Its retrospective 2024 run is pre-registered separately, with
                a ledger row, and reported whatever it scores.
              - W1 no clear difference, W2 met, W3 holds: PARK. Reported as a characterized
                ablation; the recipe does not change.
              - W1 hurts, or W3 fails: CUT.
Cost:         As job 6180656: about 6.6 h on 4 extended nodes; the smoke job a few minutes on one
              node. No 2024 labels are used, so there is no ledger row.
Run log:      All at 4b260f1 except where noted.
              - Smoke 6189742 (2026-12-16, 1 node, GBS 8192) ran out of GPU memory at the first
                step: each GPU held 1,024 rows. Smoke 6189766 reran it at GBS 2048, 256 rows per
                GPU (the same per-GPU share as the 4-node main job), and passed in 3 min 25 s:
                the run name carries "wide+", and its comparison with control smoke 6180655 ran
                end to end (scores not meaningful: different batch size and epochs).
              - Main job 6189795, 4 extended nodes, 2026-12-16 14:27-20:17: eight of nine runs
                finished. The ninth (fwd_2022, seed 3) never trained: wandb.init on rank 0
                timed out after 90 s and the other ranks hit the 600 s NCCL broadcast timeout.
                It left no checkpoint.
              - Rerun 6192657: the same cell and recipe file, WANDB_INIT_TIMEOUT=300, 2026-12-17
                09:53-10:52, finished. It ran at e93fbcf, which differs from 4b260f1 only in
                scripts/compare_forward_runs.py (--rerun, so the analysis takes one cell from
                another job).
              - Analysis: compare_forward_runs.py --job 6189795 --rerun fwd_2022:3:6192657 at
                e93fbcf, login node, about 20 min. Output data/results/forward_runs/
                6189795_vs_6180656; log logs/compare_forward_wide_6189795.log.
Outcome:      R0: all nine treatment runs pass (fwd_2022 seed 3 from 6192657).

              Macro env-PCC              2018    2020    2022    mean
              new    T (6180656)        0.125   0.068   0.182   0.125
                     W                  0.138   0.058   0.287   0.161
                     ridge + het        0.096   0.066   0.286   0.149
                     wide path alone    0.096   0.033   0.245   0.125
                     ridge              0.090   0.027   0.272   0.130
              known  T                  0.409   0.363   0.500   0.424
                     W                  0.429   0.414   0.570   0.471
                     ridge + het        0.335   0.286   0.413   0.345
                     wide path alone    0.368   0.303   0.497   0.389
                     ridge              0.325   0.294   0.432   0.350

              Paired differences [95% environment bootstrap], 2018 / 2020 / 2022 / mean:
              W1 W - T, new         +0.012 [-0.008, +0.031] / -0.010 [-0.041, +0.021] /
                                    +0.105 [+0.083, +0.126] / +0.035 [+0.021, +0.050]
              W3 W - T, known       +0.019 [-0.012, +0.049] / +0.051 [+0.012, +0.085] /
                                    +0.070 [+0.032, +0.108] / +0.047 [+0.026, +0.066]
              W4 W - ridge+het, new +0.042 [-0.002, +0.092] / -0.008 [-0.036, +0.017] /
                                    +0.001 [-0.018, +0.020] / +0.012 [-0.007, +0.031]
                 (T on job 6180656: +0.030 / +0.003 / -0.103 / -0.024 [-0.044, -0.002])
              all rows W - T        +0.016 / -0.002 / +0.095 / +0.037 [+0.023, +0.050]

              W2 within-family PCC        T       W     wide path  ridge  ridge+het
                2018 LH195               0.118   0.115   0.090     0.075   0.117
                2018 PHT69               0.025   0.072   0.040     0.022   0.042
                2020 PHK76               0.069   0.071   0.056     0.067   0.065
                2020 PHP02               0.105   0.087   0.027     0.010   0.099
                2020 PHZ51              -0.007   0.014   0.033     0.028  -0.007
                2022 LH244               0.182   0.287   0.245     0.272   0.286
              hybrid-weighted 2018       0.067   0.092   0.063     0.046   0.076
                              2020       0.056   0.057   0.039     0.035   0.053
              T recomputed here matches the diagnostic's values (max |diff| 8.3e-17).

              - W1: helps, as the rule is written. The mean is +0.035 and W is ahead in 2018
                and 2022. The gain is the 2022 fold, as the expectation said. 2018's lead
                (+0.012) is inside its interval and 2020 is slightly behind, so the 2-of-3
                condition rests on one small positive fold. The expectation's likelier read
                (no clear difference) did not happen only because 2018's point estimate is
                above zero.
              - W2: met. Within LH244 in 2022, W scores 0.287 against T's 0.182, level with
                ridge + het (0.286) and above the wide path alone (0.245), so the two paths add.
                Elsewhere W is level with T, except PHT69 2018 (+0.047) and PHP02 2020 (-0.018).
              - W3: holds. Known hybrids rise in all three folds; the mean interval is above 0.
              - W4: no clear difference from ridge + het. T was behind ridge + het on the
                three-fold mean; W closes the 2022 gap (-0.103 to +0.001).
              - W5: the wide path alone is near ridge on new hybrids (mean 0.125 vs 0.130) and
                above it on known hybrids (0.389 vs 0.350).
Action:       KEEP, by the pre-registered rule (W1 helps, W3 holds). The candidate recipe is
              paper_recipe_v2 = paper_recipe_v1 + WIDE_ADDITIVE=True. Its config file and its
              retrospective 2024 run go in a separate pre-registered entry with a ledger row,
              reported whatever it scores. Not started: it waits for the user.

### 2026-12-17 — paper_recipe_v2 on 2024, retrospective  [PRE-REGISTERED; GPU; 2024 labels, ledger row 14]
Class:        retrospective report of a recipe chosen on history (EVALUATION_SPLIT.md §4 row 14). The
              user approved it on 2026-12-17 ("pre-register the v2 2024 run and submit it").
Question:     paper_recipe_v2, the frozen recipe plus the Wide & Deep additive marker path, was kept on
              the year-ahead folds (entry above, 8ecd47b) before any v2 model was scored on 2024. How
              does it score on 2024 under the LEO-free rule, against the frozen recipe's job 6156679?
Design:       - configs/paper_recipe_v2.env: paper_recipe_v1 + WIDE_ADDITIVE=True, PAPER_RECIPE_ID
                paper_recipe_v2.
              - configs/paper_recipe_v2_fulldata.env: as paper_recipe_v1_fulldata.env (FULL_DATA=True,
                every fixed checkpoint scored on 2024, ALIGNED_YIELD_SCORING=True), except that training
                stops at epoch 400, with checkpoints every 25 epochs from 25 to 400 (16). The cosine
                spans min(2 x 200, NUM_EPOCHS) = 400 epochs for both 401 and 1001, so up to epoch 400
                the only difference from 6156679 is the wide path.
              - Seeds 1-5 (training seed = LEO seed), run in order in one 4-node extended job
                (paper_2024_cells.slurm, CELLS 1:1 ... 5:5). WANDB_INIT_TIMEOUT=300 at submit: the fold
                job lost a run to wandb's 90 s start-up limit. It changes no training setting.
              - V2 = equal-weight average of within-environment z-scored predictions over epochs 25-400
                x seeds 1-5 (80 prediction sets). V1 = the same for 6156679: the 2026-12-11 entry's
                fulldata_avg (0.322 new, 0.403 all, 0.624 known), already reported.
              - Smoke job first: 1 node, GBS 2048, 5 epochs, seed 1, checkpoints at epochs 2 and 4 scored
                on 2024, then the analysis end to end against smoke job 6156635 (the same settings for
                v1). The main job is submitted only after both pass.
Metric:       2024 macro env-PCC on new hybrids (primary); all rows and known hybrids. Scored by
              scripts/score_predictions.py (undefined r = 0), rank-only.
Checks (R0):  Before any 2024 score is read, for each v2 run:
              a. check_run_against_split.py passes with full data and recipe paper_recipe_v2 (143,050
                 training rows, LEO environments as frozen, clean commit, y_test unread);
              b. the run name carries wide+;
              c. seeds 1-3 start from the initial weights of the wide fold runs of the same seed (job
                 6189795: 76c372e9..., 249da82b..., 50e4938f...). The hash does not depend on the
                 training rows: 6156679 and 6180656 match seed by seed;
              d. all 16 fixed checkpoints are scored, for v2 and for 6156679.
              If any check fails, report it and read nothing. A run lost to an infrastructure failure is
              rerun as its own cell (--rerun SEED:JOB) and disclosed.
Reads:        scripts/compare_2024_runs.py --job <job>, committed with this entry.
              [CHECK] V1 reproduces 6156679's fulldata_avg new-hybrid PCC (|diff| <= 1e-9), or the
              script stops.
              V1 (primary): V2 minus V1 on new hybrids, paired environment bootstrap, 95%:
                - v2 better: the difference is >= +0.02 and its interval is above 0;
                - v2 worse: the difference is <= -0.02 and its interval is below 0;
                - otherwise, no clear difference. (The 2026-12-11 entry's R1 rule.)
              V2: the same rule on all rows and on known hybrids.
              V3: V2 and V1 minus ridge + het on new hybrids (AGENTS.md rule 3).
              V4 (descriptive): V2 minus V1 per seed (16-epoch averages); within-family PCC among 2024
                new hybrids for families of 30+ (LH287, 505 new hybrids, a tester absent from
                2014-2023; PHP02, 454) for V2, V1, the wide path alone, ridge, ridge + het and het; the
                wide path alone on new, all and known.
              The all-row score is reported against the main AGENTS.md target (0.458); that is not a
              decision rule.
Expectation:  (stated before any run) Two pulls. On history the path helped most within a new tester's
              family (LH244, 2022), and 2024's largest new-hybrid family has a new tester (LH287). But
              the path is a ridge-like term, and additive ridge is weak on 2024 new hybrids (0.056,
              against 0.243 for heterozygosity alone; reference baselines, 2026-11-11). No clear
              difference on new hybrids is the likelier read. Known hybrids should hold or rise, as in
              all three folds.
Actions:      Nothing is chosen from these scores, and v2 is not changed because of them.
              - Whatever V1 reads, v2's 2024 result is reported beside v1's with this ledger row, stating
                that v2 was chosen on 2014-2023 alone before it was scored on 2024.
              - V1 better: a retrospective gain in line with history.
              - V1 no clear difference: the gain on history does not show on 2024.
              - V1 worse: a year where history and 2024 disagree; reported with the folds in the limits
                section.
              - Which recipe heads the paper is the user's decision; cv00 AGENTS.md names v1 today. If
                the headline moves to v2, the paper says v2's 2024 score was known when it moved.
Cost:         Training to epoch 400 is about 40% of 6156679's 3 h 04 min per seed (~75 min), plus 16
              2024 scorings at ~1.2 min: about 1.6 h per seed, 8 h for five, in a 12 h allocation. The
              smoke job takes about 10 min on one node.
2024 labels:  5 x 16 scorings and the averages above, EVALUATION_SPLIT.md §4 row 14. The smoke job
              scores two throwaway checkpoints on 2024 as well.
Run log:      All at f9f222a, clean tree.
              - Smoke 6193046 (2026-12-17 11:49-11:55, 1 node, GBS 2048, 5 epochs, seed 1) passed: the
                run name carried wide+, its initial weights matched fold seed 1 (76c372e9), and the
                analysis ran end to end against smoke job 6156635 (scores not meaningful).
              - Main job 6193075, 4 extended nodes, submitted 2026-12-17 11:57, ran 20:03-04:27 (8 h 24 min),
                inside the 12 h limit. All five cells finished and each logged a clean tree at f9f222a.
                Seed 1 took 2 h 14 min: a 25 min start-up, 73 min of training, and a 15 min first 2024
                scoring on a cold node (Lustre stat() calls), then about 45 s per scoring. Seeds 2-5 took
                1 h 32-33 min each. No cell was rerun.
              - Six short bash steps (6193075.1-.6, 21:57-21:58, 1-22 s; one failed, one cancelled) were
                attached to the allocation from outside the cell script during seed 1's slow first
                scoring. They ran no training or scoring, and the cell logs show no effect.
              - No 2024 score was read before the job ended: at 22:15 the user chose to wait for all five
                seeds rather than look at seed 1.
              - Analysis: compare_2024_runs.py --job 6193075 at f9f222a, login node, 52 s, 2026-12-18.
                Output data/results/v2_2024/6193075_vs_6156679; log logs/compare_2024_v2_6193075.log.
Outcome:      R0: all five runs pass. Seeds 1-3 start from the wide fold runs' initial weights
              (76c372e9, 249da82b, 50e4938f); seeds 4 and 5 hash ee51ba85 and c4f61d1b. [CHECK]: V1
              reproduces 6156679's fulldata_avg new-hybrid PCC exactly (|diff| 0).

              2024 macro env-PCC [95% env bootstrap]  new                   all                   known
              V2: v2, epochs 25-400 x seeds 1-5   0.312 [0.269, 0.357]  0.394 [0.353, 0.436]  0.603 [0.536, 0.670]
              V1: 6156679 fulldata_avg            0.322 [0.290, 0.353]  0.403 [0.371, 0.434]  0.624 [0.562, 0.685]
              wide path alone                     0.166                 0.308                 0.589
              ridge + het                         0.260                 0.324                 0.474
              het alone                           0.243                 0.201                 0.139
              ridge                               0.056                 0.205                 0.471

              Paired differences [95% environment bootstrap], environments ahead of 22:
              V1  V2 - V1, new             -0.009 [-0.037, +0.018]   12   no clear difference
              V2  V2 - V1, all             -0.009 [-0.027, +0.011]   11   no clear difference
                  V2 - V1, known           -0.021 [-0.042, -0.00003]  8   v2 worse
              V3  V2 - ridge + het, new    +0.053 [+0.026, +0.079]   18
                  V1 - ridge + het, new    +0.062 [+0.035, +0.093]   19

              V4 per seed, V2 - V1 (16-epoch averages of the same seed):
                  seed        1       2       3       4       5
                  new      -0.018  +0.022  +0.011  -0.017  -0.001
                  all      -0.019  +0.007  -0.009  +0.001  +0.009
                  known    -0.013  -0.050  -0.057  +0.013  +0.001
              V4 within-family PCC among 2024 new hybrids (families of 30+ new hybrids, environments
              with 10+ of them):
                  tester (hybrids, envs)   V2     V1    wide path  ridge  ridge + het  het
                  LH287 (505, 13)         0.288  0.268    0.145    0.087     0.265    0.208
                  PHP02 (454, 15)         0.303  0.308    0.128    0.041     0.266    0.274

              - V1: no clear difference, the expectation's likelier read. V2 is 0.009 below V1 on new
                hybrids and ahead in 12 of 22 environments; per seed the difference runs from -0.018 to
                +0.022, with v2 ahead for 2 of 5 seeds.
              - V2: no clear difference on all rows. On known hybrids v2 is worse by the rule, at its
                narrowest margin (-0.021; upper bound -0.00003). Seeds 2 and 3 carry it (-0.050, -0.057);
                seeds 1, 4 and 5 are within 0.013. Known hybrids rose in all three folds (mean +0.047),
                so 2024 is the first year where they fall.
              - V3: both recipes stay ahead of ridge + het on new hybrids.
              - V4: within LH287, 2024's new tester, v2 gains +0.020 over v1, far less than the +0.105
                within LH244 in 2022. The 2022 gain came where marker models led the network within the
                family (ridge 0.272 vs 0.182); within LH287 ridge is weak (0.087) and v1 already matches
                ridge + het (0.268 vs 0.265), so the path had little to add. The wide path alone ranks
                new hybrids at 0.166, above ridge (0.056) and below het alone (0.243).
              - The main AGENTS.md target is 0.458 on all rows; v2 scores 0.394 and v1 0.403. Not a
                decision rule.
Action:       As pre-registered for V1 no clear difference: the gain on history does not show on 2024.
              v2's 2024 result is reported beside v1's with ledger row 14, stating that v2 was chosen on
              2014-2023 alone before it was scored on 2024. The known-hybrid drop (rising on every fold,
              falling on 2024) goes into the limits section with the folds. Nothing is chosen from these
              scores. Which recipe heads the paper stays the user's decision; cv00 AGENTS.md names v1.

---

## 5. Code appendix (reference skeletons — adapt to live `config`/signatures)

These match the existing `models/model.py` / `utils/loss.py` structure (config-driven,
flag-gated). They are starting points, not drop-in final code.

### 5.1 Temporal weather encoder

```python
class WeatherEncoder(nn.Module):
    """Encode a per-environment daily weather sequence into one env-temporal token.
    Input:  w (B, T_days, n_wvars)  e.g. GDD, VPD, ET0, P-ETP, FRUE, Tmin/Tmax, precip
    Output: (B, n_embd)
    """
    def __init__(self, n_wvars, n_embd, n_layers=2, n_heads=4, dropout=0.15, kind="transformer"):
        super().__init__()
        self.in_proj = nn.Linear(n_wvars, n_embd)
        self.kind = kind
        if kind == "transformer":
            layer = nn.TransformerEncoderLayer(n_embd, n_heads, 4 * n_embd,
                                               dropout=dropout, batch_first=True, norm_first=True)
            self.body = nn.TransformerEncoder(layer, n_layers)
        elif kind == "ssm":
            # Mamba/S4 over the time axis — natural fit for an ordered series.
            self.body = build_ssm_stack(n_embd, n_layers)   # external dep
        self.pool = nn.Linear(n_embd, n_embd)               # attention-pool or mean

    def forward(self, w):
        h = self.in_proj(w)                 # (B, T, C)
        h = self.body(h)                    # (B, T, C)
        return self.pool(h.mean(dim=1))     # (B, C)  — swap mean for attention pool
```
Integration: append the returned embedding as an extra token in `_encode`, gated by a
`config.use_weather_seq` flag, alongside (not instead of) the aggregated covariates
until the ablation says otherwise.

### 5.2 Per-feature tokenizer (FT-Transformer style)

```python
class FeatureTokenizer(nn.Module):
    """Per-feature affine: token_i = v_i * W_i + b_i. Identity in content, not just PE."""
    def __init__(self, n_features, n_embd):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features, n_embd)); nn.init.normal_(self.weight, std=0.02)
        self.bias   = nn.Parameter(torch.zeros(n_features, n_embd))

    def forward(self, x):                      # x: (B, n_features)
        return x.unsqueeze(-1) * self.weight + self.bias   # (B, n_features, n_embd)
```
Use for the 702 env scalars; for markers, prefer a per-locus embedding table (or add a
learned locus-position embedding) over the single shared `vocab=3` lookup.

### 5.3 Differentiable cross-GPU env-PCC

```python
def envwise_pcc_ddp(pred, target, env_id, world_size, eps=1e-8, min_samples=4):
    """Per-env Pearson over the FULL global batch by all-gathering sufficient stats.
    Keeps gradients (uses the differentiable all_gather)."""
    import torch.distributed.nn as distnn
    pred, target = pred.squeeze(-1).float(), target.squeeze(-1).float()
    E = int(env_id.max().item()) + 1
    acc = lambda v: v.new_zeros(E).scatter_add(0, env_id, v)
    local = torch.stack([acc(torch.ones_like(pred)), acc(pred), acc(target),
                         acc(pred**2), acc(target**2), acc(pred*target)])      # (6, E)
    g = torch.stack(distnn.all_gather(local)).sum(0)                            # (6, E) summed over ranks
    n, sx, sy, sxx, syy, sxy = g
    n = n.clamp_min(1.0)
    cov  = sxy/n - (sx/n)*(sy/n)
    vx   = (sxx/n - (sx/n)**2).clamp_min(eps)
    vy   = (syy/n - (sy/n)**2).clamp_min(eps)
    r    = (cov / (vx.sqrt()*vy.sqrt() + eps)).clamp(-1, 1)
    valid = g[0] >= min_samples
    return 1.0 - r[valid].mean() if valid.any() else (pred.sum()*0.0 + 1.0)
```

### 5.4 Cross-modal CLIP loss (G↔E)

```python
class CrossModalCLIP(nn.Module):
    """InfoNCE over (genotype, environment) pairs from observed plots.
    Diagonal = true co-occurrences (positives); off-diagonal = mismatched (negatives)."""
    def __init__(self, temp=0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(float(np.log(1/temp))))

    def forward(self, g_emb, e_emb):                      # (B, d) each, projected
        g = F.normalize(g_emb, dim=-1); e = F.normalize(e_emb, dim=-1)
        logits = self.logit_scale.exp() * g @ e.t()       # (B, B)
        labels = torch.arange(g.size(0), device=g.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
```
Caveat to test: needs enough distinct genotypes per batch for meaningful negatives;
env-stratified batching already helps. If negatives are too easy (different envs are
trivially separable), mine harder negatives within tester groups.

---

## 6. Literature backing

### G×E genomic prediction, combining ability, envirotyping
- **Jarquín, D., Crossa, J., Lacaze, X., et al. (2014).** A reaction norm model for
  genomic selection using high-dimensional genomic and environmental data. *Theor.
  Appl. Genet.* 127(3):595–607. doi:10.1007/s00122-013-2243-1. — Foundational
  marker×EC reaction-norm model; justifies factorized/explicit G×E (Phase 4.2) and
  the reaction-norm baseline (Phase 5).
- **Jarquín, D., de Leon, N., Romay, C., et al. (2021).** Utility of climatic
  information via combining ability models to improve genomic prediction for yield
  within the Genomes to Fields maize project. *Front. Genet.* 11:592769.
  doi:10.3389/fgene.2020.592769. — *Directly on this dataset:* climate + combining-
  ability lifts G2F yield prediction; core support for Phase 1 (weather) and the
  combining-ability framing in §0.
- **Costa-Neto, G., Galli, G., Carvalho, H.F., Crossa, J., Fritsche-Neto, R. (2021).**
  EnvRtype: a software to interplay enviromics and quantitative genomics in
  agriculture. *G3* 11(4):jkab040. doi:10.1093/g3journal/jkab040. — Envirotyping
  pipeline (NASA POWER → GDD/VPD/ET0/FRUE) and enviromic kernels; the concrete recipe
  for Phase 1's derived weather features.
- **Costa-Neto, G., Fritsche-Neto, R., Crossa, J. (2021).** Nonlinear kernels,
  dominance, and envirotyping data increase the accuracy of genome-based prediction in
  multi-environment trials. *Heredity* 126:92–106. doi:10.1038/s41437-020-00353-1. —
  Supports the dominance channel (Phase 1.3) and nonlinear E modeling.
- **VanRaden, P.M. (2008).** Efficient methods to compute genomic predictions. *J.
  Dairy Sci.* 91(11):4414–4423. — GRM definition used in `compute_grm_similarity`.
- **Meuwissen, T.H.E., Hayes, B.J., Goddard, M.E. (2001).** Prediction of total
  genetic value using genome-wide dense marker maps. *Genetics* 157(4):1819–1829. —
  Genomic-selection / GBLUP foundation behind Phase 5.

### Deep learning for tabular, sequence, and genomic prediction
- **Gorishniy, Y., Rubachev, I., Khrulkov, V., Babenko, A. (2021).** Revisiting Deep
  Learning Models for Tabular Data (FT-Transformer). *NeurIPS.* — Per-feature
  tokenization (Phase 1.2 / §5.2).
- **Jaegle, A., et al. (2021).** Perceiver: General Perception with Iterative
  Attention (*ICML*); Perceiver IO (companion). — Latent bottleneck for depth at low
  token cost (Phase 4.1).
- **Gu, A., Dao, T. (2023).** Mamba: Linear-Time Sequence Modeling with Selective
  State Spaces. — SSM on ordered marker/weather tracks (Phase 4.3); see also **Gu,
  Goel, Ré (2022)**, S4, *ICLR.*
- **Vaswani, A., et al. (2017).** Attention Is All You Need. *NeurIPS.* — Base
  encoder.
- **Shazeer, N., et al. (2017).** Outrageously Large Neural Networks: the Sparsely-
  Gated Mixture-of-Experts Layer. *ICLR.* — MoE FFN (current best config).
- **Montesinos-López, O.A., Montesinos-López, A., Crossa, J., et al. (2021).** A
  review of deep learning applications for genomic selection. *BMC Genomics.* —
  Survey context for DL-vs-classical in this domain.

### Pretraining & contrastive objectives
- **Devlin, J., et al. (2019).** BERT: Pre-training of Deep Bidirectional Transformers.
  *NAACL.* — Masked-token pretraining → marker MLM (Phase 3.1).
- **He, K., et al. (2022).** Masked Autoencoders Are Scalable Vision Learners. *CVPR.*
  — High-mask-ratio masked pretraining; alternative MLM framing.
- **Radford, A., et al. (2021).** Learning Transferable Visual Models From Natural
  Language Supervision (CLIP). *ICML.* — Cross-modal contrastive → G↔E CLIP
  (Phase 3.2 / §5.4).
- **van den Oord, A., Li, Y., Vinyals, O. (2018).** Representation Learning with
  Contrastive Predictive Coding (InfoNCE). — Contrastive objective behind §5.4.
- **Chen, T., et al. (2020).** A Simple Framework for Contrastive Learning of Visual
  Representations (SimCLR). *ICML.* — Projection-head pattern already used in
  `g_contrast_proj`.

### Ranking objectives & training
- **Blondel, M., et al. (2020).** Fast Differentiable Sorting and Ranking. *ICML.* —
  Differentiable soft-rank losses (Phase 2.3; existing `envspearman`/`ktau`).
- **Loshchilov, I., Hutter, F. (2019).** Decoupled Weight Decay Regularization
  (AdamW). *ICLR.* — Optimizer in use.
- **Huang, G., et al. (2016).** Deep Networks with Stochastic Depth. *ECCV.* —
  Stochastic depth in the encoder.
- Fisher z-transformation (R.A. Fisher, 1915/1921) — variance-stabilizing transform
  motivating the Phase 2.2 training-loss ablation.

### Crop yield / weather-sequence modeling (see also)
- **Messina, C.D., Technow, F., Tang, T., et al. (2018).** Leveraging biological
  insight and environmental variation to improve phenotypic prediction: integrating
  crop growth models with whole-genome prediction. *Eur. J. Agron.* — Crop-growth-
  model-derived stress features as inputs; conceptual backing for envirotyping over
  raw season aggregates.
- **van Klompenburg, T., Kassahun, A., Catal, C. (2020).** Crop yield prediction using
  machine learning: a systematic literature review. *Comput. Electron. Agric.* —
  Survey of weather-driven yield models.
- **Khaki, S., Wang, L. (2019).** Crop yield prediction using deep neural networks.
  *Front. Plant Sci.* — DNN yield prediction precedent.
