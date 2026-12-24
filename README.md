# GP-Transformer

A Transformer-based model for **Genomic Prediction (GP)** of maize grain yield, developed for the [Genomes to Fields (G2F) Initiative](https://www.genomes2fields.org/) prediction competition. The model predicts hybrid maize yield across diverse field environments by jointly learning from high-dimensional genotypic markers and environmental covariates.

## Competition Goal

The G2F competition challenges participants to predict grain yield for maize hybrids grown across North American field trials spanning multiple years (2014–2024). The key difficulty is **Genotype × Environment (GxE) interaction:** the same hybrid performs differently across environments due to soil, weather, management, and their interactions with genetic background. Models are evaluated on **macro-averaged per-environment Pearson correlation coefficient (PCC)**, which rewards consistent within-environment ranking of hybrids rather than absolute yield prediction.

## Data

| Split | Years | Purpose |
|-------|-------|---------|
| Train | 2014–2022 for a 2023 holdout, 2014–2023 with `FULL_DATA=True` | Model fitting |
| Validation | 2023 or LEO | With full-data training, LEO monitors in-sample fit and the ensemble uses fixed checkpoints |
| Development benchmark | 2024 | Retrospective comparison of models and ensembles |

Each sample consists of:
- **Genotype (G):** 2,024 SNP marker tokens (encoded as 0 / 0.5 / 1) or GRM-standardized continuous features
- **Environment (E):** 705 numeric covariates (weather, soil, management) + optional categorical features (irrigation, treatment, previous crop)
- **Target:** Grain yield (mg/Ha)

Data files are expected under `data/` following the `maize_data_*` directory structure with `X_train.csv`, `y_train.csv`, `X_test.csv`, `y_test.csv`.

## Architecture

### Model Variants

| Model | Class | Description |
|-------|-------|-------------|
| **FullTransformer** | `FullTransformer` | Primary architecture. Tokenizes all inputs (CLS + SNP markers + env features) into a single sequence, applies sinusoidal positional encoding, and processes through Pre-LN transformer blocks. A CLS token pools the final representation for yield regression. |
| **FullTransformerResidual** | `FullTransformerResidual` | Extends FullTransformer with a residual decomposition head: predicts env-mean yield + genotype-specific residual separately. |
| **GxE_Transformer** | `GxE_Transformer` | Three-prong encoder architecture with independent G, E, and LD encoders fused via learned weighted gating, then processed by a GxE interaction module (transformer, MLP, or CNN). |
| **GxE_ResidualTransformer** | `GxE_ResidualTransformer` | Adds residual yield decomposition to the three-prong architecture. |

### Core Components

| Component | Description |
|-----------|-------------|
| **G_Encoder** | Transformer encoder for genotype tokens with CLS pooling. Supports dense or MoE blocks. |
| **E_Encoder** | Multi-layer MLP with residual connections for environmental covariates. |
| **LD_Encoder** | 1D ResNet CNN processing one-hot encoded markers for linkage-disequilibrium patterns. |
| **MoE Layer** | Mixture-of-Experts with Top-K gating, optional shared expert, and load-balancing loss. |
| **FlashAttention** | Bidirectional self-attention via `F.scaled_dot_product_attention`. |
| **Stochastic Depth** | Linearly increasing drop-path rate across transformer blocks. |

### GxE Interaction Backends

The three-prong model supports three GxE fusion strategies (set via `GXE_ENC`):

- **`tf`** — Transformer blocks over the concatenated G+E token sequence (default)
- **`mlp`** — Residual MLP blocks over mean-pooled representations
- **`cnn`** — 1D ResNet blocks over the concatenated sequence

## Training

Training uses **PyTorch DDP** across multiple AMD MI250X GPUs on ORNL Frontier. Key settings are configured as environment variables in `train.slurm`.

### Hyperparameters

| Parameter | Variable | Default | Description |
|-----------|----------|---------|-------------|
| Global batch size | `GBS` | 1024 | Divided evenly across GPUs |
| Learning rate | `LR` | 1e-4 | AdamW with cosine schedule |
| Weight decay | `WEIGHT_DECAY` | 1e-5 | AdamW regularization |
| Embedding dim | `EMB_SIZE` | 256 | Transformer hidden dimension |
| Attention heads | `HEADS` | 4 | Multi-head attention |
| GxE layers | `GXE_LAYERS` | 1 | Transformer depth for GxE interaction |
| Dropout | `DROPOUT` | 0.15 | Applied throughout |
| Early stopping | `EARLY_STOP` | 200 | Patience (epochs) |
| Max epochs | `NUM_EPOCHS` | 3000 | Upper bound for training |

### Loss Functions

Composite losses are specified via `LOSS` (e.g., `"envpcc"`, `"mse+envpcc"`) with per-component weights in `LOSS_WEIGHTS`.

| Loss | Description |
|------|-------------|
| `envpcc` | 1 - uniform macro average of valid local-batch per-environment Pearson correlations |
| `pcc` | 1 − global Pearson correlation |
| `mse` | Mean squared error |
| `envspearman` | 1 − macro-averaged per-environment Spearman correlation (differentiable via soft ranks) |
| `spearman` | 1 − global differentiable Spearman correlation |
| `envmse` | Macro-averaged per-environment MSE |
| `envpairsoft` | Pairwise cross-entropy with sigmoid targets from observed yield gaps |
| `envlistnet` | Listwise cross-entropy between target and prediction softmax distributions |
| `envpairhuber` | Huber loss on within-environment pairwise yield differences |
| `envpairhard` | Pairwise logistic ranking with hard order labels and probability 0.5 for ties |
| `ktau` | Differentiable Kendall-tau ranking loss |
| `xi` | Reserved placeholder; `build_loss("xi")` raises until `XiLoss.forward()` is implemented |

The four comparison losses average comparisons within each environment and then
weight environments equally. They compare the supplied rows; aggregate physical
replicates before use if pair-level weighting is required. Environments with
fewer than two rows are omitted; an all-singleton batch returns differentiable
zero. `--ranking_temperature` (default 1) controls the probabilistic losses;
`--pair_huber_delta` (default 1) controls Huber. Normal training fits one population
SD on its actual training targets and divides predictions and targets by it
inside the comparison loss. Temperature/delta use those globally scaled units;
the model outputs and calibration targets retain their existing units. An
explicit positive `--ranking_target_scale` overrides that training-only fit.
The controlled suite already standardizes its targets and defaults to scale 1.
Scales, temperature and delta must be finite and positive. These losses do not fit environment mean yield,
so their raw outputs have no absolute-yield calibration claim. Any fitted scale
must come from training rows. No per-environment standardization is applied.

### Contrastive Learning (Optional)

Auxiliary contrastive objectives align learned representations with known genetic/environmental similarity structures.

| Variable | Options | Description |
|----------|---------|-------------|
| `CONTRASTIVE_MODE` | `none`, `g`, `e`, `g+e` | Which contrastive heads to activate |
| `CONTRASTIVE_SIM_TYPE` | `grm`, `ibs` | Genetic similarity metric |
| `CONTRASTIVE_LOSS_TYPE` | `mse`, `cosine`, `kl` | How to match embedding vs. target similarity |

### Validation Strategies

| Strategy | Variable | Description |
|----------|----------|-------------|
| Year-based | default | Train ≤ 2022, validate on 2023 |
| **LEO** | `LEO_VAL=True` | Leave-Environment-Out: hold out 15% of environments (all years) |
| Proxy same-tester selector | `VAL_SCHEME=proxy_same_tester` | Hold out grouped parent1 crosses for one tester as an ablation selector; not the primary policy |
| Proxy same-tester diagnostic | `PROXY_VALIDATION_MODE=same_tester_novel_cross` | Log `val_proxy/*` beside LEO using default `PROXY_TESTER=PHP02`, `PROXY_HOLDOUT_FRAC=0.20`, and `PROXY_DISJOINT_FROM_LEO=True` |
| Env-stratified batching | `ENV_STRATIFIED=True` | Ensures each batch contains ≥ `MIN_SAMPLES_PER_ENV` samples per environment for stable envwise loss computation |

### PCC-First Scale Workflow

The `dev/gxe-pcc-scale` branch keeps the main trunk optimized for macro environment PCC and treats scale improvements as secondary diagnostics unless rank is preserved.

Key flags:

| Flag | Values | Purpose |
|------|--------|---------|
| `--val_scheme` | `year`, `leo`, `proxy_same_tester`, `backtest` | Select the validation or historical transfer protocol |
| `--checkpoint_tag` | `best_leo`, `best_scale`, `latest` | Eval alias loaded from `checkpoint_manifest.json` |
| `--calibration_mode` | `none`, `env_affine` | Environment-only affine calibration, `softplus(a(E)) * rank_pred + b(E)`, preserving within-env rank order |
| `--contrastive_warmup_epochs` / `--contrastive_ramp_epochs` | integer | Sweep e-contrastive schedule without changing the trunk loss |
| `--proxy_validation_mode` | `none`, `same_tester_novel_cross` | Optional proxy diagnostic logged beside canonical LEO metrics; not used for checkpoint selection |
| `--use_parent_embeddings` | bool | Add parent ID tokens with `UNK=0` for unseen parents |
| `--use_dual_channel` | bool | Use additive and dominance marker channels |
| `--snp_tokenizer` | `shared`, `feature_affine`, `shared_feature_affine` | FullTransformer genotype embedding; `shared_feature_affine` retains the shared genotype-state lookup and adds a zero-initialized dosage weight and bias per locus |

Recommended launch path:

```bash
# Primary trunk run; writes best_leo.pt and checkpoint_manifest.json
sbatch best_train.slurm

# Rank-first campaign phases
bash sweep_econtrastive_pcc.sh --dry --phase baseline
bash sweep_econtrastive_pcc.sh --dry --phase grid
TOP_CONFIGS="top1:0.1:0.5,top2:0.2:0.25,top3:0.15:1.0" bash sweep_econtrastive_pcc.sh --dry --phase repeat-top

# Evaluate a saved run with the PCC-selected checkpoint
python -u scripts/eval.py --checkpoint_dir checkpoints/RUN_NAME --checkpoint_tag best_leo

# Fit a nonnegative stack on out-of-fold rolling-year predictions, then apply once to 2024
python -u scripts/stack_predictions.py \
  --train-predictions "data/results/rolling_oof/*_scored_predictions.csv" \
  --test-predictions "data/results/2024_candidates/*_scored_predictions.csv"
```

`scripts/eval.py` writes scored predictions, per-environment metrics, seen/novel hybrid metrics, tester metrics, prediction-scale diagnostics and a run-level metrics CSV under `data/results/`. The 2024 labels in `y_test.csv` guide retrospective development. A prospective assessment requires a frozen recipe and separate untouched data.

SINN-style structured-interaction ablations are available through `scripts/train_sinn.py` and `slurm/sinn_pipeline.sh`. They fit split-aware decomposition targets and support explicit additive output plus bilinear interaction with differential LR for encoder fine-tuning.

## Usage

### Submit a Training Job

```bash
sbatch train.slurm
```

Edit the environment variables at the top of `train.slurm` to configure the model and hyperparameters. Training logs, checkpoints, and evaluation results are saved to `logs/`, `checkpoints/`, and `data/results/` respectively. Metrics are tracked via [Weights & Biases](https://wandb.ai/).

`DIAGNOSTICS_INTERVAL=25` enables fixed-panel diagnostics in `scripts/train.py`;
`selection_free.slurm` enables them by default. `DIAGNOSTICS_HYBRIDS_PER_ENV=64`
and `DIAGNOSTICS_SEED=0` select pairs without labels, retaining every plot
replicate of each selected pair. The panel is independent of the training seed
and sampler. Panels can differ when the actual training/validation partitions
differ; the saved row manifests and hashes identify each panel exactly.
`checkpoints/<run>/diagnostics/` contains those manifests, predictions, shared
PCC/MSE scores and environment-level bootstrap SDs, plus within/between-tester
PCC contributions and family-centered PCC. The manifest records training-pair
overlap. With `FULL_DATA=True`, the LEO panel is in-sample.

W&B logs six total-head trends per panel under `diagnostics/<panel>/total/`.
They cover macro env-PCC, macro env-MSE, family-centered PCC, the between-tester PCC
contribution, interaction contrast PCC and crossover balanced accuracy.
Validation also logs new-hybrid env-PCC when that subset exists. Undefined
values and interactions with insufficient coverage are skipped. Both heads,
all subsets, within-tester interactions and bootstrap summaries remain in the
local files. Rank-head MSE is omitted. Collection preserves the
PyTorch RNG and uses unpadded distributed shards. These diagnostics do not
feed the loss, stopping rule, or checkpoint selection. They measure fitting and
failure modes, and are not a validated predictor of future-year accuracy.

`scripts/score_predictions.py --diagnostics` applies the same family and genetic
novelty measurements to saved predictions, writing `diagnostic_scores.csv` and
`diagnostic_per_env.csv`. Each source file is scored separately; checkpoint
files are not silently averaged into an ensemble. This path reads 2024 labels
and must be reported as retrospective development when used to guide choices.

`scripts/score_predictions.py --interactions` adds a direct G×E diagnostic.
It freezes up to 64 observed environment pairs and up to 12 common hybrids
per pair, using identifiers only. For every selected pair of hybrids it scores
the difference between their yield gaps in the two environments. All four
corners must be observed; plot replicates are averaged first. Output includes
the fixed designs, source contrasts, and `interaction_scores.csv`, separately
for all and within-tester rectangles. Correlation uses both orientations of
each contrast and equal total weight per environment pair. Crossovers are
reported separately because environment-dependent scaling can create raw
contrasts while preserving ranks. `--rank-only NAME` omits contrast error and
skill in yield units for that model. The zero-interaction error is the baseline.
The endpoint/seed bootstrap preserves shared IDs but gives approximate,
conditional diagnostic intervals; it does not resolve phenotype noise,
relatedness between different hybrids, or model-selection uncertainty.
The same measurements run on the fixed panels during instrumented training.
Interaction corners are chosen jointly from each partition's full observed
metadata. Collection adds the required complete pairs and their replicates to
the inference batch; ordinary PCC still uses its original fixed panel only.
Separate collection-row manifests make this coverage explicit. Fewer than
three environments, three hybrids, three environment pairs, or six rectangles
is marked `insufficient_coverage`, with contrast correlation and bootstrap
intervals omitted. Passing this minimal guard does not establish population
representativeness or validate the approximate intervals.

Controlled learnability tests use the actual FullTransformer at a small size:

```bash
CONTROLLED_LEARNING=True sbatch -J controlled-learning debug.slurm
# Or use one CPU thread without SLURM:
python scripts/train.py --controlled_learning True --control_device cpu \
  --control_output_dir data/results/controlled_learning_cpu
# Compare all isolated objectives on the fixed synthetic controls:
CONTROLLED_LEARNING=True \
CONTROL_OBJECTIVES="mse envpcc envpairsoft envlistnet envpairhuber envpairhard" \
  sbatch -J objective-controls debug.slurm
```

Defaults are three seeds and 400 fixed optimizer steps for additive,
planted-interaction and independently shuffled-label targets, with both
isolated MSE and env-PCC objectives. Separate roles hold out pairs, genotypes,
environments, or both; target normalization and analytical reference fits
use training rows only. `protocol.json` records the criteria before training.
Results include final checkpoints, predictions, learning curves, shared-score
intervals, direct interaction scores and `outcomes.csv`. Existing results are
never overwritten. Command completion means the measurements finished;
`outcomes.csv` separately records failed learning criteria. These controls
test a small model with isolated losses, not the full production-scale,
regularized training recipe, CSV preprocessing pipeline or field transfer.
`CONTROL_OBJECTIVES`, `CONTROL_SEEDS`, `CONTROL_STEPS`, `RANKING_TEMPERATURE`
and `PAIR_HUBER_DELTA` configure the controlled SLURM path; their defaults retain
the original MSE/env-PCC comparison. Direct CLI equivalents include
`--control_objectives` and `--control_seeds`. The suite records objective values,
per-environment scores, and fixed-grid genetic-effect curves/crossover locations
for the planted interaction. All comparisons use the same training-only global
target normalization. MSE skill is reported only for the MSE baseline; the other
objectives use ranking/interaction criteria and omit yield-scale error claims.

The 2024 launcher accepts `LOSS`, `RANKING_TEMPERATURE` and `PAIR_HUBER_DELTA`
overrides while retaining environment-stratified sampling for all comparison
objectives. For example:

```bash
CELLS="1 2 3" LOSS=envlistnet ANALYZE_2024=True sbatch selection_free.slurm
```

`ANALYZE_2024=True` runs the existing checkpoint averager after all cells succeed.
Its seed-inclusive comparison uses control 6156679, the five-seed control/Wide
& Deep incumbent (6156679/6193075), and fixed candidate weights 0/0.1/0.25/0.5.
`ensemble_env_seed_*` outputs recompute normalizations after resampling seeds.
The original `scores.csv` intervals condition on the fixed trained ensemble.
The local `new_within_tester` rows measure family-centered PCC on new hybrids.
After fixing blend weights using full environments, the scorer subtracts each
environment and tester group's new-hybrid mean from yields and separately
from predictions, then scores the residuals by environment. Only the all-row
comparison determines the experiment disposition.
Raw epoch-400 yield-scale metrics are reported separately. All 2024-guided
choices remain retrospective development.

### Key Environment Variables

```bash
# Architecture selection
FULL_TRANSFORMER=True       # Use FullTransformer (vs. three-prong GxE)
G_ENC=True                  # Enable genotype encoder (three-prong only)
E_ENC=True                  # Enable environment encoder (three-prong only)
LD_ENC=True                 # Enable LD encoder (three-prong only)
GXE_ENC=tf                  # GxE backend: tf, mlp, cnn
WG=True                     # Weighted gating for three-prong fusion

# Genotype input
G_INPUT_TYPE=tokens          # "tokens" (discrete SNPs) or "grm" (continuous)

# MoE settings
G_ENCODER_TYPE=moe           # "dense" or "moe"
MOE_NUM_EXPERTS=8
MOE_TOP_K=2
MOE_SHARED_EXPERT=True
```

## Project Structure

```
GP-Transformer/
├── models/
│   ├── config.py          # Config dataclass (all hyperparameters)
│   ├── model.py           # FullTransformer, GxE_Transformer, and residual variants
│   ├── transformer.py     # Attention, MLP, TransformerBlock, MoE blocks, G_Encoder
│   ├── moe.py             # Mixture-of-Experts layer (Top-K gating, shared expert)
│   ├── mlp.py             # MLP blocks, E_Encoder
│   └── cnn.py             # 1D ResNet blocks, LD_Encoder
├── scripts/
│   ├── train.py           # DDP training loop with checkpointing
│   ├── eval.py            # Checkpoint evaluation, metrics, and result export
│   ├── train_residual.py  # Training script for residual model variants
│   └── train_rolling.py   # Rolling-window temporal training
├── utils/
│   ├── dataset.py         # GxE_Dataset, data loading, env-stratified sampling
│   ├── loss.py            # All loss functions (envpcc, contrastive, ranking, etc.)
│   ├── utils.py           # CLI parsing, run naming, samplers, helpers
│   └── get_lr.py          # Cosine learning rate schedule
├── data/                  # Competition datasets (not tracked)
├── train.slurm            # Primary SLURM job script
├── best_train.slurm       # Best-config training script
└── notebooks/             # Analysis notebooks
```

## Requirements

- Python 3.9+
- PyTorch 2.0+ (with ROCm support for AMD GPUs)
- `wandb`, `scipy`, `scikit-learn`, `python-dotenv`, `tqdm`
- Optional: `torchsort` (for differentiable Spearman loss)

## Hardware

Developed and tested on [ORNL Frontier](https://www.olcf.ornl.gov/frontier/) — AMD MI250X GPUs with ROCm 6.3.1, NCCL/RCCL backend for distributed training.
