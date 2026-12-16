import argparse
import os
import re
import sys
import torch
import random
import numpy as np
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from typing import Iterator, List, Optional
from torch.utils.data import Sampler
import torch.distributed as dist

from utils.scoring import prediction_metrics

@dataclass
class LabelScaler:
    mean: float
    std: float
    def transform(self, x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()
        return (np.asarray(x) - self.mean) / (self.std + 1e-8)
    def inverse_transform(self, z):
        if isinstance(z, torch.Tensor):
            z = z.detach().cpu().numpy()
        return np.asarray(z) * (self.std + 1e-8) + self.mean


def gather_validation_rows(local: torch.Tensor, n_rows: int) -> torch.Tensor:
    """Restore dataset order from a nonshuffled DistributedSampler."""
    shards = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(shards, local.contiguous())
    # The sampler assigns row i to rank i % world_size and pads after the real rows.
    return torch.stack(shards, dim=1).flatten(0, 1)[:n_rows]


def validation_yield_metrics(dataset, predictions: torch.Tensor) -> tuple[float, float]:
    """Score full, dataset-ordered validation predictions in yield units."""
    pred = predictions.detach().cpu().double().numpy().reshape(-1)
    scaler = dataset.label_scalers.get("total")
    if scaler is not None:
        pred = scaler.inverse_transform(pred)
    frame = dataset.meta[["Env", "Hybrid"]].assign(
        Actual=dataset.y_data["Yield_Mg_ha"].to_numpy(dtype=float),
        Pred=pred,
    )
    metrics, _ = prediction_metrics(frame)
    return metrics["env_pcc"], metrics["env_mse"]


CHECKPOINT_ALIASES = ("best_leo", "best_scale", "latest")


def checkpoint_tag_arg(value: str) -> str:
    """Accept a checkpoint alias or a fixed-epoch tag (epoch_NNNN, from CHECKPOINT_EPOCHS)."""
    if value in CHECKPOINT_ALIASES or re.fullmatch(r"epoch_\d{4,}", value):
        return value
    raise argparse.ArgumentTypeError(
        f"invalid checkpoint tag {value!r}: use one of {', '.join(CHECKPOINT_ALIASES)} or epoch_NNNN")


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--g_enc", type=str2bool, default=True)
    p.add_argument("--e_enc", type=str2bool, default=True)
    p.add_argument("--ld_enc", type=str2bool, default=True)
    p.add_argument("--gxe_enc", type=str, default=True)
    p.add_argument("--wg", type=str2bool, default=True, help="Weighted gate for 3-prong architecture")
    p.add_argument("--g_encoder_type", type=str, default=None)
    p.add_argument("--moe_num_experts", type=int, default=None)
    p.add_argument("--moe_top_k", type=int, default=None)
    p.add_argument("--moe_expert_hidden_dim", type=int, default=None)
    p.add_argument("--moe_shared_expert", type=str2bool, default=None)
    p.add_argument("--moe_shared_expert_hidden_dim", type=int, default=None)
    p.add_argument("--moe_loss_weight", type=float, default=None)
    p.add_argument("--full_transformer", type=str2bool, default=False)
    p.add_argument("--full_tf_mlp_type", type=str, default=None)
    p.add_argument("--residual", type=str2bool, default=False)
    p.add_argument("--g_input_type", type=str, default="tokens", choices=["tokens", "grm"],
                   help="Genotype input representation: tokenized markers ('tokens') or GRM-standardized features ('grm').")
    p.add_argument("--env_categorical_mode", type=str, default="drop", choices=["drop", "onehot"],
                   help="Env categorical handling: 'drop' (legacy baseline) or 'onehot' (added feature path).")
    p.add_argument("--env_cat_embeddings", type=str2bool, default=None,
                   help="Deprecated alias: True -> env_categorical_mode=onehot, False -> drop.")
    p.add_argument("--use_parent_embeddings", type=str2bool, default=False,
                   help="Add P1/P2 parent ID tokens. Disabled by default.")
    p.add_argument("--use_dual_channel", type=str2bool, default=False,
                   help="Use additive and dominance marker channels instead of token/scalar marker projection.")
    p.add_argument("--wide_additive", type=str2bool, default=None,
                   help="FullTransformer: add a linear map from additive marker codes to the rank "
                        "output, trained jointly (Wide & Deep). Env WIDE_ADDITIVE. Off by default.")
    p.add_argument("--marker_mask_prob", type=float, default=None,
                   help="FullTransformer, training only: fraction of marker tokens per example whose "
                        "dosage content is zeroed (position kept). 0 disables.")

    p.add_argument("--detach_ymean", type=str2bool, default=True)
    p.add_argument("--lambda_ymean", type=float, default=0.5)
    p.add_argument("--lambda_resid", type=float, default=1.0)

    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--gbs", type=int, default=2048)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--num_epochs", type=int, default=1000)
    p.add_argument("--early_stop", type=int, default=50)

    p.add_argument("--g_layers", type=int, default=1)
    p.add_argument("--ld_layers", type=int, default=1)
    p.add_argument("--mlp_layers", type=int, default=1)
    p.add_argument("--gxe_layers", type=int, default=4)

    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--emb_size", type=int, default=768)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--scale_targets", type=str2bool, default=False)

    p.add_argument("--loss", type=str, default="pcc",
                   help="composite loss string, e.g. 'mse+envpcc'")
    p.add_argument("--loss_weights", type=str, default="1.0",
                   help="comma separated list of weights for each loss, e.g. '1.0,0.5'")
    p.add_argument("--contrastive_mode", type=str, default="none",
                   choices=["none", "g", "e", "g+e"],
                   help="Contrastive ablation mode: none, g, e, or g+e")
    p.add_argument("--contrastive_weight", type=float, default=0.1,
                   help="Weight for genomic contrastive loss (default 0.1)")
    p.add_argument("--contrastive_temperature", type=float, default=0.1,
                   help="Temperature for contrastive loss softmax (default 0.1)")
    p.add_argument("--contrastive_sim_type", type=str, default="grm",
                   help="Genetic similarity type for contrastive loss: grm or ibs")
    p.add_argument("--contrastive_loss_type", type=str, default="mse",
                   help="Contrastive loss type: mse, cosine, or kl")
    p.add_argument("--env_contrastive_weight", type=float, default=0.1,
                   help="Weight for environment contrastive loss")
    p.add_argument("--env_contrastive_temperature", type=float, default=0.5,
                   help="Temperature for environment contrastive loss")
    p.add_argument("--contrastive_warmup_epochs", type=int, default=50,
                   help="Epochs before contrastive objectives begin contributing.")
    p.add_argument("--contrastive_ramp_epochs", type=int, default=50,
                   help="Epochs used to linearly ramp contrastive weights after warmup.")
    p.add_argument("--env_stratified", type=str2bool, default=False,
                   help="Use environment-stratified sampling for envwise losses (recommended for envpcc)")
    p.add_argument("--min_samples_per_env", type=int, default=32,
                   help="Minimum samples per environment in each batch for env-stratified sampling")
    p.add_argument("--val_scheme", type=str, default=None,
                   choices=["year", "leo", "proxy_same_tester", "backtest"],
                   help="Validation scheme. If unset, --leo_val True maps to 'leo', otherwise 'year'.")
    p.add_argument("--backtest_assignments_path", type=str, default=None,
                   help="fold_id,row_index,role(,id) CSV for val_scheme=backtest (see scripts/build_cohort_folds.py).")
    p.add_argument("--backtest_fold_id", type=str, default=None,
                   help="Fold to run from the backtest assignments file.")
    p.add_argument("--outer_audit_every", type=int, default=None,
                   help="Backtest only: also score the outer fold every N epochs for auditing. "
                        "Logged, never used for selection. 0 disables.")
    p.add_argument("--inner_holdout_parent1_frac", type=float, default=None,
                   help="Backtest only: hold out parent1 groups covering about this fraction of training "
                        "rows, adding a novel-hybrid inner validation cell. 0 disables.")
    p.add_argument("--inner_selector", type=str, default=None, choices=["leo", "novel"],
                   help="Backtest only: inner cell whose best checkpoint is the primary result "
                        "(default: novel when the hybrid holdout is on, else leo). Both are scored.")
    p.add_argument("--max_train_minutes", type=float, default=None,
                   help="Stop training after this many minutes so post-training scoring runs "
                        "inside the Slurm limit. 0 disables.")
    p.add_argument("--leo_val", type=str2bool, default=False,
                   help="Use Leave-Environment-Out validation (hold out entire environments, not years)")
    p.add_argument("--leo_val_fraction", type=float, default=0.15,
                   help="Fraction of environments to hold out for LEO validation (default 0.15)")
    p.add_argument("--proxy_tester", type=str, default="PHP02",
                   help="Tester line used for proxy_same_tester validation.")
    p.add_argument("--proxy_holdout_frac", type=float, default=0.20,
                   help="Fraction of proxy tester parent1 groups to hold out for validation.")
    p.add_argument("--proxy_seed", type=int, default=1,
                   help="Seed for grouped proxy validation sampling.")
    p.add_argument("--proxy_validation_mode", type=str, default=None,
                   choices=["none", "same_tester_novel_cross"],
                   help="Optional diagnostic proxy validation logged beside the primary validation metric.")
    p.add_argument("--proxy_disjoint_from_leo", type=str2bool, default=True,
                   help="For proxy diagnostics, remove rows whose environments are already held out by LEO.")
    p.add_argument("--calibration_mode", type=str, default="none",
                   choices=["none", "env_affine"],
                   help="Rank-safe calibration mode. env_affine preserves within-env order.")
    p.add_argument("--calibration_start_epoch", type=int, default=150,
                   help="Epoch when calibration losses start.")
    p.add_argument("--calibration_ramp_epochs", type=int, default=100,
                   help="Epochs used to ramp calibration losses.")
    p.add_argument("--calibration_detach_rank_until_epoch", type=int, default=250,
                   help="Detach rank prediction from calibration branch until this epoch.")
    p.add_argument("--calibration_joint_grad_fraction", type=float, default=0.10,
                   help="Fraction of calibration gradient allowed into rank head after detach period.")
    p.add_argument("--envccc_weight", type=float, default=0.10,
                   help="Environment-wise CCC calibration loss weight.")
    p.add_argument("--huber_weight", type=float, default=0.02,
                   help="SmoothL1/Huber calibration loss weight on calibrated totals.")
    p.add_argument("--debug_probe", type=str2bool, default=None,
                   help="Synchronize and print first-step tensor probes for ROCm crash localization.")
    p.add_argument("--debug_max_steps", type=int, default=None,
                   help="Stop each training epoch after this many steps when debugging. 0 disables.")
    p.add_argument("--debug_skip_backward", type=str2bool, default=None,
                   help="Debug only: skip backward pass.")
    p.add_argument("--debug_skip_optimizer", type=str2bool, default=None,
                   help="Debug only: skip optimizer step.")
    p.add_argument("--debug_no_autocast", type=str2bool, default=None,
                   help="Debug only: disable bf16 autocast for the training step.")
    p.add_argument("--checkpoint_tag", type=checkpoint_tag_arg, default=None,
                   help="Eval-only checkpoint to load: an alias (best_leo, best_scale, latest) from "
                        "checkpoint_manifest.json, or a fixed-epoch checkpoint epoch_NNNN.")
    p.add_argument('--checkpoint_dir', type=str, required=False,
                   help='Directory from train.py for this run')
    args = p.parse_args()
    # Backward compatibility for older scripts/configs that used env_cat_embeddings.
    if getattr(args, "env_cat_embeddings", None) is not None and "--env_categorical_mode" not in sys.argv:
        args.env_categorical_mode = "onehot" if bool(args.env_cat_embeddings) else "drop"
    return args

def make_run_name(args) -> str:
    # helper to shorten float
    def short(x):
        try:
            return f"{float(x):g}"
        except Exception:
            return str(x)

    def _get_arg_env(attr, env_key, default=None, cast=None):
        val = getattr(args, attr, None)
        if val is None:
            env_val = os.getenv(env_key)
            if env_val is None or env_val == "":
                return default
            return cast(env_val) if cast is not None else env_val
        return val
    
    full_transformer = bool(getattr(args, "full_transformer", False))
    g = "g+" if args.g_enc and not full_transformer else ""
    e = "e+" if args.e_enc and not full_transformer else ""
    ld = "ld+" if args.ld_enc and not full_transformer else ""
    full = "fulltf+" if full_transformer else ""
    wg = "wg+" if args.wg and not full_transformer else ""
    res = "res+" if args.residual else ""
    strat = "strat+" if getattr(args, "env_stratified", False) else ""
    val_scheme = getattr(args, "val_scheme", None)
    if val_scheme is None:
        val_scheme = "leo" if getattr(args, "leo_val", False) else "year"
    val_scheme = str(val_scheme).strip().lower()
    if val_scheme == "leo":
        valtag = "leo+"
    elif val_scheme == "proxy_same_tester":
        proxy_tester = str(getattr(args, "proxy_tester", "PHP02")).strip().lower()
        valtag = f"proxy{proxy_tester}+"
    elif val_scheme == "backtest":
        fold_id = _get_arg_env("backtest_fold_id", "BACKTEST_FOLD_ID", None, str)
        valtag = f"bt-{fold_id}+" if fold_id else "bt+"
    else:
        valtag = ""
    cal = "affcal+" if getattr(args, "calibration_mode", "none") == "env_affine" else ""
    parent = "parent+" if getattr(args, "use_parent_embeddings", False) else ""
    dual = "adddom+" if getattr(args, "use_dual_channel", False) else ""
    mmask = _get_arg_env("marker_mask_prob", "MARKER_MASK_PROB", 0.0, float) or 0.0
    dual += f"mmask{mmask:g}+" if mmask > 0 else ""
    dual += "wide+" if _get_arg_env("wide_additive", "WIDE_ADDITIVE", False, str2bool) else ""
    inner_p1 = _get_arg_env("inner_holdout_parent1_frac", "INNER_HOLDOUT_PARENT1_FRAC", 0.0, float) or 0.0
    dual += f"innerhyb{inner_p1:g}+" if val_scheme == "backtest" and inner_p1 > 0 else ""
    # Contrastive mode can come from args or environment.
    # Keep this robust to legacy boolean-style values.
    contrastive_mode_raw = _get_arg_env("contrastive_mode", "CONTRASTIVE_MODE", "none", str)
    contrastive_mode = str(contrastive_mode_raw).strip().lower()
    if contrastive_mode in {"", "false", "0", "off", "none", "no"}:
        contrastive_mode = "none"
    elif contrastive_mode in {"true", "1", "on", "yes"}:
        contrastive_mode = "g"

    if contrastive_mode == "g+e":
        contr = "contrge+"
    elif contrastive_mode == "g":
        contr = "contrg+"
    elif contrastive_mode == "e":
        contr = "contre+"
    else:
        contr = ""
    
    ginput = "grm+" if getattr(args, "g_input_type", "tokens") == "grm" else ""
    env_cat_mode_raw = _get_arg_env("env_categorical_mode", "ENV_CATEGORICAL_MODE", "drop", str)
    env_cat_mode = str(env_cat_mode_raw).strip().lower()
    if env_cat_mode in {"", "false", "0", "off", "none", "no", "drop", "legacy"}:
        env_cat_mode = "drop"
    elif env_cat_mode in {"true", "1", "on", "yes", "onehot", "one_hot", "ohe"}:
        env_cat_mode = "onehot"
    else:
        env_cat_mode = "drop"
    envcat = "env1h+" if env_cat_mode == "onehot" else ""
    # env-input ablations (no-env / shuffled-env baselines) must never share a name with real runs
    env_input_mode = str(_get_arg_env("env_input_mode", "ENV_INPUT_MODE", "real", str)).strip().lower() or "real"
    envcat += f"env{env_input_mode}+" if env_input_mode != "real" else ""
    # full-data runs train on the LEO environments too; never share a name with held-out runs
    envcat += "fulldata+" if _get_arg_env("full_data", "FULL_DATA", False, str2bool) else ""

    if (not full_transformer) and (args.gxe_enc in ["tf", "mlp", "cnn"]):
        gxe = f"{args.gxe_enc}+"
    else:
        gxe = ""

    model_type = (full + g + e + ld + gxe + wg + res + strat + valtag + cal + parent + dual + contr + ginput + envcat).rstrip("+")

    # optional contrastive hyperparameter tag
    contr_tag = ""
    if contrastive_mode in {"g", "g+e"}:
        c_w = short(getattr(args, "contrastive_weight", 0.1))
        c_sim = str(getattr(args, "contrastive_sim_type", "grm")).lower()
        c_lt = str(getattr(args, "contrastive_loss_type", "mse")).lower()
        contr_tag += f"gcontr{c_w}{c_sim}-{c_lt}"
    if contrastive_mode in {"e", "g+e"}:
        e_w = short(getattr(args, "env_contrastive_weight", 0.1))
        e_t = short(getattr(args, "env_contrastive_temperature", 0.5))
        sep = "_" if contr_tag else ""
        contr_tag += f"{sep}econtr{e_w}t{e_t}"

    # optional MoE encoder tag
    g_encoder_type = _get_arg_env("g_encoder_type", "G_ENCODER_TYPE", "dense", str)
    if isinstance(g_encoder_type, str):
        g_encoder_type = g_encoder_type.lower()
    else:
        g_encoder_type = "moe" if g_encoder_type else "dense"

    full_tf_mlp_type = _get_arg_env("full_tf_mlp_type", "FULL_TF_MLP_TYPE", None, str)
    if full_transformer:
        if full_tf_mlp_type is None:
            full_tf_mlp_type = g_encoder_type
        if isinstance(full_tf_mlp_type, str):
            full_tf_mlp_type = full_tf_mlp_type.lower()
        else:
            full_tf_mlp_type = "moe" if full_tf_mlp_type else "dense"

    mlp_type_for_tag = full_tf_mlp_type if full_transformer else g_encoder_type
    moe_tag = ""
    if mlp_type_for_tag == "moe":
        moe_num_experts = _get_arg_env("moe_num_experts", "MOE_NUM_EXPERTS", 4, int)
        moe_top_k = _get_arg_env("moe_top_k", "MOE_TOP_K", 2, int)
        moe_expert_hidden_dim = _get_arg_env("moe_expert_hidden_dim", "MOE_EXPERT_HIDDEN_DIM", None, int)
        moe_shared_expert = _get_arg_env("moe_shared_expert", "MOE_SHARED_EXPERT", False, str2bool)
        moe_shared_expert_hidden_dim = _get_arg_env(
            "moe_shared_expert_hidden_dim", "MOE_SHARED_EXPERT_HIDDEN_DIM", None, int
        )
        moe_loss_weight = _get_arg_env("moe_loss_weight", "MOE_LOSS_WEIGHT", 0.01, float)

        moe_tag = f"moeenc{moe_num_experts}e{moe_top_k}k"
        if moe_expert_hidden_dim is not None:
            moe_tag += f"{moe_expert_hidden_dim}h"
        if moe_shared_expert:
            shared_dim = moe_shared_expert_hidden_dim if moe_shared_expert_hidden_dim is not None else "auto"
            moe_tag += f"_shared{shared_dim}h"
        moe_tag += f"_lb{short(moe_loss_weight)}"

    full_tag = ""

    # loss tag
    terms = [t.strip().lower() for t in args.loss.split("+")]
    if args.loss_weights is not None:
        weights = [short(w) for w in args.loss_weights.split(",")]
    else:
        weights = ["1"] * len(terms)
    
    # prettier tags: omit weights if single-term with weight 1
    if len(terms) == 1 and weights[0] == "1":
        loss_tag = terms[0]
    else:
        weight_tag = "-".join(weights)
        loss_tag = f"{weight_tag}w_" + "-".join(terms)
    
    scale_targets = "_scaled" if args.scale_targets else ""
    layer_tag = (
        f"{args.gxe_layers}gxe_"
        if full_transformer
        else f"{args.g_layers}g_{args.ld_layers}ld_{args.mlp_layers}mlp_{args.gxe_layers}gxe_"
    )
    return (
        f"{model_type}"
        f"{'_' + contr_tag if contr_tag else ''}"
        f"{'_' + moe_tag if moe_tag else ''}"
        f"{'_' + full_tag if full_tag else ''}"
        f"_{loss_tag}_{args.gbs}gbs_{args.lr}lr_{args.weight_decay}wd_"
        f"{args.num_epochs}epochs_{args.early_stop}es_"
        f"{layer_tag}"
        f"{args.heads}heads_{args.emb_size}emb_{args.dropout}do{scale_targets}"
    )


def add_runtime_suffix(run_name: str, seed: Optional[int] = None) -> str:
    """
    Make same-config reruns unique for W&B names and checkpoint directories.
    """
    parts: list[str] = []
    if seed is not None:
        parts.append(f"s{seed}")

    job_id = os.getenv("SLURM_JOB_ID")
    if job_id:
        parts.append(f"j{job_id}")

    array_task_id = os.getenv("SLURM_ARRAY_TASK_ID")
    if array_task_id:
        parts.append(f"a{array_task_id}")

    # a LEO split chosen apart from the training seed (LEO_SEED) is part of the run's identity
    leo_seed = os.getenv("LEO_SEED")
    if leo_seed and seed is not None and int(leo_seed) != int(seed):
        parts.append(f"leo{int(leo_seed)}")

    name_suffix = os.getenv("RUN_NAME_SUFFIX") or os.getenv("WANDB_NAME_SUFFIX")
    if name_suffix:
        parts.append(str(name_suffix).strip())

    if not parts:
        return run_name
    return f"{run_name}__{'_'.join(parts)}"


def split_runtime_suffix(run_name: str) -> tuple[str, Optional[str]]:
    """
    Split a runtime-unique run name into its stable config name and suffix.
    """
    base, sep, suffix = run_name.partition("__")
    return base, suffix if sep else None


def resolve_model_type(args) -> str:
    """
    Prefer the checkpoint directory basename during eval so logged model_type
    exactly matches the trained run name, including contrastive tags.
    """
    checkpoint_dir = getattr(args, "checkpoint_dir", None)
    if checkpoint_dir:
        return Path(checkpoint_dir).resolve().name
    return make_run_name(args)

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # make cudnn deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # optional, but slower
    # torch.use_deterministic_algorithms(True)

# need a seed function for dataloader workers
def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32  # each worker gets a distinct initial seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class EnvStratifiedSampler(Sampler[List[int]]):
    """
    Environment-stratified sampler for DDP training.
    
    Creates batches that pack multiple environments together, ensuring each
    environment has at least `min_samples_per_env` samples for reliable 
    within-environment correlation.
    
    OPTIMIZED: Pre-computes batch structure once at init, only shuffles per epoch.
    Uses numpy for fast array operations.
    
    Algorithm:
        1. For each environment, split samples into chunks of `min_samples_per_env`
        2. Pack chunks from different environments into batches of `batch_size`
        3. Each batch now has ~(batch_size / min_samples_per_env) environments,
           each with at least `min_samples_per_env` samples
    
    Usage:
        sampler = EnvStratifiedSampler(
            env_ids=train_ds.env_id_tensor.tolist(),
            batch_size=256,
            shuffle=True,
            rank=rank,
            world_size=world_size,
            min_samples_per_env=32,
        )
        loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=4)
    """
    
    def __init__(
        self,
        env_ids: List[int],
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        drop_last: bool = False,
        min_samples_per_env: int = 32,
    ):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.min_samples_per_env = min_samples_per_env
        self.epoch = 0
        
        # DDP settings
        if rank is None:
            if dist.is_available() and dist.is_initialized():
                self.rank = dist.get_rank()
                self.world_size = dist.get_world_size()
            else:
                self.rank = 0
                self.world_size = 1
        else:
            self.rank = rank
            self.world_size = world_size if world_size is not None else 1
        
        # Convert to numpy for speed
        env_ids_np = np.array(env_ids)
        
        # Pre-compute chunk structure (done ONCE at init, not every epoch)
        # Group indices by environment using numpy
        unique_envs = np.unique(env_ids_np)
        self.env_indices = {env: np.where(env_ids_np == env)[0] for env in unique_envs}
        
        # Pre-compute which environments have enough samples
        self.valid_envs = [env for env, idx in self.env_indices.items() 
                          if len(idx) >= min_samples_per_env]
        
        # Pre-compute chunk boundaries for each env (start_idx, end_idx pairs)
        self.env_chunks = {}
        for env in self.valid_envs:
            n = len(self.env_indices[env])
            n_full_chunks = n // min_samples_per_env
            self.env_chunks[env] = n_full_chunks
        
        # Total number of chunks
        self.total_chunks = sum(self.env_chunks.values())
        
        # Pre-compute batch structure (how many chunks per batch)
        self.chunks_per_batch = batch_size // min_samples_per_env
        self.n_batches_total = (self.total_chunks + self.chunks_per_batch - 1) // self.chunks_per_batch
        
        # For DDP: each rank gets a subset
        self.n_batches = (self.n_batches_total + self.world_size - 1) // self.world_size
        
        # Build initial batches
        self._current_batches = None
    
    def _build_batches(self):
        """Build batches for current epoch - optimized with numpy."""
        rng = np.random.default_rng(self.seed + self.epoch)
        
        # Step 1: Create all chunks with shuffled indices within each env
        all_chunks = []
        for env in self.valid_envs:
            indices = self.env_indices[env].copy()
            if self.shuffle:
                rng.shuffle(indices)
            
            # Split into chunks
            n_chunks = self.env_chunks[env]
            for i in range(n_chunks):
                start = i * self.min_samples_per_env
                end = start + self.min_samples_per_env
                all_chunks.append(indices[start:end])
        
        # Step 2: Shuffle chunk order
        if self.shuffle:
            chunk_order = rng.permutation(len(all_chunks))
            all_chunks = [all_chunks[i] for i in chunk_order]
        
        # Step 3: Pack chunks into batches using numpy concatenation
        all_batches = []
        for i in range(0, len(all_chunks), self.chunks_per_batch):
            batch_chunks = all_chunks[i:i + self.chunks_per_batch]
            if batch_chunks:
                batch = np.concatenate(batch_chunks)
                if not self.drop_last or len(batch) >= self.batch_size // 2:
                    all_batches.append(batch.tolist())
        
        # Step 4: Shuffle batch order
        if self.shuffle:
            batch_order = rng.permutation(len(all_batches))
            all_batches = [all_batches[i] for i in batch_order]
        
        # Step 5: Pad to ensure all ranks have same number of batches (DDP requirement)
        # Without this, ranks with fewer batches finish early and deadlock on gradient sync
        n_total = len(all_batches)
        batches_per_rank = (n_total + self.world_size - 1) // self.world_size  # ceil division
        n_padded = batches_per_rank * self.world_size
        
        # Pad by repeating batches from the beginning
        if n_padded > n_total:
            all_batches = all_batches + all_batches[:n_padded - n_total]
        
        # Distribute to this rank - now guaranteed equal count
        self._current_batches = all_batches[self.rank::self.world_size]
    
    def __iter__(self) -> Iterator[List[int]]:
        self._build_batches()
        return iter(self._current_batches)
    
    def __len__(self) -> int:
        # Approximate length (exact after first iteration)
        if self._current_batches is not None:
            return len(self._current_batches)
        return self.n_batches
    
    def set_epoch(self, epoch: int):
        """Set epoch for shuffling (call before each epoch like DistributedSampler)."""
        self.epoch = epoch


class HybridEnvSampler(Sampler[int]):
    """
    Hybrid sampler that mixes environment-stratified and random sampling.
    
    This gives a balance between:
    - Environment-stratified: Good for envwise_pcc, but may reduce diversity
    - Random: Good for MSE/global metrics, but bad for envwise correlation
    
    Usage:
        sampler = HybridEnvSampler(
            env_ids=train_ds.env_id_tensor.tolist(),
            batch_size=256,
            env_batch_ratio=0.5,  # 50% env-stratified, 50% random
            rank=rank,
            world_size=world_size,
        )
        loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler)
    """
    
    def __init__(
        self,
        env_ids: List[int],
        total_samples: int,
        env_batch_ratio: float = 0.5,
        shuffle: bool = True,
        seed: int = 42,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ):
        self.env_ids = env_ids
        self.total_samples = total_samples
        self.env_batch_ratio = env_batch_ratio
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        
        # DDP settings
        if rank is None:
            if dist.is_available() and dist.is_initialized():
                self.rank = dist.get_rank()
                self.world_size = dist.get_world_size()
            else:
                self.rank = 0
                self.world_size = 1
        else:
            self.rank = rank
            self.world_size = world_size if world_size is not None else 1
        
        # Group indices by environment
        self.env_to_indices = defaultdict(list)
        for idx, env in enumerate(env_ids):
            self.env_to_indices[env].append(idx)
        
        self.num_samples = (total_samples + self.world_size - 1) // self.world_size
    
    def _generate_indices(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        
        indices = []
        envs = list(self.env_to_indices.keys())
        
        # Env-stratified portion
        n_env_samples = int(self.total_samples * self.env_batch_ratio)
        if self.shuffle:
            perm = torch.randperm(len(envs), generator=g).tolist()
            envs = [envs[i] for i in perm]
        
        env_idx = 0
        while len(indices) < n_env_samples:
            env = envs[env_idx % len(envs)]
            env_indices = self.env_to_indices[env]
            # Add all samples from this env (or remaining needed)
            needed = min(len(env_indices), n_env_samples - len(indices))
            if self.shuffle:
                perm = torch.randperm(len(env_indices), generator=g)[:needed].tolist()
                indices.extend([env_indices[i] for i in perm])
            else:
                indices.extend(env_indices[:needed])
            env_idx += 1
        
        # Random portion
        n_random = self.total_samples - len(indices)
        if n_random > 0:
            all_indices = list(range(self.total_samples))
            perm = torch.randperm(len(all_indices), generator=g)[:n_random].tolist()
            indices.extend([all_indices[i] for i in perm])
        
        # Shuffle all together
        if self.shuffle:
            perm = torch.randperm(len(indices), generator=g).tolist()
            indices = [indices[i] for i in perm]
        
        # Distribute to ranks
        indices = indices[self.rank::self.world_size]
        return indices
    
    def __iter__(self) -> Iterator[int]:
        return iter(self._generate_indices())
    
    def __len__(self) -> int:
        return self.num_samples
    
    def set_epoch(self, epoch: int):
        self.epoch = epoch
