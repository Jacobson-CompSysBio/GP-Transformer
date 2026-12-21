# import packages
import os, sys
import wandb
import argparse
from pathlib import Path
from dotenv import load_dotenv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error

import torch
from torch.utils.data import DataLoader

sys.path.append(str(Path(__file__).resolve().parent.parent))

from utils.dataset import *
from models.config import *
from models.model import *
from utils.checkpoints import resolve_checkpoint_path
from utils.loss import macro_env_pearson
from utils.scoring import read_id_env
from utils.utils import *

RESULTS_DIR = Path("data/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR = 'data/maize_data_2014-2023_vs_2024_v2/'

# safer pcc to avoid nans
def _safe_pcc(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return np.nan
    # if our data is constant, return nan
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return np.nan
    r = pearsonr(a, b)[0]
    return r # robust to old/new scipy versions


def _safe_linear_fit(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    actual = np.asarray(actual, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    valid = np.isfinite(actual) & np.isfinite(pred)
    actual = actual[valid]
    pred = pred[valid]
    if actual.size < 2 or np.allclose(actual, actual[0]):
        return np.nan, np.nan
    try:
        slope, intercept = np.polyfit(actual, pred, 1)
    except Exception:
        return np.nan, np.nan
    return float(slope), float(intercept)


def _rebuild_env_scaler(payload: dict) -> StandardScaler | None:
    if not payload:
        return None
    scaler = StandardScaler()
    scaler.mean_ = np.array(payload['mean'], dtype=float)
    scaler.scale_ = np.array(payload['scale'], dtype=float)
    scaler.var_ = np.array(payload['var'], dtype=float)
    scaler.n_features_in_ = int(payload['n_features_in'])
    if 'feature_names_in' in payload:
        scaler.feature_names_in_ = np.array(payload['feature_names_in'], dtype=object)
    return scaler

def _rebuild_y_scalers(payload: dict) -> dict | None:
    if not payload:
        return None
    return {k: LabelScaler(v['mean'], v['std']) for k, v in payload.items()}

def _rebuild_marker_stats(payload: dict) -> dict | None:
    if not payload:
        return None
    return {
        "p": np.asarray(payload["p"], dtype=np.float32),
        "scale": np.asarray(payload["scale"], dtype=np.float32),
        "valid": np.asarray(payload["valid"], dtype=np.float32),
        "columns": list(payload["columns"]),
    }

def load_data(args,
              split: str = "test",
              batch_size: int = 32,
              env_scaler: StandardScaler | None = None,
              y_scalers: dict | None = None,
              marker_stats: dict | None = None,
              g_input_type: str = "tokens",
              env_categorical_mode: str = "drop",
              parent_vocab: dict | None = None):

    ds = GxE_Dataset(
        split=split,
        data_path=DATA_DIR,
        scaler=env_scaler,
        y_scalers=y_scalers,
        scale_targets=args.scale_targets,
        g_input_type=g_input_type,
        env_categorical_mode=env_categorical_mode,
        marker_stats=marker_stats,
        parent_vocab=parent_vocab,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, pin_memory=True)
    return ds, loader

def evaluate(model,
             test_loader: DataLoader,
             y_scalers: dict | None,
             device: torch.device):

    model.eval()
    rows = []

    with torch.no_grad():
        for xb, yb in tqdm(test_loader):
            # get things on device
            for key, value in xb.items():
                xb[key] = value.to(device, non_blocking=True)

            # forward pass
            out = model(xb)
            if isinstance(out, dict):
                rank_out = out.get("rank", out["total"])
                out = out['total']
            else:
                rank_out = out

            # inverse transform if we have scalers
            if y_scalers and 'total' in y_scalers:
                out = y_scalers['total'].inverse_transform(out)
                rank_out = y_scalers['total'].inverse_transform(rank_out)
                pred = np.array(out, dtype=float).ravel()
                rank_pred = np.array(rank_out, dtype=float).ravel()
            else:
                pred = out.detach().cpu().numpy().ravel()
                rank_pred = rank_out.detach().cpu().numpy().ravel()
            actual = np.asarray(yb['Yield_Mg_ha'], dtype=float)
            
            # track env for location-avg 
            env = np.asarray(yb['Env']).astype(str)

            has_y = ('Yield_Mg_ha' in yb)
            if has_y:
                actual = np.asarray(yb['Yield_Mg_ha'], dtype=float)
            else:
                actual = np.full_like(pred, fill_value=np.nan, dtype=float)

            env = np.asarray(yb['Env']).astype(str) if 'Env' in yb else np.array(['UNK'] * len(pred))
            sample_id = np.asarray(yb.get('id', [''] * len(pred))).astype(str)
            hybrid = np.asarray(yb.get('Hybrid', [''] * len(pred))).astype(str)
            parent1 = np.asarray(yb.get('parent1', [''] * len(pred))).astype(str)
            parent2 = np.asarray(yb.get('parent2', [''] * len(pred))).astype(str)
            rows.extend(zip(
                sample_id.tolist(),
                env.tolist(),
                hybrid.tolist(),
                parent1.tolist(),
                parent2.tolist(),
                actual.tolist(),
                pred.tolist(),
                rank_pred.tolist(),
            ))
    
    # convert our multi-dimensional list to a dataframe
    df = pd.DataFrame(rows, columns=['id', 'Env', 'Hybrid', 'parent1', 'parent2', 'Actual', 'Pred', 'RankPred'])

    # filter to finite pairs for metric computation
    y_true = df['Actual'].to_numpy(dtype=float)
    y_pred = df['Pred'].to_numpy(dtype=float)
    valid_mask = np.isfinite(y_true) & np.isfinite(y_pred)
    df_valid = df.loc[valid_mask].copy()

    if len(df_valid):
        # global results
        y_true_valid = df_valid['Actual'].to_numpy(dtype=float)
        y_pred_valid = df_valid['Pred'].to_numpy(dtype=float)
        global_pcc = _safe_pcc(y_true_valid, y_pred_valid)
        global_mse = float(mean_squared_error(y_true_valid, y_pred_valid))
        pred_slope, pred_intercept = _safe_linear_fit(y_true_valid, y_pred_valid)
        rank_pred_slope, rank_pred_intercept = _safe_linear_fit(
            y_true_valid,
            df_valid['RankPred'].to_numpy(dtype=float),
        )

        # env-avg Pearson via shared helper (same as training selection metric)
        env_ids = pd.Categorical(df_valid['Env'].astype(str)).codes
        macro_env_pcc_t = macro_env_pearson(
            pred=torch.tensor(y_pred_valid, dtype=torch.float32, device=device),
            target=torch.tensor(y_true_valid, dtype=torch.float32, device=device),
            env_id=torch.tensor(env_ids, dtype=torch.long, device=device),
            min_samples=2,
        )
        macro_env_pcc = (
            float(macro_env_pcc_t.item())
            if bool(torch.isfinite(macro_env_pcc_t).item())
            else np.nan
        )

        # per-env tables for reporting
        grp = df_valid.groupby('Env', sort=False)[['Actual', 'Pred']]
        pcc_by_env = pd.Series({
            env: _safe_pcc(g['Actual'].to_numpy(), g['Pred'].to_numpy())
            for env, g in grp
        }).dropna()
        rank_pcc_by_env = pd.Series({
            env: _safe_pcc(g['Actual'].to_numpy(), g['RankPred'].to_numpy())
            for env, g in df_valid.groupby('Env', sort=False)[['Actual', 'RankPred']]
        }).dropna()
        counts = grp.size().loc[pcc_by_env.index]
        weighted_env_pcc = (
            float(np.nansum(pcc_by_env.values * counts.values) / counts.values.sum())
            if len(pcc_by_env)
            else np.nan
        )

        mse_by_env = pd.Series({
            env: float(mean_squared_error(g['Actual'].to_numpy(), g['Pred'].to_numpy()))
            for env, g in grp
        }).dropna()
        macro_env_mse = float(mse_by_env.mean()) if len(mse_by_env) else np.nan
    else:
        global_pcc = np.nan
        global_mse = np.nan
        pred_slope = np.nan
        pred_intercept = np.nan
        rank_pred_slope = np.nan
        rank_pred_intercept = np.nan
        macro_env_pcc = np.nan
        weighted_env_pcc = np.nan
        macro_env_mse = np.nan
        pcc_by_env = pd.Series(dtype=float)
        rank_pcc_by_env = pd.Series(dtype=float)

    results = {
        'global_pcc': float(global_pcc) if not np.isnan(global_pcc) else None,
        'global_mse': global_mse,
        'pred_slope': pred_slope,
        'pred_intercept': pred_intercept,
        'rank_pred_slope': rank_pred_slope,
        'rank_pred_intercept': rank_pred_intercept,
        'env_pcc': macro_env_pcc,
        'env_mse': macro_env_mse,
        'env_pcc_weighted': weighted_env_pcc,
        'pcc_by_env': pcc_by_env,
        'rank_pcc_by_env': rank_pcc_by_env,
    }

    return results, df

def plot_results(model_type: str,
                 actuals: list,
                 preds: list):

    #find line of best fit
    actuals = np.array(actuals, dtype=float).ravel()
    preds = np.array(preds, dtype=float)

    # if preds is 2d, take first col, else, flatten
    if preds.ndim > 1:
        preds = preds.reshape(len(preds), -1)[:, 0]
    else:
        preds = preds.ravel()

    a, b = np.polyfit(actuals, preds, 1)

    #add points to plot
    plt.scatter(actuals, preds)

    #add line of best fit to plot
    plt.plot(actuals, a*actuals+b, color="orange")

    plt.title("Predicted vs. Actual Maize Yield")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")

    out_path = RESULTS_DIR / f"{model_type}_pred_plot.png"
    plt.savefig(out_path)
    plt.close()
    
    return out_path


def save_results(model_type: str, df: pd.DataFrame, out_dir: Path = RESULTS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    # df must have ['Env','Actual','Pred']
    if not set(['Env','Actual','Pred']).issubset(df.columns):
        raise ValueError("save_results expects a dataframe with columns: Env, Actual, Pred")

    def _safe(g):
        return _safe_pcc(g['Actual'].to_numpy(), g['Pred'].to_numpy())

    by_env = (df.groupby('Env', sort=False)
                .apply(lambda g: _safe(g))
                .dropna()
                .rename('pearson')
                .reset_index())
    by_env = by_env.sort_values('pearson', ascending=False).reset_index(drop=True)
    out_path = out_dir / f"{model_type}_location_results.csv"
    by_env.to_csv(out_path, index=False)
    return out_path


def _split_metrics(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for group, g in df.groupby(group_col, dropna=False, sort=False):
        yt = g["Actual"].to_numpy(dtype=float)
        yp = g["Pred"].to_numpy(dtype=float)
        yr = g["RankPred"].to_numpy(dtype=float) if "RankPred" in g else yp
        valid = np.isfinite(yt) & np.isfinite(yp)
        valid_rank = np.isfinite(yt) & np.isfinite(yr)
        rows.append({
            group_col: str(group),
            "n": int(valid.sum()),
            "pcc": _safe_pcc(yt[valid], yp[valid]) if valid.any() else np.nan,
            "rank_pcc": _safe_pcc(yt[valid_rank], yr[valid_rank]) if valid_rank.any() else np.nan,
            "pred_slope": _safe_linear_fit(yt[valid], yp[valid])[0] if valid.any() else np.nan,
            "pred_intercept": _safe_linear_fit(yt[valid], yp[valid])[1] if valid.any() else np.nan,
            "rank_pred_slope": _safe_linear_fit(yt[valid_rank], yr[valid_rank])[0] if valid_rank.any() else np.nan,
            "rank_pred_intercept": _safe_linear_fit(yt[valid_rank], yr[valid_rank])[1] if valid_rank.any() else np.nan,
            "mse": float(mean_squared_error(yt[valid], yp[valid])) if valid.any() else np.nan,
        })
    return pd.DataFrame(rows)


def save_scoreboard(
    model_type: str,
    df: pd.DataFrame,
    out_dir: Path = RESULTS_DIR,
    checkpoint_dir: str | Path | None = None,
):
    """
    Save no-leak audit artifacts. Test labels are used only here, after checkpoint
    selection, to analyze final behavior by environment, novelty, and tester.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    train_hybrids = set(read_id_env(Path(DATA_DIR) / "X_train.csv")["Hybrid"])

    scored = df.copy()
    scored["Hybrid"] = scored["Hybrid"].astype(str)
    scored["novel_hybrid"] = ~scored["Hybrid"].isin(train_hybrids)
    scored["tester"] = scored["parent2"].fillna("").astype(str).replace({"": "UNK"})
    scored["model_name"] = str(model_type)
    scored["checkpoint_dir"] = str(Path(checkpoint_dir).resolve()) if checkpoint_dir else ""

    env_rows = []
    for env, g in scored.groupby("Env", sort=False):
        yt = g["Actual"].to_numpy(dtype=float)
        yp = g["Pred"].to_numpy(dtype=float)
        yr = g["RankPred"].to_numpy(dtype=float)
        valid = np.isfinite(yt) & np.isfinite(yp)
        valid_rank = np.isfinite(yt) & np.isfinite(yr)
        env_rows.append({
            "Env": str(env),
            "n": int(valid.sum()),
            "env_pcc": _safe_pcc(yt[valid], yp[valid]) if valid.any() else np.nan,
            "rank_env_pcc": _safe_pcc(yt[valid_rank], yr[valid_rank]) if valid_rank.any() else np.nan,
            "pred_slope": _safe_linear_fit(yt[valid], yp[valid])[0] if valid.any() else np.nan,
            "pred_intercept": _safe_linear_fit(yt[valid], yp[valid])[1] if valid.any() else np.nan,
            "rank_pred_slope": _safe_linear_fit(yt[valid_rank], yr[valid_rank])[0] if valid_rank.any() else np.nan,
            "rank_pred_intercept": _safe_linear_fit(yt[valid_rank], yr[valid_rank])[1] if valid_rank.any() else np.nan,
            "env_mse": float(mean_squared_error(yt[valid], yp[valid])) if valid.any() else np.nan,
        })
    env_metrics = pd.DataFrame(env_rows)
    novelty_metrics = _split_metrics(scored, "novel_hybrid")
    tester_metrics = _split_metrics(scored, "tester").sort_values("n", ascending=False)

    paths = {
        "scored": out_dir / f"{model_type}_scored_predictions.csv",
        "env": out_dir / f"{model_type}_env_metrics.csv",
        "novelty": out_dir / f"{model_type}_novelty_metrics.csv",
        "tester": out_dir / f"{model_type}_tester_metrics.csv",
    }
    scored.to_csv(paths["scored"], index=False)
    env_metrics.to_csv(paths["env"], index=False)
    novelty_metrics.to_csv(paths["novelty"], index=False)
    tester_metrics.to_csv(paths["tester"], index=False)
    return paths, env_metrics, novelty_metrics, tester_metrics

def load_model(device: torch.device,
               args):

    ckpt_root = Path(args.checkpoint_dir)
    checkpoint_tag = getattr(args, "checkpoint_tag", None)
    best_path = resolve_checkpoint_path(ckpt_root, checkpoint_tag)
    print(f"Loading model from {best_path}")
    payload = torch.load(best_path, map_location="cpu")
    state = payload["model"]
    config = payload.get("config", {})

    g_enc = config.get("g_enc", args.g_enc)
    e_enc = config.get("e_enc", args.e_enc)
    ld_enc = config.get("ld_enc", args.ld_enc)
    gxe_enc = config.get("gxe_enc", args.gxe_enc)
    blk = config.get("block_size", None)
    n_env_fts = config.get("n_env_fts", None)
    g_layer = config.get("g_layers", args.g_layers)
    ld_layer = config.get("ld_layers", args.ld_layers)
    mlp_layer = config.get("mlp_layers", args.mlp_layers)
    gxe_layer = config.get("gxe_layers", args.gxe_layers)
    n_head = config.get("n_head", args.heads)
    n_embd = config.get("n_embd", args.emb_size)
    # Support both old "moe" key and new "wg" key for backwards compatibility
    moe = config.get("wg", config.get("moe", args.wg))
    loss = config.get("loss", args.loss)
    loss_weights = config.get("loss_weights", args.loss_weights)
    residual = config.get("residual", args.residual)
    full_transformer = config.get("full_transformer", getattr(args, "full_transformer", False))
    g_encoder_type = config.get("g_encoder_type", getattr(args, "g_encoder_type", "dense"))
    moe_num_experts = config.get("moe_num_experts", getattr(args, "moe_num_experts", 4))
    moe_top_k = config.get("moe_top_k", getattr(args, "moe_top_k", 2))
    moe_expert_hidden_dim = config.get("moe_expert_hidden_dim", getattr(args, "moe_expert_hidden_dim", None))
    moe_shared_expert = config.get("moe_shared_expert", getattr(args, "moe_shared_expert", False))
    moe_shared_expert_hidden_dim = config.get("moe_shared_expert_hidden_dim", getattr(args, "moe_shared_expert_hidden_dim", None))
    moe_loss_weight = config.get("moe_loss_weight", getattr(args, "moe_loss_weight", 0.01))
    g_input_type = config.get("g_input_type", getattr(args, "g_input_type", "tokens"))
    snp_tokenizer = config.get("snp_tokenizer", "shared")
    env_categorical_mode = config.get(
        "env_categorical_mode",
        ("onehot" if bool(config.get("env_cat_embeddings", False)) else getattr(args, "env_categorical_mode", "drop")),
    )
    env_categorical_mode = normalize_env_categorical_mode(env_categorical_mode)
    full_tf_mlp_type = config.get("full_tf_mlp_type", getattr(args, "full_tf_mlp_type", None))
    calibration_mode = config.get("calibration_mode", getattr(args, "calibration_mode", "none"))
    use_parent_embeddings = config.get("use_parent_embeddings", getattr(args, "use_parent_embeddings", False))
    use_dual_channel = config.get("use_dual_channel", getattr(args, "use_dual_channel", False))
    n_parents = config.get("n_parents", 1)
    if full_tf_mlp_type is None:
        full_tf_mlp_type = g_encoder_type
    if isinstance(full_tf_mlp_type, str):
        full_tf_mlp_type = full_tf_mlp_type.lower()
    else:
        full_tf_mlp_type = "moe" if full_tf_mlp_type else "dense"

    # build scalers
    env_scaler = _rebuild_env_scaler(payload.get("env_scaler", None))
    y_scalers = _rebuild_y_scalers(payload.get("y_scalers", None))
    marker_stats = _rebuild_marker_stats(payload.get("marker_stats", None))
    parent_vocab = payload.get("parent_vocab", None)

    config = Config(block_size=blk,
                    g_input_type=g_input_type,
                    snp_tokenizer=snp_tokenizer,
                    n_g_layer=g_layer,
                    n_ld_layer=ld_layer,
                    n_mlp_layer=mlp_layer,
                    n_gxe_layer=gxe_layer,
                    n_head=n_head,
                    n_embd=n_embd,
                    n_env_fts=n_env_fts)
    # stash MoE settings so downstream components can read from config if needed
    config.g_encoder_type = g_encoder_type
    config.moe_num_experts = moe_num_experts
    config.moe_top_k = moe_top_k
    config.moe_expert_hidden_dim = moe_expert_hidden_dim
    config.moe_shared_expert = moe_shared_expert
    config.moe_shared_expert_hidden_dim = moe_shared_expert_hidden_dim
    config.moe_loss_weight = moe_loss_weight
    config.full_tf_mlp_type = full_tf_mlp_type
    config.calibration_mode = calibration_mode
    config.use_parent_embeddings = use_parent_embeddings
    config.use_dual_channel = use_dual_channel
    config.n_parents = n_parents
    if full_transformer:
        if residual:
            model = FullTransformerResidual(
                config,
                mlp_type=full_tf_mlp_type,
                moe_num_experts=moe_num_experts,
                moe_top_k=moe_top_k,
                moe_expert_hidden_dim=moe_expert_hidden_dim,
                moe_shared_expert=moe_shared_expert,
                moe_shared_expert_hidden_dim=moe_shared_expert_hidden_dim,
                moe_loss_weight=moe_loss_weight,
                residual=residual,
            ).to(device)
            model.detach_ymean_in_sum = args.detach_ymean
        else:
            model = FullTransformer(
                config,
                mlp_type=full_tf_mlp_type,
                moe_num_experts=moe_num_experts,
                moe_top_k=moe_top_k,
                moe_expert_hidden_dim=moe_expert_hidden_dim,
                moe_shared_expert=moe_shared_expert,
                moe_shared_expert_hidden_dim=moe_shared_expert_hidden_dim,
                moe_loss_weight=moe_loss_weight,
            ).to(device)
    elif residual:
        model = GxE_ResidualTransformer(g_enc=g_enc,
                                        e_enc=e_enc,
                                        ld_enc=ld_enc,
                                        gxe_enc=gxe_enc,
                                        moe=moe,
                                        g_encoder_type=g_encoder_type,
                                        moe_num_experts=moe_num_experts,
                                        moe_top_k=moe_top_k,
                                        moe_expert_hidden_dim=moe_expert_hidden_dim,
                                        moe_shared_expert=moe_shared_expert,
                                        moe_shared_expert_hidden_dim=moe_shared_expert_hidden_dim,
                                        moe_loss_weight=moe_loss_weight,
                                        residual=residual,
                                        config=config).to(device)
        model.detach_ymean_in_sum = args.detach_ymean
    else:
        model = GxE_Transformer(g_enc=g_enc,
                                e_enc=e_enc,
                                ld_enc=ld_enc,
                                gxe_enc=gxe_enc,
                                moe=moe,
                                g_encoder_type=g_encoder_type,
                                moe_num_experts=moe_num_experts,
                                moe_top_k=moe_top_k,
                                moe_expert_hidden_dim=moe_expert_hidden_dim,
                                moe_shared_expert=moe_shared_expert,
                                moe_shared_expert_hidden_dim=moe_shared_expert_hidden_dim,
                                moe_loss_weight=moe_loss_weight,
                                config=config).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()

    return model, y_scalers, env_scaler, marker_stats, g_input_type, env_categorical_mode, parent_vocab

def _test_metric_payload(results) -> dict:
    columns = {
        "pearson": "global_pcc",
        "mse": "global_mse",
        "pred_slope": "pred_slope",
        "pred_intercept": "pred_intercept",
        "rank_pred_slope": "rank_pred_slope",
        "rank_pred_intercept": "rank_pred_intercept",
        "env_avg_pearson": "env_pcc",
        "env_avg_mse": "env_mse",
        "env_avg_pearson_weighted": "env_pcc_weighted",
    }
    return {f"test/{name}": float(results[column]) for name, column in columns.items()
            if column in results and pd.notna(results[column])}


def collect_checkpoint_scores(checkpoint_dir: str) -> pd.DataFrame:
    """Every scored checkpoint of one run, from the per-checkpoint metrics CSVs.

    Each CSV records the checkpoint_dir it came from, so a run's checkpoints are found by that
    field rather than by rebuilding the run name.
    """
    wanted = str(Path(checkpoint_dir).resolve())
    rows = []
    for path in sorted(RESULTS_DIR.glob("*_test_metrics.csv")):
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        if frame.empty or "checkpoint_dir" not in frame.columns:
            continue
        rows.append(frame[frame["checkpoint_dir"].astype(str) == wanted])
    if not rows:
        return pd.DataFrame()
    scores = pd.concat(rows, ignore_index=True)
    tag = scores["checkpoint_tag"].astype(str)
    scores["epoch"] = pd.to_numeric(tag.str.extract(r"epoch_0*(\d+)$")[0], errors="coerce")
    return scores.dropna(subset=["epoch"]).sort_values("epoch").reset_index(drop=True)


def publish_checkpoint_scores(run, checkpoint_dir: str) -> int:
    """Log a run's 2024 scores against checkpoint epoch, as one curve on the training run.

    The scoring itself already happened one checkpoint at a time; this adds the W&B record in a
    single resume rather than re-opening the run sixteen times. The summary's best epoch is
    descriptive: the protocol averages checkpoints and selects none.
    """
    scores = collect_checkpoint_scores(checkpoint_dir)
    if scores.empty:
        print(f"[WARNING] no scored checkpoints found for {checkpoint_dir}; nothing published")
        return 0

    run.define_metric("test/epoch")
    for name in _test_metric_payload(scores.iloc[-1]):
        run.define_metric(name, step_metric="test/epoch")
    run.define_metric("test2024/epoch")
    run.define_metric("test2024/*", step_metric="test2024/epoch")
    for _, row in scores.iterrows():
        run.log({
            "test/epoch": int(row["epoch"]),
            **_test_metric_payload(row),
            "test2024/epoch": int(row["epoch"]),
            "test2024/env_pcc": float(row["env_pcc"]),
            "test2024/env_pcc_weighted": float(row["env_pcc_weighted"]),
            "test2024/env_mse": float(row["env_mse"]),
            "test2024/global_pcc": float(row["global_pcc"]),
        })

    pcc = scores["env_pcc"].astype(float)
    # Historical test/* summaries describe the evaluated checkpoint, never a best-on-2024 pick.
    run.summary.update(_test_metric_payload(scores.iloc[-1]))
    run.summary["test/checkpoint_tag"] = str(scores.iloc[-1]["checkpoint_tag"])
    run.summary["test/n_checkpoints"] = int(len(scores))
    run.summary["test/env_avg_pearson_mean"] = float(pcc.mean())
    run.summary["test/env_avg_pearson_best_descriptive"] = float(pcc.max())
    run.summary["test/env_avg_pearson_best_epoch_descriptive"] = int(scores.loc[pcc.idxmax(), "epoch"])
    run.summary["test2024/n_checkpoints"] = int(len(scores))
    run.summary["test2024/env_pcc_mean"] = float(pcc.mean())
    run.summary["test2024/env_pcc_last"] = float(pcc.iloc[-1])
    run.summary["test2024/env_pcc_best_descriptive"] = float(pcc.max())
    run.summary["test2024/env_pcc_best_epoch_descriptive"] = int(scores.loc[pcc.idxmax(), "epoch"])
    print(f"[WANDB] published {len(scores)} checkpoint scores for {Path(checkpoint_dir).name} "
          f"(mean env_pcc {pcc.mean():.5f}, last {pcc.iloc[-1]:.5f})")
    return int(len(scores))


def main():
    args = parse_args()

    model_type = resolve_model_type(args)
    model_base_type, _ = split_runtime_suffix(model_type)
    checkpoint_tag = getattr(args, "checkpoint_tag", None)
    if checkpoint_tag and checkpoint_tag != "best_leo":
        # other checkpoints of the same run (epoch_0300, best_scale, ...) get their own output files
        model_type = f"{model_type}_{checkpoint_tag}"

    # set up wand tracking
    load_dotenv()
    os.environ["WANDB_PROJECT"] = os.getenv("WANDB_PROJECT")
    os.environ["WANDB_ENTITY"] = os.getenv("WANDB_ENTITY")
    os.environ["WANDB_API_KEY"] = os.getenv("WANDB_API_KEY")

    # resume the run from exported slurm id
    run_kwargs = dict(
        project=os.getenv("WANDB_PROJECT"),
        entity=os.getenv("WANDB_ENTITY"),
    )
    run_id = os.getenv("WANDB_RUN_ID")
    if run_id:
        run_kwargs.update(dict(id=run_id, resume="allow"))
        print(f"[INFO] Resuming WandB run with id: {run_id} | Appending eval metrics")
    else:
        print("[WARNING] No WandB run ID found. Starting a new run.")
        run_kwargs.update(dict(name=f"eval_{model_type}"))
    run = wandb.init(**run_kwargs)

    if getattr(args, "publish_checkpoint_scores", False):
        if not args.checkpoint_dir:
            raise ValueError("--publish_checkpoint_scores needs --checkpoint_dir")
        publish_checkpoint_scores(run, args.checkpoint_dir)
        run.finish()
        return

    # load model
    device = torch.device(f"cuda:{0}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    set_seed(args.seed)
    print("Loading model...")
    model, y_scalers, env_scaler, marker_stats, g_input_type, env_categorical_mode, parent_vocab = load_model(device, args)
    
    # load data
    print("Loading data...")
    test_data, test_loader = load_data(args,
                                    env_scaler=env_scaler,
                                    y_scalers=y_scalers,
                                    marker_stats=marker_stats,
                                    g_input_type=g_input_type,
                                    env_categorical_mode=env_categorical_mode,
                                    parent_vocab=parent_vocab,
                                    split="test",
                                    batch_size=32)

    # evaluate
    print("Evaluating model...")
    results, df = evaluate(model, test_loader, y_scalers, device)
    plot_path = plot_results(model_type, df['Actual'], df['Pred'])
    scoreboard_paths, env_metrics_df, novelty_metrics_df, tester_metrics_df = save_scoreboard(
        model_type,
        df,
        checkpoint_dir=args.checkpoint_dir,
    )
    metrics_path = RESULTS_DIR / f"{model_type}_test_metrics.csv"
    pd.DataFrame([{
        "run_name": model_type,
        "checkpoint_dir": str(Path(args.checkpoint_dir).resolve()) if args.checkpoint_dir else "",
        "checkpoint_tag": getattr(args, "checkpoint_tag", None),
        "n_rows": int(len(df)),
        "global_pcc": results["global_pcc"],
        "global_mse": results["global_mse"],
        "pred_slope": results["pred_slope"],
        "pred_intercept": results["pred_intercept"],
        "rank_pred_slope": results["rank_pred_slope"],
        "rank_pred_intercept": results["rank_pred_intercept"],
        "env_pcc": results["env_pcc"],
        "env_mse": results["env_mse"],
        "env_pcc_weighted": results["env_pcc_weighted"],
    }]).to_csv(metrics_path, index=False)

    # print results
    print("Pearson Correlation:", results['global_pcc'])
    print("Mean Squared Error:", results['global_mse'])
    print("Pred-vs-Actual Slope:", results['pred_slope'])
    print("Pred-vs-Actual Intercept:", results['pred_intercept'])
    print("Environment-Averaged Pearson Correlation:", results['env_pcc'])
    print("Environment-Averaged MSE:", results['env_mse'])
    print("Weighted Environment-Averaged Pearson Correlation:", results['env_pcc_weighted'])
    for pcc in results['pcc_by_env'].items():
        print(f"Env PCC: {pcc}")

    # log metrics
    run.summary.update(_test_metric_payload(results))
    run.summary["test/checkpoint_tag"] = checkpoint_tag or "latest"
    run.summary["test/model_type"] = model_type
    run.summary["test/model_base_type"] = model_base_type

    # table for pcc by env
    pcc_series = results['pcc_by_env']
    pcc_df = pcc_series.rename("PCC").rename_axis("Env").reset_index()
    pcc_df["Env"] = pcc_df["Env"].astype(str)
    pcc_df = pcc_df.replace({np.nan: None})

    pcc_table = wandb.Table(dataframe=pcc_df)
    run.log({"test/pcc_by_env": pcc_table})
    run.log({
        "test/env_metrics_table": wandb.Table(dataframe=env_metrics_df),
        "test/novelty_metrics_table": wandb.Table(dataframe=novelty_metrics_df),
        "test/tester_metrics_table": wandb.Table(dataframe=tester_metrics_df),
    })

    run.log(_test_metric_payload(results))

    # plot image
    run.log({"test/pred_vs_actual": wandb.Image(str(plot_path))})
    run.summary["test/metrics_csv"] = str(metrics_path)
    for key, path in scoreboard_paths.items():
        run.summary[f"test/{key}_csv"] = str(path)
    run.finish()

if __name__ == "__main__":
    main()
