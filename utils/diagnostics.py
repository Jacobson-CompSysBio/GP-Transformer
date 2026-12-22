"""Fixed training diagnostics. These measurements never select a checkpoint."""

from __future__ import annotations

import numpy as np
import pandas as pd

from utils.data_integrity import split_hybrid_parents
from utils.scoring import prediction_metrics, safe_pcc, scoring_pairs


def fixed_panel(meta: pd.DataFrame, hybrids_per_env: int = 64, seed: int = 0) -> pd.DataFrame:
    """Select pairs without labels, retaining every physical replicate of a selected pair."""
    if hybrids_per_env < 1:
        raise ValueError("hybrids_per_env must be positive")
    rows = meta.reset_index(drop=True).copy()
    if rows["row_index"].duplicated().any():
        raise ValueError("diagnostic physical row indices must be unique")
    if rows[["Env", "Hybrid"]].isna().any().any():
        raise ValueError("diagnostic pair keys must be present")
    rows["dataset_index"] = np.arange(len(rows))
    rng = np.random.default_rng(seed)
    selected = []
    for _, group in rows.groupby("Env", sort=True):
        hybrids = np.sort(group["Hybrid"].unique())
        chosen = rng.choice(hybrids, size=min(len(hybrids), hybrids_per_env), replace=False)
        selected.append(group[group["Hybrid"].isin(chosen)])
    if not selected:
        raise ValueError("a diagnostic panel cannot be empty")
    return pd.concat(selected).sort_values(["Env", "Hybrid", "row_index"]).reset_index(drop=True)


def diagnostic_metrics(
    frame: pd.DataFrame, train_meta: pd.DataFrame, *, rank_only: bool = False, n_boot: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shared-scoring metrics and a covariance decomposition by environment and tester.

    Within/between tester contributions sum to env-PCC. Family-centered PCC
    measures residual ranking separately. Label centering is for scoring only.
    Bootstrap SD covers environments of this fixed panel, not seeds or model selection.
    """
    pairs = scoring_pairs(frame)
    plot_counts = frame.groupby(["Env", "Hybrid"]).size()
    pairs["parent1"], pairs["parent2"] = split_hybrid_parents(pairs["Hybrid"])
    train_pairs = pd.MultiIndex.from_frame(train_meta[["Env", "Hybrid"]].drop_duplicates())
    known = pairs["Hybrid"].isin(set(train_meta["Hybrid"]))
    train_p1, train_p2 = split_hybrid_parents(train_meta["Hybrid"])
    known_parents = set(train_p1) | set(train_p2)
    subsets = {
        "all": np.ones(len(pairs), dtype=bool),
        "known_hybrid": known.to_numpy(),
        "new_hybrid": (~known).to_numpy(),
        "new_parent1": (~pairs["parent1"].isin(known_parents)).to_numpy(),
        "new_tester": (~pairs["parent2"].isin(set(train_p2))).to_numpy(),
    }
    summaries, details = [], []
    for subset, mask in subsets.items():
        part = pairs.loc[mask].copy()
        if part.empty:
            continue
        metrics, env_table = prediction_metrics(part)
        metrics["n_rows"] = int(plot_counts.reindex(pd.MultiIndex.from_frame(part[["Env", "Hybrid"]])).sum())
        if rank_only:
            metrics["env_mse"] = metrics["env_mse_weighted"] = metrics["global_mse"] = np.nan
            env_table["mse"] = np.nan
        overlap = pd.MultiIndex.from_frame(part[["Env", "Hybrid"]]).isin(train_pairs)
        metrics["training_pair_overlap_fraction"] = float(overlap.mean())
        components = []
        for env, group in part.groupby("Env", sort=True):
            a, p = group["Actual"].to_numpy(), group["Pred"].to_numpy()
            ac, pc = a - a.mean(), p - p.mean()
            means = group.groupby("parent2")[["Actual", "Pred"]].transform("mean")
            ar = a - means["Actual"].to_numpy()
            pr = p - means["Pred"].to_numpy()
            denom = float(np.sqrt((ac @ ac) * (pc @ pc)))
            within = float(ar @ pr / denom) if denom else 0.0
            between = float((means["Actual"].to_numpy() - a.mean()) @
                            (means["Pred"].to_numpy() - p.mean()) / denom) if denom else 0.0
            centered = safe_pcc(ar, pr)
            pred_ss = float(pc @ pc)
            components.append({
                "Env": env,
                "within_tester_pcc_component": within,
                "between_tester_pcc_component": between,
                "family_centered_env_pcc": centered,
                "pred_between_tester_variance_fraction": (
                    float(np.sum((means["Pred"].to_numpy() - p.mean()) ** 2) / pred_ss)
                    if pred_ss else 0.0
                ),
                "n_testers": int(group["parent2"].nunique()),
            })
        env_table = env_table.merge(pd.DataFrame(components), on="Env", validate="one_to_one")
        for column in ["within_tester_pcc_component", "between_tester_pcc_component",
                       "family_centered_env_pcc", "pred_between_tester_variance_fraction"]:
            metrics[column] = float(env_table[column].fillna(0).mean())
        metrics["n_envs_with_defined_family_centered_pcc"] = int(
            env_table["family_centered_env_pcc"].notna().sum()
        )
        if n_boot > 0:
            values = env_table["pcc"].fillna(0).to_numpy()
            rng = np.random.default_rng(0)
            draws = values[rng.integers(0, len(values), size=(n_boot, len(values)))].mean(axis=1)
            metrics["env_pcc_bootstrap_sd"] = float(draws.std(ddof=1)) if n_boot > 1 else 0.0
        summaries.append({"subset": subset, **metrics})
        details.append(env_table.assign(subset=subset))
    return pd.DataFrame(summaries), pd.concat(details, ignore_index=True)


def collect_panel_predictions(model, dataset, panel, *, batch_size, device):
    """Collect each panel row once across DDP ranks without consuming training RNG."""
    import torch
    import torch.distributed as dist
    from torch.utils.data import DataLoader

    distributed = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    indices = panel["dataset_index"].to_numpy(dtype=np.int64)
    shard = indices[rank::world]
    net = getattr(model, "module", model)
    flags = [(module, module.training) for module in net.modules()]
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    predictions = []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            net.eval()
            loader = DataLoader(dataset, batch_size=batch_size, sampler=shard.tolist(),
                                num_workers=0, generator=torch.Generator().manual_seed(0))
            for xb, _ in loader:
                output = net({key: value.to(device) for key, value in xb.items()})
                total = output["total"] if isinstance(output, dict) else output
                ranking = output.get("rank", total) if isinstance(output, dict) else output
                predictions.append(torch.stack([total.reshape(-1), ranking.reshape(-1)], dim=1).float())
    finally:
        for module, training in flags:
            module.training = training
    local = torch.cat(predictions) if predictions else torch.empty((0, 2), device=device)
    if local.shape[0] != len(shard):
        raise ValueError("diagnostic predictions do not match the assigned physical rows")
    if distributed:
        sizes = [len(indices[r::world]) for r in range(world)]
        padded = torch.zeros((max(sizes), 2), device=device)
        padded[:len(local)] = local
        gathered = [torch.zeros_like(padded) for _ in range(world)]
        dist.all_gather(gathered, padded)
        local = torch.cat([values[:size] for values, size in zip(gathered, sizes)])
        order = np.concatenate([indices[r::world] for r in range(world)])
    else:
        order = shard
    if rank != 0:
        return None
    values = local.cpu().numpy()
    if getattr(dataset, "scale_targets", False):
        scaler = dataset.label_scalers["total"]
        values = np.column_stack([scaler.inverse_transform(values[:, i]) for i in range(2)])
    gathered = pd.DataFrame({"dataset_index": order, "Pred": values[:, 0], "RankPred": values[:, 1]})
    if gathered["dataset_index"].duplicated().any() or set(order) != set(indices):
        raise ValueError("diagnostic rows were duplicated or omitted")
    frame = panel.merge(gathered, on="dataset_index", validate="one_to_one")
    frame["Actual"] = dataset.y_data["Yield_Mg_ha"].iloc[frame["dataset_index"]].to_numpy(dtype=float)
    if not np.isfinite(frame[["Actual", "Pred", "RankPred"]].to_numpy()).all():
        raise ValueError("diagnostic labels and predictions must be finite")
    return frame
