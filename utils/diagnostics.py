"""Fixed training diagnostics. These measurements never select a checkpoint."""

from __future__ import annotations

import numpy as np
import pandas as pd
from itertools import combinations

from utils.data_integrity import split_hybrid_parents
from utils.scoring import prediction_metrics, safe_pcc, scoring_pairs


RECTANGLE_KEYS = ["EnvA", "EnvB", "HybridA", "HybridB"]


def interaction_design(meta, *, max_env_pairs=64, hybrids_per_pair=12, seed=0):
    """Freeze complete observed rectangles using identifiers alone, never values."""
    if max_env_pairs < 1 or hybrids_per_pair < 2:
        raise ValueError("interaction design needs positive env pairs and at least two hybrids")
    if meta[["Env", "Hybrid"]].isna().any().any():
        raise ValueError("interaction keys must be present")
    groups = {str(env): set(group.Hybrid.astype(str)) for env, group in meta.groupby("Env", sort=True)}
    eligible = [(a, b) for a, b in combinations(sorted(groups), 2) if len(groups[a] & groups[b]) >= 2]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(eligible), size=min(max_env_pairs, len(eligible)), replace=False)
    rows = []
    for i in sorted(chosen):
        a, b = eligible[i]
        common = sorted(groups[a] & groups[b])
        hybrids = sorted(rng.choice(common, size=min(hybrids_per_pair, len(common)), replace=False))
        rows.extend({"EnvA": a, "EnvB": b, "HybridA": g, "HybridB": h}
                    for g, h in combinations(hybrids, 2))
    design = pd.DataFrame(rows, columns=RECTANGLE_KEYS)
    if not design.empty:
        _, tester_a = split_hybrid_parents(design.HybridA)
        _, tester_b = split_hybrid_parents(design.HybridB)
        design["same_tester"] = tester_a == tester_b
    else:
        design["same_tester"] = pd.Series(dtype=bool)
    return design


def interaction_contrasts(frame, design, *, relative_tolerance=1e-6):
    """Observed two-by-two differences, after averaging all plot replicates.

    A nonzero raw contrast can arise from environment-specific scaling alone.
    Crossover metrics therefore use the two original within-environment gaps.
    The relative tolerance suppresses FP32 cancellation, and is fixed in advance.
    """
    if relative_tolerance < 0:
        raise ValueError("relative_tolerance must be nonnegative")
    if design.duplicated(RECTANGLE_KEYS).any():
        raise ValueError("interaction design contains duplicate rectangles")
    result = design.copy()
    pairs = scoring_pairs(frame).set_index(["Env", "Hybrid"])
    corners = []
    for env, hybrid in [("EnvA", "HybridA"), ("EnvA", "HybridB"),
                        ("EnvB", "HybridA"), ("EnvB", "HybridB")]:
        key = pd.MultiIndex.from_arrays([design[env], design[hybrid]])
        values = pairs.reindex(key)[["Actual", "Pred"]].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("an interaction rectangle is missing an observed corner")
        corners.append(values)
    for column, j in [("Actual", 0), ("Pred", 1)]:
        values = np.stack([c[:, j] for c in corners], axis=1)
        tolerance = relative_tolerance * np.maximum(np.max(np.abs(values), axis=1), 1.0)
        gap_a, gap_b = values[:, 0] - values[:, 1], values[:, 2] - values[:, 3]
        delta = gap_a - gap_b
        result[f"{column}Contrast"] = np.where(np.abs(delta) <= tolerance, 0.0, delta)
        result[f"{column}GapA"] = gap_a
        result[f"{column}GapB"] = gap_b
        result[f"{column}Crossover"] = (gap_a * gap_b < 0) & (np.abs(gap_a) > tolerance) & (np.abs(gap_b) > tolerance)
        if column == "Actual":
            result["CrossoverDefined"] = (np.abs(gap_a) > tolerance) & (np.abs(gap_b) > tolerance)
    return result


def interaction_collection_panel(meta, base_panel, design):
    """Add every observed replicate needed by the design without altering the base panel."""
    rows = meta.reset_index(drop=True).copy()
    rows["dataset_index"] = np.arange(len(rows))
    corners = pd.concat([
        design[[env, hybrid]].rename(columns={env: "Env", hybrid: "Hybrid"})
        for env, hybrid in [("EnvA", "HybridA"), ("EnvA", "HybridB"),
                            ("EnvB", "HybridA"), ("EnvB", "HybridB")]
    ]).drop_duplicates()
    wanted = pd.MultiIndex.from_frame(corners)
    keys = pd.MultiIndex.from_frame(rows[["Env", "Hybrid"]])
    if not set(wanted) <= set(keys):
        raise ValueError("interaction design contains unobserved corners")
    keep = keys.isin(wanted) | rows.dataset_index.isin(base_panel.dataset_index).to_numpy()
    return rows.loc[keep].sort_values(["Env", "Hybrid", "row_index"]).reset_index(drop=True)


def summarize_interactions(contrasts, *, n_boot=1000, seed=0, rank_only=False):
    """Environment-pair-balanced contrast scores, averaged over training seeds.

    Contrasts are sign-symmetrized before correlation, so renaming hybrids or
    environments cannot change a score by reversing arbitrary orientations.
    Bootstrap independently resamples environment IDs, hybrid IDs and training
    seeds. Each rectangle gets the product of its four endpoint multiplicities;
    surviving hybrid-pair weights are normalized within each environment pair.
    This is conditional diagnostic uncertainty, not an exact population interval
    for nonlinear contrast statistics or an adjustment for model selection.
    """
    if contrasts.empty:
        return {"status": "no_observed_rectangles", "n_rectangles": 0, "n_seeds": 0}
    frame = contrasts.copy()
    if "Seed" not in frame:
        frame["Seed"] = 0
    runs = [g.sort_values(RECTANGLE_KEYS).reset_index(drop=True) for _, g in frame.groupby("Seed", sort=True)]
    reference = runs[0]
    if reference.duplicated(RECTANGLE_KEYS).any():
        raise ValueError("duplicate rectangles within a seed")
    for run in runs[1:]:
        if not run[RECTANGLE_KEYS].equals(reference[RECTANGLE_KEYS]) or not np.allclose(
            run.ActualContrast, reference.ActualContrast, rtol=0, atol=1e-12
        ) or not np.array_equal(run.ActualCrossover, reference.ActualCrossover) or not np.array_equal(
            run.CrossoverDefined, reference.CrossoverDefined
        ):
            raise ValueError("seeds must have identical observed rectangles and labels")
    a = reference.ActualContrast.to_numpy(dtype=float)
    p = np.array([r.PredContrast for r in runs], dtype=float)
    crossed = np.array([r.PredCrossover for r in runs], dtype=float)
    truth_crossed = reference.ActualCrossover.to_numpy(dtype=float)
    defined = reference.CrossoverDefined.to_numpy(dtype=float)
    pair_ids, pair_names = pd.factorize(pd.MultiIndex.from_frame(reference[["EnvA", "EnvB"]]), sort=False)
    starts = np.r_[0, np.flatnonzero(np.diff(pair_ids)) + 1]
    counts = np.bincount(pair_ids)
    envs = sorted(set(reference.EnvA) | set(reference.EnvB))
    hybrids = sorted(set(reference.HybridA) | set(reference.HybridB))
    ea = pd.Index(envs).get_indexer(reference.EnvA)
    eb = pd.Index(envs).get_indexer(reference.EnvB)
    ga = pd.Index(hybrids).get_indexer(reference.HybridA)
    gb = pd.Index(hybrids).get_indexer(reference.HybridB)

    def divide(x, y):
        shape = np.broadcast_shapes(np.shape(x), np.shape(y))
        return np.divide(x, y, out=np.full(shape, np.nan), where=np.asarray(y) > 0)

    def statistics(w):
        mass = w.sum(axis=1, keepdims=True)
        va = np.maximum(divide(w @ (a * a)[:, None], mass), 0)
        vp = np.maximum(divide(w @ (p * p).T, mass), 0)
        cov = divide(w @ (p * a).T, mass)
        den = np.sqrt(va * vp)
        corr = np.divide(cov, den, out=np.zeros_like(cov), where=den > 1e-24)
        corr[mass[:, 0] == 0] = np.nan
        mse = divide(w @ ((p - a) ** 2).T, mass)
        zero = divide(w @ (a * a)[:, None], mass)
        tp = divide(w @ (crossed * truth_crossed * defined).T, (w @ (truth_crossed * defined))[:, None])
        tn = divide(w @ ((1 - crossed) * (1 - truth_crossed) * defined).T,
                    (w @ ((1 - truth_crossed) * defined))[:, None])
        return {
            "contrast_pcc": np.clip(corr, -1, 1),
            "contrast_rmse": np.sqrt(mse) if not rank_only else np.full_like(mse, np.nan),
            "zero_interaction_rmse": np.broadcast_to(np.sqrt(zero), corr.shape),
            "contrast_skill": 1 - divide(mse, zero) if not rank_only else np.full_like(mse, np.nan),
            "pred_contrast_rms": np.sqrt(divide(w @ (p * p).T, mass)),
            "crossover_balanced_accuracy": (tp + tn) / 2,
            "pred_crossover_fraction": divide(w @ (crossed * defined).T, (w @ defined)[:, None]),
            "observed_crossover_fraction": np.broadcast_to(divide((w @ (truth_crossed * defined))[:, None],
                                                                  (w @ defined)[:, None]), corr.shape),
        }

    def row_mean(values):
        return divide(np.nansum(values, axis=1), np.isfinite(values).sum(axis=1))

    point = statistics((1 / counts[pair_ids])[None, :])
    result = {"status": "scored", "n_rectangles": len(reference), "n_env_pairs": len(pair_names),
              "n_environments": len(envs), "n_hybrids": len(hybrids), "n_seeds": len(runs),
              "n_nonzero_actual_contrasts": int(np.count_nonzero(a)), "rank_only": rank_only}
    sufficient = len(reference) >= 6 and len(pair_names) >= 3 and len(envs) >= 3 and len(hybrids) >= 3
    result["coverage_sufficient"] = sufficient
    if not sufficient:
        result["status"] = "insufficient_coverage"
    for metric, values in point.items():
        result[metric] = float(row_mean(values)[0])
        finite = values[0, np.isfinite(values[0])]
        result[f"{metric}_seed_sd"] = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan
    if not sufficient:
        result["contrast_pcc"] = np.nan
        n_boot = 0
    rng = np.random.default_rng(seed)
    samples = {key: [] for key in point}
    for start in range(0, n_boot, 64):
        batch = min(64, n_boot - start)
        ew = rng.multinomial(len(envs), np.full(len(envs), 1 / len(envs)), size=batch)
        gw = rng.multinomial(len(hybrids), np.full(len(hybrids), 1 / len(hybrids)), size=batch)
        w = (gw[:, ga] * gw[:, gb]).astype(float)
        totals = np.add.reduceat(w, starts, axis=1)
        w = np.divide(w, totals[:, pair_ids], out=np.zeros_like(w), where=totals[:, pair_ids] > 0)
        w *= ew[:, ea] * ew[:, eb]
        seed_draws = rng.integers(0, len(runs), size=(batch, len(runs)))
        for metric, values in statistics(w).items():
            samples[metric].append(row_mean(np.take_along_axis(values, seed_draws, axis=1)))
    for metric, blocks in samples.items():
        values = np.concatenate(blocks) if blocks else np.array([])
        values = values[np.isfinite(values)]
        result[f"{metric}_bootstrap_draws"] = len(values)
        result[f"{metric}_bootstrap_sd"] = float(values.std(ddof=1)) if len(values) > 1 else np.nan
        result[f"{metric}_lo"] = float(np.quantile(values, .025)) if len(values) else np.nan
        result[f"{metric}_hi"] = float(np.quantile(values, .975)) if len(values) else np.nan
    return result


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
