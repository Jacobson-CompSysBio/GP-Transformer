"""Synthetic learnability controls using the actual FullTransformer and loss code."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from utils.diagnostics import interaction_design, interaction_contrasts, summarize_interactions
from utils.provenance import git_state, file_record, write_json
from utils.scoring import ModelRuns, summarize_model, bootstrap_means, prediction_metrics


def controlled_data(seed=20261221):
    """Fixed feature grid and disjoint roles; independent shuffles stay inside each role."""
    rng = np.random.default_rng(seed)
    genotype = np.zeros((36, 8), dtype=int)
    genotype[:, 0] = np.arange(36) % 3
    for dosage in range(3):
        codes = rng.choice(3 ** 7, size=12, replace=False)
        genotype[dosage::3, 1:] = (codes[:, None] // (3 ** np.arange(7))) % 3
    environment = np.linspace(-1, 1, 12)[:, None]
    gi, ei = np.meshgrid(np.arange(36), np.arange(12), indexing="ij")
    gi, ei = gi.ravel(), ei.ravel()
    known_g, known_e = gi % 4 != 3, ei % 3 != 2
    role = np.full(len(gi), "new_both", dtype=object)
    role[known_g & ~known_e] = "new_environment"
    role[~known_g & known_e] = "new_genotype"
    role[known_g & known_e] = "train"
    role[known_g & known_e & ((gi * 3 + ei) % 5 == 0)] = "held_out_pairs"
    rows = pd.DataFrame({"row_index": np.arange(len(gi)), "Env": [f"E{e:02d}" for e in ei],
                         "Hybrid": [f"G{g:02d}/T" for g in gi], "role": role})
    g, e = genotype[gi, 0] - 1, environment[ei, 0]
    targets = {"additive": .7 * g + .3 * e,
               "interaction": .2 * g + .1 * e + 1.5 * g * e}
    shuffled = targets["interaction"].copy()
    for name in sorted(set(role)):
        ix = np.flatnonzero(role == name)
        shuffled[ix] = rng.permutation(shuffled[ix])
    targets["shuffled"] = shuffled
    return rows, genotype[gi], environment[ei], targets


def _interaction_effects(model, rows, x, mean, scale, objective, seed):
    """Measure the synthetic causal-marker slope on a fixed environment grid."""
    import torch

    indices = rows.drop_duplicates("Hybrid").index.to_numpy()
    genotypes = x["g_data"][indices]
    marker = genotypes[:, 0].cpu().numpy().astype(float) - 1
    known = rows.iloc[indices].Hybrid.isin(rows.loc[rows.role == "train", "Hybrid"]).to_numpy()
    grid = np.unique(np.r_[np.linspace(-1, 1, 801), np.linspace(-1, 1, 12)])
    genes = genotypes.repeat(len(grid), 1)
    environments = torch.tensor(np.repeat(grid, len(indices))[:, None],
                                dtype=torch.float32, device=genotypes.device)
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(genes), 512):
            predictions.append(model({"g_data": genes[start:start + 512],
                                      "e_data": environments[start:start + 512]}).reshape(-1).cpu().numpy())
    prediction = np.concatenate(predictions).reshape(len(grid), len(indices)) * scale + mean
    curves, crossings = [], []
    for role, mask in [("known_genotypes", known), ("new_genotypes", ~known)]:
        centered = marker[mask] - marker[mask].mean()
        slopes = prediction[:, mask] @ centered / (centered @ centered)
        roots = [float(grid[i] - slopes[i] * (grid[i + 1] - grid[i]) / (slopes[i + 1] - slopes[i]))
                 for i in range(len(grid) - 1) if slopes[i] * slopes[i + 1] < 0]
        roots.extend(float(grid[i]) for i in np.flatnonzero(slopes == 0))
        crossings.append({"objective": objective, "seed": seed, "genotypes": role,
                          "true_crossover": -.2 / 1.5, "crossings": json.dumps(sorted(roots))})
        curves.extend({"objective": objective, "seed": seed, "genotypes": role,
                       "environment": float(e), "true_slope": .2 + 1.5 * e, "pred_slope": float(slope)}
                      for e, slope in zip(grid, slopes))
    return curves, crossings


def run_controlled_learning(output_dir, *, steps=400, seeds=(1, 2, 3), device="cpu",
                            objectives=("mse", "envpcc"), ranking_temperature=1.0,
                            pair_huber_delta=1.0, ranking_target_scale=1.0):
    """Fixed-budget capacity/ranking tests, not a reproduction of the full field recipe."""
    import torch
    from models.config import Config
    from models.model import FullTransformer
    from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

    if steps < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("controls need positive steps and distinct training seeds")
    if not objectives or len(set(objectives)) != len(objectives) or not set(objectives) <= {
            "mse", "envpcc", *ENV_RANKING_OBJECTIVES}:
        raise ValueError("control objectives must be distinct supported isolated losses")
    loss_options = dict(ranking_temperature=ranking_temperature, pair_huber_delta=pair_huber_delta,
                        ranking_target_scale=ranking_target_scale)
    loss_functions = {objective: build_loss(objective, **loss_options) for objective in objectives}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "protocol.json").exists():
        raise FileExistsError(f"control results already exist: {out}")
    rows, genotype, environment, targets = controlled_data()
    train = rows.role.to_numpy() == "train"
    cfg = Config(block_size=8, n_env_fts=1, n_embd=32, n_head=4, n_gxe_layer=1,
                 dropout=0, calibration_mode="none", snp_tokenizer="shared_feature_affine")
    model_kwargs = dict(mlp_type="moe", moe_num_experts=8, moe_top_k=2,
                        moe_expert_hidden_dim=32, moe_shared_expert=True, moe_shared_expert_hidden_dim=32)
    protocol = {
        "git": git_state(), "data_seed": 20261221, "steps": steps, "training_seeds": list(seeds),
        "objectives": list(objectives), "config": asdict(cfg), "model_kwargs": model_kwargs,
        "loss_options": loss_options,
        "comparison_policy": {"environment_weighting": "equal mean of per-environment losses",
                              "pair_weighting": "all unordered pairs, including ties, equally within each environment",
                              "hard_ties": "target probability 0.5",
                              "soft_targets": "sigmoid of observed target gap divided by temperature",
                              "listnet_targets": "softmax of observed targets divided by temperature",
                              "units": "original training-only globally standardized targets; no per-environment scaling",
                              "replicates": "one row per synthetic genotype/environment pair",
                              "rank_only": "all objectives except mse; shift-invariant objectives do not fit yield means"},
        "target_normalization": {case: {"train_mean": float(raw[train].mean()), "train_std": float(raw[train].std())}
                                 for case, raw in targets.items()},
        "optimizer": {"type": "AdamW", "lr": .003, "weight_decay": 0, "gradient_clip": 1},
        "criteria_fixed_before_training": {"positive_mse_skill_new_both": .90,
                                           "positive_envpcc_new_both": .90,
                                           "interaction_contrast_pcc_new_both": .80,
                                           "shuffled_unexpected_pcc_lower_bound": .25},
        "scope": "small actual FullTransformer, FP32, no dropout, isolated objectives; "
                 "no auxiliary/calibration/contrastive losses; no field data or 2024 labels",
        "limits": "synthetic capacity/ranking controls, not production-scale or future-field validation; "
                  "shuffled training and held-out roles permuted independently; no best checkpoint selection",
        "verification_only": len(seeds) < 3,
        "effect_curve": {"grid": "801 equally spaced values from -1 to 1 plus original 12 environments",
                         "read": "OLS slope against causal first-marker dosage, separately for known/new genotypes",
                         "role": "post-fit synthetic mechanism diagnostic; never a selection criterion"},
        "code": {p: file_record(p) for p in ["utils/diagnostic_controls.py", "utils/diagnostics.py",
                                             "models/model.py", "utils/loss.py", "utils/utils.py",
                                             "scripts/train.py", "debug.slurm"]},
    }
    write_json(out / "protocol.json", protocol)
    rows.to_csv(out / "rows.csv", index=False)
    np.savez_compressed(out / "features.npz", genotype=genotype, environment=environment)
    dev = torch.device(device)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    x = {"g_data": torch.tensor(genotype, dtype=torch.long, device=dev),
         "e_data": torch.tensor(environment, dtype=torch.float32, device=dev)}
    train_tensor = torch.tensor(train, dtype=torch.bool, device=dev)
    env_ids = torch.tensor(pd.factorize(rows.Env)[0], dtype=torch.long, device=dev)
    baseline_x = np.column_stack([np.ones(len(rows)), genotype - 1, environment])
    interaction_x = np.column_stack([baseline_x, (genotype - 1) * environment])
    learning, summaries, interaction_summaries, decisions = [], [], [], []
    environment_scores, effect_curves, crossover_locations = [], [], []
    for case, raw in targets.items():
        mean, scale = float(raw[train].mean()), float(raw[train].std())
        actual = (raw - mean) / scale
        truth = rows.assign(Actual=actual)
        truth.to_csv(out / f"{case}_targets.csv", index=False)
        design_x = baseline_x if case == "additive" else interaction_x
        coefficients = np.linalg.lstsq(design_x[train], actual[train], rcond=None)[0]
        reference = design_x @ coefficients
        if case != "shuffled" and np.max(np.abs(reference - actual)) > 1e-10:
            raise RuntimeError("analytical control reference did not recover the declared target")
        pd.DataFrame({"row_index": rows.row_index, "Pred": reference}).to_csv(out / f"{case}_reference.csv", index=False)
        y = torch.tensor(actual, dtype=torch.float32, device=dev).reshape(-1, 1)
        for objective in objectives:
            frames = []
            for training_seed in seeds:
                torch.manual_seed(training_seed)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(training_seed)
                model = FullTransformer(cfg, **model_kwargs).to(dev)
                optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=0)
                loss_fn = loss_functions[objective]
                train_x = {key: value[train_tensor] for key, value in x.items()}
                stem = f"{case}_{objective}_s{training_seed}"
                for step in range(steps + 1):
                    if step % 25 == 0 or step == steps:
                        model.eval()
                        with torch.no_grad():
                            prediction = model(x).reshape(-1)
                            pred = prediction.float().cpu().numpy().astype(float)
                            objective_value = float(loss_fn(prediction[train_tensor].reshape(-1, 1), y[train_tensor],
                                                            env_id=env_ids[train_tensor])[0].item())
                        if not np.isfinite(pred).all():
                            raise RuntimeError("non-finite controlled-learning predictions")
                        for role in ["train", "new_both"]:
                            mask = rows.role.to_numpy() == role
                            metrics, _ = prediction_metrics(truth.loc[mask].assign(Pred=pred[mask]))
                            learning.append({"case": case, "objective": objective, "seed": training_seed,
                                             "step": step, "role": role, "train_objective": objective_value, **metrics})
                    if step == steps:
                        break
                    model.train()
                    optimizer.zero_grad(set_to_none=True)
                    loss, _ = loss_fn(model(train_x), y[train_tensor], env_id=env_ids[train_tensor])
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite controlled-learning loss")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optimizer.step()
                frame = truth.assign(Pred=pred)
                frame.to_csv(out / f"{stem}_predictions.csv.gz", index=False)
                torch.save({"model": model.state_dict(), "config": asdict(cfg), "model_kwargs": model_kwargs,
                            "seed": training_seed, "objective": objective, "case": case,
                            "target_train_mean": mean, "target_train_std": scale,
                            "loss_options": loss_options, "optimizer_steps": steps}, out / f"{stem}.pt")
                frames.append(frame)
                if case == "interaction":
                    curves, crossings = _interaction_effects(model, rows, x, mean, scale, objective, training_seed)
                    effect_curves.extend(curves)
                    crossover_locations.extend(crossings)
                print(f"[CONTROL] {stem}: {steps} fixed optimizer steps complete", flush=True)
            for role in sorted(rows.role.unique()):
                part = [f[f.role == role].copy() for f in frames]
                summary, detail = summarize_model(ModelRuns(f"{case}_{objective}", part, list(map(str, seeds)),
                                                            rank_only=objective != "mse"), n_boot=1000, seed=0)
                environment_scores.append(detail.assign(case=case, objective=objective, role=role))
                matrix = detail.pivot(index="Env", columns="seed_index", values="pcc").to_numpy()
                rng = np.random.default_rng(0)
                draws = rng.integers(0, len(matrix), size=(1000, len(matrix)))
                summary["env_pcc_bootstrap_sd"] = float(bootstrap_means(matrix, draws, rng, "zero").std(ddof=1))
                zero = float(part[0].groupby("Env").Actual.apply(lambda a: np.mean(a * a)).mean())
                summary["mse_skill_vs_train_mean"] = 1 - summary["env_mse"] / zero if zero else np.nan
                summaries.append({"case": case, "objective": objective, "role": role, **summary})
                if role == "new_both":
                    design = interaction_design(part[0])
                    contrasted = pd.concat([interaction_contrasts(f, design).assign(Seed=s)
                                             for f, s in zip(part, seeds)], ignore_index=True)
                    contrasted.to_csv(out / f"{case}_{objective}_new_both_rectangles.csv.gz", index=False)
                    direct = summarize_interactions(contrasted, n_boot=1000, rank_only=objective != "mse")
                    interaction_summaries.append({"case": case, "objective": objective, **direct})
                    if case == "shuffled":
                        status = "INVESTIGATE" if summary["env_pcc_lo"] > .25 else "COMPATIBLE_WITH_NULL"
                    else:
                        passed = (summary["mse_skill_vs_train_mean"] >= .90 if objective == "mse"
                                  else summary["env_pcc"] >= .90)
                        if case == "interaction":
                            passed = passed and direct["contrast_pcc"] >= .80
                        status = "PASS" if passed else "FAIL"
                    decisions.append({"case": case, "objective": objective, "status": status})
            pd.DataFrame(learning).to_csv(out / "learning_curves.csv", index=False)
            pd.DataFrame(summaries).to_csv(out / "scores.csv", index=False)
            pd.DataFrame(interaction_summaries).to_csv(out / "interaction_scores.csv", index=False)
            pd.DataFrame(decisions).to_csv(out / "outcomes.csv", index=False)
            pd.concat(environment_scores, ignore_index=True).to_csv(out / "per_environment.csv", index=False)
            if effect_curves:
                pd.DataFrame(effect_curves).to_csv(out / "effect_curves.csv", index=False)
                pd.DataFrame(crossover_locations).to_csv(out / "crossover_locations.csv", index=False)
    return pd.DataFrame(decisions)
