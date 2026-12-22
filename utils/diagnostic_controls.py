"""Synthetic learnability controls using the actual FullTransformer and loss code."""

from __future__ import annotations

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


def run_controlled_learning(output_dir, *, steps=400, seeds=(1, 2, 3), device="cpu",
                            objectives=("mse", "envpcc")):
    """Fixed-budget capacity/ranking tests, not a reproduction of the full field recipe."""
    import torch
    from models.config import Config
    from models.model import FullTransformer
    from utils.loss import build_loss

    if steps < 1 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("controls need positive steps and distinct training seeds")
    if not objectives or not set(objectives) <= {"mse", "envpcc"}:
        raise ValueError("control objectives must be mse and/or envpcc")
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
        "target_normalization": {case: {"train_mean": float(raw[train].mean()), "train_std": float(raw[train].std())}
                                 for case, raw in targets.items()},
        "optimizer": {"type": "AdamW", "lr": .003, "weight_decay": 0, "gradient_clip": 1},
        "criteria_fixed_before_training": {"positive_mse_skill_new_both": .90,
                                           "positive_envpcc_new_both": .90,
                                           "interaction_contrast_pcc_new_both": .80,
                                           "shuffled_unexpected_pcc_lower_bound": .25},
        "scope": "small actual FullTransformer, FP32, no dropout, isolated MSE and env-PCC losses; "
                 "no auxiliary/calibration/contrastive losses; no field data or 2024 labels",
        "limits": "synthetic capacity/ranking controls, not production-scale or future-field validation; "
                  "shuffled training and held-out roles permuted independently; no best checkpoint selection",
        "verification_only": len(seeds) < 3,
        "code": {p: file_record(p) for p in ["utils/diagnostic_controls.py", "utils/diagnostics.py",
                                             "models/model.py", "utils/loss.py"]},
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
                loss_fn = build_loss(objective)
                train_x = {key: value[train_tensor] for key, value in x.items()}
                stem = f"{case}_{objective}_s{training_seed}"
                for step in range(steps + 1):
                    if step % 25 == 0 or step == steps:
                        model.eval()
                        with torch.no_grad():
                            pred = model(x).reshape(-1).float().cpu().numpy().astype(float)
                        if not np.isfinite(pred).all():
                            raise RuntimeError("non-finite controlled-learning predictions")
                        for role in ["train", "new_both"]:
                            mask = rows.role.to_numpy() == role
                            metrics, _ = prediction_metrics(truth.loc[mask].assign(Pred=pred[mask]))
                            learning.append({"case": case, "objective": objective, "seed": training_seed,
                                             "step": step, "role": role, **metrics})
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
                            "target_train_mean": mean, "target_train_std": scale}, out / f"{stem}.pt")
                frames.append(frame)
                print(f"[CONTROL] {stem}: {steps} fixed optimizer steps complete", flush=True)
            for role in sorted(rows.role.unique()):
                part = [f[f.role == role].copy() for f in frames]
                summary, detail = summarize_model(ModelRuns(f"{case}_{objective}", part, list(map(str, seeds)),
                                                            rank_only=objective == "envpcc"), n_boot=1000, seed=0)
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
                    direct = summarize_interactions(contrasted, n_boot=1000, rank_only=objective == "envpcc")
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
    return pd.DataFrame(decisions)
