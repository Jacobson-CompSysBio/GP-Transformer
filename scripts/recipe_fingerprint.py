#!/usr/bin/env python3
"""Fingerprint one codebase's version of the frozen recipe, to compare two codebases on CPU.

The paper's frozen recipe is j4227430, which ran at commit 08b0ee5 (branch affine-shift).
Paper runs use this branch, which has diverged from that commit by ~1,750 lines of
training code. This script checks, without 2024 scoring and without GPUs, that both
codebases build the same experiment:

  datasets  LEO validation environments for the seed, and exact hashes of every split's
            marker tokens, scaled env features, targets, env ids and row order
  model     parameter names/shapes and the seed-initialized weights
  forward   rank and calibrated predictions, env embeddings, and every loss term on a
            fixed batch, with the *same* weights loaded into both codebases
  sampler   the first batches EnvStratifiedSampler gives rank 0 of 32 at epoch 0

Run it once per codebase; the second run loads the first run's weights:

  python scripts/recipe_fingerprint.py --code-root ../GP-Transformer-08b0ee5 --out fp/ref
  python scripts/recipe_fingerprint.py --code-root . --out fp/new --weights fp/ref/weights.pt
  python scripts/recipe_fingerprint.py --compare fp/ref fp/new

It imports utils/ and models/ from --code-root, so it runs against old code unchanged.
The test split is fingerprinted from features only. Its loader opens y_test.csv, but
the yields are never hashed, compared or scored.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path

import numpy as np

RECIPE = {  # j4227430 (wandb run tkrp3xxb), train.slurm at 08b0ee5
    "seed": 1, "leo_val_fraction": 0.15, "scale_targets": False, "g_input_type": "tokens",
    "env_categorical_mode": "drop", "n_head": 4, "n_layers": 1, "n_embd": 256, "dropout": 0.15,
    "moe_num_experts": 8, "moe_top_k": 2, "moe_expert_hidden_dim": 256, "moe_shared_expert": True,
    "moe_shared_expert_hidden_dim": 256, "moe_loss_weight": 0.01, "env_contrastive_temperature": 0.5,
    "batch_size": 256, "world_size": 32, "min_samples_per_env": 32, "huber_delta": 1.0,
}
DATA_PATH = "data/maize_data_2014-2023_vs_2024_v2/"


def digest(array) -> str:
    array = np.ascontiguousarray(np.asarray(array))
    if array.dtype == object:
        return hashlib.sha256("\x1f".join(map(str, array.ravel())).encode()).hexdigest()[:16]
    return hashlib.sha256(array.tobytes() + str(array.dtype).encode() + str(array.shape).encode()).hexdigest()[:16]


def accepted(fn, kwargs: dict) -> dict:
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def split_fingerprint(ds) -> dict:
    g = ds.g_data.to_numpy()
    e = ds.e_data.to_numpy(dtype=np.float32)
    out = {
        "n_rows": int(len(ds)),
        "block_size": int(getattr(ds, "block_size", g.shape[1])),
        "n_env_fts": int(getattr(ds, "n_env_fts", e.shape[1])),
        "marker_columns": digest(np.array(list(ds.g_data.columns), dtype=object)),
        "env_columns": digest(np.array(list(ds.e_cols), dtype=object)),
        "g_tokens": digest(g.astype(np.int64)),
        "e_scaled": digest(e),
        "e_column_means": [round(float(v), 6) for v in e.mean(axis=0)[:5]],
    }
    meta = getattr(ds, "meta", None)
    if meta is not None and "id" in meta.columns:
        out["row_ids"] = digest(meta["id"].astype(str).to_numpy(dtype=object))
        out["n_envs"] = int(meta["Env"].nunique())
    if getattr(ds, "split", None) != "test":
        out["targets"] = digest(np.asarray(ds.total_series, dtype=np.float64))
        out["env_ids"] = digest(ds.env_id_tensor.numpy().astype(np.int64))
    return out


def fixed_batch(ds, per_env: int = 48, n_envs: int = 6):
    """Rows of the first n_envs environments (alphabetical), first per_env ids in each."""
    meta = ds.meta.reset_index(drop=True)
    rows = []
    for env in sorted(meta["Env"].astype(str).unique())[:n_envs]:
        ids = meta.index[meta["Env"].astype(str) == env]
        order = meta.loc[ids, "id"].astype(str).sort_values(kind="stable").index[:per_env]
        rows.extend(order.tolist())
    return rows, meta.loc[rows, "id"].astype(str).tolist()


def run_codebase(code_root: Path, out: Path, weights: Path | None) -> None:
    code_root = code_root.resolve()
    sys.path.insert(0, str(code_root))
    os.chdir(code_root)
    import torch
    from torch.utils.data import default_collate
    import torch.nn.functional as F
    from models.config import Config
    from models.model import FullTransformer
    from utils.dataset import GxE_Dataset
    from utils import loss as loss_mod
    from utils.utils import EnvStratifiedSampler

    r = RECIPE
    common = dict(data_path=DATA_PATH, scale_targets=r["scale_targets"], g_input_type=r["g_input_type"],
                  env_categorical_mode=r["env_categorical_mode"])
    train = GxE_Dataset(**accepted(GxE_Dataset.__init__, dict(
        split="train", scaler=None, y_scalers=None, marker_stats=None, val_scheme="leo", leo_val=True,
        leo_val_envs=None, leo_val_fraction=r["leo_val_fraction"], leo_seed=r["seed"], **common)))
    carry = dict(scaler=train.scaler, y_scalers=getattr(train, "label_scalers", None),
                 marker_stats=getattr(train, "marker_stats", None), parent_vocab=getattr(train, "parent_vocab", None))
    val = GxE_Dataset(**accepted(GxE_Dataset.__init__, dict(
        split="val", val_scheme="leo", leo_val=True, leo_val_envs=train.leo_val_envs,
        leo_val_fraction=r["leo_val_fraction"], leo_seed=r["seed"], **carry, **common)))
    test = GxE_Dataset(**accepted(GxE_Dataset.__init__, dict(split="test", **carry, **common)))

    record: dict = {
        "code_root": str(code_root),
        "leo_val_envs": sorted(map(str, train.leo_val_envs or [])),
        "splits": {name: split_fingerprint(ds) for name, ds in (("train", train), ("val", val), ("test", test))},
    }

    torch.manual_seed(r["seed"])
    np.random.seed(r["seed"])
    config = Config(block_size=train.block_size, g_input_type=r["g_input_type"], n_head=r["n_head"],
                    n_g_layer=r["n_layers"], n_ld_layer=r["n_layers"], n_mlp_layer=r["n_layers"],
                    n_gxe_layer=r["n_layers"], n_embd=r["n_embd"], dropout=r["dropout"], n_env_fts=train.n_env_fts)
    config.calibration_mode = "env_affine"
    model = FullTransformer(config, mlp_type="moe", moe_num_experts=r["moe_num_experts"], moe_top_k=r["moe_top_k"],
                            moe_expert_hidden_dim=r["moe_expert_hidden_dim"], moe_shared_expert=r["moe_shared_expert"],
                            moe_shared_expert_hidden_dim=r["moe_shared_expert_hidden_dim"],
                            moe_loss_weight=r["moe_loss_weight"])
    state = model.state_dict()
    record["model"] = {
        "n_parameters": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "layout": digest(np.array([f"{k}:{tuple(v.shape)}" for k, v in state.items()], dtype=object)),
        "init_weights": digest(np.concatenate([v.detach().float().numpy().ravel() for v in state.values()])),
    }
    out.mkdir(parents=True, exist_ok=True)
    if weights is None:
        torch.save(state, out / "weights.pt")
    else:
        missing, unexpected = model.load_state_dict(torch.load(weights, map_location="cpu"), strict=False)
        record["model"]["loaded_reference_weights"] = {"missing": list(missing), "unexpected": list(unexpected)}

    rows, ids = fixed_batch(train)
    x, y = default_collate([train[i] for i in rows])
    model.eval()
    with torch.no_grad():
        preds, e_emb = model(x, return_e_embeddings=True, detach_rank_in_calibration=True,
                             calibration_rank_grad_scale=1.0)
        total, rank = preds["total"], preds["rank"]
        y_true, env_id = y["y"], y["env_id"]
        envpcc, _ = loss_mod.build_loss("envpcc", "1.0")(rank, y_true, env_id=env_id)
        econtr = loss_mod.EnvironmentContrastiveLoss(temperature=r["env_contrastive_temperature"])(e_emb, e_data=x["e_data"])
        envccc, _ = loss_mod.build_loss("envccc", "1.0")(total, y_true, env_id=env_id)
        huber = F.huber_loss(total.float(), y_true.float(), reduction="mean", delta=r["huber_delta"])
        moe_aux = getattr(model, "moe_aux_loss", None)
    np.savez(out / "batch_outputs.npz", rank=rank.numpy(), total=total.numpy(), e_emb=e_emb.numpy())
    record["batch"] = {
        "ids": digest(np.array(ids, dtype=object)),
        "n": len(ids),
        "losses": {"envpcc": float(envpcc), "env_contrastive": float(econtr), "envccc": float(envccc),
                   "huber": float(huber), "moe_aux": None if moe_aux is None else float(moe_aux)},
    }

    sampler = EnvStratifiedSampler(env_ids=train.env_id_tensor.tolist(), batch_size=r["batch_size"], shuffle=True,
                                   seed=r["seed"], rank=0, world_size=r["world_size"],
                                   min_samples_per_env=r["min_samples_per_env"])
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(0)
    meta_ids = train.meta.reset_index(drop=True)["id"].astype(str).to_numpy()
    batches = []
    for i, batch in enumerate(sampler):
        if i >= 15:
            break
        batches.append(digest(meta_ids[np.asarray(batch)].astype(object)))
    record["sampler"] = {"n_batches_rank0": int(len(sampler)), "first_batches": batches}

    (out / "fingerprint.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    print(json.dumps({"wrote": str(out / "fingerprint.json")}))


def compare(ref: Path, new: Path) -> int:
    a = json.loads((ref / "fingerprint.json").read_text())
    b = json.loads((new / "fingerprint.json").read_text())
    differences = []

    def walk(x, y, path=""):
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                if key in ("code_root", "loaded_reference_weights"):
                    continue
                walk(x.get(key), y.get(key), f"{path}.{key}" if path else key)
        elif isinstance(x, float) and isinstance(y, float):
            if not np.isclose(x, y, rtol=1e-6, atol=1e-7):
                differences.append((path, x, y))
        elif x != y:
            differences.append((path, x, y))

    walk(a, b)
    loaded = b.get("model", {}).get("loaded_reference_weights")
    oa, ob = np.load(ref / "batch_outputs.npz"), np.load(new / "batch_outputs.npz")
    print("loaded reference weights:", loaded)
    for key in oa.files:
        print(f"batch {key}: max |diff| = {float(np.abs(oa[key] - ob[key]).max()):.3g}")
    for name in ("ref", "new"):
        losses = (a if name == "ref" else b)["batch"]["losses"]
        print(f"{name} losses: " + ", ".join(f"{k}={v:.8f}" for k, v in losses.items() if v is not None))
    if not differences:
        print("IDENTICAL: every fingerprint field matches")
        return 0
    print(f"{len(differences)} field(s) differ:")
    for path, x, y in differences:
        print(f"  {path}: {str(x)[:80]}  !=  {str(y)[:80]}")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--weights", type=Path, help="Reference weights.pt to load before the forward pass.")
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("REF", "NEW"))
    args = parser.parse_args(argv)
    if args.compare:
        return compare(*args.compare)
    if not args.code_root or not args.out:
        parser.error("--code-root and --out are required unless --compare is given")
    run_codebase(args.code_root, args.out.resolve(), args.weights.resolve() if args.weights else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
