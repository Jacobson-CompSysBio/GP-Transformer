import importlib.util
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.checkpoints import resolve_checkpoint_path


def _has_modules(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


HAS_DATASET_RUNTIME = _has_modules("torch", "transformers")
HAS_TORCH = _has_modules("torch")
HAS_LOSS_RUNTIME = _has_modules("torch", "torchsort")


def _write_synthetic_gxe_data(root: Path) -> None:
    rng = np.random.default_rng(7)
    marker_cols = ["m0", "m1", "m2"]
    env_cols = [f"env_{i:03d}" for i in range(705)]
    rows = []
    y_rows = []

    envs = [f"LOC{i}_{year}" for i, year in enumerate(range(2019, 2024), start=1)]
    parent1s = ["P001", "P002", "P003", "P004"]
    testers = ["PHP02", "CHK01"]
    for env_idx, env in enumerate(envs):
        year = int(env.rsplit("_", 1)[1])
        for p_idx, parent1 in enumerate(parent1s):
            for tester in testers:
                hybrid = f"{parent1}/{tester}"
                markers = ((rng.integers(0, 3, size=len(marker_cols))) / 2.0).tolist()
                env_values = np.linspace(0, 1, len(env_cols), dtype=float) + env_idx
                sample_id = f"{env}-{hybrid}"
                rows.append([sample_id, env, *markers, *env_values.tolist()])
                y_rows.append({"Yield_Mg_ha": 2.5 + 0.1 * (year - 2019) + 0.05 * p_idx})

    test_rows = []
    test_y = []
    for hybrid in ["LH287/PHP02", "P001/PHP02"]:
        env = "TST1_2024"
        markers = ((rng.integers(0, 3, size=len(marker_cols))) / 2.0).tolist()
        env_values = np.linspace(1, 2, len(env_cols), dtype=float)
        test_rows.append([f"{env}-{hybrid}", env, *markers, *env_values.tolist()])
        test_y.append({"Yield_Mg_ha": 3.0})

    cols = ["id", "Env", *marker_cols, *env_cols]
    pd.DataFrame(rows, columns=cols).to_csv(root / "X_train.csv", index=False)
    pd.DataFrame(y_rows).to_csv(root / "y_train.csv", index=False)
    pd.DataFrame(test_rows, columns=cols).to_csv(root / "X_test.csv", index=False)
    pd.DataFrame(test_y).to_csv(root / "y_test.csv", index=False)


class CheckpointResolutionTests(unittest.TestCase):
    def test_checkpoint_tag_resolution_prefers_manifest_and_latest_numeric(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "checkpoint_0001.pt").write_text("old")
            (root / "checkpoint_0002.pt").write_text("new")
            alias = root / "best_leo.pt"
            alias.write_text("alias")
            (root / "checkpoint_manifest.json").write_text(json.dumps({
                "aliases": {"best_leo": {"path": str(alias.resolve()), "epoch": 2}}
            }))

            self.assertEqual(resolve_checkpoint_path(root, "best_leo"), alias.resolve())
            self.assertEqual(resolve_checkpoint_path(root), root / "checkpoint_0002.pt")

            with self.assertRaises(FileNotFoundError):
                resolve_checkpoint_path(root, "missing")

    def test_checkpoint_tag_resolution_falls_back_to_latest_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            latest = root / "latest.pt"
            latest.write_text("latest")
            self.assertEqual(resolve_checkpoint_path(root), latest)


@unittest.skipIf(not HAS_TORCH, "torch is required to import utils.utils")
class CliDefaultTests(unittest.TestCase):
    def test_schedule_and_proxy_defaults_match_rank_first_plan(self):
        from utils.utils import parse_args

        old_argv = sys.argv
        try:
            sys.argv = ["prog"]
            args = parse_args()
        finally:
            sys.argv = old_argv

        self.assertEqual(args.contrastive_warmup_epochs, 50)
        self.assertEqual(args.contrastive_ramp_epochs, 50)
        self.assertEqual(args.proxy_holdout_frac, 0.20)
        self.assertTrue(args.proxy_disjoint_from_leo)
        self.assertEqual(args.envccc_weight, 0.10)
        self.assertEqual(args.huber_weight, 0.02)
        self.assertIsNone(args.snp_tokenizer)


@unittest.skipIf(not HAS_DATASET_RUNTIME, "torch/transformers are required for dataset tests")
class DatasetSplitTests(unittest.TestCase):
    def test_training_targets_replace_listed_pairs_in_training_split_only(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            for name in ("X_train.csv", "y_train.csv"):  # a second plot of the first pair
                frame = pd.read_csv(root / name)
                pd.concat([frame, frame.head(1)], ignore_index=True).to_csv(root / name, index=False)
            common = dict(data_path=f"{root}/", scale_targets=False, val_scheme="leo",
                          leo_val_envs={"LOC1_2019"}, leo_train_on_val_envs=True)
            base = GxE_Dataset(split="train", **common)
            pairs = base.meta[["Env", "Hybrid"]].drop_duplicates()
            listed = pairs[pairs.Env != "LOC5_2023"].assign(Yield_Mg_ha=100.0 + np.arange(len(pairs) - 8))
            path = root / "targets.csv"
            listed.to_csv(path, index=False)

            train = GxE_Dataset(split="train", training_targets_path=str(path), **common)
            expected = base.meta[["Env", "Hybrid"]].merge(listed, on=["Env", "Hybrid"], how="left")["Yield_Mg_ha"]
            replaced = expected.notna().to_numpy()
            self.assertEqual(int(replaced.sum()), 33)
            np.testing.assert_array_equal(train.replaced_target_mask, replaced)
            np.testing.assert_allclose(train.total_series.to_numpy()[replaced], expected.to_numpy()[replaced])
            np.testing.assert_allclose(train.total_series.to_numpy()[~replaced], base.total_series.to_numpy()[~replaced])
            self.assertEqual(train.total_series.iloc[0], train.total_series.iloc[-1])
            np.testing.assert_allclose(train.y_data["Yield_Mg_ha"], base.y_data["Yield_Mg_ha"])

            with self.assertRaises(ValueError):
                GxE_Dataset(split="val", training_targets_path=str(path), scaler=train.scaler,
                            parent_vocab=train.parent_vocab, **common)
            for bad in (pd.concat([listed, listed.head(1)]), listed.assign(Yield_Mg_ha=np.nan)):
                bad.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    GxE_Dataset(split="train", training_targets_path=str(path), **common)

    def test_distill_targets_add_a_masked_second_target_in_training_split_only(self):
        import torch
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            common = dict(data_path=f"{root}/", val_scheme="leo",
                          leo_val_envs={"LOC1_2019"}, leo_train_on_val_envs=True)
            base = GxE_Dataset(split="train", scale_targets=True, **common)
            pairs = base.meta[["Env", "Hybrid"]].drop_duplicates()
            listed = pairs[pairs.Env != "LOC5_2023"].assign(Yield_Mg_ha=100.0 + np.arange(len(pairs) - 8))
            path = root / "distill.csv"
            listed.to_csv(path, index=False)

            train = GxE_Dataset(split="train", scale_targets=True, distill_targets_path=str(path), **common)
            expected = base.meta[["Env", "Hybrid"]].merge(listed, on=["Env", "Hybrid"], how="left")["Yield_Mg_ha"]
            covered = expected.notna().to_numpy()
            np.testing.assert_array_equal(train.distill_mask, covered)
            # The main target and its scaler are those of a run without the file.
            np.testing.assert_allclose(train.total_series, base.total_series)
            scaler = base.label_scalers["total"]
            self.assertEqual((train.label_scalers["total"].mean, train.label_scalers["total"].std),
                             (scaler.mean, scaler.std))
            np.testing.assert_allclose(train.distill_series.to_numpy()[covered],
                                       scaler.transform(expected.to_numpy()[covered]), rtol=1e-6)

            first = int(np.flatnonzero(covered)[0])
            last = int(np.flatnonzero(~covered)[0])
            _, y = train[first]
            self.assertTrue(bool(y["distill_mask"].item()))
            np.testing.assert_allclose(float(y["y_distill"]), train.distill_series.iloc[first], rtol=1e-6)
            self.assertEqual(y["distill_mask"].dtype, torch.bool)
            _, y = train[last]
            self.assertFalse(bool(y["distill_mask"].item()))
            _, y = base[first]
            self.assertNotIn("y_distill", y)

            with self.assertRaises(ValueError):
                GxE_Dataset(split="val", scale_targets=True, distill_targets_path=str(path),
                            scaler=train.scaler, y_scalers=train.label_scalers,
                            parent_vocab=train.parent_vocab, **common)

    def test_hybrid_bag_omits_whole_hybrids_before_scaling_and_from_monitor(self):
        from utils.dataset import GxE_Dataset, hybrid_bag_exclusions

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            common = dict(data_path=f"{root}/", scale_targets=False, val_scheme="leo",
                          leo_val_envs={"LOC1_2019"}, leo_train_on_val_envs=True)
            full = GxE_Dataset(split="train", **common)
            groups = [set(hybrid_bag_exclusions(full.meta, g, 4)) for g in range(1, 5)]
            self.assertEqual(set.union(*groups), set(full.meta.Hybrid))
            for group in groups:
                self.assertEqual(len(group), 2)
                self.assertEqual({h.split("/")[1] for h in group}, {"PHP02", "CHK01"})
            with self.assertRaises(ValueError):
                hybrid_bag_exclusions(full.meta, 0, 4)

            x = pd.read_csv(root / "X_train.csv")
            omitted = full.meta.Hybrid.isin(groups[0])
            x.loc[omitted, "env_000"] = 1000
            x.to_csv(root / "X_train.csv", index=False)
            train = GxE_Dataset(split="train", hybrid_bag=(1, 4), **common)
            val = GxE_Dataset(split="val", hybrid_bag=(1, 4), scaler=train.scaler,
                              parent_vocab=train.parent_vocab, **common)
            self.assertEqual(train.meta.row_index.tolist(), full.meta.loc[~omitted, "row_index"].tolist())
            self.assertEqual(set(val.meta.Hybrid), set(train.meta.Hybrid))
            self.assertEqual(train.unbagged_env_counts, [8] * 5)
            self.assertAlmostEqual(train.scaler.mean_[0], x.loc[~omitted, "env_000"].mean())

    def test_bag_sampler_matches_full_step_count_on_every_rank(self):
        from utils.utils import EnvStratifiedSampler

        env_ids = np.repeat(np.arange(2), 8)
        for rank in range(2):
            args = dict(batch_size=4, min_samples_per_env=2, rank=rank, world_size=2, seed=1)
            full = EnvStratifiedSampler(np.repeat(np.arange(2), 12), **args)
            bag = EnvStratifiedSampler(env_ids, reference_env_counts=[12, 12], **args)
            self.assertEqual(len(bag), len(full))
            batches = list(bag)
            self.assertEqual(len(batches), 3)
            for batch in batches:
                self.assertEqual(len(batch), 4)
                self.assertTrue((env_ids[batch][::2] == env_ids[batch][1::2]).all())
            bag.set_epoch(1)
            self.assertNotEqual(list(bag), batches)

    def test_proxy_same_tester_validation_is_group_disjoint(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            data_path = f"{root}/"

            train = GxE_Dataset(
                split="train",
                data_path=data_path,
                scale_targets=False,
                val_scheme="proxy_same_tester",
                proxy_tester="PHP02",
                proxy_holdout_frac=0.25,
                proxy_seed=3,
            )
            val = GxE_Dataset(
                split="val",
                data_path=data_path,
                scaler=train.scaler,
                scale_targets=False,
                val_scheme="proxy_same_tester",
                proxy_tester="PHP02",
                proxy_holdout_frac=0.25,
                proxy_seed=3,
                proxy_val_parent1s=train.proxy_val_parent1s,
                parent_vocab=train.parent_vocab,
            )

            self.assertGreater(len(val), 0)
            self.assertFalse(set(train.meta["id"]) & set(val.meta["id"]))
            self.assertEqual(set(val.meta["parent2"]), {"PHP02"})
            self.assertTrue(set(val.meta["parent1"]).issubset(train.proxy_val_parent1s))
            self.assertEqual(train.proxy_info["proxy_row_count"], len(val))

    def test_proxy_same_tester_can_be_disjoint_from_leo_envs(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            data_path = f"{root}/"
            leo_envs = {"LOC1_2019"}

            val = GxE_Dataset(
                split="val",
                data_path=data_path,
                scale_targets=False,
                val_scheme="proxy_same_tester",
                proxy_tester="PHP02",
                proxy_holdout_frac=0.50,
                proxy_seed=3,
                leo_val_envs=leo_envs,
                proxy_disjoint_from_leo=True,
            )

            self.assertGreater(len(val), 0)
            self.assertFalse(set(val.meta["Env"]) & leo_envs)
            self.assertTrue(val.proxy_info["proxy_disjoint_from_leo"])
            self.assertGreaterEqual(val.proxy_info["proxy_leo_overlap_rows_removed"], 0)

    def test_leo_validation_has_no_environment_overlap(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            data_path = f"{root}/"

            train = GxE_Dataset(
                split="train",
                data_path=data_path,
                scale_targets=False,
                val_scheme="leo",
                leo_val_fraction=0.40,
                leo_seed=11,
            )
            val = GxE_Dataset(
                split="val",
                data_path=data_path,
                scaler=train.scaler,
                scale_targets=False,
                val_scheme="leo",
                leo_val_envs=train.leo_val_envs,
                parent_vocab=train.parent_vocab,
            )

            self.assertGreater(len(val), 0)
            self.assertFalse(set(train.meta["Env"]) & set(val.meta["Env"]))
            self.assertTrue((train.meta["Year"] < 2024).all())
            self.assertTrue((val.meta["Year"] < 2024).all())

    def test_full_data_training_keeps_the_leo_environments(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            data_path = f"{root}/"
            common = dict(data_path=data_path, scale_targets=False, val_scheme="leo",
                          leo_val_fraction=0.40, leo_seed=11)

            held_out = GxE_Dataset(split="train", **common)
            full = GxE_Dataset(split="train", leo_train_on_val_envs=True, **common)
            val = GxE_Dataset(split="val", scaler=full.scaler, leo_val_envs=full.leo_val_envs,
                              parent_vocab=full.parent_vocab, **common)

            # the same environments are picked; full data trains on them, the holdout run does not
            self.assertEqual(full.leo_val_envs, held_out.leo_val_envs)
            self.assertEqual(len(full), len(held_out) + len(val))
            self.assertTrue(set(val.meta["id"]) <= set(full.meta["id"]))
            self.assertTrue((full.meta["Year"] < 2024).all())

    def test_parent_metadata_does_not_shift_marker_and_env_blocks(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            data_path = f"{root}/"

            train = GxE_Dataset(
                split="train",
                data_path=data_path,
                scale_targets=False,
                val_scheme="leo",
                leo_val_fraction=0.40,
                leo_seed=11,
            )

            self.assertEqual(list(train.g_data.columns), ["m0", "m1", "m2"])
            self.assertTrue(set(np.unique(train.g_data.to_numpy())) <= {0, 1, 2})
            self.assertIn("env_000", train.e_cols)
            self.assertIn("env_001", train.e_cols)
            self.assertNotIn("parent1", train.e_cols)
            self.assertNotIn("parent2", train.e_cols)

    def test_hyphenated_env_names_keep_exact_hybrid(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            x = pd.read_csv(root / "X_train.csv")
            x["id"] = x["id"].str.replace("LOC1_2019-", "TXH1-Dry_2019-", regex=False)
            x["Env"] = x["Env"].replace({"LOC1_2019": "TXH1-Dry_2019"})
            x.to_csv(root / "X_train.csv", index=False)

            train = GxE_Dataset(split="train", data_path=f"{root}/", scale_targets=False)

            hyphenated = train.meta[train.meta["Env"] == "TXH1-Dry_2019"]
            self.assertGreater(len(hyphenated), 0)
            self.assertEqual(set(hyphenated["parent1"]), {"P001", "P002", "P003", "P004"})
            self.assertEqual(set(hyphenated["parent2"]), {"PHP02", "CHK01"})

    def test_unseen_parent_maps_to_unk(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            data_path = f"{root}/"

            train = GxE_Dataset(
                split="train",
                data_path=data_path,
                scale_targets=False,
                val_scheme="year",
            )
            test = GxE_Dataset(
                split="test",
                data_path=data_path,
                scaler=train.scaler,
                scale_targets=False,
                parent_vocab=train.parent_vocab,
            )

            unseen_idx = test.meta.index[test.meta["parent1"] == "LH287"][0]
            self.assertEqual(int(test.parent_id_tensor[unseen_idx, 0]), 0)
            self.assertGreater(int(test.parent_id_tensor[unseen_idx, 1]), 0)


@unittest.skipIf(not HAS_TORCH, "torch is required for model tests")
class EnvAffineCalibrationTests(unittest.TestCase):
    def test_env_affine_preserves_within_environment_rank_order(self):
        import torch
        from models.config import Config
        from models.model import FullTransformer

        torch.manual_seed(0)
        config = Config(
            block_size=3,
            n_env_fts=5,
            n_embd=16,
            n_gxe_layer=1,
            n_head=4,
            dropout=0.0,
            calibration_mode="env_affine",
        )
        model = FullTransformer(config, mlp_type="dense")
        model.eval()
        x = {
            "g_data": torch.tensor([[0, 1, 2], [2, 1, 0]], dtype=torch.long),
            "e_data": torch.ones(2, 5),
            "parent_ids": torch.zeros(2, 2, dtype=torch.long),
            "g_additive": torch.zeros(2, 3),
            "g_dominance": torch.ones(2, 3),
        }

        with torch.no_grad():
            out = model(x)

        self.assertIn("total", out)
        self.assertTrue(torch.all(out["scale"] > 0))
        self.assertTrue(torch.allclose(out["scale"][0], out["scale"][1], atol=1e-6))
        rank_diff = out["rank"][0] - out["rank"][1]
        total_diff = out["total"][0] - out["total"][1]
        self.assertGreaterEqual(float((rank_diff * total_diff).item()), -1e-7)


@unittest.skipIf(not HAS_TORCH, "torch is required for model tests")
class SnpTokenizerTests(unittest.TestCase):
    def _config(self, **kwargs):
        from models.config import Config

        return Config(block_size=3, n_env_fts=2, n_embd=8, n_gxe_layer=1,
                      n_head=2, dropout=0.0, **kwargs)

    def _inputs(self):
        import torch

        return {"g_data": torch.tensor([[0, 1, 2], [2, 0, 1]]),
                "e_data": torch.ones(2, 2)}

    def test_feature_affine_uses_each_locus_dosage_weight_and_bias(self):
        import torch
        from models.model import FullTransformer

        model = FullTransformer(self._config(snp_tokenizer="feature_affine"))
        with torch.no_grad():
            model.g_feature_weight.copy_(torch.arange(24).reshape(3, 8))
            model.g_feature_bias.fill_(0.25)
        inputs = self._inputs()
        tokens, env_start, g_start, _ = model._build_tokens(inputs)
        expected = ((inputs["g_data"].float() - 1).unsqueeze(-1) * model.g_feature_weight
                    + model.g_feature_bias + model.wpe.pe[:, g_start:env_start])
        self.assertTrue(torch.allclose(tokens[:, g_start:env_start], expected))
        self.assertIsNone(model.g_embed)

    def test_shared_feature_affine_starts_identical_to_shared(self):
        import torch
        from models.model import FullTransformer

        for mlp_type in ("dense", "moe"):
            for calibration_mode in ("none", "env_affine"):
                with self.subTest(mlp_type=mlp_type, calibration_mode=calibration_mode):
                    torch.manual_seed(17)
                    baseline = FullTransformer(self._config(calibration_mode=calibration_mode),
                                               mlp_type=mlp_type).eval()
                    torch.manual_seed(17)
                    corrected = FullTransformer(self._config(snp_tokenizer="shared_feature_affine",
                                                            calibration_mode=calibration_mode),
                                                mlp_type=mlp_type).eval()
                    state = corrected.state_dict()
                    self.assertEqual(set(state) - set(baseline.state_dict()),
                                     {"g_feature_weight", "g_feature_bias"})
                    for name, value in baseline.state_dict().items():
                        self.assertTrue(torch.equal(value, state[name]), name)
                    self.assertEqual(int(torch.count_nonzero(corrected.g_feature_weight)), 0)
                    self.assertEqual(int(torch.count_nonzero(corrected.g_feature_bias)), 0)
                    with torch.no_grad():
                        expected = baseline(self._inputs())
                        actual = corrected(self._inputs())
                    if isinstance(expected, dict):
                        for key in expected:
                            self.assertTrue(torch.equal(expected[key], actual[key]), key)
                    else:
                        self.assertTrue(torch.equal(expected, actual))

    def test_shared_feature_affine_keeps_genotype_states_and_adds_locus_terms(self):
        import torch
        from models.model import FullTransformer

        model = FullTransformer(self._config(snp_tokenizer="shared_feature_affine"))
        with torch.no_grad():
            model.g_embed.weight[0].zero_()
            model.g_embed.weight[1].fill_(2)
            model.g_embed.weight[2].fill_(-1)
            model.g_feature_weight.copy_(torch.arange(24).reshape(3, 8) / 10)
            model.g_feature_bias.fill_(0.25)
        inputs = self._inputs()
        tokens, env_start, g_start, _ = model._build_tokens(inputs)
        expected = (model.g_embed(inputs["g_data"])
                    + (inputs["g_data"].float() - 1).unsqueeze(-1) * model.g_feature_weight
                    + model.g_feature_bias + model.wpe.pe[:, g_start:env_start])
        self.assertTrue(torch.allclose(tokens[:, g_start:env_start], expected))

    def test_locus_tokenizers_receive_gradients_through_the_yield_model(self):
        import torch
        from models.model import FullTransformer

        for tokenizer in ("feature_affine", "shared_feature_affine"):
            with self.subTest(tokenizer=tokenizer):
                torch.manual_seed(0)
                model = FullTransformer(self._config(snp_tokenizer=tokenizer))
                loss = model(self._inputs()).square().sum()
                loss.backward()
                parameters = [model.g_feature_weight, model.g_feature_bias]
                if model.g_embed is not None:
                    parameters.append(model.g_embed.weight)
                for parameter in parameters:
                    self.assertTrue(torch.isfinite(parameter.grad).all())
                    self.assertGreater(float(parameter.grad.abs().sum().detach()), 0)

    def test_locus_tokenizers_reject_incompatible_inputs(self):
        from models.model import FullTransformer

        for tokenizer in ("feature_affine", "shared_feature_affine"):
            for kwargs in ({"g_input_type": "grm"}, {"use_dual_channel": True}):
                with self.subTest(tokenizer=tokenizer, **kwargs), self.assertRaises(ValueError):
                    FullTransformer(self._config(snp_tokenizer=tokenizer, **kwargs))
            model = FullTransformer(self._config(snp_tokenizer=tokenizer))
            inputs = self._inputs()
            inputs["g_data"] = inputs["g_data"][:, :2]
            with self.subTest(tokenizer=tokenizer), self.assertRaisesRegex(ValueError, "Expected 3 SNPs"):
                model(inputs)

    def test_cli_selects_and_names_the_locus_correction(self):
        from utils.utils import make_run_name, parse_args

        with patch.object(sys, "argv", ["train", "--full_transformer", "True",
                                       "--snp_tokenizer", "shared_feature_affine"]):
            args = parse_args()
        self.assertEqual(args.snp_tokenizer, "shared_feature_affine")
        self.assertIn("snpres", make_run_name(args).split("_")[0].split("+"))

    def test_eval_restores_tokenizer_from_checkpoint_and_defaults_old_checkpoints_to_shared(self):
        import torch
        from models.model import FullTransformer
        from scripts.eval import load_model
        from utils.utils import parse_args

        with patch.object(sys, "argv", ["eval", "--snp_tokenizer", "feature_affine"]):
            args = parse_args()
        for tokenizer in ("shared", "feature_affine", "shared_feature_affine"):
            with self.subTest(tokenizer=tokenizer), tempfile.TemporaryDirectory() as tmp:
                model = FullTransformer(self._config(snp_tokenizer=tokenizer)).eval()
                if tokenizer == "shared_feature_affine":
                    with torch.no_grad():
                        model.g_feature_weight.fill_(0.2)
                        model.g_feature_bias.normal_(std=0.05)
                config = {"block_size": 3, "n_env_fts": 2, "n_embd": 8, "n_head": 2,
                          "gxe_layers": 1, "full_transformer": True, "full_tf_mlp_type": "dense"}
                if tokenizer != "shared":
                    config["snp_tokenizer"] = tokenizer
                else:
                    self.assertFalse(any("g_feature" in key for key in model.state_dict()))
                torch.save({"model": model.state_dict(), "config": config}, Path(tmp) / "latest.pt")
                args.checkpoint_dir = tmp
                loaded, *_ = load_model(torch.device("cpu"), args)
                self.assertEqual(loaded.snp_tokenizer, tokenizer)
                with torch.no_grad():
                    self.assertTrue(torch.allclose(model(self._inputs()), loaded(self._inputs())))


@unittest.skipIf(not HAS_LOSS_RUNTIME, "torch/torchsort are required to import eval")
class WandbCheckpointScoreTests(unittest.TestCase):
    def test_publisher_uses_historical_fields_and_summarizes_the_last_checkpoint(self):
        from scripts import eval as evaluation

        class Run:
            def __init__(self):
                self.summary = {}
                self.history = []
                self.definitions = {}

            def define_metric(self, name, **kwargs):
                self.definitions[name] = kwargs

            def log(self, payload):
                self.history.append(payload)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint_dir = root / "checkpoints"
            checkpoint_dir.mkdir()
            for epoch, pcc in ((50, 0.2), (25, 0.8)):
                pd.DataFrame([{
                    "checkpoint_dir": str(checkpoint_dir), "checkpoint_tag": f"epoch_{epoch:04d}",
                    "global_pcc": 0.1, "global_mse": 4.0, "env_pcc": pcc,
                    "env_pcc_weighted": pcc + 0.01, "env_mse": 5.0,
                    "pred_slope": 0.5, "pred_intercept": 1.0,
                    "rank_pred_slope": 0.4, "rank_pred_intercept": 0.9,
                }]).to_csv(root / f"run_epoch_{epoch:04d}_test_metrics.csv", index=False)
            run = Run()
            with patch.object(evaluation, "RESULTS_DIR", root):
                self.assertEqual(evaluation.publish_checkpoint_scores(run, str(checkpoint_dir)), 2)

        self.assertEqual([r["test/epoch"] for r in run.history], [25, 50])
        self.assertEqual([r["test/env_avg_pearson"] for r in run.history], [0.8, 0.2])
        self.assertEqual(run.summary["test/env_avg_pearson"], 0.2)
        self.assertEqual(run.summary["test/env_avg_pearson_mean"], 0.5)
        self.assertEqual(run.summary["test/checkpoint_tag"], "epoch_0050")
        self.assertEqual(run.summary["test/env_avg_pearson_best_epoch_descriptive"], 25)
        self.assertEqual(run.summary["test/pearson"], 0.1)
        self.assertEqual(run.summary["test/mse"], 4.0)
        self.assertEqual(run.summary["test/env_avg_mse"], 5.0)
        self.assertEqual(run.summary["test/pred_slope"], 0.5)
        self.assertEqual(run.summary["test/rank_pred_intercept"], 0.9)
        self.assertEqual(run.definitions["test/env_avg_pearson"]["step_metric"], "test/epoch")
        self.assertEqual(run.history[-1]["test2024/env_pcc"], run.summary["test/env_avg_pearson"])


@unittest.skipIf(not HAS_LOSS_RUNTIME, "torch/torchsort are required for loss tests")
class LossBehaviorTests(unittest.TestCase):
    def test_all_comparison_objectives_request_environment_groups(self):
        from utils.loss import uses_environment_loss, ENV_RANKING_OBJECTIVES

        for name in (*ENV_RANKING_OBJECTIVES, "envpcc", "mse+envpairsoft"):
            self.assertTrue(uses_environment_loss(name))
        self.assertFalse(uses_environment_loss("mse+pcc"))

    def test_comparison_scale_uses_one_training_population_sd(self):
        import numpy as np
        from utils.loss import ranking_loss_scale

        training = np.array([1., 2., 4., 9.])
        self.assertAlmostEqual(ranking_loss_scale("envpairsoft", training), training.std(ddof=0))
        self.assertEqual(ranking_loss_scale("envpcc", training), 1.)
        self.assertEqual(ranking_loss_scale("envpairsoft", training, explicit=2.), 2.)
        for value in (0., -1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                ranking_loss_scale("envpairsoft", training, explicit=value)
        with self.assertRaises(ValueError):
            ranking_loss_scale("envpairhuber", [1., 1.])

    def test_comparison_losses_match_global_rescaling_without_changing_output_units(self):
        import torch
        from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

        target = torch.tensor([-1., 0., 2., .2, -.5, 1.])
        pred = torch.tensor([-.7, .1, 1.2, 1., -.3, .2])
        env = torch.tensor([0, 0, 0, 4, 4, 4])
        for name in ENV_RANKING_OBJECTIVES:
            with self.subTest(objective=name):
                normalized, _ = build_loss(name)(pred, target, env)
                raw_pred = (3 * pred + 11).requires_grad_()
                scaled, _ = build_loss(name, ranking_target_scale=3.)(raw_pred, 3 * target + 11, env)
                self.assertAlmostEqual(normalized.item(), scaled.item(), places=6)
                scaled.backward()
                self.assertTrue(torch.isfinite(raw_pred.grad).all())

    def test_gap_objectives_identify_scale_and_ignore_environment_means(self):
        import torch
        from utils.loss import build_loss

        env = torch.tensor([0, 0, 0, 3, 3, 3])
        target = torch.tensor([-1., 0., 1., -2., 0., 2.], requires_grad=True)
        shift = torch.tensor([4., 4., 4., -3., -3., -3.])
        for name in ("envpairsoft", "envlistnet", "envpairhuber"):
            with self.subTest(objective=name):
                fn = build_loss(name)
                pred = (target.detach() + shift).requires_grad_()
                best, _ = fn(pred, target, env)
                wrong, _ = fn(2 * target.detach() + shift, target, env)
                self.assertGreater(wrong.item(), best.item() + .01)
                best.backward()
                self.assertLess(pred.grad.abs().max().item(), 1e-6)
                self.assertIsNone(target.grad)

    def test_ranking_losses_macro_average_environments_and_ignore_singletons(self):
        import torch
        from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

        pred = torch.tensor([-.8, .5, 2., -.3, .2, .4, 1.2, 100.])
        target = torch.tensor([0., 1., -1., 0., 1., 2., 3., -100.])
        env = torch.tensor([2, 2, 7, 7, 7, 7, 7, 10])
        for name in ENV_RANKING_OBJECTIVES:
            with self.subTest(objective=name):
                fn = build_loss(name)
                combined, _ = fn(pred, target, env)
                a, _ = fn(pred[:2], target[:2], env[:2])
                b, _ = fn(pred[2:7], target[2:7], env[2:7])
                self.assertAlmostEqual(combined.item(), ((a + b) / 2).item(), places=6)

    def test_ranking_losses_are_row_order_and_environment_shift_invariant(self):
        import torch
        from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

        pred = torch.tensor([-.7, .1, 1.2, 1., -.3, .2])
        target = torch.tensor([-1., 0., 2., .2, -.5, 1.])
        env = torch.tensor([0, 0, 0, 4, 4, 4])
        order = torch.tensor([4, 0, 2, 5, 3, 1])
        p_shift = torch.tensor([3., 3., 3., -2., -2., -2.])
        t_shift = torch.tensor([-2., -2., -2., 5., 5., 5.])
        for name in ENV_RANKING_OBJECTIVES:
            with self.subTest(objective=name):
                fn = build_loss(name)
                original, _ = fn(pred, target, env)
                shifted, _ = fn((pred + p_shift)[order], (target + t_shift)[order], env[order])
                self.assertAlmostEqual(original.item(), shifted.item(), places=6)

    def test_hard_pairwise_prefers_correct_order_and_ties_pull_scores_together(self):
        import torch
        from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

        fn = build_loss("envpairhard")
        target = torch.tensor([-1., 0., 1.])
        forward, _ = fn(target, target, torch.zeros(3, dtype=torch.long))
        reverse, _ = fn(-target, target, torch.zeros(3, dtype=torch.long))
        self.assertLess(forward.item(), reverse.item())
        for name in ENV_RANKING_OBJECTIVES:
            with self.subTest(objective=name):
                pred = torch.tensor([-1., 1.], requires_grad=True)
                loss, _ = build_loss(name)(pred, torch.zeros(2), torch.zeros(2, dtype=torch.long))
                loss.backward()
                self.assertLess(pred.grad[0].item(), 0)
                self.assertGreater(pred.grad[1].item(), 0)

    def test_ranking_losses_return_differentiable_zero_for_all_singletons(self):
        import torch
        from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

        for name in ENV_RANKING_OBJECTIVES:
            with self.subTest(objective=name):
                pred = torch.tensor([-1., 1.], requires_grad=True)
                loss, _ = build_loss(name)(pred, torch.zeros(2), torch.tensor([0, 1]))
                loss.backward()
                self.assertEqual(loss.item(), 0)
                self.assertTrue(torch.equal(pred.grad, torch.zeros(2)))

    def test_ranking_losses_have_finite_extreme_logit_gradients(self):
        import torch
        from utils.loss import build_loss, ENV_RANKING_OBJECTIVES

        for name in ENV_RANKING_OBJECTIVES:
            with self.subTest(objective=name):
                pred = torch.tensor([1e4, -1e4], requires_grad=True)
                loss, _ = build_loss(name)(pred, torch.tensor([-1e3, 1e3]), torch.zeros(2, dtype=torch.long))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(torch.isfinite(pred.grad).all())

    def test_pair_huber_matches_centered_squared_error_in_quadratic_region(self):
        import torch
        from utils.loss import build_loss

        target = torch.tensor([-1., 0., .5, 1.])
        pred = target + torch.tensor([.1, .2, -.1, 0.]) + 3.
        loss, _ = build_loss("envpairhuber")(pred, target, torch.zeros(4, dtype=torch.long))
        residual = pred - target
        expected = 4 / 3 * ((residual - residual.mean()) ** 2).mean()
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)

    def test_ranking_losses_reject_invalid_temperature_and_huber_delta(self):
        from utils.loss import build_loss

        for value in (0., -1., float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build_loss("envpairsoft", ranking_temperature=value)
                with self.assertRaises(ValueError):
                    build_loss("envpairhuber", pair_huber_delta=value)

    def test_xi_loss_fails_fast_until_implemented(self):
        from utils.loss import build_loss

        with self.assertRaises(NotImplementedError):
            build_loss("xi")

    def test_env_affine_positive_scale_preserves_envwise_pcc(self):
        import torch
        from utils.loss import macro_env_pearson

        rank_pred = torch.tensor([0.0, 1.0, 2.0, 2.0, 1.0, 0.0])
        target = torch.tensor([0.1, 1.1, 2.1, 2.2, 1.2, 0.2])
        env_id = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        scale = torch.tensor([2.0, 2.0, 2.0, 0.5, 0.5, 0.5])
        shift = torch.tensor([-3.0, -3.0, -3.0, 4.0, 4.0, 4.0])
        total_pred = scale * rank_pred + shift

        rank_pcc = macro_env_pearson(rank_pred, target, env_id, min_samples=2)
        total_pcc = macro_env_pearson(total_pred, target, env_id, min_samples=2)
        self.assertTrue(torch.all(scale > 0))
        self.assertAlmostEqual(float(rank_pcc), float(total_pcc), places=6)

    def test_aux_trait_loss_ignores_unmeasured_traits(self):
        import torch
        from utils.loss import aux_trait_loss

        pred = torch.zeros(2, 3)
        target = torch.tensor([[1.0, 0.0, 9.0], [1.0, 0.0, -9.0]])
        # The third trait is unmeasured, so its filled target must not reach the loss.
        mask = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])

        masked = aux_trait_loss(pred, target, mask)
        measured_only = aux_trait_loss(pred[:, :2], target[:, :2], mask[:, :2])
        self.assertAlmostEqual(float(masked), float(measured_only), places=6)

    def test_aux_trait_loss_is_differentiable_when_nothing_is_measured(self):
        import torch
        from utils.loss import aux_trait_loss

        pred = torch.zeros(2, 3, requires_grad=True)
        loss = aux_trait_loss(pred, torch.ones(2, 3), torch.zeros(2, 3))
        loss.backward()

        self.assertEqual(float(loss), 0.0)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_masked_ranking_term_scores_only_rows_with_the_second_target(self):
        import torch
        from utils.loss import build_loss, masked_ranking_term

        loss_function = build_loss("envpcc")
        pred = torch.tensor([0.1, 0.9, 0.4, 0.3, 0.8, 0.2, 0.5, 0.7, 0.6, 0.0], requires_grad=True)
        target = torch.tensor([1.0, 3.0, 2.0, 5.0, 4.0, 9.0, 7.0, 8.0, 6.0, -50.0])
        env_id = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        # The last row has no second target: its filled value must not reach the loss.
        mask = torch.tensor([True] * 9 + [False])

        term = masked_ranking_term(loss_function, pred, target, mask, env_id)
        expected, _ = loss_function(pred[:9], target[:9], env_id=env_id[:9])
        self.assertAlmostEqual(float(term), float(expected), places=6)
        term.backward()
        self.assertEqual(float(pred.grad[9]), 0.0)
        self.assertTrue(torch.isfinite(pred.grad).all())

        empty = masked_ranking_term(loss_function, pred, target, torch.zeros(10, dtype=torch.bool), env_id)
        self.assertEqual(float(empty), 0.0)
        self.assertTrue(empty.requires_grad)


if __name__ == "__main__":
    unittest.main()
