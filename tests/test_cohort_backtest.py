import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_cohort_folds import build_fold, load_row_metadata, parse_cohorts
from scripts.loco_fixed_epoch import (
    common_epochs, load_audit_curves, loco_fixed_epoch, per_seed_scores, restrict_to_shared_runs,
)
from tests.test_gxe_plan import _write_synthetic_gxe_data
from utils.backtest import load_backtest_fold_masks, validate_and_order_outer_predictions

HAS_DATASET_RUNTIME = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))


def _write_cohort_panel(root: Path) -> Path:
    """Synthetic panel (one env per year, 2019-2023) where 2023 carries novel parent1s."""
    _write_synthetic_gxe_data(root)
    x = pd.read_csv(root / "X_train.csv")
    in_2023 = x["Env"] == "LOC5_2023"
    x.loc[in_2023, "id"] = x.loc[in_2023, "id"].str.replace("-P00", "-N00", regex=False)
    x.to_csv(root / "X_train.csv", index=False)
    meta = load_row_metadata(root / "X_train.csv")
    assignments, _ = build_fold(meta, (2022, 2023), min_hybrids_per_env=2)
    path = root / "assignments.csv.gz"
    assignments.to_csv(path, index=False)
    return path


class CohortFoldBuilderTests(unittest.TestCase):
    def test_parse_cohorts_rejects_overlap(self):
        self.assertEqual(parse_cohorts("2014-2015,2016-2017"), [(2014, 2015), (2016, 2017)])
        with self.assertRaises(ValueError):
            parse_cohorts("2014-2016,2016-2017")

    def test_fold_holds_out_cohort_and_unseen_hybrids_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_cohort_panel(root)
            meta = load_row_metadata(root / "X_train.csv")
            assignments, summary = build_fold(meta, (2022, 2023), min_hybrids_per_env=2)

            rows = meta.set_index("row_index")
            train = rows.loc[assignments.loc[assignments["role"] == "train", "row_index"]]
            val = rows.loc[assignments.loc[assignments["role"] == "validation", "row_index"]]
            self.assertFalse(train["Year"].isin([2022, 2023]).any())
            self.assertTrue((val["Env"] == "LOC5_2023").all())
            self.assertFalse(set(val["Hybrid"]) & set(train["Hybrid"]))
            # known hybrids in the cohort (all of 2022) are in neither role
            self.assertNotIn("LOC4_2022", set(train["Env"]) | set(val["Env"]))
            self.assertEqual(summary["n_excluded_cohort_rows"], int((meta["Env"] == "LOC4_2022").sum()))
            self.assertEqual(summary["validation_parent1_seen_frac"], 0.0)

    def test_known_tester_filter_keeps_new_parent1_by_known_tester_only(self):
        meta = pd.DataFrame({
            "id": [f"r{i}" for i in range(6)],
            "Env": ["E1_2020", "E1_2020", "E2_2021", "E3_2022", "E3_2022", "E3_2022"],
            "Year": [2020, 2020, 2021, 2022, 2022, 2022],
            "Hybrid": ["A1/T1", "A2/T1", "A3/T2", "B1/T1", "B2/NEW", "A1/T1"],
        })
        meta["parent1"], meta["parent2"] = meta["Hybrid"].str.split("/").str[0], meta["Hybrid"].str.split("/").str[1]
        meta["row_index"] = range(len(meta))
        assignments, summary = build_fold(meta, (2022,), min_hybrids_per_env=1, min_tester_train_rows=2)
        val = assignments.loc[assignments["role"] == "validation", "row_index"]
        self.assertEqual(summary["fold_id"], "year_2022")
        self.assertEqual(meta.loc[val, "Hybrid"].tolist(), ["B1/T1"])  # T2 has 1 train row, NEW none
        self.assertEqual(summary["n_new_hybrid_rows_dropped_for_tester"], 1)
        unfiltered, _ = build_fold(meta, (2022,), min_hybrids_per_env=1)
        self.assertEqual(int((unfiltered["role"] == "validation").sum()), 2)

    def test_min_hybrids_per_env_drops_thin_envs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_cohort_panel(root)
            meta = load_row_metadata(root / "X_train.csv")
            assignments, summary = build_fold(meta, (2022, 2023), min_hybrids_per_env=100)
            self.assertFalse((assignments["role"] == "validation").any())
            self.assertEqual(summary["n_envs_dropped_below_min_hybrids"], 1)


class BacktestLoaderTests(unittest.TestCase):
    def test_ids_must_match_source_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.csv"
            pd.DataFrame({
                "fold_id": ["f"] * 3, "row_index": [0, 1, 2],
                "role": ["train", "train", "validation"], "id": ["a", "b", "c"],
            }).to_csv(path, index=False)
            masks, _ = load_backtest_fold_masks(path, "f", n_rows=3, ids=pd.Series(["a", "b", "c"]))
            self.assertEqual(masks["validation"].tolist(), [False, False, True])
            with self.assertRaises(ValueError):
                load_backtest_fold_masks(path, "f", n_rows=3, ids=pd.Series(["a", "x", "c"]))

    def test_outer_predictions_dedupe_padding_and_restore_order(self):
        meta = pd.DataFrame({"row_index": [5, 2, 9], "id": list("abc"), "Env": ["E"] * 3, "Hybrid": list("xyz")})
        gathered = pd.DataFrame({"row_index": [9, 5, 2, 5], "Pred": [3.0, 1.0, 2.0, 1.0], "RankPred": [3.0, 1.0, 2.0, 1.0]})
        ordered = validate_and_order_outer_predictions(gathered, meta, np.array([10.0, 20.0, 30.0]))
        self.assertEqual(ordered["row_index"].tolist(), [5, 2, 9])
        self.assertEqual(ordered["Pred"].tolist(), [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            validate_and_order_outer_predictions(gathered.iloc[:2], meta, np.array([10.0, 20.0, 30.0]))


def _write_run(root: Path, name: str, fold_id: str, seed: int, outer: list[float]) -> None:
    backtest = root / name / "backtest"
    backtest.mkdir(parents=True)
    (backtest / "backtest_result.json").write_text(
        json.dumps({"fold_id": fold_id, "seed": seed, "run_name": name}))
    pd.DataFrame({"epoch": [25 * i for i in range(len(outer))], "outer_env_pcc": outer}).to_csv(
        backtest / "outer_audit.csv", index=False)


class LocoFixedEpochTests(unittest.TestCase):
    def test_each_fold_epoch_is_chosen_without_its_own_curve(self):
        outer = pd.DataFrame({"A": [0.0, 0.1, 0.9], "B": [0.0, 0.5, 0.1], "C": [0.0, 0.4, 0.2]},
                             index=pd.Index([0, 25, 50], name="epoch"))
        loco = loco_fixed_epoch(outer)
        # A peaks at 50 on its own curve, but B and C (which pick A's epoch) peak at 25
        self.assertEqual(loco["loco_epoch"].to_dict(), {"A": 25, "B": 50, "C": 50})
        self.assertEqual(loco["outer_env_pcc"].to_dict(), {"A": 0.1, "B": 0.1, "C": 0.2})

    def test_loader_uses_epochs_every_run_reached_and_rejects_duplicate_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_run(root, "r_a_s1", "A", 1, [0.1, 0.3, 0.2])
            _write_run(root, "r_b_s1", "B", 1, [0.2, 0.4])
            curves = load_audit_curves(root, "r_*")
            self.assertEqual(common_epochs(curves), [0, 25])
            loco = loco_fixed_epoch(curves.pivot(index="epoch", columns="fold_id", values="outer_env_pcc")
                                    .loc[common_epochs(curves)])
            self.assertEqual(per_seed_scores(curves, loco).loc[1].to_dict(), {"A": 0.3, "B": 0.4})

            _write_run(root, "r_a_s1_rerun", "A", 1, [0.1, 0.3, 0.2])
            with self.assertRaises(ValueError):
                load_audit_curves(root, "r_*")

    def test_paired_comparison_keeps_only_runs_both_recipes_have(self):
        a = pd.DataFrame({"fold_id": ["A", "A", "B"], "seed": [1, 2, 1], "epoch": [0, 0, 0]})
        b = pd.DataFrame({"fold_id": ["A", "B", "B"], "seed": [1, 1, 2], "epoch": [0, 0, 0]})
        a_kept, b_kept, dropped = restrict_to_shared_runs(a, b)
        self.assertEqual(set(zip(a_kept["fold_id"], a_kept["seed"])), {("A", 1), ("B", 1)})
        self.assertEqual(set(zip(b_kept["fold_id"], b_kept["seed"])), {("A", 1), ("B", 1)})
        self.assertEqual(dropped, [("A", 2), ("B", 2)])


@unittest.skipIf(not HAS_DATASET_RUNTIME, "torch/transformers are required for dataset tests")
class BacktestDatasetTests(unittest.TestCase):
    def test_nested_split_keeps_outer_fold_out_of_inner_splits(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assignments_path = _write_cohort_panel(root)
            common = dict(
                data_path=f"{root}/", scale_targets=False, val_scheme="backtest",
                backtest_assignments_path=str(assignments_path), backtest_fold_id="cohort_2022_2023",
                leo_val_fraction=0.40, leo_seed=11,
            )
            train = GxE_Dataset(split="train", **common)
            val = GxE_Dataset(split="val", scaler=train.scaler, leo_val_envs=train.leo_val_envs,
                              parent_vocab=train.parent_vocab, **common)
            outer = GxE_Dataset(split="outer_val", scaler=train.scaler, parent_vocab=train.parent_vocab, **common)

            assignments = pd.read_csv(assignments_path)
            train_role = set(assignments.loc[assignments["role"] == "train", "row_index"])
            val_role = set(assignments.loc[assignments["role"] == "validation", "row_index"])
            self.assertEqual(set(train.meta["row_index"]) | set(val.meta["row_index"]), train_role)
            self.assertFalse(set(train.meta["row_index"]) & set(val.meta["row_index"]))
            self.assertEqual(set(outer.meta["row_index"]), val_role)
            self.assertFalse(set(train.meta["Year"]) & {2022, 2023})
            self.assertFalse(set(val.meta["Year"]) & {2022, 2023})
            self.assertEqual(list(train.g_data.columns), ["m0", "m1", "m2"])

            _, y = outer[0]
            self.assertEqual(int(y["row_index"]), int(outer.meta["row_index"].iloc[0]))

    def test_full_data_backtest_trains_on_inner_envs_but_not_the_outer_fold(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assignments_path = _write_cohort_panel(root)
            common = dict(
                data_path=f"{root}/", scale_targets=False, val_scheme="backtest",
                backtest_assignments_path=str(assignments_path), backtest_fold_id="cohort_2022_2023",
                leo_val_fraction=0.40, leo_seed=11,
            )
            full = GxE_Dataset(split="train", leo_train_on_val_envs=True, **common)
            held_out = GxE_Dataset(split="train", **common)
            monitor = GxE_Dataset(split="val", scaler=full.scaler, leo_val_envs=full.leo_val_envs,
                                  parent_vocab=full.parent_vocab, **common)

            assignments = pd.read_csv(assignments_path)
            train_role = set(assignments.loc[assignments["role"] == "train", "row_index"])
            self.assertEqual(full.leo_val_envs, held_out.leo_val_envs)
            self.assertEqual(set(full.meta["row_index"]), train_role)
            self.assertTrue(set(monitor.meta["row_index"]) <= set(full.meta["row_index"]))
            self.assertFalse(set(full.meta["Year"]) & {2022, 2023})
            with self.assertRaises(ValueError):
                GxE_Dataset(split="train", leo_train_on_val_envs=True, inner_holdout_parent1_frac=0.30,
                            inner_min_novel_hybrids_per_env=1, **common)

    def test_inner_hybrid_holdout_separates_known_and_novel_cells(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assignments_path = _write_cohort_panel(root)
            common = dict(
                data_path=f"{root}/", scale_targets=False, val_scheme="backtest",
                backtest_assignments_path=str(assignments_path), backtest_fold_id="cohort_2022_2023",
                leo_val_fraction=0.40, leo_seed=11, inner_holdout_parent1_frac=0.30,
                inner_min_novel_hybrids_per_env=1,
            )
            train = GxE_Dataset(split="train", **common)
            shared = dict(scaler=train.scaler, leo_val_envs=train.leo_val_envs,
                          inner_val_parent1s=train.inner_val_parent1s, parent_vocab=train.parent_vocab)
            known = GxE_Dataset(split="val", inner_val_cell="known", **shared, **common)
            novel = GxE_Dataset(split="val", inner_val_cell="novel", **shared, **common)

            held = train.inner_val_parent1s
            self.assertTrue(held)
            self.assertFalse(set(train.meta["parent1"]) & held)
            self.assertTrue(set(novel.meta["parent1"]) <= held)
            self.assertFalse(set(known.meta["parent1"]) & held)
            self.assertFalse(set(novel.meta["Hybrid"]) & set(train.meta["Hybrid"]))
            self.assertEqual(set(known.meta["Env"]), set(novel.meta["Env"]))
            self.assertFalse(set(train.meta["Env"]) & set(known.meta["Env"]))
            self.assertFalse(set(known.meta["row_index"]) & set(novel.meta["row_index"]))

    def test_novel_cell_requires_hybrid_holdout(self):
        from utils.dataset import GxE_Dataset

        with self.assertRaises(ValueError):
            GxE_Dataset(split="val", data_path="unused/", val_scheme="backtest",
                        backtest_assignments_path="a.csv", backtest_fold_id="f", inner_val_cell="novel")


class InnerHoldoutTests(unittest.TestCase):
    def test_parent1_groups_cover_requested_row_fraction(self):
        from utils.dataset import compute_inner_holdout_parent1s

        pool = pd.DataFrame({"parent1": [f"P{i % 40:02d}" for i in range(4000)]})
        held = compute_inner_holdout_parent1s(pool, 0.15, seed=3)
        covered = pool["parent1"].isin(held).mean()
        self.assertGreaterEqual(covered, 0.15)
        self.assertLess(covered, 0.15 + 1 / 40 + 1e-9)
        self.assertEqual(held, compute_inner_holdout_parent1s(pool, 0.15, seed=3))
        self.assertNotEqual(held, compute_inner_holdout_parent1s(pool, 0.15, seed=4))


@unittest.skipIf(not HAS_DATASET_RUNTIME, "torch/transformers are required for model tests")
class MarkerMaskTests(unittest.TestCase):
    def test_masking_applies_only_in_training(self):
        import torch
        from models.config import Config
        from models.model import FullTransformer

        torch.manual_seed(0)
        config = Config(block_size=6, n_env_fts=5, n_embd=16, n_gxe_layer=1, n_head=4,
                        dropout=0.0, marker_mask_prob=0.5)
        model = FullTransformer(config, mlp_type="dense")
        x = {
            "g_data": torch.randint(0, 3, (4, 6)),
            "e_data": torch.ones(4, 5),
            "parent_ids": torch.zeros(4, 2, dtype=torch.long),
            "g_additive": torch.zeros(4, 6),
            "g_dominance": torch.ones(4, 6),
        }
        model.eval()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x), model(x)))
        model.train()
        with torch.no_grad():
            self.assertFalse(torch.allclose(model(x), model(x)))
        with self.assertRaises(ValueError):
            FullTransformer(Config(block_size=6, n_env_fts=5, n_embd=16, n_head=4, marker_mask_prob=1.0))


if __name__ == "__main__":
    unittest.main()
