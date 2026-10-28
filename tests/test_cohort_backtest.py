import importlib.util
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


if __name__ == "__main__":
    unittest.main()
