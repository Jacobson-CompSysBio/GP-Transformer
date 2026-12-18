"""Year-ahead folds: the fold builder, the fold loader, and the dataset's fold split."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.build_forward_folds import main as build_forward_folds  # noqa: E402
from tests.test_gxe_plan import _write_synthetic_gxe_data  # noqa: E402
from utils.backtest import load_backtest_fold_masks, order_outer_predictions  # noqa: E402


def _write_fold(root: Path) -> Path:
    """Synthetic panel (one env per year, 2019-2023) with a year-ahead fold on 2022."""
    _write_synthetic_gxe_data(root)
    build_forward_folds(["--data-dir", str(root), "--years", "2022", "--output-dir", str(root / "folds")])
    return root / "folds" / "assignments.csv.gz"


class FoldLoaderTests(unittest.TestCase):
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

    def test_outer_predictions_restore_order_and_cover_every_row_once(self):
        meta = pd.DataFrame({"row_index": [5, 2, 9], "id": list("abc"), "Env": ["E"] * 3, "Hybrid": list("xyz")})
        gathered = pd.DataFrame({"row_index": [9, 5, 2], "Pred": [3.0, 1.0, 2.0], "RankPred": [3.0, 1.0, 2.0]})
        ordered = order_outer_predictions(gathered, meta, np.array([10.0, 20.0, 30.0]))
        self.assertEqual(ordered["row_index"].tolist(), [5, 2, 9])
        self.assertEqual(ordered["Pred"].tolist(), [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            order_outer_predictions(gathered.iloc[:2], meta, np.array([10.0, 20.0, 30.0]))


class FoldDatasetTests(unittest.TestCase):
    def test_year_ahead_fold_trains_on_earlier_years_and_holds_out_the_year(self):
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assignments_path = _write_fold(root)
            common = dict(data_path=f"{root}/", scale_targets=False, val_scheme="backtest",
                          backtest_assignments_path=str(assignments_path), backtest_fold_id="fwd_2022",
                          leo_val_fraction=0.40, leo_seed=11)
            held_out = GxE_Dataset(split="train", **common)
            full = GxE_Dataset(split="train", leo_train_on_val_envs=True, **common)
            monitor = GxE_Dataset(split="val", scaler=full.scaler, leo_val_envs=full.leo_val_envs,
                                  parent_vocab=full.parent_vocab, **common)
            outer = GxE_Dataset(split="outer_val", scaler=full.scaler, parent_vocab=full.parent_vocab, **common)

            assignments = pd.read_csv(assignments_path)
            train_role = set(assignments.loc[assignments["role"] == "train", "row_index"])
            # full data trains on every earlier-year row, the inner LEO environments included
            self.assertEqual(set(full.meta["row_index"]), train_role)
            self.assertEqual(set(held_out.meta["row_index"]) | set(monitor.meta["row_index"]), train_role)
            self.assertFalse(set(held_out.meta["row_index"]) & set(monitor.meta["row_index"]))
            self.assertEqual(set(full.meta["Year"]), {2019, 2020, 2021})
            self.assertEqual(set(outer.meta["Year"]), {2022})
            self.assertEqual(list(full.g_data.columns), ["m0", "m1", "m2"])
            _, y = outer[0]
            self.assertEqual(int(y["row_index"]), int(outer.meta["row_index"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
