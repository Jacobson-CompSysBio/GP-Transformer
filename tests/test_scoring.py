"""Shared scorer (utils/scoring.py) and reference baselines."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.scoring import (  # noqa: E402
    ModelRuns,
    align_predictions,
    build_truth,
    macro_mean,
    paired_difference,
    per_env_table,
    safe_pcc,
    summarize_model,
)


def _frame(pred_by_env: dict[str, list[float]], actual_by_env: dict[str, list[float]]) -> pd.DataFrame:
    rows = []
    for env, actual in actual_by_env.items():
        for i, (a, p) in enumerate(zip(actual, pred_by_env[env])):
            rows.append({"Env": env, "Hybrid": f"H{i}/T", "Actual": a, "Pred": p})
    return pd.DataFrame(rows)


ACTUAL = {"E1_2024": [1.0, 2.0, 3.0, 4.0], "E2_2024": [4.0, 3.0, 5.0, 1.0], "E3_2024": [2.0, 2.5, 1.0, 3.0]}


class ScoringTests(unittest.TestCase):
    def test_constant_predictions_are_undefined_and_policy_decides_their_weight(self):
        self.assertTrue(np.isnan(safe_pcc(np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0]))))
        pred = {"E1_2024": [1, 2, 3, 4], "E2_2024": [2, 2, 2, 2], "E3_2024": [2, 2.5, 1, 3]}
        table = per_env_table(_frame(pred, ACTUAL))
        self.assertEqual(int(table["pcc"].isna().sum()), 1)
        self.assertAlmostEqual(macro_mean(table["pcc"].to_numpy(), "zero"), 2.0 / 3.0)
        self.assertAlmostEqual(macro_mean(table["pcc"].to_numpy(), "drop"), 1.0)

    def test_rank_only_models_report_no_mse(self):
        model = ModelRuns("blend", [_frame(ACTUAL, ACTUAL)], ["x"], rank_only=True)
        summary, _ = summarize_model(model, n_boot=200)
        self.assertTrue(np.isnan(summary["env_mse"]))
        self.assertAlmostEqual(summary["env_pcc"], 1.0)

    def test_paired_difference_of_a_model_with_itself_is_zero(self):
        frame = _frame({e: list(reversed(a)) for e, a in ACTUAL.items()}, ACTUAL)
        model = ModelRuns("m", [frame], ["x"])
        result = paired_difference(model, model, n_boot=500)
        self.assertAlmostEqual(result["diff"], 0.0)
        self.assertAlmostEqual(result["diff_lo"], 0.0)
        self.assertAlmostEqual(result["diff_hi"], 0.0)

    def test_alignment_rejects_wrong_envs_missing_rows_and_wrong_yields(self):
        truth = _frame(ACTUAL, ACTUAL).drop(columns="Pred")
        truth["row_index"] = np.arange(len(truth))
        preds = truth[["row_index", "Env"]].assign(Pred=1.0)
        self.assertEqual(len(align_predictions(truth, preds)), len(truth))
        preds.loc[0, "Env"] = "E9_2024"
        with self.assertRaises(ValueError):
            align_predictions(truth, preds)
        with self.assertRaises(ValueError):
            align_predictions(truth, truth[["Env", "Hybrid"]].iloc[1:].assign(Pred=1.0))
        wrong = truth[["Env", "Hybrid", "Actual"]].assign(Pred=1.0)
        wrong["Actual"] = wrong["Actual"] + 1.0
        with self.assertRaises(ValueError):
            align_predictions(truth, wrong)

    def test_build_truth_marks_new_hybrids(self):
        from tests.test_gxe_plan import _write_synthetic_gxe_data

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            truth = build_truth(root / "X_test.csv", root / "y_test.csv", train_x_path=root / "X_train.csv")
            self.assertEqual(dict(zip(truth["Hybrid"], truth["novel_hybrid"])),
                             {"LH287/PHP02": True, "P001/PHP02": False})


class ReferenceBaselineTests(unittest.TestCase):
    def test_baselines_on_a_small_panel(self):
        from scripts.reference_baselines import genotype_matrix, predict_baselines

        rng = np.random.default_rng(0)
        hybrids = [f"P{i}/{t}" for i in range(6) for t in ("TA", "TB")]
        genotypes = {h: rng.integers(0, 3, size=20) / 2.0 for h in hybrids}
        rows = []
        for env in ("S1_2022", "S2_2022", "S1_2023"):
            for h in hybrids:
                tester_bonus = 1.0 if h.endswith("TA") else 0.0
                rows.append({"Env": env, "Hybrid": h, "tester": h.split("/")[1],
                             "het": float((genotypes[h] == 0.5).mean()), "y": 5.0 + tester_bonus + rng.normal(0, 0.1)})
        train = pd.DataFrame(rows)
        held = train[train["Env"] == "S1_2023"].copy()
        train = train[train["Env"] != "S1_2023"]
        names, G = genotype_matrix(genotypes)
        preds = predict_baselines(train, held, G, names)

        self.assertTrue(np.allclose(preds["grand_mean"], train["y"].mean()))
        self.assertTrue(np.allclose(preds["site_mean"], train.loc[train["Env"] == "S1_2022", "y"].mean()))
        self.assertTrue(np.allclose(preds["oracle_env_mean"], held["y"].mean()))
        self.assertGreater(safe_pcc(held["y"].to_numpy(), preds["tester_mean"]), 0.9)
        self.assertAlmostEqual(float(np.mean(preds["ridge_het"])), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
