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
from utils.diagnostics import fixed_panel, diagnostic_metrics, collect_panel_predictions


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


class DiagnosticTests(unittest.TestCase):
    def test_fixed_panel_is_label_free_order_independent_and_keeps_all_replicates(self):
        rows = pd.DataFrame([
            {"Env": env, "Hybrid": f"H{h}/T", "row_index": i * 100 + h * 2 + rep, "Actual": h}
            for i, env in enumerate(["E1", "E2"]) for h in range(8) for rep in range(2)
        ])
        selected = fixed_panel(rows, hybrids_per_env=3, seed=7)
        shuffled = rows.sample(frac=1, random_state=3).assign(Actual=-1000)
        again = fixed_panel(shuffled, hybrids_per_env=3, seed=7)
        self.assertEqual(set(selected.row_index), set(again.row_index))
        self.assertEqual(len(selected), 12)
        self.assertTrue((selected.groupby(["Env", "Hybrid"]).size() == 2).all())
        np.testing.assert_array_equal(rows.iloc[selected.dataset_index].row_index, selected.row_index)
        with self.assertRaises(ValueError):
            fixed_panel(pd.concat([rows, rows.iloc[:1]]))

    def test_family_components_expose_good_family_means_and_reversed_line_ranking(self):
        frame = pd.DataFrame([
            {"Env": env, "Hybrid": f"H{i}/{tester}", "Actual": mean + residual,
             "Pred": mean - residual}
            for env in ["E1", "E2"] for tester, mean in [("TA", -10), ("TB", 10)]
            for i, residual in enumerate([-2, -1, 1, 2])
        ])
        scores, envs = diagnostic_metrics(frame, frame, n_boot=100)
        all_rows = scores.set_index("subset").loc["all"]
        self.assertGreater(all_rows.env_pcc, 0.9)
        self.assertAlmostEqual(all_rows.family_centered_env_pcc, -1.0)
        self.assertAlmostEqual(all_rows.training_pair_overlap_fraction, 1.0)
        np.testing.assert_allclose(envs.pcc,
                                   envs.within_tester_pcc_component + envs.between_tester_pcc_component)
        transformed = frame.assign(Pred=frame.Pred * 3 + 17)
        again, _ = diagnostic_metrics(transformed, frame, rank_only=True, n_boot=100)
        self.assertAlmostEqual(again.iloc[0].env_pcc, all_rows.env_pcc)
        self.assertTrue(np.isnan(again.iloc[0].env_mse))

    def test_diagnostic_novelty_uses_actual_training_parents_and_constant_envs_count_as_zero(self):
        train = pd.DataFrame({"Env": ["OLD"], "Hybrid": ["H0/TA"]})
        frame = pd.DataFrame({"Env": ["NEW"] * 4,
                              "Hybrid": ["H0/TA", "H0/TB", "H1/TA", "H2/TB"],
                              "Actual": [1, 2, 3, 4], "Pred": [7, 7, 7, 7]})
        scores, _ = diagnostic_metrics(frame, train)
        scores = scores.set_index("subset")
        self.assertEqual(scores.loc["new_hybrid", "n_hybrid_env_pairs"], 3)
        self.assertEqual(scores.loc["new_parent1", "n_hybrid_env_pairs"], 2)
        self.assertEqual(scores.loc["new_tester", "n_hybrid_env_pairs"], 2)
        self.assertEqual(scores.loc["all", "training_pair_overlap_fraction"], 0)
        self.assertEqual(scores.loc["all", "env_pcc"], 0)
        self.assertEqual(scores.loc["all", "n_envs_with_defined_family_centered_pcc"], 0)

    def test_collection_preserves_training_rng_gradients_modes_and_the_next_update(self):
        import copy
        import torch

        class TinyDataset(torch.utils.data.Dataset):
            scale_targets = False
            meta = pd.DataFrame({"Env": ["E"] * 4, "Hybrid": [f"H{i}/T" for i in range(4)],
                                 "row_index": [3, 7, 19, 23]})
            y_data = pd.DataFrame({"Yield_Mg_ha": [1.0, 2.0, 3.0, 4.0]})

            def __len__(self):
                return 4

            def __getitem__(self, i):
                return {"g_data": torch.tensor([float(i + 1)])}, {}

        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = torch.nn.Linear(1, 1)
                self.dropout = torch.nn.Dropout(0.5)

            def forward(self, x):
                # Also exercise models that use randomness during evaluation.
                unused = torch.rand(())
                output = self.layer(self.dropout(x["g_data"])) + unused * 0
                return {"total": output + 10, "rank": output}

        torch.manual_seed(9)
        model = TinyModel()
        model.layer.weight.grad = torch.ones_like(model.layer.weight)
        reference = copy.deepcopy(model)
        reference.layer.weight.grad = model.layer.weight.grad.clone()
        saved_rng = torch.get_rng_state().clone()
        panel = fixed_panel(TinyDataset.meta)
        frame = collect_panel_predictions(model, TinyDataset(), panel, batch_size=3, device=torch.device("cpu"))
        self.assertTrue(torch.equal(torch.get_rng_state(), saved_rng))
        self.assertTrue(model.training)
        self.assertTrue(model.dropout.training)
        self.assertTrue(torch.equal(model.layer.weight.grad, reference.layer.weight.grad))
        np.testing.assert_allclose(frame.Pred - frame.RankPred, 10)
        self.assertEqual(frame.row_index.tolist(), panel.row_index.tolist())
        np.testing.assert_array_equal(frame.Actual, [1, 2, 3, 4])
        batch = {"g_data": torch.arange(1, 5, dtype=torch.float32).reshape(-1, 1)}
        outputs = []
        for net in [model, reference]:
            torch.set_rng_state(saved_rng)
            opt = torch.optim.SGD(net.parameters(), lr=0.01)
            net(batch)["total"].square().mean().backward()
            opt.step()
            outputs.append(net.layer.weight.detach().clone())
        self.assertTrue(torch.equal(*outputs))


if __name__ == "__main__":
    unittest.main()
