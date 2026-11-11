"""Shared scorer, reference baselines and data-use records (paper evaluation)."""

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

    def test_interval_brackets_point_and_seeds_average_by_env(self):
        rng = np.random.default_rng(3)
        actual = {f"E{i}_2024": rng.normal(size=30).tolist() for i in range(12)}
        seeds = []
        for _ in range(3):
            pred = {env: (np.array(a) + rng.normal(scale=1.0, size=30)).tolist() for env, a in actual.items()}
            seeds.append(_frame(pred, actual))
        summary, long = summarize_model(ModelRuns("m", seeds, ["a", "b", "c"]), n_boot=2000)
        self.assertLess(summary["env_pcc_lo"], summary["env_pcc"])
        self.assertGreater(summary["env_pcc_hi"], summary["env_pcc"])
        expected = long.groupby("Env")["pcc"].mean().mean()
        self.assertAlmostEqual(summary["env_pcc"], expected)
        self.assertEqual(summary["n_seeds"], 3)
        self.assertFalse(np.isnan(summary["env_pcc_seed_sd"]))

    def test_paired_difference_of_a_model_with_itself_is_zero(self):
        frame = _frame({e: list(reversed(a)) for e, a in ACTUAL.items()}, ACTUAL)
        model = ModelRuns("m", [frame], ["x"])
        result = paired_difference(model, model, n_boot=500)
        self.assertAlmostEqual(result["diff"], 0.0)
        self.assertAlmostEqual(result["diff_lo"], 0.0)
        self.assertAlmostEqual(result["diff_hi"], 0.0)

    def test_subset_restricts_rows(self):
        frame = _frame(ACTUAL, ACTUAL)
        mask = frame["Env"] != "E3_2024"
        summary, _ = summarize_model(ModelRuns("m", [frame], ["x"]), subset=mask, n_boot=100)
        self.assertEqual(summary["n_envs"], 2)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.truth = _frame(ACTUAL, ACTUAL).drop(columns="Pred")
        self.truth["row_index"] = np.arange(len(self.truth))

    def test_submission_format_joins_on_env_and_hybrid(self):
        submission = self.truth[["Env", "Hybrid"]].assign(Yield_Mg_ha=np.arange(len(self.truth), dtype=float))
        aligned = align_predictions(self.truth, submission.sample(frac=1.0, random_state=1))
        np.testing.assert_allclose(aligned["Pred"], np.arange(len(self.truth)))
        np.testing.assert_allclose(aligned["Actual"], self.truth["Actual"])

    def test_row_index_join_checks_env(self):
        preds = self.truth[["row_index", "Env"]].assign(Pred=1.0)
        aligned = align_predictions(self.truth, preds)
        self.assertEqual(len(aligned), len(self.truth))
        preds.loc[0, "Env"] = "E9_2024"
        with self.assertRaises(ValueError):
            align_predictions(self.truth, preds)

    def test_missing_rows_and_wrong_yields_are_rejected(self):
        partial = self.truth[["Env", "Hybrid"]].iloc[1:].assign(Pred=1.0)
        with self.assertRaises(ValueError):
            align_predictions(self.truth, partial)
        wrong = self.truth[["Env", "Hybrid", "Actual"]].assign(Pred=1.0)
        wrong["Actual"] = wrong["Actual"] + 1.0
        with self.assertRaises(ValueError):
            align_predictions(self.truth, wrong)

    def test_named_prediction_column(self):
        preds = self.truth[["Env", "Hybrid"]].assign(y_true=self.truth["Actual"], pred_gblup=2.0, pred_irf=3.0)
        aligned = align_predictions(self.truth, preds, pred_column="pred_irf")
        self.assertTrue((aligned["Pred"] == 3.0).all())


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
        tester_gap = preds["tester_mean"][held["tester"].to_numpy() == "TA"].mean() - \
            preds["tester_mean"][held["tester"].to_numpy() == "TB"].mean()
        self.assertAlmostEqual(tester_gap, 1.0, delta=0.1)
        self.assertGreater(safe_pcc(held["y"].to_numpy(), preds["tester_mean"]), 0.9)
        self.assertAlmostEqual(float(np.mean(preds["ridge_het"])), 0.0, places=6)


class EnvInputModeTests(unittest.TestCase):
    def _panel(self):
        rng = np.random.default_rng(5)
        envs = np.repeat([f"E{i}_2020" for i in range(7)], 4)
        per_env = {e: rng.normal(size=6) for e in np.unique(envs)}
        return np.stack([per_env[e] for e in envs]).astype(np.float32), envs

    def test_zero_gives_training_mean_everywhere(self):
        from utils.dataset import apply_env_input_mode

        e, envs = self._panel()
        out, info = apply_env_input_mode(e, envs, "zero")
        self.assertEqual(info["mode"], "zero")
        self.assertTrue((out == 0).all())
        self.assertEqual(out.shape, e.shape)

    def test_shuffle_is_a_seeded_derangement_of_whole_environments(self):
        from utils.dataset import apply_env_input_mode

        e, envs = self._panel()
        out, info = apply_env_input_mode(e, envs, "shuffle", seed=3)
        again, _ = apply_env_input_mode(e, envs, "shuffle", seed=3)
        np.testing.assert_array_equal(out, again)  # same on every rank
        mapping = info["receives_covariates_of"]
        self.assertEqual(sorted(mapping.values()), sorted(mapping))  # a permutation
        self.assertTrue(all(src != dst for src, dst in mapping.items()))  # nobody keeps its own
        for env in np.unique(envs):
            rows = out[envs == env]
            self.assertTrue((rows == rows[0]).all())  # one vector per env
            donor_rows = e[envs == mapping[env]]
            np.testing.assert_allclose(rows[0], donor_rows[0], rtol=1e-6)
        self.assertAlmostEqual(info["max_within_env_deviation"], 0.0, places=6)
        other, _ = apply_env_input_mode(e, envs, "shuffle", seed=4)
        self.assertFalse(np.array_equal(out, other))

    def test_unknown_mode_is_rejected(self):
        from utils.dataset import normalize_env_input_mode

        self.assertEqual(normalize_env_input_mode(None), "real")
        with self.assertRaises(ValueError):
            normalize_env_input_mode("off")

    def test_dataset_applies_mode_after_a_scaler_fit_on_real_features(self):
        from tests.test_gxe_plan import _write_synthetic_gxe_data
        from utils.dataset import GxE_Dataset

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            kwargs = dict(split="train", data_path=f"{root}/", scale_targets=False, val_scheme="leo",
                          leo_val_fraction=0.40, leo_seed=11)
            real = GxE_Dataset(**kwargs)
            zero = GxE_Dataset(**kwargs, env_input_mode="zero")
            shuf = GxE_Dataset(**kwargs, env_input_mode="shuffle", env_input_seed=2)
            np.testing.assert_allclose(zero.scaler.mean_, real.scaler.mean_)
            self.assertTrue((zero.e_data.to_numpy() == 0).all())
            self.assertFalse(np.allclose(shuf.e_data.to_numpy(), real.e_data.to_numpy()))
            np.testing.assert_array_equal(shuf.g_data.to_numpy(), real.g_data.to_numpy())
            np.testing.assert_array_equal(shuf.total_series.to_numpy(), real.total_series.to_numpy())
            self.assertEqual(shuf.env_input_info["mode"], "shuffle")
            test = GxE_Dataset(split="test", data_path=f"{root}/", scaler=real.scaler, scale_targets=False,
                               parent_vocab=real.parent_vocab, env_input_mode="zero")
            self.assertTrue((test.e_data.to_numpy() == 0).all())

    def test_run_names_mark_env_ablations(self):
        import argparse
        import os
        from unittest import mock
        from utils.utils import make_run_name

        args = argparse.Namespace(g_enc=True, e_enc=True, ld_enc=True, wg=True, residual=False, full_transformer=True,
                                  gxe_enc="tf", env_stratified=True, val_scheme="leo", calibration_mode="env_affine",
                                  loss="envpcc", loss_weights="1.0", gbs=8192, lr=1e-4, weight_decay=1e-5,
                                  num_epochs=3000, early_stop=200, g_layers=1, ld_layers=1, mlp_layers=1,
                                  gxe_layers=1, heads=4, emb_size=256, dropout=0.15, batch_size=256,
                                  scale_targets=False)
        with mock.patch.dict(os.environ, {"ENV_INPUT_MODE": "real"}):
            real = make_run_name(args)
        with mock.patch.dict(os.environ, {"ENV_INPUT_MODE": "shuffle"}):
            shuffled = make_run_name(args)
        self.assertNotIn("envshuffle", real)
        self.assertIn("+envshuffle", shuffled)
        self.assertEqual(shuffled.replace("+envshuffle", ""), real)


class ProvenanceTests(unittest.TestCase):
    def test_training_record_then_evaluations_append(self):
        from utils.provenance import append_evaluation_record, write_training_record

        with tempfile.TemporaryDirectory() as tmp:
            write_training_record(tmp, {"run_name": "r", "test_labels_read_during_training": False})
            append_evaluation_record(tmp, {"kind": "test_2024", "test_labels_read": True})
            append_evaluation_record(tmp, {"kind": "test_2024", "test_labels_read": True})
            record = json.loads((Path(tmp) / "data_use.json").read_text())
            self.assertEqual(record["schema"], "data-use/v1")
            self.assertEqual(record["training"]["run_name"], "r")
            self.assertEqual(len(record["evaluations"]), 2)
            self.assertIn("commit", record["git"])

    def test_record_failures_warn_instead_of_raising(self):
        from utils.provenance import record_or_warn

        def broken(*_args, **_kwargs):
            raise OSError("disk full")

        self.assertIsNone(record_or_warn(broken, "anywhere", {}))

    def test_evaluation_without_training_record_is_marked(self):
        from utils.provenance import append_evaluation_record

        with tempfile.TemporaryDirectory() as tmp:
            append_evaluation_record(tmp, {"kind": "test_2024"})
            record = json.loads((Path(tmp) / "data_use.json").read_text())
            self.assertIsNone(record["training"])
            self.assertIn("note", record)

    def test_split_summaries_record_source_files(self):
        from tests.test_gxe_plan import _write_synthetic_gxe_data
        from utils.dataset import GxE_Dataset
        from utils.provenance import any_split_reads_test_labels, split_summary

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            train = GxE_Dataset(split="train", data_path=f"{root}/", scale_targets=False,
                                val_scheme="leo", leo_val_fraction=0.40, leo_seed=11)
            test = GxE_Dataset(split="test", data_path=f"{root}/", scaler=train.scaler, scale_targets=False,
                               parent_vocab=train.parent_vocab)
            summary = split_summary(train)
            self.assertEqual(summary["n_rows"], len(train))
            self.assertTrue(summary["source_files"]["y"].endswith("y_train.csv"))
            self.assertTrue(all(year < 2024 for year in summary["years"]))
            self.assertFalse(any_split_reads_test_labels(train))
            self.assertTrue(any_split_reads_test_labels(train, test))

    def test_build_truth_marks_new_hybrids(self):
        from tests.test_gxe_plan import _write_synthetic_gxe_data

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_gxe_data(root)
            truth = build_truth(root / "X_test.csv", root / "y_test.csv", train_x_path=root / "X_train.csv")
            self.assertEqual(dict(zip(truth["Hybrid"], truth["novel_hybrid"])),
                             {"LH287/PHP02": True, "P001/PHP02": False})
            self.assertEqual(set(truth["tester"]), {"PHP02"})


if __name__ == "__main__":
    unittest.main()
