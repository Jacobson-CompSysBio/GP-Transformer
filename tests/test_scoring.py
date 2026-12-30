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
from utils.diagnostics import (fixed_panel, diagnostic_metrics, collect_panel_predictions,
                               interaction_design, interaction_contrasts, summarize_interactions,
                               interaction_collection_panel)


def _frame(pred_by_env: dict[str, list[float]], actual_by_env: dict[str, list[float]]) -> pd.DataFrame:
    rows = []
    for env, actual in actual_by_env.items():
        for i, (a, p) in enumerate(zip(actual, pred_by_env[env])):
            rows.append({"Env": env, "Hybrid": f"H{i}/T", "Actual": a, "Pred": p})
    return pd.DataFrame(rows)


ACTUAL = {"E1_2024": [1.0, 2.0, 3.0, 4.0], "E2_2024": [4.0, 3.0, 5.0, 1.0], "E3_2024": [2.0, 2.5, 1.0, 3.0]}


class ScoringTests(unittest.TestCase):
    def test_seed_bootstrap_blends_reconstruct_full_environment_normalization_on_subsets(self):
        from scripts.average_checkpoints import ensemble_comparison, zscore_average, on_rows

        truth = _frame(ACTUAL, ACTUAL).drop(columns='Pred')
        truth['novel_hybrid'] = truth.Hybrid.isin(['H0/T', 'H2/T'])
        second = truth.assign(Hybrid=truth.Hybrid.str.replace('/T', '/U'), Actual=truth.Actual + 3)
        truth = pd.concat([truth, second], ignore_index=True)
        recipes = {}
        for recipe, factor in [('candidate', .17), ('control', -.13), ('wide', .31)]:
            recipes[recipe] = {}
            for seed in [1, 2, 3]:
                f = truth[['Env', 'Hybrid']].copy()
                f['Pred'] = truth.Actual + factor * seed * np.sin(np.arange(len(f)) + seed)
                recipes[recipe][seed] = f
        scores, paired, _, error = ensemble_comparison(
            truth, recipes, 'candidate', 'control', [1, 2], ['control', 'wide'], n_boot=128)
        self.assertLess(error, 1e-10)

        def mean_recipe(name):
            return pd.concat(recipes[name].values()).groupby(['Env', 'Hybrid'], as_index=False).Pred.mean()

        incumbent = zscore_average([mean_recipe('control'), mean_recipe('wide')])
        candidate = zscore_average([mean_recipe('candidate')])
        incumbent_z = zscore_average([incumbent])
        blend = incumbent_z.copy()
        blend['Pred'] = .75 * incumbent_z.Pred + .25 * candidate.Pred
        for subset, mask in [('all', np.ones(len(truth), dtype=bool)),
                             ('new', truth.novel_hybrid), ('known', ~truth.novel_hybrid)]:
            expected = macro_mean(per_env_table(on_rows(truth, blend).loc[mask], rank_only=True).pcc.to_numpy())
            actual = scores.loc[scores.model.eq('blend_w0.25') & scores.subset.eq(subset), 'env_pcc'].iloc[0]
            self.assertAlmostEqual(actual, expected, places=10)
        diagnostics, _ = diagnostic_metrics(on_rows(truth, blend), truth[~truth.novel_hybrid], rank_only=True)
        expected = diagnostics.set_index('subset').loc['new_hybrid', 'family_centered_env_pcc']
        actual = scores.loc[scores.model.eq('blend_w0.25') & scores.subset.eq('new_within_tester'), 'env_pcc'].iloc[0]
        self.assertAlmostEqual(actual, expected, places=10)
        zero = paired[paired.model.eq('blend_w0')]
        self.assertTrue(np.allclose(zero[['difference', 'lo', 'hi', 'bootstrap_sd']], 0., atol=1e-12))

    def test_seed_bootstrap_rejects_incomplete_prediction_coverage(self):
        from scripts.average_checkpoints import ensemble_comparison

        truth = _frame(ACTUAL, ACTUAL)
        truth['novel_hybrid'] = truth.Hybrid.eq('H0/T')
        full = truth[['Env', 'Hybrid', 'Pred']]
        recipes = {'candidate': {1: full.iloc[1:]}, 'control': {1: full}, 'wide': {1: full}}
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            ensemble_comparison(truth, recipes, 'candidate', 'control', [1], ['control', 'wide'], n_boot=16)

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


class InteractionTests(unittest.TestCase):
    @staticmethod
    def grid(interaction=True):
        return pd.DataFrame([
            {"Env": f"E{j}", "Hybrid": f"G{i}/T", "Actual": g + e + (g * e if interaction else 0),
             "Pred": g + e + (g * e if interaction else 0)}
            for j, e in enumerate([-2.0, -.5, 1.0, 2.0]) for i, g in enumerate([-2.0, -1, 1, 2])
        ])

    def test_design_uses_only_complete_observed_pairs_and_ignores_labels_order_and_replicates(self):
        frame = self.grid().iloc[:-1]
        design = interaction_design(frame, max_env_pairs=4, hybrids_per_pair=3, seed=11)
        shuffled = pd.concat([frame, frame]).sample(frac=1, random_state=4).assign(Actual=-1000, Pred=9)
        again = interaction_design(shuffled, max_env_pairs=4, hybrids_per_pair=3, seed=11)
        pd.testing.assert_frame_equal(design, again)
        values = interaction_contrasts(frame, design)
        self.assertEqual(len(values), len(design))
        missing = frame[~((frame.Env == design.iloc[0].EnvA) & (frame.Hybrid == design.iloc[0].HybridA))]
        with self.assertRaises(ValueError):
            interaction_contrasts(missing, design)

    def test_additive_effects_cancel_and_planted_interaction_and_crossovers_are_recovered(self):
        frame = self.grid()
        design = interaction_design(frame)
        exact = interaction_contrasts(frame, design)
        result = summarize_interactions(pd.concat([exact.assign(Seed=i) for i in [1, 2, 3]]), n_boot=100)
        self.assertAlmostEqual(result['contrast_pcc'], 1)
        self.assertAlmostEqual(result['contrast_rmse'], 0)
        self.assertAlmostEqual(result['crossover_balanced_accuracy'], 1)
        self.assertLess(result['contrast_pcc_bootstrap_sd'], 1e-12)
        additive = self.grid(interaction=False)
        zero = interaction_contrasts(additive, design)
        self.assertTrue((zero.ActualContrast == 0).all())
        self.assertTrue((zero.PredContrast == 0).all())
        repeated = pd.concat([frame.assign(Actual=frame.Actual + .5), frame.assign(Actual=frame.Actual - .5)])
        averaged = interaction_contrasts(repeated, design)
        np.testing.assert_allclose(averaged.ActualContrast, exact.ActualContrast)

    def test_environment_scaling_is_not_mistaken_for_rank_crossovers(self):
        frame = self.grid(interaction=False)
        genotype = frame.Hybrid.str.extract(r'G(\d+)')[0].astype(float) + 1
        scale = frame.Env.str[1:].astype(float) + 1
        frame['Pred'] = genotype * scale + scale * 10
        values = interaction_contrasts(frame, interaction_design(frame))
        result = summarize_interactions(values, n_boot=20, rank_only=True)
        self.assertGreater(result['pred_contrast_rms'], 0)
        self.assertEqual(result['pred_crossover_fraction'], 0)
        self.assertTrue(np.isnan(result['contrast_rmse']))
        self.assertTrue(np.isnan(result['contrast_skill']))

    def test_seed_alignment_and_insufficient_overlap_are_explicit(self):
        frame = self.grid()
        values = interaction_contrasts(frame, interaction_design(frame))
        wrong = values.assign(Seed=2).copy()
        wrong.loc[0, 'ActualContrast'] += 1
        with self.assertRaises(ValueError):
            summarize_interactions(pd.concat([values.assign(Seed=1), wrong]), n_boot=10)
        sparse = frame.drop_duplicates('Hybrid')
        design = interaction_design(sparse)
        self.assertTrue(design.empty)
        result = summarize_interactions(interaction_contrasts(sparse, design))
        self.assertEqual(result['status'], 'no_observed_rectangles')
        self.assertNotIn('contrast_pcc', result)

    def test_contrast_score_is_invariant_to_arbitrary_identifier_orientations(self):
        frame = self.grid()
        frame['Pred'] += .3 * np.sin(frame.Actual)
        original = summarize_interactions(interaction_contrasts(frame, interaction_design(frame)), n_boot=0)
        renamed = frame.replace({'Env': {'E0': 'Z', 'E1': 'B', 'E2': 'A', 'E3': 'Q'},
                                  'Hybrid': {'G0/T': 'Z/T', 'G1/T': 'A/T', 'G2/T': 'Q/T', 'G3/T': 'B/T'}})
        again = summarize_interactions(interaction_contrasts(renamed, interaction_design(renamed)), n_boot=0)
        self.assertAlmostEqual(original['contrast_pcc'], again['contrast_pcc'], places=12)
        self.assertAlmostEqual(original['contrast_rmse'], again['contrast_rmse'], places=12)

    def test_joint_collection_preserves_base_panel_and_collects_all_required_replicates(self):
        frame = pd.concat([self.grid(), self.grid()], ignore_index=True)
        frame['row_index'] = np.arange(len(frame))
        base = fixed_panel(frame, hybrids_per_env=1)
        design = interaction_design(frame)
        original = base.copy(deep=True)
        collection = interaction_collection_panel(frame, base, design)
        pd.testing.assert_frame_equal(base, original)
        self.assertEqual(len(collection), len(frame))
        self.assertFalse(collection.row_index.duplicated().any())
        self.assertTrue(set(base.dataset_index) <= set(collection.dataset_index))
        small = interaction_contrasts(frame, design.iloc[:1])
        result = summarize_interactions(small, n_boot=100)
        self.assertEqual(result['status'], 'insufficient_coverage')
        self.assertTrue(np.isnan(result['contrast_pcc']))
        self.assertEqual(result['contrast_pcc_bootstrap_draws'], 0)
        self.assertTrue(np.isnan(result['contrast_pcc_bootstrap_sd']))


class ControlledLearningTests(unittest.TestCase):
    def test_gap_objective_control_records_rank_only_scores_and_effect_curves(self):
        import json
        from utils.diagnostic_controls import run_controlled_learning

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            run_controlled_learning(out, steps=1, seeds=[1], objectives=["envpairsoft"],
                                    ranking_temperature=.7)
            protocol = json.loads((out / 'protocol.json').read_text())
            self.assertEqual(protocol['loss_options']['ranking_temperature'], .7)
            scores = pd.read_csv(out / 'scores.csv')
            self.assertTrue(scores['rank_only'].all())
            self.assertTrue(scores.env_mse.isna().all())
            self.assertTrue(pd.read_csv(out / 'interaction_scores.csv').contrast_rmse.isna().all())
            self.assertEqual(set(pd.read_csv(out / 'per_environment.csv').role),
                             {'train', 'held_out_pairs', 'new_genotype', 'new_environment', 'new_both'})
            curves = pd.read_csv(out / 'effect_curves.csv')
            self.assertEqual(set(curves.genotypes), {'known_genotypes', 'new_genotypes'})
            self.assertTrue(np.isfinite(curves[['environment', 'pred_slope']]).all().all())
            self.assertEqual(len(pd.read_csv(out / 'crossover_locations.csv')), 2)

    def test_control_roles_are_disjoint_and_shuffling_never_crosses_roles(self):
        from utils.diagnostic_controls import controlled_data

        rows, genotype, environment, targets = controlled_data()
        again = controlled_data()
        pd.testing.assert_frame_equal(rows, again[0])
        train = rows[rows.role == 'train']
        both = rows[rows.role == 'new_both']
        self.assertFalse(set(train.Hybrid) & set(both.Hybrid))
        self.assertFalse(set(train.Env) & set(both.Env))
        self.assertEqual(len(np.unique(genotype, axis=0)), 36)
        np.testing.assert_allclose(targets['additive'], .7 * (genotype[:, 0] - 1) + .3 * environment[:, 0])
        for role in rows.role.unique():
            mask = rows.role.to_numpy() == role
            np.testing.assert_array_equal(np.sort(targets['interaction'][mask]), np.sort(targets['shuffled'][mask]))

    def test_small_actual_model_run_writes_protocol_predictions_and_separate_failures(self):
        import json
        from utils.diagnostic_controls import run_controlled_learning

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            results = run_controlled_learning(out, steps=1, seeds=[1], objectives=['mse'])
            self.assertEqual(set(results.case), {'additive', 'interaction', 'shuffled'})
            protocol = json.loads((out / 'protocol.json').read_text())
            self.assertTrue(protocol['verification_only'])
            self.assertEqual(protocol['steps'], 1)
            self.assertEqual(protocol['criteria_fixed_before_training']['positive_mse_skill_new_both'], .9)
            learning = pd.read_csv(out / 'learning_curves.csv')
            for case in results.case:
                frame = pd.read_csv(out / f'{case}_mse_s1_predictions.csv.gz')
                self.assertEqual(len(frame), 432)
                self.assertTrue(np.isfinite(frame[['Actual', 'Pred']].to_numpy()).all())
                self.assertTrue((out / f'{case}_mse_s1.pt').exists())
                training = frame[frame.role == 'train']
                reported = learning[(learning.case == case) & (learning.role == 'train') & (learning.step == 1)]
                self.assertAlmostEqual(reported.train_objective.iloc[0],
                                       np.mean((training.Pred - training.Actual) ** 2), places=5)
            with self.assertRaises(FileExistsError):
                run_controlled_learning(out, steps=1, seeds=[1], objectives=['mse'])


if __name__ == "__main__":
    unittest.main()
