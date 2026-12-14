import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.parabra import (
    aggregate_state_predictions,
    author_gaussian_kernel,
    build_response,
    fit_full_rank_megasem,
    fit_variance_ridge_dual,
    fit_variance_ridge_primal,
    kernel_feature_gram,
    mean_impute_markers,
    predict_rows,
)


class ParabraKernelTests(unittest.TestCase):
    def test_mean_imputation_uses_each_marker_mean(self):
        markers = np.array([[0.0, np.nan], [1.0, 0.5], [0.5, 1.0]])
        actual, count = mean_impute_markers(markers)

        self.assertEqual(count, 1)
        self.assertAlmostEqual(float(actual[0, 1]), 0.75)
        self.assertTrue(np.isfinite(actual).all())

    def test_author_kernel_matches_direct_euclidean_formula(self):
        markers = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
        actual, mean_distance = author_gaussian_kernel(markers, phi=1.0)

        distances = np.linalg.norm(markers[:, None, :] - markers[None, :, :], axis=2)
        expected_mean = distances.sum() / (len(markers) * (len(markers) - 1))
        expected = np.exp(-distances / expected_mean)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(mean_distance, float(expected_mean), places=6)

    def test_k2x_feature_gram_equals_kernel_square(self):
        kernel = np.array([[1.0, 0.2], [0.2, 1.0]], dtype=np.float32)
        actual = kernel_feature_gram(kernel)
        np.testing.assert_allclose(actual, kernel @ kernel.T, rtol=0, atol=1e-7)


class ParabraSolverTests(unittest.TestCase):
    def test_dual_and_primal_variance_ridge_predictions_match(self):
        rng = np.random.default_rng(17)
        features = rng.normal(size=(10, 5))
        observed_indices = np.array([0, 1, 3, 4, 6, 8, 9])
        response = rng.normal(size=len(observed_indices))
        gram = features @ features.T

        dual = fit_variance_ridge_dual(
            gram[np.ix_(observed_indices, observed_indices)],
            gram[:, observed_indices],
            response,
        )
        primal = fit_variance_ridge_primal(
            features[observed_indices],
            features,
            response,
        )

        np.testing.assert_allclose(
            dual.predictions + dual.intercept,
            primal.predictions,
            rtol=1e-7,
            atol=1e-7,
        )
        self.assertAlmostEqual(dual.h2, primal.h2, places=7)
        self.assertAlmostEqual(dual.ridge, primal.ridge, places=7)

    def test_spectral_solver_matches_coordinate_fixed_point(self):
        rng = np.random.default_rng(31)
        features = rng.normal(size=(12, 6))
        response = rng.normal(size=12)
        spectral = fit_variance_ridge_primal(
            features,
            features,
            response,
            tolerance=1e-12,
            max_iterations=1000,
        )

        n, marker_count = features.shape
        intercept = float(response.mean())
        y = response - intercept
        tilde = features.T @ y
        centered = features - features.mean(axis=0)
        sums_of_squares = np.square(centered).sum(axis=0)
        trace_xsx = float(sums_of_squares.sum())
        vy = float(y @ y / (n - 1))
        ve = 0.5 * vy
        vb = 0.5 * vy / (trace_xsx / (n - 1))
        ve0 = ve * 20.0
        vb0 = vb * 20.0
        ridge = ve / vb
        coefficients = np.zeros(marker_count)
        residual = y.copy()

        for _ in range(1000):
            old = coefficients.copy()
            for column in range(marker_count):
                value = (
                    residual @ centered[:, column]
                    + sums_of_squares[column] * coefficients[column]
                ) / (sums_of_squares[column] + ridge)
                residual -= centered[:, column] * (value - coefficients[column])
                coefficients[column] = value
            residual -= residual.mean()
            ve = (float(residual @ y) + ve0) / (n + 20.0)
            vb = (float(tilde @ coefficients) + vb0) / (trace_xsx + 20.0)
            ridge = ve / vb
            if np.square(old - coefficients).sum() < 1e-12:
                break

        coordinate_predictions = features @ coefficients + intercept
        np.testing.assert_allclose(
            spectral.predictions,
            coordinate_predictions,
            rtol=1e-5,
            atol=1e-5,
        )
        self.assertAlmostEqual(spectral.h2, 1.0 - ve / vy, places=5)

    def test_full_rank_megasem_accepts_trait_missing_values(self):
        rng = np.random.default_rng(23)
        features = rng.normal(size=(14, 7))
        gram = features @ features.T
        fit_indices = np.arange(11)
        response = np.column_stack(
            [
                features[:11, 0] + rng.normal(scale=0.1, size=11),
                features[:11, 1] + rng.normal(scale=0.1, size=11),
                features[:11, 2] + rng.normal(scale=0.1, size=11),
            ]
        )
        response[[1, 5], 0] = np.nan
        response[[2, 7], 1] = np.nan
        response[[0, 8], 2] = np.nan

        fit = fit_full_rank_megasem(
            response,
            gram,
            fit_indices,
            ["IAH1_2021", "IAH2_2022", "DEH1_2023"],
        )
        states, names = aggregate_state_predictions(
            fit.predictions,
            ["IAH1_2021", "IAH2_2022", "DEH1_2023"],
        )

        self.assertEqual(fit.predictions.shape, (14, 3))
        self.assertTrue(np.isfinite(fit.predictions).all())
        self.assertEqual(states.shape, (14, 2))
        self.assertEqual(names, ["IA", "DE"])
        self.assertEqual(len(fit.first_stage), 3)
        self.assertEqual(len(fit.second_stage), 3)
        json.dumps({"first_stage": fit.first_stage, "second_stage": fit.second_stage})


class ParabraYearAheadTests(unittest.TestCase):
    def test_response_uses_earlier_years_in_target_states_only(self):
        traits = pd.DataFrame(
            {
                "Env": ["AA1_2014"] * 4 + ["BB1_2014"] * 2 + ["AA1_2015"] * 2,
                "Year": [2014] * 6 + [2015] * 2,
                "Hybrid": ["H1", "H1", "H2", "H3", "H1", "H2", "H1", "H2"],
                "Yield_Mg_ha": [1.0, np.nan, 2.0, 4.0, 5.0, 7.0, 3.0, 9.0],
            }
        )
        response, facts = build_response(
            traits, 2015, {"AA"}, pd.Index(["H1", "H2", "H3"]), min_observations=0
        )

        self.assertEqual(response.columns.tolist(), ["AA1_2014"])
        self.assertTrue(np.isnan(response.loc["H1", "AA1_2014"]))  # one of its two plots is missing
        np.testing.assert_allclose(response["AA1_2014"].dropna().to_numpy(), [-1 / np.sqrt(2), 1 / np.sqrt(2)])
        self.assertEqual(facts["cells_with_missing_plots"], 1)

    def test_rows_in_a_state_without_training_environments_get_the_overall_mean(self):
        predictions = np.array([[1.0, 3.0, 10.0], [2.0, 4.0, 20.0]])
        names = ["AA1_2014", "AA2_2014", "BB1_2014"]
        pred, fallback = predict_rows(
            predictions,
            names,
            pd.Index(["H1", "H2"]),
            pd.Series(["AA9_2015", "BB1_2015", "CC1_2015"]),
            pd.Series(["H1", "H2", "H1"]),
        )

        np.testing.assert_allclose(pred, [2.0, 20.0, 14.0 / 3.0])
        self.assertEqual(fallback.tolist(), [False, False, True])


if __name__ == "__main__":
    unittest.main()
