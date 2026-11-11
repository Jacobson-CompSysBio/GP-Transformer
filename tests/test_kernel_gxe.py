import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.train_kernel_gxe import (
    CanonicalData,
    KernelFeatureBuilder,
    TensorSketch,
    aggregate_pairs,
    pair_sample_weights,
    compute_split_masks,
    prediction_frame,
    main,
)
from scripts.score_kernel_predictions import score_run


def _data() -> CanonicalData:
    # A/T is replicated in E1; B/T is replicated in E2. C/T occurs only in
    # the validation year, which lets the tests verify train-only fitting.
    ids = [
        "E1_2021-A/T",
        "E1_2021-A/T",
        "E1_2021-B/T",
        "E2_2022-A/T",
        "E2_2022-B/T",
        "E2_2022-B/T",
        "E3_2023-C/T",
        "E3_2023-A/T",
    ]
    envs = ["E1_2021"] * 3 + ["E2_2022"] * 3 + ["E3_2023"] * 2
    hybrids = ["A/T", "A/T", "B/T", "A/T", "B/T", "B/T", "C/T", "A/T"]
    meta = pd.DataFrame(
        {
            "id": ids,
            "Env": envs,
            "Hybrid": hybrids,
            "parent1": [value.split("/")[0] for value in hybrids],
            "parent2": ["T"] * len(ids),
            "Year": [2021] * 3 + [2022] * 3 + [2023] * 2,
            "row_index": np.arange(len(ids)),
            "source_split": ["train"] * len(ids),
        }
    )
    return CanonicalData(
        source_split="train",
        meta=meta,
        marker_columns=["S1_1", "S1_2", "S2_3"],
        env_columns=["EC1", "EC2"],
        g_values=np.asarray([[0, 1, 2], [2, 1, 0], [1, 0, 2]], dtype=np.float32),
        e_values=np.asarray([[0, 1], [1, 0], [5, 5]], dtype=np.float32),
        g_codes=np.asarray([0, 0, 1, 0, 1, 1, 2, 0], dtype=np.int32),
        e_codes=np.asarray([0, 0, 0, 1, 1, 1, 2, 2], dtype=np.int32),
        g_keys=np.asarray(["A/T", "B/T", "C/T"]),
        e_keys=np.asarray(["E1_2021", "E2_2022", "E3_2023"]),
        y=np.asarray([1.0, 1.2, 2.0, 3.0, 4.0, 4.2, 7.0, 6.0]),
    )


class KernelGxeTests(unittest.TestCase):
    def test_pair_collapse_is_replicate_weighted_and_expands_exact_rows(self):
        data = _data()
        pairs = aggregate_pairs(data, data.meta["Year"].to_numpy() <= 2022)

        self.assertEqual(pairs.counts.tolist(), [2.0, 1.0, 1.0, 2.0])
        self.assertEqual(pairs.y_mean.tolist(), [1.1, 3.0, 2.0, 4.1])
        pair_pred = np.asarray([10.0, 20.0, 30.0, 40.0])
        frame = prediction_frame(data, pairs, pair_pred, "test", "test", True)
        self.assertEqual(frame["row_index"].tolist(), list(range(6)))
        self.assertEqual(frame["Pred"].tolist(), [10, 10, 30, 20, 40, 40])
        self.assertEqual(pair_sample_weights(pairs, "replicate").tolist(), [2, 1, 1, 2])
        self.assertEqual(pair_sample_weights(pairs, "equal").tolist(), [1, 1, 1, 1])

    def test_linear_main_is_exact_sum_of_normalized_component_kernels(self):
        data = _data()
        pairs = aggregate_pairs(data, data.meta["Year"].to_numpy() <= 2022)
        builder = KernelFeatureBuilder(
            "linear_main", interaction_dim=32, rbf_g_dim=64, rbf_e_dim=32, seed=7
        ).fit(data, pairs)
        features = builder.assemble(data, pairs)
        g_map, e_map = builder.entity_maps(data)
        np.testing.assert_array_equal(
            features,
            np.concatenate(
                [
                    g_map[pairs.pair_g_codes] * (1.0 / math.sqrt(2.0)),
                    e_map[pairs.pair_e_codes] * (1.0 / math.sqrt(2.0)),
                ],
                axis=1,
            ).astype(np.float32),
        )
        expected = (
            g_map[pairs.pair_g_codes] @ g_map[pairs.pair_g_codes].T
            + e_map[pairs.pair_e_codes] @ e_map[pairs.pair_e_codes].T
        ) / 2.0
        np.testing.assert_allclose(features @ features.T, expected, atol=1e-6)
        self.assertEqual(
            builder.manifest()["kernel_formula"],
            "(K_G_linear + K_E_linear) / 2",
        )
        self.assertEqual(builder.manifest()["h_input_dim"], 0)

    def test_hybrid_covariates_are_a_separate_frozen_kernel_component(self):
        data = _data()
        original_markers = list(data.marker_columns)
        data.hybrid_columns = ["anthesis_gdd", "coverage"]
        data.h_values = np.asarray(
            [[-1.0, 1.0], [1.0, 1.0], [500.0, 0.0]], dtype=np.float32
        )
        fit_mask = data.meta["Year"].to_numpy() <= 2022
        pairs = aggregate_pairs(data, fit_mask)
        builder = KernelFeatureBuilder(
            "linear_main", interaction_dim=32, rbf_g_dim=64, rbf_e_dim=32, seed=7
        ).fit(data, pairs)
        features = builder.assemble(data, pairs)
        g_map, e_map = builder.entity_maps(data)
        h_map = builder.hybrid_map(data)
        self.assertIsNotNone(h_map)
        expected = (
            g_map[pairs.pair_g_codes] @ g_map[pairs.pair_g_codes].T
            + h_map[pairs.pair_g_codes] @ h_map[pairs.pair_g_codes].T
            + e_map[pairs.pair_e_codes] @ e_map[pairs.pair_e_codes].T
        ) / 3.0
        np.testing.assert_allclose(features @ features.T, expected, atol=1e-6)
        self.assertEqual(data.marker_columns, original_markers)
        manifest = builder.manifest()
        self.assertEqual(
            manifest["kernel_formula"],
            "(K_G_linear + K_H_linear + K_E_linear) / 3",
        )
        self.assertEqual(manifest["hybrid_columns"], data.hybrid_columns)
        self.assertEqual(
            manifest["hybrid_component"],
            "separate_normalized_linear_main_effect",
        )
        self.assertFalse(manifest["hybrid_interaction"])

        changed = _data()
        changed.hybrid_columns = list(data.hybrid_columns)
        changed.h_values = data.h_values.copy()
        changed.h_values[2] = -1_000_000.0
        changed_builder = KernelFeatureBuilder(
            "linear_main", interaction_dim=32, rbf_g_dim=64, rbf_e_dim=32, seed=7
        ).fit(changed, aggregate_pairs(changed, fit_mask))
        np.testing.assert_array_equal(
            builder.h_standardizer.mean_, changed_builder.h_standardizer.mean_
        )
        np.testing.assert_array_equal(
            builder.h_standardizer.scale_, changed_builder.h_standardizer.scale_
        )
        self.assertEqual(builder.h_linear_scale, changed_builder.h_linear_scale)

    def test_gaussian_fit_is_deterministic_and_ignores_validation_entities(self):
        data_a = _data()
        fit_mask = data_a.meta["Year"].to_numpy() <= 2022
        pairs_a = aggregate_pairs(data_a, fit_mask)
        builder_a = KernelFeatureBuilder(
            "gaussian_rn", interaction_dim=64, rbf_g_dim=128, rbf_e_dim=64, seed=11
        ).fit(data_a, pairs_a)

        data_b = _data()
        # C/T and E3 occur only outside fit_mask. Extreme changes must not alter
        # fitted means, bandwidths, random maps, or interaction normalization.
        data_b.g_values[2] = 1_000_000
        data_b.e_values[2] = -1_000_000
        pairs_b = aggregate_pairs(data_b, fit_mask)
        builder_b = KernelFeatureBuilder(
            "gaussian_rn", interaction_dim=64, rbf_g_dim=128, rbf_e_dim=64, seed=11
        ).fit(data_b, pairs_b)

        np.testing.assert_array_equal(builder_a.g_standardizer.mean_, builder_b.g_standardizer.mean_)
        np.testing.assert_array_equal(builder_a.e_standardizer.mean_, builder_b.e_standardizer.mean_)
        np.testing.assert_array_equal(builder_a.g_omega, builder_b.g_omega)
        np.testing.assert_array_equal(builder_a.e_omega, builder_b.e_omega)
        self.assertEqual(builder_a.g_bandwidth, builder_b.g_bandwidth)
        self.assertEqual(builder_a.e_bandwidth, builder_b.e_bandwidth)
        self.assertEqual(builder_a.interaction_scale, builder_b.interaction_scale)

    def test_tensor_sketch_is_seed_deterministic(self):
        rng = np.random.default_rng(3)
        left = rng.normal(size=(12, 5)).astype(np.float32)
        right = rng.normal(size=(12, 4)).astype(np.float32)
        first = TensorSketch(5, 4, 128, seed=19).transform(left, right)
        second = TensorSketch(5, 4, 128, seed=19).transform(left, right)
        changed = TensorSketch(5, 4, 128, seed=20).transform(left, right)
        np.testing.assert_array_equal(first, second)
        self.assertFalse(np.array_equal(first, changed))
        self.assertTrue(np.isfinite(first).all())

    def test_year_and_leo_splits_are_disjoint_and_deterministic(self):
        data = _data()
        fit, val, details = compute_split_masks(data, "year", 2023, 2022, 0.15, 1)
        self.assertFalse(np.any(fit & val))
        self.assertEqual(int(fit.sum()), 6)
        self.assertEqual(int(val.sum()), 2)
        self.assertEqual(details["val_year"], 2023)

        first = compute_split_masks(data, "leo", 2023, 2022, 0.34, 5)
        second = compute_split_masks(data, "leo", 2023, 2022, 0.34, 5)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])
        self.assertFalse(np.any(first[0] & first[1]))

    def test_end_to_end_fit_freezes_before_test_labels_are_available(self):
        marker_columns = [f"S1_{index}" for index in range(2_224)]
        env_columns = [f"EC_{index}" for index in range(702)]
        raw_columns = [*marker_columns, "Irrigated", "Treatment", "Previous_Crop", *env_columns]

        def make_x(rows):
            records = []
            for sample_id, env, hybrid_code, env_code in rows:
                record = {"id": sample_id, "Env": env}
                record.update({name: float((index + hybrid_code) % 3) for index, name in enumerate(marker_columns)})
                record.update({"Irrigated": "N", "Treatment": "standard", "Previous_Crop": "corn"})
                record.update({name: float((index + env_code) % 7) for index, name in enumerate(env_columns)})
                records.append(record)
            return pd.DataFrame(records, columns=["id", "Env", *raw_columns])

        train_rows = [
            ("E1_2021-A/T", "E1_2021", 0, 0),
            ("E1_2021-A/T", "E1_2021", 0, 0),
            ("E1_2021-B/T", "E1_2021", 1, 0),
            ("E1_2021-C/T", "E1_2021", 2, 0),
            ("E2_2022-A/T", "E2_2022", 0, 1),
            ("E2_2022-B/T", "E2_2022", 1, 1),
            ("E2_2022-C/T", "E2_2022", 2, 1),
            ("E2_2022-C/T", "E2_2022", 2, 1),
            ("E3_2023-A/T", "E3_2023", 0, 2),
            ("E3_2023-B/T", "E3_2023", 1, 2),
            ("E3_2023-C/T", "E3_2023", 2, 2),
            ("E3_2023-D/T", "E3_2023", 0, 2),
        ]
        test_rows = [
            ("E4_2024-A/T", "E4_2024", 0, 3),
            ("E4_2024-B/T", "E4_2024", 1, 3),
            ("E4_2024-C/T", "E4_2024", 2, 3),
            ("E4_2024-D/T", "E4_2024", 0, 3),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_root = root / "out"
            data_dir.mkdir()
            make_x(train_rows).to_csv(data_dir / "X_train.csv", index=False)
            make_x(test_rows).to_csv(data_dir / "X_test.csv", index=False)
            pd.DataFrame(
                {
                    "id": [row[0] for row in train_rows],
                    "Yield_Mg_ha": [1, 1.2, 2, 3, 2, 3, 4, 4.2, 3, 4, 5, 3.5],
                }
            ).to_csv(data_dir / "y_train.csv", index=False)

            # There is intentionally no y_test.csv during this call.
            exit_code = main(
                [
                    "--cell", "linear_main",
                    "--campaign-id", "synthetic",
                    "--data-dir", str(data_dir),
                    "--out-root", str(out_root),
                    "--val-scheme", "year",
                    "--val-year", "2023",
                    "--train-year-max", "2022",
                    "--alphas", "1,10",
                    "--solver-max-iter", "100",
                ]
            )
            self.assertEqual(exit_code, 0)
            run_dir = out_root / "synthetic" / "linear_main"
            manifest = json.loads((run_dir / "fit_manifest.json").read_text())
            self.assertEqual(manifest["status"], "frozen")
            self.assertFalse(manifest["data_files"]["y_test_opened_during_fit"])
            unscored = pd.read_csv(run_dir / "test_predictions_unscored.csv")
            self.assertNotIn("Actual", unscored.columns)
            self.assertEqual(unscored["row_index"].tolist(), list(range(4)))

            pd.DataFrame(
                {
                    "id": [row[0] for row in test_rows],
                    "Env": [row[1] for row in test_rows],
                    "Yield_Mg_ha": [4.0, 5.0, 6.0, 4.5],
                }
            ).to_csv(data_dir / "y_test.csv", index=False)
            payload, _, _ = score_run(run_dir, data_dir)
            self.assertEqual(payload["n_rows"], 4)

    def test_normalized_bundle_refits_transforms_and_records_variant_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "bundle"
            out_root = root / "out"
            data_dir.mkdir()
            manifest = {
                "schema_version": "canonical-normalized-v1",
                "dataset_fingerprint": "f" * 64,
                "marker_columns": ["m1", "m2", "m3"],
                "environment_feature_sets": {
                    "base": {
                        "columns": ["f1", "f2", "constant", "duplicate"],
                        "drop_constant": ["constant"],
                        "drop_exact_duplicates": {"duplicate": "f1"},
                    }
                },
                "hybrid_feature_sets": {
                    "parent_public": {
                        "columns": ["anthesis_gdd", "coverage"],
                        "drop_constant": [],
                        "drop_exact_duplicates": {},
                    }
                },
                "variants": {
                    "complete_current": {
                        "row_policy": "complete",
                        "window": "current",
                        "feature_set": "base",
                        "hybrid_feature_set": "parent_public",
                    }
                },
            }
            (data_dir / "manifest.json").write_text(json.dumps(manifest))
            pd.DataFrame(
                {
                    "Hybrid": ["A/T", "B/T", "C/T", "D/T"],
                    "m1": [0.0, 2.0, np.nan, np.nan],
                    "m2": [np.nan, 1.0, np.nan, np.nan],
                    "m3": [2.0, 0.0, np.nan, np.nan],
                }
            ).to_csv(data_dir / "genotypes.csv", index=False)
            pd.DataFrame(
                {
                    "Hybrid": ["A/T", "B/T", "C/T", "D/T"],
                    "anthesis_gdd": [1.0, 3.0, 100.0, 200.0],
                    "coverage": [1.0, 1.0, 0.0, 0.0],
                }
            ).to_csv(data_dir / "hybrid_covariates.csv", index=False)
            pd.DataFrame(
                {
                    "Env": ["E1_2021", "E2_2022", "E3_2023", "E4_2024"],
                    "f1": [0.0, 1.0, 2.0, 3.0],
                    "f2": [1.0, 0.0, np.nan, np.nan],
                    "constant": [1.0, 1.0, 1.0, 1.0],
                    "duplicate": [0.0, 1.0, 2.0, 3.0],
                }
            ).to_csv(data_dir / "environments_current.csv", index=False)
            train_records = []
            targets = []
            source_row = 0
            for env, hybrids in (
                ("E1_2021", ["A/T", "A/T", "B/T"]),
                ("E2_2022", ["A/T", "B/T", "B/T"]),
                ("E3_2023", ["A/T", "B/T", "C/T", "D/T"]),
            ):
                for offset, hybrid in enumerate(hybrids):
                    train_records.append(
                        {
                            "row_index": source_row,
                            "source_row_index": source_row + 10,
                            "id": f"{env}-{hybrid}",
                            "Env": env,
                            "Hybrid": hybrid,
                            "Yield_Mg_ha": float(source_row + offset + 1),
                        }
                    )
                    source_row += 1
            pd.DataFrame(train_records).to_csv(
                data_dir / "rows_complete_train.csv", index=False
            )
            test_records = [
                {
                    "row_index": index,
                    "source_row_index": 100 + index,
                    "id": f"E4_2024-{hybrid}",
                    "Env": "E4_2024",
                    "Hybrid": hybrid,
                }
                for index, hybrid in enumerate(["A/T", "B/T", "C/T", "D/T"])
            ]
            pd.DataFrame(test_records).to_csv(
                data_dir / "rows_complete_test.csv", index=False
            )

            exit_code = main(
                [
                    "--cell", "linear_main",
                    "--campaign-id", "normalized",
                    "--data-dir", str(data_dir),
                    "--data-variant", "complete_current",
                    "--pair-weighting", "equal",
                    "--out-root", str(out_root),
                    "--val-scheme", "year",
                    "--val-year", "2023",
                    "--train-year-max", "2022",
                    "--alphas", "1,10",
                    "--solver-max-iter", "100",
                ]
            )
            self.assertEqual(exit_code, 0)
            run_dir = out_root / "normalized" / "linear_main"
            fit = json.loads((run_dir / "fit_manifest.json").read_text())
            self.assertEqual(fit["dataset"]["layout"], "normalized_canonical_bundle")
            self.assertEqual(fit["dataset"]["variant"], "complete_current")
            self.assertRegex(fit["dataset"]["manifest_fingerprint"], r"^[0-9a-f]{64}$")
            self.assertRegex(
                fit["dataset"]["combined_dataset_fingerprint"], r"^[0-9a-f]{64}$"
            )
            self.assertEqual(fit["config"]["pair_weighting"], "equal")
            self.assertEqual(fit["config"]["marker_columns"], 3)
            self.assertEqual(fit["config"]["hybrid_covariate_columns"], 2)
            self.assertEqual(fit["config"]["numeric_environment_columns"], 2)
            self.assertEqual(
                fit["dataset"]["hybrid_feature_set"], "parent_public"
            )
            self.assertEqual(
                fit["dataset"]["hybrid_columns"],
                ["anthesis_gdd", "coverage"],
            )
            self.assertEqual(
                fit["transforms"]["inner"]["genotype"]["train_reference_hybrid_count"],
                2,
            )
            self.assertEqual(
                fit["transforms"]["inner"]["environment"]["train_reference_env_count"],
                2,
            )
            self.assertEqual(
                fit["transforms"]["inner"]["hybrid_covariate"][
                    "train_reference_hybrid_count"
                ],
                2,
            )
            self.assertEqual(
                fit["inner_feature_map"]["kernel_formula"],
                "(K_G_linear + K_H_linear + K_E_linear) / 3",
            )
            self.assertEqual(fit["inner_feature_map"]["h_input_dim"], 2)
            self.assertFalse(fit["data_files"]["targets_test_opened_during_fit"])
            predictions = pd.read_csv(run_dir / "test_predictions_unscored.csv")
            self.assertNotIn("Actual", predictions)
            self.assertEqual(predictions["source_row_index"].tolist(), [100, 101, 102, 103])


if __name__ == "__main__":
    unittest.main()
