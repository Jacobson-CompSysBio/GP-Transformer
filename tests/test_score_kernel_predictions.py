import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.score_kernel_predictions import (
    load_verified_existing_score,
    prediction_metrics,
    score_run,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class KernelPredictionScoringTests(unittest.TestCase):
    def _fixture(self, root: Path, *, status: str = "frozen") -> tuple[Path, Path]:
        run_dir = root / "run"
        data_dir = root / "data"
        run_dir.mkdir()
        data_dir.mkdir()

        ids = [
            "E1_2024-A/T1",
            "E1_2024-B/T1",
            "E1_2024-C/T1",
            "E2_2024-A/T2",
            "E2_2024-B/T2",
            "E2_2024-D/T2",
        ]
        envs = ["E1_2024"] * 3 + ["E2_2024"] * 3
        predictions = pd.DataFrame(
            {
                "row_index": np.arange(6),
                "id": ids,
                "Env": envs,
                "Pred": [1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
                "RankPred": [1.0, 2.0, 3.0, 3.0, 2.0, 1.0],
            }
        )
        unscored = run_dir / "test_predictions_unscored.csv"
        predictions.to_csv(unscored, index=False)
        manifest = {
            "status": status,
            "artifacts": {
                "test_predictions_unscored": {
                    "path": "test_predictions_unscored.csv",
                    "sha256": _sha256(unscored),
                }
            },
        }
        (run_dir / "fit_manifest.json").write_text(json.dumps(manifest))

        pd.DataFrame(
            {
                "id": ids,
                "Env": envs,
                "Yield_Mg_ha": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            }
        ).to_csv(data_dir / "y_test.csv", index=False)
        pd.DataFrame(
            {
                "id": ["TXH1-Dry_2023-A/T1", "OLD_2023-B/T2"],
                "Env": ["TXH1-Dry_2023", "OLD_2023"],
            }
        ).to_csv(data_dir / "X_train.csv", index=False)
        return run_dir, data_dir

    def _normalized_fixture(self, root: Path) -> tuple[Path, Path]:
        run_dir = root / "run"
        data_dir = root / "bundle"
        run_dir.mkdir()
        data_dir.mkdir()

        ids = ["E1_2024-A/T1", "E1_2024-B/T1", "E1_2024-C/T1"]
        envs = ["E1_2024"] * 3
        unscored = run_dir / "test_predictions_unscored.csv"
        pd.DataFrame(
            {
                "row_index": np.arange(3),
                "source_row_index": np.arange(10, 13),
                "id": ids,
                "Env": envs,
                "Pred": [1.0, 2.0, 3.0],
                "RankPred": [1.0, 2.0, 3.0],
            }
        ).to_csv(unscored, index=False)

        targets_path = data_dir / "targets_complete_test.csv"
        pd.DataFrame(
            {
                "row_index": np.arange(3),
                "id": ids,
                "Env": envs,
                "Hybrid": ["A/T1", "B/T1", "C/T1"],
                "Yield_Mg_ha": [1.0, 2.0, 3.0],
            }
        ).to_csv(targets_path, index=False)
        train_path = data_dir / "rows_complete_train.csv"
        pd.DataFrame(
            {
                "row_index": [0, 1],
                "id": ["OLD_2023-A/T1", "OLD_2023-B/T1"],
                "Env": ["OLD_2023", "OLD_2023"],
            }
        ).to_csv(train_path, index=False)

        dataset_fingerprint = "f" * 64
        bundle_manifest = {
            "dataset_fingerprint": dataset_fingerprint,
            "variants": {
                "complete_current": {
                    "row_policy": "complete",
                    "window": "current",
                    "feature_set": "base",
                }
            },
            "files": {
                targets_path.name: {"sha256": _sha256(targets_path)},
                train_path.name: {"sha256": _sha256(train_path)},
            },
        }
        bundle_manifest_path = data_dir / "manifest.json"
        bundle_manifest_path.write_text(json.dumps(bundle_manifest))
        fit_manifest = {
            "status": "frozen",
            "dataset": {
                "layout": "normalized_canonical_bundle",
                "variant": "complete_current",
                "row_policy": "complete",
                "manifest_fingerprint": _sha256(bundle_manifest_path),
                "combined_dataset_fingerprint": dataset_fingerprint,
            },
            "artifacts": {
                "test_predictions_unscored": {
                    "path": unscored.name,
                    "sha256": _sha256(unscored),
                }
            },
        }
        (run_dir / "fit_manifest.json").write_text(json.dumps(fit_manifest))
        return run_dir, data_dir

    def test_scores_frozen_digest_verified_predictions_and_subgroups(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            payload, predictions_path, metrics_path = score_run(run_dir, data_dir)

            self.assertTrue(predictions_path.is_file())
            self.assertTrue(metrics_path.is_file())
            scored = pd.read_csv(predictions_path)
            self.assertEqual(scored["row_index"].tolist(), list(range(6)))
            self.assertEqual(scored["Actual"].tolist(), [1, 2, 3, 1, 2, 3])
            self.assertEqual(scored["Hybrid"].tolist()[0], "A/T1")
            self.assertEqual(scored["parent2"].tolist()[-1], "T2")
            self.assertEqual(scored["novel_hybrid"].tolist(), [False, True, True, True, False, True])

            self.assertAlmostEqual(payload["env_avg_pearson"], 0.0, places=7)
            self.assertAlmostEqual(payload["env_weighted_pearson"], 0.0, places=7)
            self.assertEqual(set(payload["subgroups"]["tester"]), {"T1", "T2"})
            persisted = json.loads(metrics_path.read_text())
            self.assertEqual(persisted["status"], "scored")
            self.assertEqual(persisted["role"], "post_selection_test")
            self.assertEqual(persisted["test_year"], 2024)
            self.assertEqual(
                persisted["artifacts"]["test_predictions"]["sha256"],
                _sha256(predictions_path),
            )

    def test_scores_verified_normalized_bundle_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._normalized_fixture(Path(tmp))
            payload, predictions_path, _ = score_run(run_dir, data_dir)

            self.assertEqual(payload["schema_version"], "kernel-test-score/v2")
            self.assertEqual(payload["source"]["layout"], "normalized_canonical_bundle")
            self.assertEqual(payload["source"]["variant"], "complete_current")
            self.assertEqual(payload["source"]["row_policy"], "complete")
            self.assertEqual(
                payload["source"]["test_labels_sha256"],
                _sha256(data_dir / "targets_complete_test.csv"),
            )
            scored = pd.read_csv(predictions_path)
            self.assertEqual(scored["Actual"].tolist(), [1.0, 2.0, 3.0])
            self.assertEqual(scored["novel_hybrid"].tolist(), [False, False, True])

    def test_normalized_bundle_target_tampering_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._normalized_fixture(Path(tmp))
            with (data_dir / "targets_complete_test.csv").open("a") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                score_run(run_dir, data_dir)
            self.assertFalse((run_dir / "test_metrics.json").exists())

    def test_unfrozen_or_tampered_fit_fails_before_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp), status="fitting")
            with self.assertRaisesRegex(ValueError, "status must be exactly 'frozen'"):
                score_run(run_dir, data_dir)
            self.assertFalse((run_dir / "test_predictions.csv").exists())

        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            with (run_dir / "test_predictions_unscored.csv").open("a") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                score_run(run_dir, data_dir)
            self.assertFalse((run_dir / "test_metrics.json").exists())

    def test_row_coverage_and_label_alignment_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            path = run_dir / "test_predictions_unscored.csv"
            frame = pd.read_csv(path)
            frame.loc[1, "row_index"] = 2
            frame.to_csv(path, index=False)
            manifest_path = run_dir / "fit_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["artifacts"]["test_predictions_unscored"]["sha256"] = _sha256(path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "exactly ordered physical rows"):
                score_run(run_dir, data_dir)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            labels = pd.read_csv(data_dir / "y_test.csv")
            labels.loc[2, "id"] = "wrong-id"
            labels.to_csv(data_dir / "y_test.csv", index=False)
            with self.assertRaisesRegex(ValueError, "does not match y_test.csv"):
                score_run(run_dir, data_dir)

    def test_non_2024_test_rows_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            predictions_path = run_dir / "test_predictions_unscored.csv"
            predictions = pd.read_csv(predictions_path)
            predictions.loc[0, "id"] = "E1_2023-A/T1"
            predictions.loc[0, "Env"] = "E1_2023"
            predictions.to_csv(predictions_path, index=False)
            fit_manifest_path = run_dir / "fit_manifest.json"
            manifest = json.loads(fit_manifest_path.read_text())
            manifest["artifacts"]["test_predictions_unscored"]["sha256"] = _sha256(
                predictions_path
            )
            fit_manifest_path.write_text(json.dumps(manifest))
            labels = pd.read_csv(data_dir / "y_test.csv")
            labels.loc[0, "id"] = "E1_2023-A/T1"
            labels.loc[0, "Env"] = "E1_2023"
            labels.to_csv(data_dir / "y_test.csv", index=False)
            with self.assertRaisesRegex(ValueError, "expected only year 2024"):
                score_run(run_dir, data_dir)

    def test_refuses_collisions_without_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            score_run(run_dir, data_dir)
            with self.assertRaisesRegex(FileExistsError, "--overwrite"):
                score_run(run_dir, data_dir)
            payload, _, _ = score_run(run_dir, data_dir, overwrite=True)
            self.assertEqual(payload["status"], "scored")

    def test_existing_score_replay_verifies_without_reopening_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir, data_dir = self._fixture(Path(tmp))
            expected, _, _ = score_run(run_dir, data_dir)
            (data_dir / "y_test.csv").unlink()
            replayed, predictions_path, metrics_path = load_verified_existing_score(
                run_dir
            )
            self.assertEqual(replayed["env_avg_pearson"], expected["env_avg_pearson"])
            self.assertTrue(predictions_path.is_file())
            self.assertTrue(metrics_path.is_file())

            with predictions_path.open("a", encoding="utf-8") as handle:
                handle.write("\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_verified_existing_score(run_dir)

    def test_metric_definitions_skip_undefined_environment_correlations(self):
        frame = pd.DataFrame(
            {
                "Env": ["A", "A", "B", "B"],
                "Actual": [1.0, 2.0, 1.0, 1.0],
                "Pred": [1.0, 2.0, 1.0, 2.0],
            }
        )
        metrics = prediction_metrics(frame)
        self.assertEqual(metrics["n_envs_with_defined_pearson"], 1)
        self.assertAlmostEqual(metrics["env_avg_pearson"], 1.0)
        self.assertAlmostEqual(metrics["env_weighted_pearson"], 1.0)


if __name__ == "__main__":
    unittest.main()
