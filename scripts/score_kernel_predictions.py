#!/usr/bin/env python3
"""Score a frozen kernel fit against the 2024 labels exactly once.

The fitting process deliberately writes predictions without test labels.  This
script is the only boundary that reads test targets: it first verifies the
frozen fit manifest, the prediction-file digest, exact physical-row coverage,
and (for normalized bundles) the bundle fingerprint and target-file digest.
Only then does it attach labels and write immutable-by-default score artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.data_integrity import extract_hybrid_series, split_hybrid_parents


PREDICTIONS_NAME = "test_predictions_unscored.csv"
SCORED_PREDICTIONS_NAME = "test_predictions.csv"
METRICS_NAME = "test_metrics.json"
SCHEMA_VERSION = "kernel-test-score/v2"
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Required file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def _recorded_prediction_sha256(manifest: dict[str, Any]) -> str:
    """Read the canonical nested digest, with a flat compatibility fallback."""
    artifacts = manifest.get("artifacts")
    if isinstance(artifacts, dict):
        record = artifacts.get("test_predictions_unscored")
        if isinstance(record, dict):
            recorded_path = record.get("path")
            if recorded_path != PREDICTIONS_NAME:
                raise ValueError(
                    "fit_manifest.json must record the unscored prediction path as "
                    f"the basename {PREDICTIONS_NAME!r}; found {recorded_path!r}"
                )
            digest = record.get("sha256")
            if isinstance(digest, str) and SHA256_RE.fullmatch(digest):
                return digest.lower()
            raise ValueError(
                "fit_manifest.json artifacts.test_predictions_unscored.sha256 "
                "must be a 64-character hexadecimal SHA256"
            )

        flat_nested = artifacts.get("test_predictions_unscored_sha256")
        if isinstance(flat_nested, str) and SHA256_RE.fullmatch(flat_nested):
            return flat_nested.lower()

    flat = manifest.get("test_predictions_unscored_sha256")
    if isinstance(flat, str) and SHA256_RE.fullmatch(flat):
        return flat.lower()
    raise ValueError(
        "fit_manifest.json does not record a valid SHA256 for "
        f"{PREDICTIONS_NAME}"
    )


def _safe_pcc(actual: np.ndarray, pred: np.ndarray) -> float | None:
    actual = np.asarray(actual, dtype=float).reshape(-1)
    pred = np.asarray(pred, dtype=float).reshape(-1)
    valid = np.isfinite(actual) & np.isfinite(pred)
    actual = actual[valid]
    pred = pred[valid]
    if (
        actual.size < 2
        or np.allclose(actual, actual[0])
        or np.allclose(pred, pred[0])
    ):
        return None
    value = float(np.corrcoef(actual, pred)[0, 1])
    return value if np.isfinite(value) else None


def prediction_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    """Return eval-compatible global, macro-environment, and weighted metrics."""
    required = {"Env", "Actual", "Pred"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Prediction frame is missing columns: {sorted(missing)}")

    actual = pd.to_numeric(frame["Actual"], errors="coerce").to_numpy(dtype=float)
    pred = pd.to_numeric(frame["Pred"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(actual).all() and np.isfinite(pred).all()):
        raise ValueError("Actual and Pred must be finite for every scored row")

    correlations: list[tuple[int, float]] = []
    environment_mse: list[float] = []
    for _, group in frame.groupby("Env", sort=False):
        group_actual = group["Actual"].to_numpy(dtype=float)
        group_pred = group["Pred"].to_numpy(dtype=float)
        pcc = _safe_pcc(group_actual, group_pred)
        if pcc is not None:
            correlations.append((int(len(group)), pcc))
        environment_mse.append(float(np.mean((group_actual - group_pred) ** 2)))

    env_avg = (
        float(np.mean([value for _, value in correlations]))
        if correlations
        else None
    )
    env_weighted = (
        float(
            np.average(
                [value for _, value in correlations],
                weights=[count for count, _ in correlations],
            )
        )
        if correlations
        else None
    )
    return {
        "n_rows": int(len(frame)),
        "n_envs": int(frame["Env"].astype(str).nunique()),
        "n_envs_with_defined_pearson": int(len(correlations)),
        "global_pcc": _safe_pcc(actual, pred),
        "global_mse": float(np.mean((actual - pred) ** 2)),
        "env_avg_pearson": env_avg,
        "env_weighted_pearson": env_weighted,
        "env_mse": float(np.mean(environment_mse)) if environment_mse else None,
    }


def _subgroup_metrics(frame: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for group_name, group in frame.groupby(column, dropna=False, sort=False):
        result[str(group_name)] = prediction_metrics(group)
    return result


def _load_and_validate_unscored(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required unscored predictions not found: {path}")
    frame = pd.read_csv(path)
    frame = frame.loc[:, ~frame.columns.str.contains(r"^Unnamed")].copy()
    required = {"row_index", "id", "Env", "Pred"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    leaked = {"Actual", "Yield_Mg_ha"} & set(frame.columns)
    if leaked:
        raise ValueError(
            f"{path} is not unscored; forbidden test-label columns are present: "
            f"{sorted(leaked)}"
        )
    if frame.empty:
        raise ValueError(f"{path} contains no prediction rows")

    numeric_index = pd.to_numeric(frame["row_index"], errors="coerce")
    values = numeric_index.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.array_equal(values, np.floor(values)):
        raise ValueError("Prediction row_index must contain finite integers")
    row_index = values.astype(np.int64)
    expected = np.arange(len(frame), dtype=np.int64)
    if not np.array_equal(row_index, expected):
        raise ValueError(
            "Prediction row_index must be exactly ordered physical rows 0..n-1"
        )
    frame["row_index"] = row_index

    for column in ("Pred", "RankPred"):
        if column not in frame:
            if column == "RankPred":
                frame[column] = frame["Pred"]
                continue
            raise ValueError(f"{path} is missing required column {column!r}")
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Prediction column {column} must be finite")

    frame["id"] = frame["id"].astype(str)
    frame["Env"] = frame["Env"].astype(str)
    derived_hybrid = extract_hybrid_series(
        frame["id"], frame["Env"], source="kernel prediction rows"
    )
    if "Hybrid" in frame:
        supplied = frame["Hybrid"].fillna("").astype(str)
        mismatch = supplied.to_numpy() != derived_hybrid.to_numpy()
        if mismatch.any():
            first = int(np.flatnonzero(mismatch)[0])
            raise ValueError(
                "Prediction Hybrid does not match id at physical "
                f"row_index={first}"
            )
    frame["Hybrid"] = derived_hybrid
    frame["parent1"], frame["parent2"] = split_hybrid_parents(frame["Hybrid"])
    return frame


def _verified_bundle_file(
    data_dir: Path,
    bundle_manifest: dict[str, Any],
    relative_name: str,
) -> Path:
    """Resolve a file recorded by the immutable normalized-bundle manifest."""
    if Path(relative_name).name != relative_name:
        raise ValueError(f"Unsafe normalized bundle filename: {relative_name!r}")
    files = bundle_manifest.get("files")
    record = files.get(relative_name) if isinstance(files, dict) else None
    if not isinstance(record, dict):
        raise ValueError(f"Bundle manifest does not record {relative_name!r}")
    expected = record.get("sha256")
    if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
        raise ValueError(
            f"Bundle manifest has no valid SHA256 for {relative_name!r}"
        )
    path = data_dir / relative_name
    if not path.is_file():
        raise FileNotFoundError(f"Required normalized bundle file not found: {path}")
    observed = _sha256_file(path)
    if observed != expected.lower():
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected.lower()}, observed {observed}"
        )
    return path


def _resolve_scoring_sources(
    manifest: dict[str, Any],
    data_dir: Path,
) -> tuple[Path, Path | None, dict[str, Any]]:
    """Resolve labels and training rows without trusting mutable CLI context."""
    dataset = manifest.get("dataset")
    if (
        not isinstance(dataset, dict)
        or dataset.get("layout") != "normalized_canonical_bundle"
    ):
        label_path = data_dir / "y_test.csv"
        train_path = data_dir / "X_train.csv"
        return label_path, train_path if train_path.is_file() else None, {
            "layout": "legacy_flat_csv",
            "test_labels": str(label_path.resolve()),
        }

    manifest_path = data_dir / "manifest.json"
    bundle_manifest = _load_json_object(manifest_path)
    observed_manifest_sha = _sha256_file(manifest_path)
    expected_manifest_sha = dataset.get("manifest_fingerprint")
    if not isinstance(expected_manifest_sha, str) or not SHA256_RE.fullmatch(
        expected_manifest_sha
    ):
        raise ValueError("Frozen fit lacks a valid normalized manifest_fingerprint")
    if observed_manifest_sha != expected_manifest_sha.lower():
        raise ValueError(
            "Normalized bundle manifest fingerprint does not match the frozen fit: "
            f"expected {expected_manifest_sha.lower()}, observed {observed_manifest_sha}"
        )

    expected_dataset_fingerprint = dataset.get("combined_dataset_fingerprint")
    observed_dataset_fingerprint = bundle_manifest.get("dataset_fingerprint")
    if (
        not isinstance(expected_dataset_fingerprint, str)
        or not SHA256_RE.fullmatch(expected_dataset_fingerprint)
        or observed_dataset_fingerprint != expected_dataset_fingerprint.lower()
    ):
        raise ValueError(
            "Normalized bundle dataset_fingerprint does not match the frozen fit"
        )

    variant = dataset.get("variant")
    variants = bundle_manifest.get("variants")
    variant_record = variants.get(variant) if isinstance(variants, dict) else None
    if not isinstance(variant, str) or not isinstance(variant_record, dict):
        raise ValueError(f"Frozen fit records an unknown normalized variant: {variant!r}")
    row_policy = variant_record.get("row_policy")
    if row_policy not in {"complete", "recovered"}:
        raise ValueError(
            f"Normalized variant {variant!r} has unsupported row_policy={row_policy!r}"
        )
    if dataset.get("row_policy") != row_policy:
        raise ValueError(
            "Frozen fit row_policy disagrees with the verified normalized bundle"
        )

    target_name = f"targets_{row_policy}_test.csv"
    train_name = f"rows_{row_policy}_train.csv"
    label_path = _verified_bundle_file(data_dir, bundle_manifest, target_name)
    train_path = _verified_bundle_file(data_dir, bundle_manifest, train_name)
    return label_path, train_path, {
        "layout": "normalized_canonical_bundle",
        "variant": variant,
        "row_policy": row_policy,
        "dataset_fingerprint": observed_dataset_fingerprint,
        "bundle_manifest": str(manifest_path.resolve()),
        "bundle_manifest_sha256": observed_manifest_sha,
        "test_labels": str(label_path.resolve()),
        "test_labels_sha256": _sha256_file(label_path),
    }


def _attach_test_labels(frame: pd.DataFrame, label_path: Path) -> pd.DataFrame:
    try:
        labels = pd.read_csv(label_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"Required test labels not found: {label_path}") from None
    labels = labels.loc[:, ~labels.columns.str.contains(r"^Unnamed")].copy()
    required = {"id", "Env", "Yield_Mg_ha"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"{label_path} is missing required columns: {sorted(missing)}")
    if len(labels) != len(frame):
        raise ValueError(
            "Prediction/label row count mismatch: "
            f"predictions={len(frame)}, labels={len(labels)}"
        )

    if "row_index" in labels:
        label_row_index = pd.to_numeric(labels["row_index"], errors="coerce").to_numpy(
            dtype=float
        )
        expected_row_index = frame["row_index"].to_numpy(dtype=np.int64)
        if (
            not np.isfinite(label_row_index).all()
            or not np.array_equal(label_row_index, expected_row_index)
        ):
            raise ValueError(f"Prediction row_index does not match {label_path.name}")

    label_ids = labels["id"].astype(str).to_numpy()
    label_envs = labels["Env"].astype(str).to_numpy()
    if not np.array_equal(frame["id"].to_numpy(), label_ids):
        mismatch = int(np.flatnonzero(frame["id"].to_numpy() != label_ids)[0])
        raise ValueError(
            f"Prediction id does not match {label_path.name} at row_index={mismatch}"
        )
    if not np.array_equal(frame["Env"].to_numpy(), label_envs):
        mismatch = int(np.flatnonzero(frame["Env"].to_numpy() != label_envs)[0])
        raise ValueError(
            f"Prediction Env does not match {label_path.name} at row_index={mismatch}"
        )

    actual = pd.to_numeric(labels["Yield_Mg_ha"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(actual).all():
        raise ValueError(
            f"{label_path.name} Yield_Mg_ha must be finite for every row"
        )
    scored = frame.copy()
    scored.insert(scored.columns.get_loc("Pred"), "Actual", actual)
    return scored


def _require_test_year(frame: pd.DataFrame, expected_year: int = 2024) -> int:
    """Fail closed unless every physical test row belongs to the expected year."""
    years = frame["Env"].astype(str).str.extract(
        r"(?:^|_)(20\d{2})(?:$|_)", expand=False
    )
    if years.isna().any():
        first = int(np.flatnonzero(years.isna().to_numpy())[0])
        raise ValueError(
            "Could not infer a four-digit year from test Env at physical "
            f"row_index={first}: {frame.iloc[first]['Env']!r}"
        )
    observed = sorted({int(value) for value in years})
    if observed != [expected_year]:
        raise ValueError(
            f"Refusing test scoring: expected only year {expected_year}, "
            f"observed years={observed}"
        )
    return expected_year


def _add_novelty(frame: pd.DataFrame, train_path: Path | None) -> pd.DataFrame:
    """Add the established novel-hybrid audit column when train rows are available."""
    if train_path is None or not train_path.is_file():
        return frame
    try:
        train_meta = pd.read_csv(train_path, usecols=["id", "Env"])
    except (ValueError, OSError) as exc:
        print(f"[WARN] Could not compute novel-hybrid subgroups: {exc}", file=sys.stderr)
        return frame
    train_hybrids = set(
        extract_hybrid_series(
            train_meta["id"], train_meta["Env"], source="kernel novelty training rows"
        ).astype(str)
    )
    out = frame.copy()
    out["novel_hybrid"] = ~out["Hybrid"].astype(str).isin(train_hybrids)
    return out


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_outputs(
    frame: pd.DataFrame,
    payload: dict[str, Any],
    run_dir: Path,
    overwrite: bool,
) -> tuple[Path, Path]:
    predictions_path = run_dir / SCORED_PREDICTIONS_NAME
    metrics_path = run_dir / METRICS_NAME
    collisions = [path for path in (predictions_path, metrics_path) if path.exists()]
    if collisions and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite scored artifact(s); pass --overwrite explicitly: "
            + ", ".join(str(path) for path in collisions)
        )

    predictions_tmp = run_dir / f".{SCORED_PREDICTIONS_NAME}.tmp-{os.getpid()}"
    metrics_tmp = run_dir / f".{METRICS_NAME}.tmp-{os.getpid()}"
    try:
        frame.to_csv(predictions_tmp, index=False)
        payload["artifacts"]["test_predictions"] = {
            "path": SCORED_PREDICTIONS_NAME,
            "sha256": _sha256_file(predictions_tmp),
        }
        metrics_tmp.write_text(
            json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(predictions_tmp, predictions_path)
        os.replace(metrics_tmp, metrics_path)
    finally:
        predictions_tmp.unlink(missing_ok=True)
        metrics_tmp.unlink(missing_ok=True)
    return predictions_path, metrics_path


def _refuse_existing_outputs(run_dir: Path, overwrite: bool) -> None:
    collisions = [
        run_dir / name
        for name in (SCORED_PREDICTIONS_NAME, METRICS_NAME)
        if (run_dir / name).exists()
    ]
    if collisions and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite scored artifact(s); pass --overwrite explicitly: "
            + ", ".join(str(path) for path in collisions)
        )


def _maybe_log_wandb(args: argparse.Namespace, metrics: dict[str, Any]) -> None:
    if not args.wandb:
        return
    try:
        try:
            from dotenv import load_dotenv

            # ``find_dotenv`` can raise when this helper is reached through an
            # unusual Slurm/Python entrypoint.  The repository-local path is
            # unambiguous and keeps score-only telemetry consistent with fit jobs.
            load_dotenv(dotenv_path=REPO_ROOT / ".env")
        except Exception:
            pass
        import wandb

        project = args.wandb_project or os.getenv("WANDB_PROJECT")
        if not project:
            raise ValueError("WANDB_PROJECT/--wandb-project is unset")
        run = wandb.init(
            project=project,
            entity=args.wandb_entity or os.getenv("WANDB_ENTITY"),
            name=args.wandb_name,
            group=args.wandb_group,
            mode=args.wandb_mode,
            config={
                "scoring_boundary": SCHEMA_VERSION,
                "run_dir": str(args.run_dir.resolve()),
            },
        )
        scalar_metrics = {
            f"test/{key}": float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and value is not None
        }
        if scalar_metrics:
            run.log(scalar_metrics)
        for key, value in scalar_metrics.items():
            run.summary[key] = value
        run.finish()
    except Exception as exc:
        # Scoring artifacts are already durable. A telemetry outage must not
        # recast a valid scientific result as a failed fit.
        print(f"[WARN] W&B scalar reporting failed: {exc}", file=sys.stderr)


def score_run(
    run_dir: Path,
    data_dir: Path,
    *,
    overwrite: bool = False,
) -> tuple[dict[str, Any], Path, Path]:
    run_dir = Path(run_dir).expanduser().resolve()
    data_dir = Path(data_dir).expanduser().resolve()
    if not run_dir.is_dir():
        raise NotADirectoryError(f"Run directory not found: {run_dir}")
    if not data_dir.is_dir():
        raise NotADirectoryError(f"Data directory not found: {data_dir}")

    manifest_path = run_dir / "fit_manifest.json"
    manifest = _load_json_object(manifest_path)
    if manifest.get("status") != "frozen":
        raise ValueError(
            "Refusing test-label access: fit_manifest.json status must be exactly "
            f"'frozen', found {manifest.get('status')!r}"
        )

    unscored_path = run_dir / PREDICTIONS_NAME
    expected_sha256 = _recorded_prediction_sha256(manifest)
    if not unscored_path.is_file():
        raise FileNotFoundError(f"Required unscored predictions not found: {unscored_path}")
    observed_sha256 = _sha256_file(unscored_path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"SHA256 mismatch for {unscored_path}: expected {expected_sha256}, "
            f"observed {observed_sha256}"
        )

    # These validation steps intentionally precede the first read of test labels.
    unscored = _load_and_validate_unscored(unscored_path)
    _refuse_existing_outputs(run_dir, overwrite)
    label_path, train_path, scoring_source = _resolve_scoring_sources(
        manifest, data_dir
    )
    scored = _attach_test_labels(unscored, label_path)
    test_year = _require_test_year(scored)
    scored = _add_novelty(scored, train_path)
    metrics = prediction_metrics(scored)

    subgroups: dict[str, Any] = {
        "tester": _subgroup_metrics(scored, "parent2"),
    }
    if "novel_hybrid" in scored:
        subgroups["novel_hybrid"] = _subgroup_metrics(scored, "novel_hybrid")

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "scored",
        "role": "post_selection_test",
        "test_year": test_year,
        **metrics,
        "subgroups": subgroups,
        "source": {
            "fit_manifest": "fit_manifest.json",
            "fit_manifest_sha256": _sha256_file(manifest_path),
            **scoring_source,
        },
        "artifacts": {
            "test_predictions_unscored": {
                "path": PREDICTIONS_NAME,
                "sha256": observed_sha256,
            }
        },
    }
    predictions_path, metrics_path = _write_outputs(
        scored,
        payload,
        run_dir,
        overwrite=overwrite,
    )
    return payload, predictions_path, metrics_path


def load_verified_existing_score(run_dir: Path) -> tuple[dict[str, Any], Path, Path]:
    """Verify a durable score without reopening targets, for telemetry replay."""
    run_dir = Path(run_dir).expanduser().resolve()
    metrics_path = run_dir / METRICS_NAME
    payload = _load_json_object(metrics_path)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported existing score schema: {payload.get('schema_version')!r}"
        )
    if payload.get("status") != "scored" or payload.get("test_year") != 2024:
        raise ValueError(f"Existing score is not a completed 2024 result: {metrics_path}")
    if payload.get("role") != "post_selection_test":
        raise ValueError(f"Existing score is not post-selection test scoring: {metrics_path}")

    manifest_path = run_dir / "fit_manifest.json"
    source = payload.get("source")
    if not isinstance(source, dict):
        raise ValueError(f"Existing score lacks source provenance: {metrics_path}")
    if source.get("fit_manifest_sha256") != _sha256_file(manifest_path):
        raise ValueError(f"Existing score fit-manifest checksum mismatch: {metrics_path}")

    artifacts = payload.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    prediction_record = artifacts.get("test_predictions")
    prediction_record = prediction_record if isinstance(prediction_record, dict) else {}
    if prediction_record.get("path") != SCORED_PREDICTIONS_NAME:
        raise ValueError(
            f"Existing score must record {SCORED_PREDICTIONS_NAME!r}: {metrics_path}"
        )
    predictions_path = run_dir / SCORED_PREDICTIONS_NAME
    if prediction_record.get("sha256") != _sha256_file(predictions_path):
        raise ValueError(f"Existing scored-prediction checksum mismatch: {metrics_path}")
    return payload, predictions_path, metrics_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Attach y_test labels to a verified frozen kernel fit and score it."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--report-existing",
        action="store_true",
        help="Verify an existing score and replay only its W&B telemetry; do not reopen targets.",
    )
    parser.add_argument("--wandb", action="store_true", help="Report scalar metrics to W&B.")
    parser.add_argument("--wandb-project", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-name", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument(
        "--wandb-mode",
        type=str,
        default=os.getenv("WANDB_MODE", "online"),
        choices=["online", "offline", "disabled"],
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.report_existing:
        if args.overwrite:
            raise ValueError("--report-existing and --overwrite are mutually exclusive")
        metrics, predictions_path, metrics_path = load_verified_existing_score(
            args.run_dir
        )
    else:
        metrics, predictions_path, metrics_path = score_run(
            args.run_dir,
            args.data_dir,
            overwrite=args.overwrite,
        )
    _maybe_log_wandb(args, metrics)
    print(f"[INFO] Test env_avg_pearson: {metrics['env_avg_pearson']}")
    print(f"[INFO] Test env_weighted_pearson: {metrics['env_weighted_pearson']}")
    action = "Verified existing" if args.report_existing else "Wrote"
    print(f"[INFO] {action} {predictions_path}")
    print(f"[INFO] {action} {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
