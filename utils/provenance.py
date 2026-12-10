"""Run provenance: which code ran, on which rows, and whether 2024 labels were read.

The paper has to say, for every number, what data trained the model, what chose
its checkpoint, and whether the 2024 labels had been seen. These helpers write
that down at run time instead of reconstructing it from job logs afterwards.

data_use.json in a run's checkpoint directory holds a 'training' section written
by scripts/train.py and an 'evaluations' list that scripts/eval.py appends to.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_USE_SCHEMA = "data-use/v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_state(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Commit, branch and whether tracked files differ from it. None fields if git is unavailable."""

    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True,
                                 text=True, timeout=30, check=True)
        except (OSError, subprocess.SubprocessError):
            return None
        # rstrip only: porcelain lines start with a status column that may be a space
        return out.stdout.rstrip()

    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if status is None else bool(status),
        "dirty_files": None if not status else [line[3:] for line in status.splitlines()][:50],
    }


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: str | Path, *, hash_contents: bool = True) -> dict[str, Any]:
    path = Path(path)
    record: dict[str, Any] = {"path": str(path.resolve())}
    if path.exists():
        record["bytes"] = path.stat().st_size
        if hash_contents:
            record["sha256"] = sha256_file(path)
    else:
        record["missing"] = True
    return record


def invocation() -> dict[str, Any]:
    slurm = {key: os.environ[key] for key in ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
                                               "SLURM_JOB_NODELIST") if key in os.environ}
    return {"argv": list(sys.argv), "cwd": os.getcwd(), "slurm": slurm}


def split_summary(dataset: Any) -> dict[str, Any] | None:
    """Rows, environments, years and hybrids of one GxE_Dataset split."""
    if dataset is None:
        return None
    meta = getattr(dataset, "meta", None)
    summary: dict[str, Any] = {
        "split": getattr(dataset, "split", None),
        "source_files": getattr(dataset, "source_files", None),
        "n_rows": int(len(dataset)),
    }
    if meta is not None:
        summary.update({
            "n_envs": int(meta["Env"].nunique()),
            "envs": sorted(map(str, meta["Env"].unique())),
            "years": sorted(int(year) for year in meta["Year"].unique()),
            "n_hybrids": int(meta["Hybrid"].nunique()),
            "n_parent1": int(meta["parent1"].nunique()),
            "n_testers": int(meta["parent2"].nunique()),
        })
    for attribute in ("env_input_info", "backtest_info", "proxy_info"):
        value = getattr(dataset, attribute, None)
        if value:
            summary[attribute] = value
    return summary


def any_split_reads_test_labels(*datasets: Any) -> bool:
    """True if any of these splits loaded y_test.csv."""
    for dataset in datasets:
        files = getattr(dataset, "source_files", None) or {}
        if str(files.get("y", "")).endswith("y_test.csv"):
            return True
    return False


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n")
    tmp.replace(path)
    return path


def write_training_record(checkpoint_dir: str | Path, training: dict[str, Any]) -> Path:
    """Start data_use.json for a new run; any earlier record in the directory is replaced."""
    payload = {
        "schema": DATA_USE_SCHEMA,
        "created_utc": utc_now(),
        "git": git_state(),
        "invocation": invocation(),
        "training": training,
        "evaluations": [],
    }
    return write_json(Path(checkpoint_dir) / "data_use.json", payload)


def record_or_warn(writer, *args: Any, **kwargs: Any) -> Path | None:
    """Call a record writer; on failure print a warning instead of killing a GPU job.

    A missing data_use.json is a provenance gap to fix afterwards, not a reason to
    lose a multi-node run (one failed task kills the whole srun step).
    """
    try:
        return writer(*args, **kwargs)
    except Exception as error:  # noqa: BLE001 - provenance must never abort training
        import traceback
        print(f"[WARNING] data_use.json not written ({type(error).__name__}: {error}); "
              "this run's data use must be reconstructed by hand", flush=True)
        traceback.print_exc()
        return None


def append_evaluation_record(checkpoint_dir: str | Path, evaluation: dict[str, Any]) -> Path:
    """Add one evaluation to data_use.json, creating a stub if training predates the record."""
    path = Path(checkpoint_dir) / "data_use.json"
    if path.exists():
        payload = json.loads(path.read_text())
    else:
        payload = {"schema": DATA_USE_SCHEMA, "created_utc": utc_now(), "training": None,
                   "note": "run trained before data_use.json existed; training section unknown",
                   "evaluations": []}
    payload.setdefault("evaluations", []).append({
        "recorded_utc": utc_now(),
        "git": git_state(),
        "invocation": invocation(),
        **evaluation,
    })
    return write_json(path, payload)
