"""Manifests for results folders: which commit, command and input files produced them.

scripts/score_predictions.py, scripts/reference_baselines.py and scripts/average_checkpoints.py
write a manifest.json next to their outputs with these helpers.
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
