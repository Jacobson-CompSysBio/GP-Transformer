#!/usr/bin/env python3
"""Label-free follow-ups to the LEO split x initialization test (DEVELOPMENT_PLAN.md, 2026-12-11).

A. What each frozen LEO split removes from training (2014-2023 rows), described against
   the 2024 hybrids by name only: years, sites, rows, and the 2024 lines (parent1) and
   testers (parent2) whose training rows go to validation.
B. How each checkpoint's 2024 predictions relate to label-free references, per epoch:
   within-env correlation with heterozygosity (the het_only reference, linear in het
   within an environment), with additive marker ridge, with the same run at epoch 150,
   and with the other runs at the same epoch. New and known hybrids separately.

Neither part reads a 2024 yield: Part B replaces the observed yield with a reference
prediction before calling the scorer, so the scorer's "PCC" is an agreement measure.

    python scripts/diagnose_split_init.py --job 6135835
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from utils.data_integrity import extract_hybrid_series  # noqa: E402
from utils.dataset import split_hybrid_parents  # noqa: E402
from utils.scoring import prediction_metrics  # noqa: E402

DATA = REPO / "data" / "maize_data_2014-2023_vs_2024_v2"
REFERENCES = REPO / "data" / "results" / "reference_baselines" / "v1" / "2024"
CELLS = [(1, 1), (3, 1), (1, 3), (3, 3)]


def site(env: pd.Series) -> pd.Series:
    return env.str.rsplit("_", n=1).str[0]


def load_ids(path: Path, source: str) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=["id", "Env"])
    frame["Hybrid"] = extract_hybrid_series(frame["id"], frame["Env"], source=source)
    frame["parent1"], frame["parent2"] = split_hybrid_parents(frame["Hybrid"])
    frame["Year"] = frame["Env"].str.rsplit("_", n=1).str[1].astype(int)
    frame["site"] = site(frame["Env"])
    return frame


def part_a(frozen: dict) -> pd.DataFrame:
    train = load_ids(DATA / "X_train.csv", "X_train")
    test = load_ids(DATA / "X_test.csv", "X_test")
    train = train[train["Year"] < 2024]
    known = set(train["Hybrid"])
    new24 = test[~test["Hybrid"].isin(known)]
    lines24, testers24, sites24 = set(new24["parent1"]), set(new24["parent2"]), set(test["site"])
    known24 = set(test["Hybrid"]) & known
    rows = []
    for seed, info in sorted(frozen["leo"]["per_seed"].items(), key=lambda kv: int(kv[0])):
        val_envs = set(info["val_envs"])
        held = train["Env"].isin(val_envs)
        kept = train[~held]
        lost = train[held]
        line_rows = train["parent1"].isin(lines24)
        tester_rows = train["parent2"].isin(testers24)
        line_share_lost = (lost["parent1"].isin(lines24).sum() / max(1, line_rows.sum()))
        lines_gone = len(lines24 & set(train.loc[line_rows, "parent1"])) - len(lines24 & set(kept["parent1"]))
        tester_share_lost = lost["parent2"].isin(testers24).sum() / max(1, tester_rows.sum())
        known24_gone = len(known24) - len(known24 & set(kept["Hybrid"]))
        years = lost.drop_duplicates("Env")["Year"].value_counts().sort_index()
        rows.append({
            "leo_seed": int(seed),
            "val_envs": len(val_envs),
            "val_rows": int(held.sum()),
            "val_envs_2022_2023": int(years.reindex([2022, 2023]).fillna(0).sum()),
            "val_env_years": " ".join(f"{y}:{n}" for y, n in years.items()),
            "val_envs_at_2024_sites": int(lost.drop_duplicates("Env")["site"].isin(sites24).sum()),
            "val_rows_at_2024_sites": int(lost["site"].isin(sites24).sum()),
            "share_of_2024_new_line_rows_held_out": round(float(line_share_lost), 4),
            "2024_new_lines_with_no_training_rows_left": int(lines_gone),
            "share_of_2024_tester_rows_held_out": round(float(tester_share_lost), 4),
            "2024_known_hybrids_with_no_training_rows_left": int(known24_gone),
        })
    table = pd.DataFrame(rows)
    table.attrs["context"] = {
        "train_rows_2014_2023": len(train), "test_2024_hybrids": int(test["Hybrid"].nunique()),
        "test_2024_new_hybrids": int(new24["Hybrid"].nunique()),
        "test_2024_new_lines": len(lines24), "test_2024_testers": len(testers24),
        "train_rows_with_a_2024_new_line": int(train["parent1"].isin(lines24).sum()),
    }
    return table


def agreement(model: pd.DataFrame, reference: pd.DataFrame) -> float:
    """Macro within-env PCC between two prediction sets on the same rows (no yields)."""
    joined = model[["Env", "Hybrid", "Pred"]].merge(
        reference[["Env", "Hybrid", "Pred"]].rename(columns={"Pred": "Actual"}), on=["Env", "Hybrid"])
    return prediction_metrics(joined)[0]["env_pcc"]


def part_b(job: str) -> pd.DataFrame:
    refs = {name: pd.read_csv(REFERENCES / f"{name}.csv.gz", usecols=["Env", "Hybrid", "Pred"])
            for name in ("het_only", "ridge")}
    preds: dict[tuple, pd.DataFrame] = {}
    for seed, leo in CELLS:
        run_dir = Path((REPO / "logs" / "ckpt_ids" / f"checkpoint_dir_{job}_s{seed}l{leo}.txt").read_text().strip())
        stem = REPO / "data" / "results" / run_dir.name
        files = {"recipe": Path(f"{stem}_scored_predictions.csv")}
        files.update({int(p.name.split("_epoch_")[1][:4]): p
                      for p in stem.parent.glob(f"{run_dir.name}_epoch_*_scored_predictions.csv")})
        for epoch, path in files.items():
            frame = pd.read_csv(path, usecols=["Env", "Hybrid", "Pred", "novel_hybrid"])
            preds[(seed, leo, epoch)] = frame
    rows = []
    for (seed, leo, epoch), frame in preds.items():
        anchor = preds.get((seed, leo, 150))
        for subset, mask in (("new", frame["novel_hybrid"].astype(bool)), ("known", ~frame["novel_hybrid"].astype(bool))):
            sub = frame[mask]
            row = {"cell": f"{seed}:{leo}", "epoch": epoch, "subset": subset,
                   "r_het": agreement(sub, refs["het_only"]), "r_ridge": agreement(sub, refs["ridge"]),
                   "r_epoch150": agreement(sub, anchor) if anchor is not None else np.nan}
            rows.append(row)
    table = pd.DataFrame(rows)
    # agreement between runs at the same checkpoint epoch
    between = []
    epochs = sorted({e for (_, _, e) in preds if isinstance(e, int)})
    for epoch in epochs:
        for subset in ("new", "known"):
            values = []
            for a, b in itertools.combinations(CELLS, 2):
                fa, fb = preds.get((*a, epoch)), preds.get((*b, epoch))
                if fa is None or fb is None:
                    continue
                mask = fa["novel_hybrid"].astype(bool) if subset == "new" else ~fa["novel_hybrid"].astype(bool)
                values.append(agreement(fa[mask], fb))
            between.append({"epoch": epoch, "subset": subset, "n_pairs": len(values),
                            "mean_r_between_runs": float(np.mean(values)) if values else np.nan,
                            "min_r_between_runs": float(np.min(values)) if values else np.nan})
    table.attrs["between"] = pd.DataFrame(between)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--job", required=True)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    out = Path(args.output_dir or REPO / "data" / "results" / "split_init" / args.job / "diagnostics")
    out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((REPO / "configs" / "evaluation_split_v1.json").read_text())

    a = part_a(frozen)
    a.to_csv(out / "split_composition.csv", index=False)
    print("== A. what each LEO split removes from training ==")
    print(json.dumps(a.attrs["context"]))
    print(a.set_index("leo_seed").T.to_string())

    b = part_b(args.job)
    b.to_csv(out / "prediction_agreement.csv", index=False)
    b.attrs["between"].to_csv(out / "between_run_agreement.csv", index=False)
    pd.set_option("display.width", 200)
    for subset in ("new", "known"):
        sub = b[b.subset == subset].copy()
        sub["epoch"] = sub["epoch"].astype(str)
        print(f"\n== B. {subset} hybrids: within-env r of predictions with het / ridge / own epoch 150 ==")
        for metric in ("r_het", "r_ridge", "r_epoch150"):
            pivot = sub.pivot_table(index="epoch", columns="cell", values=metric)
            order = sorted(pivot.index, key=lambda e: (e == "recipe", int(e) if e.isdigit() else 0))
            print(f"-- {metric}")
            print(pivot.reindex(order)[[f"{s}:{l}" for s, l in CELLS]].round(3).to_string())
    print("\n== B. agreement between the four runs at the same epoch ==")
    print(b.attrs["between"].pivot_table(index="epoch", columns="subset",
                                         values="mean_r_between_runs").round(3).to_string())
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
