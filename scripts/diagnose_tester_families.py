#!/usr/bin/env python3
"""How models rank new hybrids within and between tester families on the year-ahead folds.

Diagnostic for DEVELOPMENT_PLAN.md (2026-12-16, "Within-family line ranking"). New hybrids of
fold year Y are grouped by tester (a family = one tester's new crosses). Models: the frozen
recipe's checkpoint-and-seed average (job 6180656), PARaBra, and the step-1 panel's ridge,
ridge + het, Gaussian-kernel ridge, het alone and tester mean, recomputed year-ahead.

  D1  within-family accuracy: macro env-PCC among one family's new crosses, over environments
      with at least MIN_CELL of them; families with at least MIN_FAMILY new hybrids.
  D2  between-family accuracy: env-PCC over all new hybrids when each prediction is replaced by
      its family's mean prediction in that environment.
  D3  where predictions vary: share of the within-environment variance of z-scored predictions
      that lies between families (eta squared); the same for the observed yields.
  D4  agreement within families: Pearson r between two models' predictions within an
      (environment, family) cell, averaged over cells.
  D5  within-family accuracy of the transformer's seed average at each fixed epoch.

History only: reads X_train / y_train and saved fold predictions, never 2024.

    python scripts/diagnose_tester_families.py --output-dir data/results/tester_family_diagnostic/v1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.analyze_full_data import zscore_average  # noqa: E402
from scripts.year_ahead_panel import load_history, predict_panel  # noqa: E402
from utils.provenance import git_state, invocation, utc_now, write_json  # noqa: E402
from utils.scoring import safe_pcc  # noqa: E402

FOLDS = {"fwd_2018": 2018, "fwd_2020": 2020, "fwd_2022": 2022}
JOB = "6180656"
SEEDS = (1, 2, 3)
EPOCHS = list(range(25, 401, 25))
PANEL_MODELS = {"ridge": "ridge_l1", "ridge_het": "ridge_het_w1", "gauss_ridge": "rbf_t1",
                "het_only": "het_only", "tester_mean": "tester_mean"}
MODELS = ["transformer", "parabra", *PANEL_MODELS]
MIN_FAMILY = 30   # new hybrids in a family
MIN_CELL = 10     # new hybrids of the family in one environment
RESULTS = REPO / "data" / "results"


def cells(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """One row per (Env, Hybrid): plot replicates averaged, as the shared scorer does."""
    return frame.groupby(["Env", "Hybrid", "tester"], as_index=False)[columns].mean()


def within_family(pairs: pd.DataFrame, families: list[str], pred: str) -> pd.DataFrame:
    """Per-family macro env-PCC of one prediction column among the family's new crosses."""
    out = []
    for family in families:
        part = pairs[pairs["tester"] == family]
        rs = [safe_pcc(g["y"].to_numpy(), g[pred].to_numpy())
              for _, g in part.groupby("Env") if len(g) >= MIN_CELL]
        out.append({"tester": family, "n_hybrids": part["Hybrid"].nunique(), "n_envs": len(rs),
                    "pcc": float(np.mean(np.nan_to_num(rs))) if rs else np.nan})
    return pd.DataFrame(out)


def between_family(pairs: pd.DataFrame, pred: str) -> float:
    """Macro env-PCC when each prediction is its family's mean prediction in the environment."""
    family_mean = pairs.groupby(["Env", "tester"])[pred].transform("mean")
    rs = [safe_pcc(g["y"].to_numpy(), family_mean[g.index].to_numpy()) for _, g in pairs.groupby("Env")]
    return float(np.mean(np.nan_to_num(rs)))


def between_share(pairs: pd.DataFrame, column: str) -> float:
    """Mean over environments of the between-family share of within-env variance (eta squared)."""
    shares = []
    for _, g in pairs.groupby("Env"):
        z = (g[column] - g[column].mean()) / g[column].std(ddof=0)
        if not np.isfinite(z).all() or g["tester"].nunique() < 2:
            continue
        family = z.groupby(g["tester"])
        shares.append(float((family.count() * family.mean() ** 2).sum() / (z ** 2).sum()))
    return float(np.mean(shares)) if shares else np.nan


def agreement(pairs: pd.DataFrame, families: list[str], a: str, b: str) -> float:
    """Mean within-(environment, family) Pearson r between two models' predictions."""
    rs = [safe_pcc(g[a].to_numpy(), g[b].to_numpy())
          for (_, family), g in pairs.groupby(["Env", "tester"]) if family in families and len(g) >= MIN_CELL]
    return float(np.mean(np.nan_to_num(rs)))


def transformer_by_epoch(fold: str, keys: pd.DataFrame) -> dict[int, pd.Series]:
    """The transformer's seed average at each fixed epoch, aligned to keys (Env, Hybrid)."""
    out = {}
    for epoch in EPOCHS:
        frames = []
        for seed in SEEDS:
            run = (REPO / "logs" / "ckpt_ids" / f"checkpoint_dir_{JOB}_s{seed}l{seed}_{fold}.txt").read_text().strip()
            path = REPO / run / "backtest" / f"outer_oof_predictions_epoch_{epoch:04d}.csv"
            frames.append(pd.read_csv(path, usecols=["Env", "Hybrid", "Pred"]))
        averaged = zscore_average(frames)
        out[epoch] = keys.merge(averaged, on=["Env", "Hybrid"], how="left")["Pred"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/maize_data_2014-2023_vs_2024_v2")
    parser.add_argument("--output-dir", default="data/results/tester_family_diagnostic/v1")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, names, M, env_x = load_history(Path(args.data_dir))
    D = 4 * M * (1 - M)
    parabra = pd.read_csv(RESULTS / "parabra_year_ahead" / "v1" / "predictions.csv.gz")
    d1, d2, d3, d4, d5 = [], [], [], [], []
    for fold, year in FOLDS.items():
        train, held = rows[rows["year"] < year], rows[rows["year"] == year].reset_index(drop=True)
        new = ~held["Hybrid"].isin(set(train["Hybrid"]))
        panel = predict_panel(train, held, names, M, D, env_x)
        for name, model in PANEL_MODELS.items():
            held[name] = panel[model]
        transformer = pd.read_csv(RESULTS / "forward_runs" / JOB / f"transformer_{fold}.csv.gz")
        held = held.merge(transformer.rename(columns={"Pred": "transformer"}), on=["Env", "Hybrid"], how="left")
        held = held.merge(parabra.loc[parabra["year"] == year, ["Env", "Hybrid", "Pred"]]
                          .rename(columns={"Pred": "parabra"}), on=["Env", "Hybrid"], how="left")
        if held[MODELS].isna().any().any():
            raise SystemExit(f"{fold}: a held-out row has no prediction")
        pairs = cells(held[new.to_numpy()], ["y", *MODELS])
        sizes = pairs.groupby("tester")["Hybrid"].nunique()
        families = sorted(sizes[sizes >= MIN_FAMILY].index)
        seen = set(train["tester"])

        for name in MODELS:
            table = within_family(pairs, families, name).assign(fold=fold, model=name)
            d1.append(table.assign(tester_seen=table["tester"].isin(seen)))
            if len(families) > 1:
                d2.append({"fold": fold, "model": name, "between_family_pcc": between_family(pairs, name)})
                d3.append({"fold": fold, "column": name, "between_share": between_share(pairs, name)})
        if len(families) > 1:
            d3.append({"fold": fold, "column": "observed yield", "between_share": between_share(pairs, "y")})
        for a, b in (("transformer", "ridge"), ("transformer", "parabra"), ("ridge", "parabra"),
                     ("transformer", "het_only"), ("ridge", "het_only")):
            d4.append({"fold": fold, "pair": f"{a} ~ {b}", "within_family_r": agreement(pairs, families, a, b)})

        keys = pairs[["Env", "Hybrid"]]
        for epoch, pred in transformer_by_epoch(fold, keys).items():
            table = within_family(pairs.assign(epoch_pred=pred.to_numpy()), families, "epoch_pred")
            weights = table["n_hybrids"] / table["n_hybrids"].sum()
            d5.append({"fold": fold, "epoch": epoch, "within_family_pcc": float((weights * table["pcc"]).sum())})
        print(f"[INFO] {fold}: {len(pairs):,} new-hybrid cells, families {families}", flush=True)

    d1 = pd.concat(d1, ignore_index=True)
    d2, d3, d4, d5 = (pd.DataFrame(d2), pd.DataFrame(d3), pd.DataFrame(d4), pd.DataFrame(d5))
    for name, table in (("within_family", d1), ("between_family", d2), ("between_share", d3),
                        ("agreement", d4), ("within_family_by_epoch", d5)):
        table.to_csv(out / f"{name}.csv", index=False)
    write_json(out / "manifest.json", {"created_utc": utc_now(), "git": git_state(), "invocation": invocation(),
                                       "settings": {"min_family": MIN_FAMILY, "min_cell": MIN_CELL, "job": JOB}})

    pd.set_option("display.width", 220)
    print("\nD1 within-family macro env-PCC (new hybrids):")
    print(d1.pivot_table(index=["fold", "tester", "tester_seen", "n_hybrids"], columns="model", values="pcc")[MODELS]
          .round(3).to_string())
    weighted = (d1.assign(w=d1["n_hybrids"]).groupby(["fold", "model"])
                .apply(lambda g: np.average(g["pcc"], weights=g["w"]), include_groups=False).unstack()[MODELS])
    print("\nD1 hybrid-weighted over families:")
    print(weighted.round(3).to_string())
    print("\nD2 between-family env-PCC (family-mean predictions):")
    print(d2.pivot(index="fold", columns="model", values="between_family_pcc")[MODELS].round(3).to_string())
    print("\nD3 between-family share of within-env variance:")
    print(d3.pivot(index="fold", columns="column", values="between_share")[[*MODELS, "observed yield"]]
          .round(3).to_string())
    print("\nD4 within-family agreement between models:")
    print(d4.pivot(index="pair", columns="fold", values="within_family_r").round(3).to_string())
    print("\nD5 transformer within-family PCC by epoch (seed average):")
    print(d5.pivot(index="epoch", columns="fold", values="within_family_pcc").round(3).to_string())
    print(f"\n[INFO] wrote {out}")


if __name__ == "__main__":
    main()
