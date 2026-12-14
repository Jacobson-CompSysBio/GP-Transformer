import numpy as np
import pandas as pd

from scripts.cohort_ridge_baseline import ridge_predict
from scripts.year_ahead_panel import ENV_PAIRS, analyze, predict_panel, verdict


def synthetic_history(seed=0):
    rng = np.random.default_rng(seed)
    names = pd.Index(sorted(f"L{i}/T{j}" for i in range(40) for j in range(2)))
    M = rng.choice([0.0, 0.5, 1.0], size=(len(names), 50))
    envs = [f"S{k}_2014" for k in range(12)] + [f"S{k}_2015" for k in range(4)]
    env_x = pd.DataFrame(rng.normal(size=(len(envs), 15)), index=envs)
    het = pd.Series((4 * M * (1 - M)).mean(axis=1), index=names)
    rows = []
    for env in envs:
        year = int(env.split("_")[1])
        pool = names[: len(names) // 2] if year == 2014 else names
        for hybrid in rng.choice(pool, size=30, replace=False):
            rows.append({"Env": env, "Hybrid": hybrid, "year": year, "site": env.split("_")[0]})
    rows = pd.DataFrame(rows)
    rows["het"] = rows["Hybrid"].map(het)
    rows["y"] = rng.normal(size=len(rows)) + 3 * rows["het"]
    rows["line"] = rows["Hybrid"].str.split("/").str[0]
    rows["tester"] = rows["Hybrid"].str.split("/").str[1]
    return rows, names, M, env_x


def test_panel_ridge_matches_cohort_ridge_and_every_prediction_is_finite():
    rows, names, M, env_x = synthetic_history()
    train, held = rows[rows["year"] == 2014], rows[rows["year"] == 2015]
    preds = predict_panel(train, held, names, M, 4 * M * (1 - M), env_x)

    yc = train["y"] - train.groupby("Env")["y"].transform("mean")
    t = yc.groupby(train["Hybrid"]).mean()
    G = M - M[names.get_indexer(t.index)].mean(axis=0)
    held_hybrids = held["Hybrid"].unique()
    expected = pd.Series(ridge_predict(G, names, t.index, t.to_numpy(), held_hybrids, 1.0), index=held_hybrids)
    np.testing.assert_allclose(preds["ridge_l1"], held["Hybrid"].map(expected).to_numpy(), rtol=1e-8, atol=1e-10)
    assert len(preds) == 26 and set(ENV_PAIRS) | set(ENV_PAIRS.values()) <= set(preds)
    assert all(np.isfinite(p).all() and p.shape == (len(held),) for p in preds.values())


def synthetic_per_env(reverse_targets: bool, seed=0):
    rng = np.random.default_rng(seed)
    models = sorted(set(ENV_PAIRS) | set(ENV_PAIRS.values()) | {f"g{i}" for i in range(10)})
    quality = pd.Series(np.linspace(0.0, 0.4, len(models)), index=rng.permutation(models))
    rows = []
    for year in (2015, 2016, 2018, 2020, 2022):
        q = -quality if reverse_targets and year >= 2018 else quality
        for env in range(20):
            for model in models:
                rows.append({"year": year, "subset": "new", "Env": f"E{env}_{year}", "n": 30, "model": model,
                             "pcc": q[model] + rng.normal(scale=0.02)})
    return pd.DataFrame(rows)


def test_verdict_passes_when_years_agree_and_fails_when_targets_reverse():
    years = {"new_panel": [2015, 2016, 2018, 2020, 2022], "extra": []}
    agree = analyze(synthetic_per_env(False), years, n_splits=20, n_boot=50)
    assert sorted(agree["targets"]) == [2018, 2020, 2022]
    assert agree["targets"][2020]["validation_years"] == [2015, 2016, 2018]
    assert all(t["rho"] > 0.9 and t["ceiling_rho"] > 0.9 for t in agree["targets"].values())
    assert agree["env_agree"] == agree["env_cases"] == 3 * len(ENV_PAIRS)
    assert verdict(agree) == "PASS"

    reverse = analyze(synthetic_per_env(True), years, n_splits=20, n_boot=50)
    assert reverse["targets"][2018]["rho"] < 0
    assert verdict(reverse) == "FAIL"
