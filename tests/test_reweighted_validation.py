import numpy as np

from scripts.reweighted_validation import density_ratio_weights, ess, verdict
from scripts.year_ahead_panel import ENV_PAIRS


def test_weights_favour_pool_environments_that_look_like_the_target():
    rng = np.random.default_rng(0)
    target = rng.normal(loc=2.0, size=(40, 3))
    alike, unlike = rng.normal(loc=2.0, size=(40, 3)), rng.normal(loc=-2.0, size=(40, 3))
    w, auc = density_ratio_weights(np.vstack([alike, unlike]), target)
    assert np.median(w[:40]) > 20 * np.median(w[40:])
    assert 0.5 < auc < 0.9  # the pool is half target-like, so the classifier separates it only partly
    assert ess(np.ones(10)) == 10.0 and ess(np.r_[1.0, np.zeros(9)]) == 1.0


def test_verdict_rules_only_on_years_whose_same_year_ceiling_is_high():
    good = {"rho": 0.8, "ess": {"0.5": 20.0}, "env_agree": len(ENV_PAIRS)}
    bad = {"rho": 0.1, "ess": {"0.5": 20.0}, "env_agree": 0}
    assert verdict({2018: good, 2020: bad, 2022: good}, {2018: 0.83, 2020: 0.42, 2022: 0.97}) == ("PASS", [2018, 2022])
    assert verdict({2018: bad, 2020: good, 2022: good}, {2018: 0.83, 2020: 0.42, 2022: 0.97})[0] == "FAIL"
    degenerate = {**good, "ess": {"0.5": 2.0}}
    assert verdict({2018: degenerate, 2022: good}, {2018: 0.83, 2022: 0.97})[0] == "FAIL"
    assert verdict({2020: good}, {2020: 0.42})[0] == "UNINFORMATIVE"
