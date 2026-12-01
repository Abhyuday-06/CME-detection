import numpy as np

from kp_benchmark.metrics import (block_bootstrap_rmse_diff, regression_metrics,
                                  skill_vs_persistence, storm_metrics)


def test_persistence_has_zero_skill():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 9, 200)
    persist = y + rng.normal(0, 1, 200)
    assert skill_vs_persistence(y, persist, persist) == 0.0


def test_perfect_prediction():
    y = np.array([1.0, 2.0, 5.3, 6.0, 3.0, 7.7])
    assert regression_metrics(y, y)["rmse"] == 0.0
    assert storm_metrics(y, y)["hss"] == 1.0


def test_hss_hand_computed():
    # a=2 hits, b=1 false alarm, c=1 miss, d=4 correct negatives
    y = np.array([6, 6, 6, 1, 1, 1, 1, 1], float)
    p = np.array([6, 6, 1, 6, 1, 1, 1, 1], float)
    s = storm_metrics(y, p)
    a, b, c, d = 2, 1, 1, 4
    expected = 2 * (a * d - b * c) / ((a + c) * (c + d) + (a + b) * (b + d))
    assert (s["hits"], s["false_alarms"], s["misses"], s["correct_negatives"]) == (a, b, c, d)
    assert np.isclose(s["hss"], expected)
    assert np.isclose(s["pod"], 2 / 3) and np.isclose(s["far"], 1 / 3)


def test_bootstrap_self_difference_is_zero():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 9, 500)
    p = y + rng.normal(0, 0.5, 500)
    r = block_bootstrap_rmse_diff(y, p, p, n=200)
    assert r["ci_low"] == 0.0 and r["ci_high"] == 0.0 and r["diff"] == 0.0
