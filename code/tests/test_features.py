import numpy as np
import pandas as pd

from kp_benchmark.features import (FEATURE_COLS, build_frame, fit_scaler, kp_known,
                                   make_windows, split_by_time, tabular_features)


def _synthetic_omni(start="2022-12-20", hours=24 * 30, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    block = (np.arange(hours) + idx[0].hour) // 3
    return pd.DataFrame({
        "b_mag": rng.uniform(2, 20, hours),
        "by_gsm": rng.normal(0, 4, hours),
        "bz_gsm": rng.normal(0, 4, hours),
        "temp": rng.uniform(2e4, 5e5, hours),
        "density": rng.uniform(1, 20, hours),
        "speed": rng.uniform(300, 800, hours),
        "kp": block.astype(float),   # Kp equals its global block number
    }, index=idx)


def test_kp_known_never_uses_incomplete_block():
    omni = _synthetic_omni()
    known = kp_known(omni["kp"])
    block = omni["kp"].values
    # block containing t+1
    next_block = np.append(block[1:], block[-1] + 1)
    ok = ~np.isnan(known.values)
    assert ok.sum() > 0
    assert np.all(known.values[ok] < next_block[ok])
    # it is the most recent completed block, not something older
    assert np.all(known.values[ok] == next_block[ok] - 1)


def test_newell_zero_without_field_and_grows_southward():
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    omni = pd.DataFrame({"b_mag": [0, 5, 5], "by_gsm": [0, 0, 0], "bz_gsm": [0, -2, -5],
                         "temp": [1e5] * 3, "density": [5] * 3, "speed": [400] * 3,
                         "kp": [1.0] * 3}, index=idx)
    f = build_frame(omni)
    assert f["newell"].iloc[0] == 0
    assert f["newell"].iloc[2] > f["newell"].iloc[1] > 0


def test_split_purges_train_targets_past_boundary():
    f = build_frame(_synthetic_omni(start="2022-12-20", hours=24 * 30))
    X, Y, persist, t_index, _ = make_windows(f, FEATURE_COLS)
    masks = split_by_time(t_index, train_end="2022-12-31 23:00", val_end="2023-01-10 23:00")
    t = pd.DatetimeIndex(t_index)
    assert masks["train"].any() and masks["val"].any() and masks["test"].any()
    assert (t[masks["train"]] + pd.Timedelta(hours=6)).max() <= pd.Timestamp("2022-12-31 23:00", tz="UTC")
    assert (t[masks["val"]] + pd.Timedelta(hours=6)).max() <= pd.Timestamp("2023-01-10 23:00", tz="UTC")
    assert not (masks["train"] & masks["val"]).any()
    assert not (masks["val"] & masks["test"]).any()


def test_windows_targets_and_persistence():
    f = build_frame(_synthetic_omni())
    X, Y, persist, t_index, t_pos = make_windows(f, FEATURE_COLS, lookback=24, horizons=(1, 3, 6))
    assert X.shape[1:] == (24, len(FEATURE_COLS))
    kp = f["kp"].values
    np.testing.assert_array_equal(Y[:, 0], kp[t_pos + 1])
    np.testing.assert_array_equal(Y[:, 2], kp[t_pos + 6])
    np.testing.assert_array_equal(persist, f["kp_known"].values[t_pos])
    # last window row is the issue row
    col = FEATURE_COLS.index("speed")
    np.testing.assert_allclose(X[:, -1, col], f["speed"].values[t_pos], rtol=1e-6)


def test_scaler_uses_train_only():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 24, 3)).astype(np.float32)
    X[80:] += 50.0
    sc = fit_scaler(X[:80])
    np.testing.assert_allclose(sc.mean_, X[:80].reshape(-1, 3).mean(axis=0), rtol=1e-5)


def test_rolling_features_are_causal():
    f = build_frame(_synthetic_omni())
    tab_a = tabular_features(f)
    g = f.copy()
    cut = 300
    g.iloc[cut + 1:, :] = g.iloc[cut + 1:, :] * 3.0 + 7.0
    tab_b = tabular_features(g)
    pd.testing.assert_frame_equal(tab_a.iloc[:cut + 1], tab_b.iloc[:cut + 1])
