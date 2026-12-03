"""Leakage-free features, windows and chronological splits for Kp forecasting.

Conventions
-----------
Row t covers the hour [t, t+1). A forecast is issued at the end of row t
using only rows <= t. Kp is a 3-hour index on blocks starting at 00, 03, ...
UTC; OMNI repeats the block value on each of its 3 hours. A block's Kp is
known only once the block has ended, so at row t the latest known Kp is the
current block's value when t.hour % 3 == 2, otherwise the previous block's.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

SW_COLS = ["b_mag", "by_gsm", "bz_gsm", "temp", "density", "speed"]
IMF_COLS = ["b_mag", "by_gsm", "bz_gsm", "bt", "newell", "bs", "vbs", "ey"]

FEATURE_COLS = [
    "b_mag", "by_gsm", "bz_gsm", "bt", "newell", "bs", "vbs", "ey",
    "speed", "density", "log_temp", "pdyn",
    "doy_sin", "doy_cos", "hour_in_block",
    "kp_known", "kp_known_lag3", "kp_known_lag6",
]
# Solar-wind and coupling columns that get trailing rolling stats for the trees.
ROLL_COLS = ["b_mag", "by_gsm", "bz_gsm", "bt", "newell", "bs", "vbs", "ey",
             "speed", "density", "log_temp", "pdyn"]
COUPLING_COLS = ["newell", "vbs"]


def kp_known(kp):
    """Latest fully completed 3-hour Kp block available at the end of each row.

    `kp` must be on a contiguous hourly UTC index.
    """
    hours = kp.index.hour.values % 3
    # hour%3 == 2 -> current block just ended (shift 0); 0 -> shift 1; 1 -> shift 2.
    out = np.full(len(kp), np.nan)
    vals = kp.values
    for r, shift in ((2, 0), (0, 1), (1, 2)):
        idx = np.where(hours == r)[0]
        src = idx - shift
        ok = src >= 0
        out[idx[ok]] = vals[src[ok]]
    return pd.Series(out, index=kp.index, name="kp_known")


def build_frame(omni):
    """Hourly frame with causal gap filling and physics features."""
    full = pd.date_range(omni.index.min(), omni.index.max(), freq="h", tz="UTC")
    df = omni.reindex(full)
    df.index.name = "time"
    # Causal gap handling only: carry the last observation forward up to 3 h.
    df[SW_COLS] = df[SW_COLS].ffill(limit=3)

    by, bz, v = df["by_gsm"], df["bz_gsm"], df["speed"]
    df["bt"] = np.sqrt(by ** 2 + bz ** 2)
    theta = np.arctan2(by, bz)
    # Newell et al. (2007) coupling dPhi/dt, scaled by 1e-3 for readability.
    df["newell"] = 1e-3 * (v ** (4 / 3)) * (df["bt"] ** (2 / 3)) * np.abs(np.sin(theta / 2)) ** (8 / 3)
    df["bs"] = np.maximum(-bz, 0.0)
    df["vbs"] = v * df["bs"] * 1e-3          # mV/m
    df["ey"] = -v * bz * 1e-3                # mV/m
    df["pdyn"] = 1.6726e-6 * df["density"] * v ** 2   # nPa
    df["log_temp"] = np.log10(df["temp"])

    doy = df.index.dayofyear.values
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["hour_in_block"] = (df.index.hour.values % 3).astype(float)

    df["kp_known"] = kp_known(df["kp"])
    df["kp_known_lag3"] = df["kp_known"].shift(3)
    df["kp_known_lag6"] = df["kp_known"].shift(6)
    return df


def make_windows(frame, feature_cols, lookback=24, horizons=(1, 3, 6)):
    """Sliding windows ending at issue row t.

    Returns X[n, lookback, f] (float32), Y[n, len(horizons)] with Y[:, k] = kp[t+h_k],
    persist[n] = kp_known[t], and the issue times t_index. Windows with any NaN
    feature and samples with a NaN target or persistence are dropped.
    """
    feats = frame[feature_cols].to_numpy(dtype=np.float32)
    kp = frame["kp"].to_numpy(dtype=np.float64)
    known = frame["kp_known"].to_numpy(dtype=np.float64)
    n_rows = len(frame)
    max_h = max(horizons)

    bad = np.isnan(feats).any(axis=1).astype(np.int64)
    csum = np.concatenate([[0], np.cumsum(bad)])
    t_pos = np.arange(lookback - 1, n_rows - max_h)
    win_bad = csum[t_pos + 1] - csum[t_pos + 1 - lookback]

    Y = np.stack([kp[t_pos + h] for h in horizons], axis=1)
    persist = known[t_pos]
    keep = (win_bad == 0) & ~np.isnan(Y).any(axis=1) & ~np.isnan(persist)
    t_pos = t_pos[keep]

    windows = np.lib.stride_tricks.sliding_window_view(feats, lookback, axis=0)
    # windows[i] covers rows i..i+lookback-1 with shape (f, lookback)
    X = np.ascontiguousarray(windows[t_pos - lookback + 1].transpose(0, 2, 1))
    return X, Y[keep], persist[keep], frame.index[t_pos], t_pos


def split_by_time(t_index, train_end="2022-12-31 23:00", val_end="2024-04-30 23:00",
                  max_h=6):
    """Boolean masks for train/val/test by issue time, purging boundary-crossing targets."""
    t = pd.DatetimeIndex(t_index)
    tr_end = pd.Timestamp(train_end, tz="UTC")
    va_end = pd.Timestamp(val_end, tz="UTC")
    target_t = t + pd.Timedelta(hours=max_h)
    train = np.asarray(target_t <= tr_end)
    val = np.asarray((t > tr_end) & (target_t <= va_end))
    test = np.asarray(t > va_end)
    return {"train": train, "val": val, "test": test}


def fit_scaler(X_train):
    """StandardScaler on train rows only. Accepts 2-D or 3-D (n, steps, f) input."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    return StandardScaler().fit(flat)


def apply_scaler(scaler, X):
    shape = X.shape
    return scaler.transform(X.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)


def tabular_features(frame, feature_cols=FEATURE_COLS):
    """Per-row tabular features for trees and ridge; every rolling window is trailing."""
    out = {c: frame[c] for c in feature_cols}
    roll = [c for c in ROLL_COLS if c in feature_cols]
    for c in roll:
        for w in (3, 6, 24):
            out[f"{c}_mean{w}h"] = frame[c].rolling(w, min_periods=1).mean()
    if "bz_gsm" in feature_cols:
        for w in (3, 6):
            out[f"bz_gsm_min{w}h"] = frame["bz_gsm"].rolling(w, min_periods=1).min()
    if "newell" in feature_cols:
        out["newell_max6h"] = frame["newell"].rolling(6, min_periods=1).max()
    return pd.DataFrame(out, index=frame.index)
