"""Forecast metrics: regression, skill vs persistence, storm events, block bootstrap."""
import numpy as np

STORM_THR = 4.65  # Kp >= 5- (NOAA G1); OMNI stores 5- as 4.7


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = np.abs(y - p)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "rmse": _rmse(y, p),
        "mae": float(err.mean()),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "accuracy_within_05": float(np.mean(err <= 0.5) * 100),
        "accuracy_within_1": float(np.mean(err <= 1.0) * 100),
        "accuracy_within_15": float(np.mean(err <= 1.5) * 100),
    }


def skill_vs_persistence(y, p, persist):
    y = np.asarray(y, float)
    mse_p = np.mean((y - np.asarray(p, float)) ** 2)
    mse_ref = np.mean((y - np.asarray(persist, float)) ** 2)
    return float(1 - mse_p / mse_ref)


def storm_metrics(y, p, thr=STORM_THR):
    """Storm-time RMSE and contingency scores for the event Kp >= thr."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    obs, fc = y >= thr, p >= thr
    a = int(np.sum(fc & obs))     # hits
    b = int(np.sum(fc & ~obs))    # false alarms
    c = int(np.sum(~fc & obs))    # misses
    d = int(np.sum(~fc & ~obs))   # correct negatives
    pod = a / (a + c) if a + c else float("nan")
    far = b / (a + b) if a + b else float("nan")
    denom = (a + c) * (c + d) + (a + b) * (b + d)
    hss = 2 * (a * d - b * c) / denom if denom else float("nan")
    return {
        "storm_n": int(obs.sum()),
        "storm_rmse": _rmse(y[obs], p[obs]) if obs.any() else float("nan"),
        "pod": float(pod), "far": float(far), "hss": float(hss),
        "hits": a, "false_alarms": b, "misses": c, "correct_negatives": d,
    }


def block_bootstrap_rmse_diff(y, p_a, p_b, block=24, n=1000, seed=0):
    """Mean and 95% CI of RMSE(a) - RMSE(b) from resampled contiguous blocks.

    p_a / p_b may be 1-D (n,) or 2-D (seeds, n); for 2-D the RMSE on each
    resample is the mean of the per-seed RMSEs.
    """
    y = np.asarray(y, float)
    p_a, p_b = (np.atleast_2d(np.asarray(v, float)) for v in (p_a, p_b))
    m = len(y)
    n_blocks = int(np.ceil(m / block))
    starts_max = max(m - block, 0)
    rng = np.random.default_rng(seed)
    se_a, se_b = (y[None, :] - p_a) ** 2, (y[None, :] - p_b) ** 2
    diffs = np.empty(n)
    offs = np.arange(block)
    for i in range(n):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        idx = (starts[:, None] + offs[None, :]).ravel()[:m]
        idx = np.minimum(idx, m - 1)
        diffs[i] = (np.sqrt(se_a[:, idx].mean(axis=1)).mean()
                    - np.sqrt(se_b[:, idx].mean(axis=1)).mean())
    point = (np.sqrt(se_a.mean(axis=1)).mean() - np.sqrt(se_b.mean(axis=1)).mean())
    return {"diff": float(point), "boot_mean": float(diffs.mean()),
            "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "block_hours": block, "n_boot": n}
