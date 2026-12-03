"""Read-only audit of the legacy Kp benchmarks: what does persistence score on their splits?

Run from code/:
    python -m kp_benchmark.legacy_audit --env-file "E:/path/to/.env"

The database session is opened with readonly=True, so any write fails at the
server. Only SELECT queries run. Nothing in the repo is rewritten except the
--out JSON file.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from kp_benchmark.metrics import regression_metrics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_RESULTS = os.path.join(BASE_DIR, "model_output", "results.json")
OLD_DASHBOARD = os.path.join(BASE_DIR, "model_output", "dashboard_model_metrics.json")
OLD_FUSION = os.path.join(BASE_DIR, "model_output", "fusion_report.json")

# Copied verbatim from code/train_kp_fast.py (that script trains and writes at import).
DASHBOARD_QUERY = """
    SELECT 
        date_trunc('hour', s.observation_time) as obs_hour,
        AVG(s.proton_speed) as speed, 
        AVG(s.proton_density) as density,
        AVG(s.proton_thermal_speed) as thermal_speed,
        AVG(k.kp_index) as kp
    FROM swis_moments s
    LEFT JOIN geomagnetic_indices k 
       ON date_trunc('hour', s.observation_time) = date_trunc('hour', k.timestamp)
    GROUP BY obs_hour
    ORDER BY obs_hour ASC
"""


def readonly_connect(db_uri):
    import psycopg2
    conn = psycopg2.connect(db_uri)
    conn.set_session(readonly=True)
    return conn


def _json(path):
    with open(path) as f:
        return json.load(f)


def audit_model_comparison(db_uri):
    """Persistence on the setup of code/model_comparison.py (LOOKBACK 6, 80/20 split)."""
    import data_fusion_pipeline as dfp
    dfp.get_db_connection = lambda: readonly_connect(db_uri)
    df = dfp.create_advanced_dataset(verbose=False)   # verbose=False: no report rewrite
    df["kp_target"] = df["kp_index"].shift(-1)
    df = df.dropna(subset=["kp_target"])
    kp = df["kp_index"].to_numpy(float)
    target = df["kp_target"].to_numpy(float)
    lookback = 6
    n_seq = len(df) - lookback
    i = np.arange(n_seq)
    y = target[i + lookback]          # create_sequences: X[i:i+6] -> target[i+6]
    persist = kp[i + lookback - 1]    # last Kp value inside the input window
    split = int(n_seq * 0.8)
    y_te, p_te = y[split:], persist[split:]

    # The old features include the current Kp (kp_index lags/rolling mean) at the last row.
    old = {r["model"]: r["rmse"] for r in _json(OLD_RESULTS)} if os.path.exists(OLD_RESULTS) else {}
    fusion = _json(OLD_FUSION) if os.path.exists(OLD_FUSION) else {}
    m = regression_metrics(y_te, p_te)
    return {
        "setup": "model_comparison.py: create_advanced_dataset(), kp_target = kp_index.shift(-1), "
                 "LOOKBACK 6 sequences, last 20% as test",
        "rows_now": int(len(df)),
        "rows_in_fusion_report": fusion.get("fused_dataset", {}).get("total_rows",
                                                                    fusion.get("total_rows")),
        "test_n": int(len(y_te)),
        "persistence": m,
        "share_test_target_equals_persistence": float(np.mean(np.isclose(y_te, p_te))),
        "old_model_rmse_from_results_json": old,
        "note": "Persistence = Kp of the last input row. Kp is 3-hourly and forward-filled to "
                "hourly, so the target often equals a value already in the inputs.",
    }


def audit_dashboard(db_uri):
    """Persistence on the setup of code/train_kp_fast.py (SEQ_LEN 24, 85/15 split)."""
    conn = readonly_connect(db_uri)
    try:
        df = pd.read_sql(DASHBOARD_QUERY, conn)
    finally:
        conn.close()
    df.set_index("obs_hour", inplace=True)
    df = df.interpolate(method="linear", limit=4).ffill(limit=12).bfill()
    df = df.fillna(df.median())
    n_forecast, seq_len = 6, 24
    for h in range(1, n_forecast + 1):
        df[f"kp+{h}h"] = df["kp"].shift(-h)
    df = df.dropna()
    kp = df["kp"].to_numpy(float)
    targets = df[[f"kp+{h}h" for h in range(1, n_forecast + 1)]].to_numpy(float)
    n_seq = len(df) - seq_len
    i = np.arange(n_seq)
    Y = targets[i + seq_len]           # X[i:i+24] -> Y[i+24]
    persist = kp[i + seq_len - 1]      # Kp at the last input row
    split = int(n_seq * 0.85)
    Y_te, p_te = Y[split:], persist[split:]

    stored = _json(OLD_DASHBOARD)["per_hour_metrics"] if os.path.exists(OLD_DASHBOARD) else {}
    per_h = {}
    for h in range(1, n_forecast + 1):
        m = regression_metrics(Y_te[:, h - 1], p_te)
        key = f"kp+{h}h"
        per_h[key] = {
            "persistence_rmse": m["rmse"],
            "persistence_accuracy_within_1": m["accuracy_within_1"],
            "share_target_equals_persistence": float(np.mean(np.isclose(Y_te[:, h - 1], p_te))),
            "stored_lstm_rmse": stored.get(key, {}).get("rmse"),
            "stored_lstm_accuracy_within_1": stored.get(key, {}).get("accuracy"),
        }
    return {
        "setup": "train_kp_fast.py: swis_moments hourly join geomagnetic_indices, "
                 "interpolate/ffill/bfill, SEQ_LEN 24, last 15% as test (also used as validation)",
        "rows_now": int(len(df)), "test_n": int(len(Y_te)),
        "kp_test_mean": float(Y_te[:, 0].mean()), "kp_test_std": float(Y_te[:, 0].std()),
        "per_horizon": per_h,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--env-file", required=True)
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "model_output", "kp_benchmark",
                                                  "legacy_audit.json"))
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    out = {"read_only": True}
    try:
        from dotenv import dotenv_values
        db_uri = dotenv_values(args.env_file).get("DB_URI")
        if not db_uri:
            raise RuntimeError(f"DB_URI not found in {args.env_file}")
        os.environ["DB_URI"] = db_uri          # in-process only; .env is never copied
        for name, fn in (("model_comparison", audit_model_comparison),
                         ("dashboard", audit_dashboard)):
            for attempt in range(1, args.retries + 1):
                try:
                    out[name] = fn(db_uri)
                    break
                except Exception as e:  # Neon drops long idle/large reads; retry
                    print(f"{name} attempt {attempt} failed: {type(e).__name__}: {e}")
                    if attempt == args.retries:
                        out[name] = {"status": "skipped", "reason": f"{type(e).__name__}: {e}"}
                    else:
                        time.sleep(20)
        ok = all(out[k].get("status") != "skipped" for k in ("model_comparison", "dashboard"))
        out["status"] = "ok" if ok else "partial"
    except Exception as e:  # DB unreachable etc. does not block the benchmark
        out = {"status": "skipped", "reason": f"{type(e).__name__}: {e}", **out}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
