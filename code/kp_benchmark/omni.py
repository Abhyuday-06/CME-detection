"""NASA OMNI2 hourly loader (public OMNIWeb CGI, no database access).

Columns: IMF |B|, By/Bz (GSM), plasma temperature, proton density,
bulk speed and Kp (OMNI stores Kp*10). Fill values become NaN.
"""
import hashlib
import io
import os

import numpy as np
import pandas as pd
import requests

OMNI_CGI = "https://omniweb.gsfc.nasa.gov/cgi/nx1.cgi"

# OMNIWeb variable code -> column name. Output columns follow this order.
OMNI_VARS = {8: "b_mag", 15: "by_gsm", 16: "bz_gsm", 22: "temp",
             23: "density", 24: "speed", 38: "kp10"}

# Values at or above these thresholds are OMNI fill values.
_FILL_GE = {"b_mag": 999.9, "by_gsm": 999.9, "bz_gsm": 999.9,
            "density": 999.9, "temp": 9999999.0, "speed": 9999.0}
_KP_FILL = 99

DEFAULT_START = "20000101"
DEFAULT_END = "20261124"
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CACHE = os.path.join(_REPO_ROOT, "data", "omni2",
                             f"omni2_hourly_{DEFAULT_START}_{DEFAULT_END}.csv")


def parse_omni_text(text, var_names=tuple(OMNI_VARS.values())):
    """Parse OMNIWeb text output (YEAR DOY HR v1 v2 ...) into a UTC hourly frame."""
    var_names = list(var_names)
    n_cols = 3 + len(var_names)
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != n_cols:
            continue
        try:
            year, doy, hour = int(parts[0]), int(parts[1]), int(parts[2])
            vals = [float(p) for p in parts[3:]]
        except ValueError:
            continue
        rows.append((year, doy, hour, *vals))
    if not rows:
        raise ValueError("no OMNI data rows found in response")

    raw = pd.DataFrame(rows, columns=["year", "doy", "hour", *var_names])
    ts = (pd.to_datetime(raw["year"].astype(str), format="%Y", utc=True)
          + pd.to_timedelta(raw["doy"] - 1, unit="D")
          + pd.to_timedelta(raw["hour"], unit="h"))
    df = raw[var_names].copy()
    df.index = pd.DatetimeIndex(ts, name="time")

    for col, thr in _FILL_GE.items():
        if col in df:
            df.loc[df[col] >= thr - 1e-6, col] = np.nan
    if "kp10" in df:
        kp10 = df.pop("kp10")
        kp10[kp10 >= _KP_FILL] = np.nan
        df["kp"] = kp10 / 10.0
    return df.sort_index()


def fetch_omni(start=DEFAULT_START, end=DEFAULT_END, timeout=600):
    """Download hourly OMNI2 data for [start, end] (YYYYMMDD) as text."""
    data = [("activity", "retrieve"), ("res", "hour"), ("spacecraft", "omni2"),
            ("start_date", start), ("end_date", end)]
    data += [("vars", str(code)) for code in OMNI_VARS]
    r = requests.post(OMNI_CGI, data=data, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"OMNIWeb returned HTTP {r.status_code}")
    if "Error" in r.text and "INVALID" in r.text.upper():
        raise RuntimeError(f"OMNIWeb error page: {r.text[:500]}")
    return r.text


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_omni(cache_path=DEFAULT_CACHE, refresh=False,
              start=DEFAULT_START, end=DEFAULT_END):
    """Return (frame, sha256 of the CSV cache). Downloads once, then reads the cache."""
    if refresh or not os.path.exists(cache_path):
        df = parse_omni_text(fetch_omni(start, end))
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        df.to_csv(cache_path, float_format="%.6g")
    df = pd.read_csv(cache_path, index_col="time")
    df.index = pd.to_datetime(df.index, utc=True)
    return df, _sha256(cache_path)
