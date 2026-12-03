import numpy as np
import pandas as pd

from kp_benchmark.omni import parse_omni_text

SAMPLE = """<HTML><pre>
YEAR DOY HR  1  2  3  4  5  6  7
2000   1  0   7.5   2.2   1.6  324194.   2.9  675. 53
2024 131 18  45.1  20.3 -40.2  950000.  25.0  850. 87
2026 328 23 999.9 999.9 999.9 9999999. 999.9 9999. 13
</pre></HTML>
"""


def test_parse_rows_and_index():
    df = parse_omni_text(SAMPLE)
    assert len(df) == 3
    assert df.index[0] == pd.Timestamp("2000-01-01 00:00", tz="UTC")
    assert df.index[1] == pd.Timestamp("2024-05-10 18:00", tz="UTC")
    assert df.index[2] == pd.Timestamp("2026-11-24 23:00", tz="UTC")


def test_kp_divided_by_ten():
    df = parse_omni_text(SAMPLE)
    assert np.isclose(df["kp"].iloc[0], 5.3)
    assert np.isclose(df["kp"].iloc[1], 8.7)
    assert np.isclose(df["kp"].iloc[2], 1.3)


def test_fill_values_become_nan():
    df = parse_omni_text(SAMPLE)
    last = df.iloc[2]
    for col in ["b_mag", "by_gsm", "bz_gsm", "temp", "density", "speed"]:
        assert np.isnan(last[col]), col
    first = df.iloc[0]
    assert first["speed"] == 675.0 and first["b_mag"] == 7.5


def test_kp_fill_99_is_nan():
    text = "2000   1  1   7.5   2.2   1.6  324194.   2.9  675. 99\n"
    df = parse_omni_text(text)
    assert np.isnan(df["kp"].iloc[0])
