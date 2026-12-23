"""Unit tests verifying causal indicators, shifted channels, and lagged execution."""

import numpy as np
import pandas as pd

from plateau_engine.indicators import donchian_channels, rsi_wilder, sma
from plateau_engine.metrics import compute_tearsheet


def test_donchian_channel_excludes_current_bar():
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    df = pd.DataFrame(
        {
            "High": np.arange(10, 20, dtype=float),
            "Low": np.arange(1, 11, dtype=float),
            "Close": np.arange(5, 15, dtype=float),
        },
        index=idx,
    )
    ch = donchian_channels(df, entry_window=3, exit_window=3)
    # Bar 3 sees shifted Highs [10.0, 11.0, 12.0] (max=12.0) and Lows [1.0, 2.0, 3.0] (min=1.0).
    assert ch["donchian_high"].iloc[3] == 12.0
    assert ch["donchian_low"].iloc[3] == 1.0


def test_execution_lags_position_by_one_bar():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    close = pd.Series([100.0, 110.0, 100.0, 100.0, 100.0], index=idx)
    # Signal jumps to +1 on bar 1 (when close moved 100->110); must NOT capture that move.
    pos = pd.Series([0.0, 1.0, 1.0, 0.0, 0.0], index=idx)
    sheet, ledger = compute_tearsheet(close=close, position=pos, signals_generated=1, cost_bps_per_side=0.0)
    assert ledger["strat_ret"].iloc[1] == 0.0
    # Bar 2 close drops 110->100 (-9.09%), which lagged position (+1) absorbs.
    assert np.isclose(ledger["strat_ret"].iloc[2], (100.0 / 110.0) - 1.0)
    assert sheet.signals_traded == 1


def test_rsi_bounds_and_sma():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    close = pd.Series(100.0 + np.sin(np.linspace(0, 6, 60)) * 5.0, index=idx)
    r = rsi_wilder(close, period=14).dropna()
    assert (r >= 0.0).all() and (r <= 100.0).all()
    m = sma(close, 5).dropna()
    assert len(m) == 56
