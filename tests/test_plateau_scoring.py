"""Tests for L1-neighbor plateau scoring and rank-decay diagnostics."""

import pandas as pd

from plateau_engine.stability import compute_rank_decay, score_parameter_grid


def test_plateau_beats_isolated_spike():
    grid = pd.DataFrame(
        [
            # Isolated spike cell with no positive neighbors.
            {"p1": 10, "p2": 10, "sharpe_ratio": 3.5, "max_drawdown": -0.10, "signals_traded": 40},
            # Connected plateau centered at (20, 20).
            {"p1": 20, "p2": 20, "sharpe_ratio": 1.3, "max_drawdown": -0.12, "signals_traded": 45},
            {"p1": 21, "p2": 20, "sharpe_ratio": 1.2, "max_drawdown": -0.14, "signals_traded": 42},
            {"p1": 19, "p2": 20, "sharpe_ratio": 1.25, "max_drawdown": -0.13, "signals_traded": 44},
            {"p1": 20, "p2": 21, "sharpe_ratio": 1.15, "max_drawdown": -0.15, "signals_traded": 41},
            {"p1": 20, "p2": 19, "sharpe_ratio": 1.2, "max_drawdown": -0.14, "signals_traded": 43},
        ]
    )
    scored = score_parameter_grid(grid, param_cols=["p1", "p2"], min_trades=20)
    top = scored.iloc[0]
    assert int(top["p1"]) == 20 and int(top["p2"]) == 20


def test_rank_decay_spearman():
    train = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    test_same = pd.Series([1.2, 2.1, 2.9, 4.2, 5.1])
    res = compute_rank_decay(train, test_same)
    assert res["spearman_rho"] > 0.9
