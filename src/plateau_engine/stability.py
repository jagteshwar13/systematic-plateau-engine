"""Parameter-grid plateau geometry, L1 neighbor smoothing, and rank-decay audits."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def score_parameter_grid(
    grid_df: pd.DataFrame,
    param_cols: list[str],
    min_trades: int = 20,
    neighbor_radius: float = 1.0,
    pos_rate_weight: float = 0.25,
    dd_penalty_weight: float = 0.50,
    isolated_spike_penalty: float = 2.5,
    support_weight: float = 0.15,
) -> pd.DataFrame:
    """Annotate grid results with L1-neighbor plateau metrics and stability score.

    Penalizes isolated spikes and lightly favors interior cells with broader
    L1-neighbor support so walk-forward selection prefers connected plateaus.
    """
    if grid_df.empty:
        return grid_df.copy()

    df = grid_df.copy()
    valid_mask = (df["signals_traded"] >= min_trades) & np.isfinite(df["sharpe_ratio"])
    valid_arr = valid_mask.to_numpy(dtype=bool)

    coords = df[param_cols].to_numpy(dtype=float)
    sharpe = np.clip(df["sharpe_ratio"].to_numpy(dtype=float), -3.0, 5.0)
    dd_abs = np.abs(df["max_drawdown"].fillna(0.0).to_numpy(dtype=float))

    n = len(df)
    nb_count = np.zeros(n, dtype=int)
    nb_mean = np.full(n, np.nan, dtype=float)
    nb_median = np.full(n, np.nan, dtype=float)
    nb_pos_rate = np.full(n, 0.0, dtype=float)
    robustness = np.full(n, 0.0, dtype=float)
    plateau_score = np.full(n, -10.0, dtype=float)

    peak_sharpe = float(np.max(sharpe[valid_arr])) if np.any(valid_arr) else 0.0
    denom = max(abs(peak_sharpe), 1e-6)
    max_nb = max(2 * len(param_cols), 1)

    for i in range(n):
        if not valid_arr[i]:
            continue
        dist = np.abs(coords - coords[i]).sum(axis=1)
        other_valid = valid_arr.copy()
        other_valid[i] = False
        nb_only_mask = (dist <= neighbor_radius) & other_valid
        k_nb = int(np.sum(nb_only_mask))
        nb_count[i] = k_nb

        if k_nb > 0:
            nb_s = sharpe[nb_only_mask]
            mean_s = float(np.mean(nb_s))
            med_s = float(np.median(nb_s))
            pos_rate = float(np.mean(nb_s > 0.0))
            eff_sharpe = 0.35 * sharpe[i] + 0.65 * med_s
            spike_haircut = 0.0
            support_bonus = support_weight * min(k_nb / max_nb, 1.0)
        else:
            mean_s = float(sharpe[i])
            med_s = float(sharpe[i])
            pos_rate = 1.0 if sharpe[i] > 0.0 else 0.0
            eff_sharpe = float(sharpe[i])
            spike_haircut = isolated_spike_penalty
            support_bonus = 0.0

        nb_mean[i] = mean_s
        nb_median[i] = med_s
        nb_pos_rate[i] = pos_rate
        robustness[i] = float(np.clip(med_s / denom, -2.0, 2.0))

        dd_excess = max(0.0, dd_abs[i] - 0.30)
        plateau_score[i] = (
            0.70 * eff_sharpe
            + 0.30 * mean_s
            + pos_rate_weight * pos_rate
            + support_bonus
            - dd_penalty_weight * dd_excess
            - spike_haircut
        )

    df["valid_floor"] = valid_mask
    df["neighbor_count"] = nb_count
    df["neighbor_sharpe_mean"] = nb_mean
    df["neighbor_sharpe_median"] = nb_median
    df["neighbor_pos_rate"] = nb_pos_rate
    df["plateau_robustness_ratio"] = robustness
    df["plateau_score"] = plateau_score
    return df.sort_values("plateau_score", ascending=False).reset_index(drop=True)


def compute_rank_decay(train_scores: pd.Series, test_scores: pd.Series) -> dict[str, float]:
    """Compute Spearman rank correlation between train and subsequent OOS grids."""
    aligned = pd.DataFrame({"train": train_scores, "test": test_scores}).dropna()
    if len(aligned) < 3 or aligned["train"].nunique() < 2 or aligned["test"].nunique() < 2:
        return {"spearman_rho": np.nan, "p_value": np.nan, "n_pairs": float(len(aligned))}
    res = spearmanr(aligned["train"], aligned["test"])
    return {
        "spearman_rho": float(res.statistic),
        "p_value": float(res.pvalue),
        "n_pairs": float(len(aligned)),
    }
