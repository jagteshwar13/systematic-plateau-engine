# Systematic Plateau Engine

Empirical audit and walk-forward research framework evaluating **dynamic plateau-selected parameter rotation** against **static default baselines** across equity and index breakout/mean-reversion strategies.

- **Repository:** `jagteshwar13/systematic-plateau-engine`
- **Audited baseline (`main` @ `247ef46`):** Vectorized walk-forward engine with 45-row `reports/audit_summary.csv` checkpoint and no-lookahead test suite.
- **Core takeaway:** Dynamic-vs-static Sharpe gaps on `SPY` breakouts are driven primarily by plateau-selection lag and weak out-of-sample (OOS) rank persistence, not switching friction.

## Architecture
- `configs/experiments.yaml`: Universe, date range, friction, and walk-forward defaults.
- `data/cache/`: Cached OHLCV series used by `plateau_engine.data.fetch_ohlcv(ticker, start=..., end=..., cache_dir=...)`.
- `src/plateau_engine/`: Vectorized strategy grids (`strategies.py`), walk-forward plateau runner (`walkforward.py`), and data loader (`data.py`).
- `scripts/run_audit.py`: Baseline audit runner (`build_specs()` and 45-row summary generation).
- `tests/test_no_lookahead.py`: Causal channel and 1-bar execution-lag tests.
- `reports/audit_summary.csv`: Audited baseline checkpoint on `main`.
- `reports/exp_switch_margin_spy_findings.md`: Negative/inconclusive ablation notes on `exp/switch-margin-spy` (local commit `6b2d2d7`, not merged to `main`).

## Key Findings (Zero-Cost Diagnostic, `switch_margin = 0.15`)
| Ticker | Strategy | Window | Switches | `dyn_SR` | `stat_SR` | Gap | Mean Spearman rho |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SPY` | `turtle_atr` | 756 | 8 | 0.387 | 0.667 | -0.280 | +0.004 |
| `SPY` | `turtle_atr` | 504 | 12 | 0.581 | 0.700 | -0.118 | +0.017 |
| `SPY` | `donchian_hl` | 756 | 9 | 0.455 | 0.630 | -0.175 | +0.084 |
| `SPY` | `donchian_hl` | 504 | 16 | 0.393 | 0.648 | -0.255 | +0.001 |
| `^HSI` | `down_streak` | 756 | 13 | -0.087 | 0.131 | -0.218 | -0.045 |
| `^HSI` | `down_streak` | 504 | 17 | -0.104 | 0.192 | -0.296 | -0.024 |

- `isolated_spike_penalty` (`0.5` vs `2.5`) and `dd_penalty_weight` (`0.0` vs `0.5`) were invariant across `dyn_SR` and switch counts under `switch_margin = 0.15`.
- Static defaults remain the reference anchor for `SPY` breakouts; `exp/switch-margin-spy` is kept unmerged on `main`.

## Verification & Caveats
- Run `pytest -q` and `PYTHONPATH=src python scripts/run_audit.py`.
- Fold-level `n_pairs` varies across strategies (e.g., 27, 16, 6), making rank-decay estimates noisy.
- Pending future checks: `switch_margin = 0.0` ablation to separate hysteresis dead-zones from scoring normalization, plus `5.0` bps guardrail checks on positive-carry cells.
