# Systematic Plateau Engine

Leak-free walk-forward backtesting and parameter-stability engine for the five QuantInsti exercises (Triple MA, Down-Streak Reversal, RSI Reversion, Turtle/ATR Breakout, Donchian High/Low) across SPY, ^NSEI, and ^HSI.

Features:
- Plateau geometry: L1-neighbor smoothed Sharpe, local sign consistency, and trade-count floors.
- Dynamic walk-forward selection: rolling train windows, hysteresis switching (switch_margin), and separate signal vs. switch turnover.
- Rigor: t -> t+1 execution lag, 0x/1x/2x friction multipliers, PSR, and DSR.

Install and test:
  pip install -e ".[dev]"
  pytest -q
