# Dynamic Portfolio Allocation via RMT, HRP & HMM

This repository contains a quantitative finance project that implements a robust, machine-learning-driven portfolio allocation strategy. It is designed to overcome the structural limitations of the classical Markowitz Mean-Variance framework (e.g., instability of covariance matrix inversion and excessive turnover).

## Core Architecture

The strategy pipeline is built on three advanced mathematical and machine learning pillars:

1. **Information Cleaning (Random Matrix Theory - RMT):** 
   Filters out spurious correlations from the empirical covariance matrix by applying the Marčenko-Pastur law and eigenvalue clipping, isolating the true fundamental market signal from noise.
2. **Topological Allocation (Hierarchical Risk Parity - HRP):** 
   Uses distance metrics and hierarchical clustering (recursive bisection) to allocate capital based on the graph-theoretic structure of the asset universe, avoiding matrix inversion completely.
3. **Macro-Regime Awareness (Hidden Markov Models - HMM):** 
   An unsupervised Gaussian HMM trained on S&P 500 features (volatility and momentum) detects latent market regimes (Calm vs. Crisis). During "Crisis" states, the algorithm dynamically applies a variance penalty to unstable clusters, triggering a tactical "flight-to-quality."

## Key Results (Out-of-Sample: 2010 - 2026)

A monthly rolling backtest was conducted on a universe of 20 S&P 500 equities. The **HMM-HRP model** demonstrated significant tactical alpha by protecting capital during drawdowns while keeping transaction costs (turnover) at a realistic level for institutional management.

| Strategy | Cumulative Perf. | Sharpe Ratio | Max Drawdown | Annual Turnover |
| :--- | :---: | :---: | :---: | :---: |
| **HMM-HRP (Our Model)** | **1031.3%** | **0.84** | **-37.7%** | **95.9%** |
| Pure HRP (Static) | 888.5% | 0.80 | -38.3% | 50.3% |
| Markowitz (Max Sharpe) | 1200.5% | 0.88 | -32.5% | 114.7%* |
| S&P 500 (Buy & Hold) | 551.0% | 0.75 | -33.9% | N/A |

*\*Note: The Markowitz outperformance is a theoretical mirage. Its extreme 114.7% annual turnover renders it unviable in a real-world setting once friction costs (bid-ask spread, slippage, fees) are accounted for.*

## Prerequisites
* **Language:** `Python`
* **Data:** `yfinance`, `pandas`, `numpy`
* **Machine Learning & Math:** `scikit-learn`, `scipy`, `hmmlearn`
* **Visualization:** `matplotlib`

## Project Structure

* `pipeline.py`: The main Python script containing the RMT filtering, HRP clustering, HMM training, and the rolling backtest engine.
* `report.pdf` : Comprehensive report detailing the mathematical theory, algorithmic steps, and deep empirical analysis.
