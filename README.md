# 📈 Stock Price Analysis & Portfolio Optimizer

A comprehensive stock analysis tool featuring technical indicators, ML-based direction prediction, and portfolio optimization — all wrapped in an interactive Plotly Dash dashboard.

## 🚀 Features

| Module | Details |
|---|---|
| **Technical Analysis** | RSI, MACD, Bollinger Bands, SMA/EMA, ATR, OBV |
| **ML Prediction** | Random Forest / Gradient Boosting — predicts next-day direction (BUY / HOLD / SELL) |
| **Portfolio Optimization** | Markowitz Mean-Variance — maximizes Sharpe Ratio or minimizes volatility |
| **Interactive Dashboard** | Plotly Dash — candlestick charts, efficient frontier, correlation heatmap |

## 🗂 Project Structure

```
stock-analysis/
├── data/
│   └── fetcher.py          # yfinance data pipeline
├── analysis/
│   ├── technical.py        # RSI, MACD, Bollinger Bands, signals
│   └── ml_model.py         # Feature engineering + ML classifier
├── portfolio/
│   └── optimizer.py        # Markowitz optimization + efficient frontier
├── dashboard/
│   └── app.py              # Plotly Dash interactive UI
├── main.py                 # CLI entry point
└── requirements.txt
```

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 🖥 Usage

**Run the dashboard:**
```bash
python dashboard/app.py
# Open: http://127.0.0.1:8050
```

**Run CLI analysis:**
```bash
python main.py
```

**Use as a library:**
```python
from data.fetcher import fetch_stock_data
from analysis.technical import add_all_indicators, generate_signals

df = fetch_stock_data("THYAO.IS", period="1y")
df = add_all_indicators(df)
df = generate_signals(df)
print(df[["Close", "RSI", "MACD", "Signal_Combined"]].tail(10))
```

## 🧠 ML Model Details

- **Features:** RSI, MACD, Bollinger Band position, SMA ratios, ATR, lagged returns, volume ratio
- **Target:** 3-class: SELL (0) / HOLD (1) / BUY (2) — based on next-day return threshold
- **Validation:** TimeSeriesSplit cross-validation (no data leakage)
- **Train/Test split:** 80% train, last 20% test (time-ordered)

## 📊 Portfolio Optimization

Uses **Modern Portfolio Theory (Markowitz)**:
- Maximizes **Sharpe Ratio** (return per unit of risk)
- Or minimizes **volatility** at each target return level
- Generates the **Efficient Frontier** curve
- No short selling (weights bounded 0–100%)

## 🔧 Supported Tickers

Any ticker supported by Yahoo Finance:
- US stocks: `AAPL`, `MSFT`, `GOOGL`, `NVDA`
- Turkish stocks: `THYAO.IS`, `GARAN.IS`, `ASELS.IS`
- Crypto: `BTC-USD`, `ETH-USD`
- ETFs: `SPY`, `QQQ`

## 📦 Tech Stack

`Python` · `yfinance` · `pandas` · `scikit-learn` · `Plotly Dash` · `scipy` · `ta`

---
*Built by Zumrut Akdogan*
