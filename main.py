# main.py
# Dashboard açmadan terminal üzerinden tüm analizleri çalıştırır.
# Hızlı test ve CI/CD pipeline'larında kullanılabilir.

from data.fetcher import fetch_stock_data, fetch_multiple
from analysis.technical import add_all_indicators, generate_signals, compute_returns
from analysis.ml_model import StockPredictor, build_features, build_target
from portfolio.optimizer import PortfolioOptimizer


def run_single_stock_analysis(ticker: str = "AAPL", period: str = "2y"):
    """Tek hisse için teknik analiz + ML tahmin çalıştırır."""
    print(f"\n{'='*55}")
    print(f"  {ticker} ANALİZİ BAŞLATILIYOR")
    print(f"{'='*55}")

    # 1. Veri Çek
    df = fetch_stock_data(ticker, period=period)

    # 2. Teknik Göstergeleri Ekle
    df = add_all_indicators(df)
    df = generate_signals(df)
    df = compute_returns(df)

    # Son değerleri göster
    print(f"\n[Teknik] Son Değerler ({df.index[-1].date()}):")
    print(f"  Kapanış : ${df['Close'].iloc[-1]:.2f}")
    print(f"  RSI     : {df['RSI'].iloc[-1]:.1f}")
    print(f"  MACD    : {df['MACD'].iloc[-1]:.4f}")
    print(f"  ATR     : {df['ATR'].iloc[-1]:.4f}")
    print(f"  Kümül. Getiri: %{df['Cumulative_Return'].iloc[-1]*100:.2f}")

    # 3. ML Modeli Eğit & Değerlendir
    features = build_features(df)
    target   = build_target(df, horizon=1, threshold=0.005)

    predictor = StockPredictor(model_type="random_forest")
    predictor.train(features, target)
    predictor.evaluate(features, target)

    print("\n[ML] En Önemli 5 Feature:")
    print(predictor.feature_importance().head(5).to_string())

    return df, predictor


def run_portfolio_analysis(tickers: list = None, risk_free_rate: float = 0.05):
    """Portföy optimizasyonu çalıştırır."""
    if tickers is None:
        tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

    print(f"\n{'='*55}")
    print(f"  PORTFÖY OPTİMİZASYONU")
    print(f"{'='*55}")

    price_data = fetch_multiple(tickers, period="2y")

    optimizer = PortfolioOptimizer(price_data, risk_free_rate=risk_free_rate)
    optimizer.fit()

    print("\nBireysel Hisse İstatistikleri:")
    print(optimizer.individual_stats().to_string())

    max_sharpe = optimizer.optimize(strategy="max_sharpe")
    min_vol    = optimizer.optimize(strategy="min_volatility")

    return optimizer, max_sharpe, min_vol


if __name__ == "__main__":
    # Tekil analiz
    run_single_stock_analysis("AAPL", period="2y")

    # Portföy analizi
    run_portfolio_analysis(["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"])

    print("\n✅ Tüm analizler tamamlandı.")
    print("   Dashboard için: python dashboard/app.py")
