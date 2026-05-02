# portfolio/optimizer.py
# Modern Portfolio Theory (Markowitz) kullanarak optimal portföy ağırlıklarını bulur.
#
# Temel fikir: Getiriyi maksimize ederken riski (volatilite) minimize et.
# Sharpe Ratio = (Portföy Getirisi - Risksiz Faiz) / Portföy Volatilitesi
# Bu oranı maksimize eden ağırlık kombinasyonu "Optimal Portföy"dür.

import numpy as np
import pandas as pd
from scipy.optimize import minimize


# ── Getiri & Risk Hesaplama ───────────────────────────────────────────────────

def compute_portfolio_stats(weights: np.ndarray,
                             mean_returns: pd.Series,
                             cov_matrix: pd.DataFrame,
                             risk_free_rate: float = 0.05) -> tuple:
    """
    Verilen ağırlıklar için yıllıklaştırılmış getiri, volatilite ve Sharpe Ratio hesaplar.

    Args:
        weights         : Hisse ağırlıkları (toplamları 1 olmalı)
        mean_returns    : Her hissenin günlük ortalama getirisi
        cov_matrix      : Kovaryans matrisi (hisseler arası korelasyon)
        risk_free_rate  : Risksiz faiz oranı (Türkiye için ~%40, ABD için ~%5)

    Returns:
        (yıllık_getiri, yıllık_volatilite, sharpe_ratio)
    """
    # 252 işlem günü → yıllıklaştırma çarpanı
    annual_return = np.dot(weights, mean_returns) * 252
    annual_vol    = np.sqrt(weights @ cov_matrix @ weights) * np.sqrt(252)
    sharpe_ratio  = (annual_return - risk_free_rate) / annual_vol if annual_vol > 0 else 0

    return annual_return, annual_vol, sharpe_ratio


def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    """scipy minimize() maksimizasyon yapamaz; negatif Sharpe minimize ederiz."""
    _, _, sharpe = compute_portfolio_stats(weights, mean_returns, cov_matrix, risk_free_rate)
    return -sharpe


def minimum_volatility(weights, mean_returns, cov_matrix, risk_free_rate):
    """Minimum volatilite portföyü için hedef fonksiyon."""
    _, vol, _ = compute_portfolio_stats(weights, mean_returns, cov_matrix, risk_free_rate)
    return vol


# ── Ana Optimizer Sınıfı ──────────────────────────────────────────────────────

class PortfolioOptimizer:
    """
    Markowitz Mean-Variance Optimization ile portföy optimizasyonu.

    Kullanım:
        optimizer = PortfolioOptimizer(price_dict, risk_free_rate=0.05)
        optimizer.fit()
        result = optimizer.optimize(strategy="max_sharpe")
        optimizer.efficient_frontier()  # Getiri-Risk grafiği için
    """

    def __init__(self, price_data: dict, risk_free_rate: float = 0.05):
        """
        Args:
            price_data    : {ticker: DataFrame} — fetcher.fetch_multiple() çıktısı
            risk_free_rate: Yıllık risksiz faiz oranı (ondalık, ör: 0.05 = %5)
        """
        self.risk_free_rate = risk_free_rate
        self.tickers        = list(price_data.keys())
        self.n              = len(self.tickers)

        # Tüm hisselerin kapanış fiyatlarını tek DataFrame'de birleştir
        self.prices = pd.DataFrame(
            {t: price_data[t]["Close"] for t in self.tickers}
        ).dropna()

        self.returns     = None
        self.mean_returns = None
        self.cov_matrix  = None

    def fit(self):
        """
        Günlük getiri, ortalama getiri ve kovaryans matrisini hesaplar.
        Kovaryans matrisi hisseler arasındaki birlikte hareket etme eğilimini ölçer.
        """
        self.returns      = self.prices.pct_change().dropna()
        self.mean_returns  = self.returns.mean()
        self.cov_matrix    = self.returns.cov()

        print(f"[Portfolio] {self.n} hisse, {len(self.returns)} gün verisi hazırlandı.")
        print(f"[Portfolio] Hisseler: {self.tickers}")

    def optimize(self, strategy: str = "max_sharpe") -> dict:
        """
        Portföy optimizasyonu çalıştırır.

        Args:
            strategy: "max_sharpe" veya "min_volatility"

        Returns:
            {ticker: ağırlık, "annual_return", "annual_volatility", "sharpe_ratio"}
        """
        if self.returns is None:
            raise RuntimeError("Önce fit() çağırın.")

        # Başlangıç tahmini: eşit ağırlık
        x0 = np.ones(self.n) / self.n

        # Kısıt: ağırlıkların toplamı 1 olmalı
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1}

        # Sınırlar: her hisse 0-100% arası (açığa satış yok)
        bounds = tuple((0, 1) for _ in range(self.n))

        objective = negative_sharpe if strategy == "max_sharpe" else minimum_volatility

        result = minimize(
            objective,
            x0,
            args=(self.mean_returns, self.cov_matrix, self.risk_free_rate),
            method="SLSQP",        # Sequential Least Squares Programming
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12}
        )

        if not result.success:
            print(f"[Portfolio] UYARI: Optimizasyon tam yakınsamamadı: {result.message}")

        opt_weights = result.x
        ann_ret, ann_vol, sharpe = compute_portfolio_stats(
            opt_weights, self.mean_returns, self.cov_matrix, self.risk_free_rate
        )

        output = {t: round(float(w), 4) for t, w in zip(self.tickers, opt_weights)}
        output.update({
            "annual_return"    : round(ann_ret, 4),
            "annual_volatility": round(ann_vol, 4),
            "sharpe_ratio"     : round(sharpe, 4),
            "strategy"         : strategy
        })

        print(f"\n[Portfolio] {strategy.upper()} Sonuçları:")
        for t, w in zip(self.tickers, opt_weights):
            print(f"  {t:12s}: %{w*100:.1f}")
        print(f"  Yıllık Getiri   : %{ann_ret*100:.2f}")
        print(f"  Yıllık Volatilite: %{ann_vol*100:.2f}")
        print(f"  Sharpe Ratio    : {sharpe:.3f}")

        return output

    def efficient_frontier(self, n_points: int = 200) -> pd.DataFrame:
        """
        Verimli Sınır (Efficient Frontier) noktalarını üretir.
        Her hedef getiri için minimum volatiliteyi bulur.
        Dashboard'daki risk-getiri grafiği bu veriyle çizilir.

        Returns:
            DataFrame: volatility, return, sharpe sütunlarıyla EF noktaları
        """
        if self.returns is None:
            raise RuntimeError("Önce fit() çağırın.")

        target_returns = np.linspace(
            self.mean_returns.min() * 252,
            self.mean_returns.max() * 252,
            n_points
        )

        ef_points = []
        for target in target_returns:
            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1},
                {"type": "eq", "fun": lambda w, t=target: np.dot(w, self.mean_returns) * 252 - t}
            ]
            bounds = tuple((0, 1) for _ in range(self.n))
            result = minimize(
                minimum_volatility,
                np.ones(self.n) / self.n,
                args=(self.mean_returns, self.cov_matrix, self.risk_free_rate),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 500}
            )
            if result.success:
                _, vol, sharpe = compute_portfolio_stats(
                    result.x, self.mean_returns, self.cov_matrix, self.risk_free_rate
                )
                ef_points.append({"return": target, "volatility": vol, "sharpe": sharpe})

        return pd.DataFrame(ef_points)

    def correlation_matrix(self) -> pd.DataFrame:
        """Hisseler arası korelasyon matrisini döner (ısı haritası için)."""
        return self.returns.corr()

    def individual_stats(self) -> pd.DataFrame:
        """Her hissenin bireysel getiri ve risk istatistikleri."""
        stats = []
        for ticker in self.tickers:
            r = self.returns[ticker]
            ann_ret = r.mean() * 252
            ann_vol = r.std() * np.sqrt(252)
            sharpe  = (ann_ret - self.risk_free_rate) / ann_vol
            stats.append({
                "Ticker"    : ticker,
                "Yıllık Getiri" : round(ann_ret * 100, 2),
                "Yıllık Volatilite": round(ann_vol * 100, 2),
                "Sharpe Ratio": round(sharpe, 3),
                "Max Drawdown": round(self._max_drawdown(ticker) * 100, 2)
            })
        return pd.DataFrame(stats).set_index("Ticker")

    def _max_drawdown(self, ticker: str) -> float:
        """Bir hissenin maksimum çöküş oranını hesaplar (tepe → dip)."""
        prices = self.prices[ticker]
        rolling_max = prices.cummax()
        drawdown    = (prices - rolling_max) / rolling_max
        return drawdown.min()
