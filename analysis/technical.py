# RSI, MACD, Bollinger Bands ve diğer teknik göstergeleri hesaplar.
# 'ta' (Technical Analysis) kütüphanesi kullanılır; tüm hesaplamalar
# pandas Series üzerinde çalışır — harici veri gerektirmez.

import pandas as pd
import ta


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    DataFrame'e tüm teknik göstergeleri ekler.
    Orijinal df'i değiştirmez; kopyası üzerinde çalışır.

    Eklenen göstergeler:
        - RSI (14 günlük)
        - MACD + Signal + Histogram
        - Bollinger Bands (Üst / Orta / Alt bant)
        - SMA 20 ve SMA 50 (Basit Hareketli Ortalama)
        - EMA 20 (Üstel Hareketli Ortalama)
        - ATR (Average True Range — volatilite ölçümü)
        - OBV (On Balance Volume — hacim/fiyat ilişkisi)
    """
    data = df.copy()
    close = data["Close"]
    high  = data["High"]
    low   = data["Low"]
    volume = data["Volume"]

    #RSI (Relative Strength Index)
    # 0-100 arasında değer alır.
    # RSI < 30 → aşırı satım (alım sinyali), RSI > 70 → aşırı alım (satım sinyali) -- RSI = 50  → Nötr
    data["RSI"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()

    #MACD (Moving Average Convergence Divergence)
    # Hızlı EMA (12) ile yavaş EMA (26) farkıdır.
    # Signal line: MACD'nin 9 günlük EMA'sı
    # Histogram: MACD - Signal → momentum yönünü gösterir
    macd_obj          = ta.trend.MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
    data["MACD"]      = macd_obj.macd()
    data["MACD_Signal"] = macd_obj.macd_signal()
    data["MACD_Hist"] = macd_obj.macd_diff()

    #Bollinger Bands
    # Orta bant: 20 günlük SMA
    # Üst bant: SMA + 2 * standart sapma
    # Alt bant: SMA - 2 * standart sapma
    # Fiyat üst banda yakınsa aşırı alım, alt banda yakınsa aşırı satım
    bb                  = ta.volatility.BollingerBands(close=close, window=20, window_dev=2)
    data["BB_Upper"]    = bb.bollinger_hband()
    data["BB_Middle"]   = bb.bollinger_mavg()
    data["BB_Lower"]    = bb.bollinger_lband()
    data["BB_Width"]    = bb.bollinger_wband()   # Bant genişliği → volatilite

    #Hareketli Ortalamalar
    data["SMA_20"] = ta.trend.SMAIndicator(close=close, window=20).sma_indicator()
    data["SMA_50"] = ta.trend.SMAIndicator(close=close, window=50).sma_indicator()
    data["EMA_20"] = ta.trend.EMAIndicator(close=close, window=20).ema_indicator()

    #ATR (Average True Range)
    # Belirli bir pencerede fiyat dalgalanma büyüklüğünü ölçer.
    # Yüksek ATR → yüksek volatilite
    data["ATR"] = ta.volatility.AverageTrueRange(high=high, low=low, close=close, window=14).average_true_range()

    #OBV (On Balance Volume)
    # Fiyat yükselirse hacmi toplar, düşerse çıkarır.
    # Trend gücünü hacimle doğrulamak için kullanılır.
    data["OBV"] = ta.volume.OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()

    return data


def generate_signals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Teknik göstergelere göre basit alım/satım sinyalleri üretir.

    Sinyal mantığı:
        +1 → Alım (BUY)
         0 → Bekle (HOLD)
        -1 → Satım (SELL)

    Kullanılan kurallar:
        - RSI < 30  → alım, RSI > 70 → satım
        - MACD > Signal line → alım, MACD < Signal → satım
        - Fiyat < BB Alt bant → alım, fiyat > BB Üst bant → satım
    """
    data = df.copy()

    # Her gösterge için ayrı sinyal sütunu
    data["Signal_RSI"]  = 0
    data["Signal_MACD"] = 0
    data["Signal_BB"]   = 0

    # RSI sinyali
    data.loc[data["RSI"] < 30, "Signal_RSI"] =  1
    data.loc[data["RSI"] > 70, "Signal_RSI"] = -1

    # MACD sinyali (crossover)
    data.loc[data["MACD"] > data["MACD_Signal"], "Signal_MACD"] =  1
    data.loc[data["MACD"] < data["MACD_Signal"], "Signal_MACD"] = -1

    # Bollinger Bands sinyali
    data.loc[data["Close"] < data["BB_Lower"], "Signal_BB"] =  1
    data.loc[data["Close"] > data["BB_Upper"], "Signal_BB"] = -1

    # Birleşik sinyal: 3 göstergenin ortalaması, yön belirlenir
    data["Signal_Combined"] = (
        data["Signal_RSI"] + data["Signal_MACD"] + data["Signal_BB"]
    ) / 3

    return data


def compute_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Günlük ve kümülatif getirileri hesaplar.
    """
    data = df.copy()
    data["Daily_Return"]      = data["Close"].pct_change()          # Günlük % değişim
    data["Cumulative_Return"] = (1 + data["Daily_Return"]).cumprod() - 1  # Kümülatif getiri
    data["Log_Return"]        = pd.np.log(data["Close"] / data["Close"].shift(1)) if hasattr(pd, 'np') \
                                else __import__('numpy').log(data["Close"] / data["Close"].shift(1))
    return data
