# Yahoo Finance üzerinden hisse senedi verisi çeker.
# yfinance kütüphanesi ile OHLCV (Open/High/Low/Close/Volume) verisi alınır.

import yfinance as yf
import pandas as pd


def fetch_stock_data(ticker: str, period: str = "2y", interval: str = "1d") -> pd.DataFrame:
    """
    Belirtilen hisse senedinin tarihsel verisini çeker.

    Args:
        ticker  : Hisse kodu (ör: "AAPL", "THYAO.IS", "GARAN.IS")
        period  : Kaç yıllık veri (ör: "1y", "2y", "5y")
        interval: Veri aralığı (ör: "1d", "1wk", "1mo")

    Returns:
        OHLCV sütunlarını içeren temizlenmiş DataFrame
    """
    print(f"[Fetcher] {ticker} verisi çekiliyor... (period={period}, interval={interval})")

    raw = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False)

    if raw.empty:
        raise ValueError(f"'{ticker}' için veri bulunamadı. Ticker'ı kontrol edin.")

    # Sütun isimlerini düzleştir (MultiIndex olabilir)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    # Sadece ihtiyaç duyulan sütunları al ve yeniden adlandır
    df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    df.dropna(inplace=True) #borsa kapalı olduğunda çıkan nan değerleri siler.

    print(f"[Fetcher] {len(df)} satır veri alındı ({df.index[0].date()} - {df.index[-1].date()})")
    return df


def fetch_multiple(tickers: list, period: str = "2y") -> dict:
    """
    Birden fazla hisse senedinin verilerini çekip sözlük olarak döner.
    !!!Listedeki tüm hisseleri tek seferde çeker

    Returns:
        {ticker: DataFrame} formatında sözlük
    """
    result = {}
    for ticker in tickers:
        try:
            result[ticker] = fetch_stock_data(ticker, period=period)
        except ValueError as e:
            print(f"[Fetcher] UYARI: {e}")
    return result


def get_company_info(ticker: str) -> dict:
    """
    Şirket hakkındaki bilgileri döner (isim, sektör, piyasa değeri vb.)
    """
    info = yf.Ticker(ticker).info
    return {
        "name"         : info.get("longName", ticker),
        "sector"       : info.get("sector", "N/A"),
        "industry"     : info.get("industry", "N/A"),
        "market_cap"   : info.get("marketCap", None),
        "currency"     : info.get("currency", "USD"),
        "country"      : info.get("country", "N/A"),
    }
