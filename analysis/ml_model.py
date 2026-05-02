# analysis/ml_model.py
# Teknik göstergelerden üretilen feature'lar kullanılarak
# bir sonraki günün fiyat yönünü tahmin eden ML modeli.
#
# Model: Random Forest Classifier (yorumlanabilir, overfitting'e dayanıklı)
# Alternatif model: Gradient Boosting (daha yüksek doğruluk için)

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")


#Feature Engineering

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Teknik göstergelerden ML için feature (özellik) matrisi oluşturur.

    Neden bu feature'lar?
        - RSI / MACD / BB: Momentum ve trend sinyalleri
        - ATR: Volatilite ölçümü (risk göstergesi)
        - SMA oranı: Fiyatın uzun dönem ortalamasına göre konumu
        - Hacim değişimi: Kurumsal ilgi / likidite
        - Gecikmeli getiriler: Son N günün fiyat hareketi
    """
    data = df.copy().dropna()

    features = pd.DataFrame(index=data.index)

    # Normalize edilmiş RSI (0-1 arası)
    features["rsi_norm"]       = data["RSI"] / 100

    # MACD'yi fiyata göre normalize et
    features["macd_norm"]      = data["MACD"] / data["Close"]
    features["macd_signal_norm"] = data["MACD_Signal"] / data["Close"]
    features["macd_hist_norm"] = data["MACD_Hist"] / data["Close"]

    # Bollinger Band pozisyonu: fiyat bant içinde nerede?
    # 0 = alt bant, 1 = üst bant
    bb_range = data["BB_Upper"] - data["BB_Lower"]
    features["bb_position"]    = (data["Close"] - data["BB_Lower"]) / bb_range.replace(0, np.nan)
    features["bb_width_norm"]  = data["BB_Width"] / 100

    # Fiyatın hareketli ortalamalara oranı
    features["price_to_sma20"] = data["Close"] / data["SMA_20"] - 1
    features["price_to_sma50"] = data["Close"] / data["SMA_50"] - 1
    features["sma20_to_sma50"] = data["SMA_20"] / data["SMA_50"] - 1  # Altın çapraz

    # ATR volatilite normalize
    features["atr_norm"]       = data["ATR"] / data["Close"]

    # Gecikmeli günlük getiriler (son 1, 3, 5 gün)
    for lag in [1, 3, 5]:
        features[f"return_lag{lag}"] = data["Daily_Return"].shift(lag)

    # Hacim değişimi (5 günlük ortalamaya göre)
    features["volume_ratio"]   = data["Volume"] / data["Volume"].rolling(5).mean()

    return features.dropna()


def build_target(df: pd.DataFrame, horizon: int = 1, threshold: float = 0.005) -> pd.Series:
    """
    Hedef değişkeni oluşturur: N gün sonra fiyat artacak mı?

    Args:
        horizon   : Kaç gün sonraya bakılacak (default: 1)
        threshold : Minimum değişim eşiği (default: %0.5)
                    Gürültüyü azaltmak için küçük hareketler 'HOLD' sayılır.

    Returns:
        0 → Düşecek (SELL), 1 → Yatay (HOLD), 2 → Yükselecek (BUY)
    """
    future_return = df["Close"].shift(-horizon) / df["Close"] - 1

    target = pd.Series(1, index=future_return.index, name="Target")  # Varsayılan: HOLD
    target[future_return >  threshold] = 2   # BUY
    target[future_return < -threshold] = 0   # SELL

    return target


#Model Eğitimi

class StockPredictor:
    """
    Hisse senedi yön tahmini için ML modeli.

    Kullanım:
        predictor = StockPredictor()
        predictor.train(features, target)
        preds = predictor.predict(features)
        report = predictor.evaluate(features, target)
    """

    def __init__(self, model_type: str = "random_forest"):
        self.model_type = model_type
        self.scaler     = StandardScaler()
        self.model      = self._init_model()
        self.is_trained = False
        self.feature_names = None

    def _init_model(self):
        if self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=200,       # 200 karar ağacı
                max_depth=8,            # Derinliği sınırla → overfitting önle
                min_samples_split=20,   # Dallanma için min örnek
                class_weight="balanced",# Dengesiz sınıflar için ağırlıklandır
                random_state=42,
                n_jobs=-1               # Tüm CPU çekirdeklerini kullan
            )
        elif self.model_type == "gradient_boosting":
            return GradientBoostingClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                random_state=42
            )
        else:
            raise ValueError(f"Bilinmeyen model tipi: {self.model_type}")

    def train(self, features: pd.DataFrame, target: pd.Series):
        """
        Modeli eğitir.

        Zaman serisi verisinde karıştırma yapmamak kritik önem taşır!
        Gelecekteki verilerin geçmişi 'kirletmemesi' için
        TimeSeriesSplit ile zaman sıralı çapraz doğrulama yapılır.
        """
        # İndeksleri hizala
        common_idx   = features.index.intersection(target.index)
        X = features.loc[common_idx].values
        y = target.loc[common_idx].values

        self.feature_names = features.columns.tolist()

        # Feature'ları normalize et (StandardScaler: ortalama=0, std=1)
        X_scaled = self.scaler.fit_transform(X)

        # TimeSeriesSplit: Geçmişten geleceğe doğru 5 katlı CV
        tscv = TimeSeriesSplit(n_splits=5)
        cv_scores = cross_val_score(self.model, X_scaled, y, cv=tscv, scoring="accuracy")
        print(f"[ML] Cross-val doğruluğu: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

        # Tüm veri ile final modeli eğit
        self.model.fit(X_scaled, y)
        self.is_trained = True
        print(f"[ML] Model eğitimi tamamlandı. ({len(X)} örnek)")

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Sınıf tahminleri döner: 0 (SELL), 1 (HOLD), 2 (BUY)"""
        if not self.is_trained:
            raise RuntimeError("Önce train() çağırın.")
        X_scaled = self.scaler.transform(features.values)
        return self.model.predict(X_scaled)

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Her sınıf için olasılık döner — dashboard'da güven skoru olarak gösterilir."""
        if not self.is_trained:
            raise RuntimeError("Önce train() çağırın.")
        X_scaled = self.scaler.transform(features.values)
        return self.model.predict_proba(X_scaled)

    def evaluate(self, features: pd.DataFrame, target: pd.Series) -> dict:
        """
        Son %20 veri üzerinde test sonuçlarını döner.
        NOT: Eğitim verisiyle test yapılmaz — bu 'data leakage' olur.
        """
        common_idx = features.index.intersection(target.index)
        X = features.loc[common_idx].values
        y = target.loc[common_idx].values

        # Zaman sırasına göre son %20 test seti
        split = int(len(X) * 0.8)
        X_test, y_test = X[split:], y[split:]
        X_test_scaled  = self.scaler.transform(X_test)

        y_pred = self.model.predict(X_test_scaled)

        report = classification_report(
            y_test, y_pred,
            target_names=["SELL", "HOLD", "BUY"],
            output_dict=True
        )
        cm = confusion_matrix(y_test, y_pred)

        print("\n[ML] Test Seti Sonuçları:")
        print(classification_report(y_test, y_pred, target_names=["SELL", "HOLD", "BUY"]))

        return {"report": report, "confusion_matrix": cm, "test_size": len(y_test)}

    def feature_importance(self) -> pd.Series:
        """
        Hangi feature'ın modele en çok katkı sağladığını gösterir.
        Bar grafik olarak dashboard'da gösterilecek.
        """
        if not self.is_trained or self.feature_names is None:
            raise RuntimeError("Önce train() çağırın.")
        importances = self.model.feature_importances_
        return pd.Series(importances, index=self.feature_names).sort_values(ascending=False)
