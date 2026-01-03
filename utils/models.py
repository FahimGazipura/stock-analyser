# utils/models.py

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib  # for saving/loading models if needed later
import os

# Optional: Cache directory for saved models
MODEL_CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "model_cache")
os.makedirs(MODEL_CACHE_DIR, exist_ok=True)

class NextDayPredictor:
    """
    ML model to predict next-day closing price (regression).
    Used in Grok Analyse.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            random_state=42
        )
        self.features = None

    def fit(self, df: pd.DataFrame, feature_cols: list):
        self.features = feature_cols
        X = df[feature_cols]
        y = df["target"]  # next day close

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.features is None:
            raise ValueError("Model not trained yet.")
        X = df[self.features]
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def save(self, ticker: str):
        path = os.path.join(MODEL_CACHE_DIR, f"{ticker}_nextday.pkl")
        joblib.dump({"scaler": self.scaler, "model": self.model, "features": self.features}, path)

    def load(self, ticker: str):
        path = os.path.join(MODEL_CACHE_DIR, f"{ticker}_nextday.pkl")
        if os.path.exists(path):
            data = joblib.load(path)
            self.scaler = data["scaler"]
            self.model = data["model"]
            self.features = data["features"]
            return True
        return False


class IntradayBuyerClassifier:
    """
    ML model for intraday long entry probability (classification).
    Used in Pro Intraday Buyer tabs.
    """
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=300,
            class_weight='balanced',
            random_state=42
        )
        self.features = None

    def fit(self, df: pd.DataFrame, feature_cols: list, use_smote: bool = True):
        self.features = feature_cols
        X = df[feature_cols]
        y = df["target"]  # 1 if price up in horizon

        if use_smote and y.sum() > 5:
            smote = SMOTE(random_state=42)
            X, y = smote.fit_resample(X, y)

        self.model.fit(X, y)

    def predict_proba_up(self, df: pd.DataFrame) -> np.ndarray:
        if self.features is None:
            raise ValueError("Model not trained.")
        X = df[self.features]
        probs = self.model.predict_proba(X)
        return probs[:, 1]  # probability of up move

    def get_feature_importance(self) -> pd.Series:
        if self.features is None:
            return pd.Series()
        return pd.Series(self.model.feature_importances_, index=self.features).sort_values(ascending=False)


# Helper function for quick training & prediction
def train_next_day_model(df: pd.DataFrame, feature_cols: list) -> NextDayPredictor:
    predictor = NextDayPredictor()
    predictor.fit(df, feature_cols)
    return predictor


def train_intraday_buyer_model(df: pd.DataFrame, feature_cols: list, use_smote: bool = True) -> IntradayBuyerClassifier:
    classifier = IntradayBuyerClassifier()
    classifier.fit(df, feature_cols, use_smote=use_smote)
    return classifier