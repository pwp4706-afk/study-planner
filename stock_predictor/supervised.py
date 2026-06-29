"""지도 학습 모듈 — 주가/수익률 예측.

다음 거래일의 수익률을 회귀로 예측한 뒤 현재가에 곱해
예측 종가를 산출한다. 선형 회귀와 랜덤 포레스트 두 가지를
지원하며, 비지도 학습이 만든 국면 라벨을 추가 특징으로 받는다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


MODELS = {
    "random_forest": lambda: RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
    ),
    "gradient_boosting": lambda: GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42
    ),
    "ridge": lambda: Pipeline(
        [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]
    ),
}


class PricePredictor:
    """다음 거래일 수익률을 예측하는 지도 학습 회귀 모델."""

    def __init__(self, model_name: str = "random_forest"):
        if model_name not in MODELS:
            raise ValueError(f"지원하지 않는 모델: {model_name}. 선택지: {list(MODELS)}")
        self.model_name = model_name
        self.model = MODELS[model_name]()
        self.feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "PricePredictor":
        """특징 X 와 타깃 수익률 y 로 모델을 학습한다."""
        self.feature_names_ = list(X.columns)
        self.model.fit(X.values, y.values)
        return self

    def predict_return(self, X: pd.DataFrame) -> np.ndarray:
        """다음 거래일 수익률을 예측한다."""
        return self.model.predict(X.values)

    def predict_price(self, X: pd.DataFrame, current_close: pd.Series) -> np.ndarray:
        """예측 수익률을 현재 종가에 적용해 예측 종가를 반환한다."""
        pred_return = self.predict_return(X)
        return current_close.values * (1.0 + pred_return)

    def feature_importance(self) -> pd.Series | None:
        """트리 기반 모델의 특징 중요도를 반환한다."""
        if self.feature_names_ is None:
            return None
        model = self.model
        if hasattr(model, "named_steps"):  # Pipeline (ridge)
            model = model.named_steps["model"]
            if hasattr(model, "coef_"):
                return pd.Series(
                    np.abs(model.coef_), index=self.feature_names_
                ).sort_values(ascending=False)
            return None
        if hasattr(model, "feature_importances_"):
            return pd.Series(
                model.feature_importances_, index=self.feature_names_
            ).sort_values(ascending=False)
        return None


def evaluate_predictions(
    y_true_price: np.ndarray,
    y_pred_price: np.ndarray,
    y_true_return: np.ndarray,
    y_pred_return: np.ndarray,
) -> dict[str, float]:
    """예측 성능을 다양한 지표로 평가한다.

    - RMSE / MAE / R² : 가격 예측 정확도
    - 방향 정확도(directional accuracy) : 상승/하락 방향을 맞춘 비율
      (트레이딩에서는 절대 가격보다 방향이 더 중요하다)
    """
    rmse = float(np.sqrt(mean_squared_error(y_true_price, y_pred_price)))
    mae = float(mean_absolute_error(y_true_price, y_pred_price))
    r2 = float(r2_score(y_true_price, y_pred_price))

    # 방향 정확도
    correct_direction = np.sign(y_pred_return) == np.sign(y_true_return)
    directional_acc = float(np.mean(correct_direction))

    # MAPE (평균 절대 백분율 오차)
    mape = float(np.mean(np.abs((y_true_price - y_pred_price) / y_true_price)) * 100)

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "directional_accuracy": directional_acc,
    }
