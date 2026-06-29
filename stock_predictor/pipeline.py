"""전체 파이프라인 — 비지도 + 지도 학습 결합.

흐름:
1. OHLCV 데이터 → 기술적 특징 생성 (features)
2. 비지도 학습: PCA + KMeans 로 시장 국면 탐지 (unsupervised)
3. 국면 라벨을 원-핫으로 특징에 추가
4. 지도 학습: 확장된 특징으로 다음 거래일 수익률 회귀 (supervised)
5. 시계열을 시간 순서대로 학습/테스트 분할하여 미래 누수 없이 평가
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS, build_features
from .supervised import PricePredictor, evaluate_predictions
from .unsupervised import RegimeDetector


class StockPredictionPipeline:
    """비지도 국면 탐지와 지도 가격 예측을 결합한 파이프라인."""

    def __init__(
        self,
        model_name: str = "random_forest",
        n_regimes: int = 3,
        horizon: int = 1,
        test_size: float = 0.2,
        use_regimes: bool = True,
    ):
        self.model_name = model_name
        self.n_regimes = n_regimes
        self.horizon = horizon
        self.test_size = test_size
        self.use_regimes = use_regimes

        self.regime_detector = RegimeDetector(n_regimes=n_regimes)
        self.predictor = PricePredictor(model_name=model_name)
        self.results_: dict | None = None

    def _add_regime_features(
        self, base: pd.DataFrame, regimes: np.ndarray
    ) -> pd.DataFrame:
        """국면 라벨을 원-핫 인코딩하여 특징에 추가한다."""
        X = base.copy()
        for r in range(self.n_regimes):
            X[f"regime_{r}"] = (regimes == r).astype(int)
        return X

    def run(self, df: pd.DataFrame) -> dict:
        """데이터프레임을 받아 전체 학습·평가를 수행한다.

        Returns
        -------
        dict
            평가 지표, 예측값, 국면 정보 등을 담은 결과 딕셔너리.
        """
        feat = build_features(df, horizon=self.horizon)
        base_features = feat[FEATURE_COLUMNS]
        target_return = feat["target_return"]
        target_price = feat["target_price"]
        current_close = feat["current_close"]

        # 시계열 분할: 과거로 학습, 미래로 테스트 (셔플 금지)
        n = len(feat)
        split = int(n * (1 - self.test_size))
        if split < 10 or n - split < 5:
            raise ValueError("데이터가 너무 적습니다. 더 긴 기간이 필요합니다.")

        train_idx = slice(0, split)
        test_idx = slice(split, n)

        # --- 비지도 학습: 학습 구간으로만 국면 탐지기 학습 (누수 방지) ---
        regime_names = {}
        if self.use_regimes:
            self.regime_detector.fit(base_features.iloc[train_idx])
            all_regimes = self.regime_detector.predict(base_features)
            regime_names = self.regime_detector.label_names()
            X = self._add_regime_features(base_features, all_regimes)
        else:
            X = base_features
            all_regimes = np.zeros(n, dtype=int)

        # --- 지도 학습 ---
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train = target_return.iloc[train_idx]

        self.predictor.fit(X_train, y_train)

        pred_return_test = self.predictor.predict_return(X_test)
        pred_price_test = current_close.iloc[test_idx].values * (1 + pred_return_test)

        metrics = evaluate_predictions(
            y_true_price=target_price.iloc[test_idx].values,
            y_pred_price=pred_price_test,
            y_true_return=target_return.iloc[test_idx].values,
            y_pred_return=pred_return_test,
        )

        # 베이스라인: "내일도 오늘과 같다"(naive) 와 비교
        naive_price = current_close.iloc[test_idx].values
        naive_rmse = float(
            np.sqrt(np.mean((target_price.iloc[test_idx].values - naive_price) ** 2))
        )

        self.results_ = {
            "model_name": self.model_name,
            "n_samples": n,
            "n_train": split,
            "n_test": n - split,
            "horizon": self.horizon,
            "use_regimes": self.use_regimes,
            "metrics": metrics,
            "naive_rmse": naive_rmse,
            "feature_importance": self.predictor.feature_importance(),
            "regime_names": regime_names,
            "regime_profiles": self.regime_detector.regime_profiles_
            if self.use_regimes
            else None,
            "explained_variance": self.regime_detector.explained_variance_ratio_
            if self.use_regimes
            else None,
            "test_index": feat.index[test_idx],
            "test_true_price": target_price.iloc[test_idx].values,
            "test_pred_price": pred_price_test,
            "test_regimes": all_regimes[test_idx],
        }
        return self.results_

    def predict_next(self, df: pd.DataFrame) -> dict:
        """가장 최근 데이터로 다음 거래일 가격을 예측한다.

        run() 으로 이미 학습된 모델을 사용한다.
        """
        if self.results_ is None:
            raise RuntimeError("먼저 run() 으로 모델을 학습하세요.")

        feat = build_features(df, horizon=self.horizon)
        base_features = feat[FEATURE_COLUMNS]
        last = base_features.iloc[[-1]]
        current = feat["current_close"].iloc[-1]

        if self.use_regimes:
            regime = self.regime_detector.predict(last)
            X = self._add_regime_features(last, regime)
            regime_name = self.results_["regime_names"].get(int(regime[0]), "알 수 없음")
        else:
            X = last
            regime_name = "사용 안 함"

        pred_return = float(self.predictor.predict_return(X)[0])
        pred_price = float(current * (1 + pred_return))

        return {
            "as_of": feat.index[-1],
            "current_close": float(current),
            "predicted_return": pred_return,
            "predicted_price": pred_price,
            "direction": "상승 📈" if pred_return > 0 else "하락 📉",
            "current_regime": regime_name,
        }
