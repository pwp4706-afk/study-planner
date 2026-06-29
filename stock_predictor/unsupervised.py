"""비지도 학습 모듈 — 시장 국면(regime) 탐지.

PCA 로 특징을 압축하고 KMeans 로 시장 상태를 군집화한다.
탐지된 국면 라벨은 지도 학습 모델에 추가 특징으로 들어가,
"지금이 어떤 시장이냐"에 따라 예측을 조정할 수 있게 한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class RegimeDetector:
    """PCA + KMeans 로 시장 국면을 비지도 학습으로 탐지한다."""

    def __init__(self, n_regimes: int = 3, n_components: int = 3, random_state: int = 42):
        self.n_regimes = n_regimes
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.kmeans = KMeans(n_clusters=n_regimes, random_state=random_state, n_init=10)
        self._fitted = False
        self.regime_profiles_: pd.DataFrame | None = None

    def fit(self, features: pd.DataFrame) -> "RegimeDetector":
        """특징 데이터로 PCA 와 KMeans 를 학습한다."""
        X = self.scaler.fit_transform(features.values)
        Z = self.pca.fit_transform(X)
        labels = self.kmeans.fit_predict(Z)
        self._fitted = True
        self._profile_regimes(features, labels)
        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """각 행이 속한 시장 국면 라벨을 반환한다."""
        if not self._fitted:
            raise RuntimeError("먼저 fit() 을 호출하세요.")
        X = self.scaler.transform(features.values)
        Z = self.pca.transform(X)
        return self.kmeans.predict(Z)

    def fit_predict(self, features: pd.DataFrame) -> np.ndarray:
        self.fit(features)
        return self.predict(features)

    def transform_pca(self, features: pd.DataFrame) -> np.ndarray:
        """특징을 PCA 주성분 공간으로 변환한다."""
        if not self._fitted:
            raise RuntimeError("먼저 fit() 을 호출하세요.")
        return self.pca.transform(self.scaler.transform(features.values))

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        return self.pca.explained_variance_ratio_

    def _profile_regimes(self, features: pd.DataFrame, labels: np.ndarray) -> None:
        """각 국면의 평균 특징을 계산해 해석 가능한 프로필을 만든다."""
        tmp = features.copy()
        tmp["_regime"] = labels
        profile = tmp.groupby("_regime").mean()
        profile["_count"] = pd.Series(labels).value_counts().sort_index().values
        self.regime_profiles_ = profile

    def label_names(self) -> dict[int, str]:
        """국면 프로필을 바탕으로 사람이 읽을 수 있는 이름을 붙인다.

        평균 수익률과 변동성을 기준으로 강세/약세/횡보 등으로 분류한다.
        """
        if self.regime_profiles_ is None:
            return {}
        names: dict[int, str] = {}
        prof = self.regime_profiles_
        ret_col = "return_5d" if "return_5d" in prof.columns else prof.columns[0]
        vol_col = "volatility_20" if "volatility_20" in prof.columns else None

        ret_median = prof[ret_col].median()
        vol_median = prof[vol_col].median() if vol_col else None
        for regime, row in prof.iterrows():
            high_vol = vol_col is not None and row[vol_col] > vol_median
            if row[ret_col] > ret_median:
                names[regime] = "강세장(상승추세)" if not high_vol else "변동성 강세장"
            elif row[ret_col] < ret_median:
                names[regime] = "약세장(하락추세)" if high_vol else "약세/조정장"
            else:
                names[regime] = "횡보장"
        return names
