"""주가 예측 패키지.

지도 학습(회귀)과 비지도 학습(군집화 · 차원 축소)을 결합하여
다음 거래일의 주가를 예측한다.
"""

from .data import load_prices, generate_synthetic_prices
from .features import build_features
from .unsupervised import RegimeDetector
from .supervised import PricePredictor
from .pipeline import StockPredictionPipeline

__all__ = [
    "load_prices",
    "generate_synthetic_prices",
    "build_features",
    "RegimeDetector",
    "PricePredictor",
    "StockPredictionPipeline",
]

__version__ = "1.0.0"
