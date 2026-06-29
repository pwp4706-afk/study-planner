"""기술적 지표 기반 특징 공학(feature engineering) 모듈.

원시 OHLCV 데이터로부터 머신러닝 모델이 학습할 수 있는
수익률 · 이동평균 · 변동성 · RSI · MACD 등의 특징을 만든다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """상대강도지수(RSI) 계산."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD 라인과 시그널 라인 계산."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


# 모델 학습에 사용할 특징 컬럼 목록
FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_10d",
    "ma_ratio_5",
    "ma_ratio_20",
    "ma_cross",
    "volatility_10",
    "volatility_20",
    "rsi_14",
    "macd",
    "macd_hist",
    "volume_ratio",
    "high_low_ratio",
    "close_open_ratio",
]


def build_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """OHLCV 데이터에서 특징과 예측 타깃을 생성한다.

    타깃은 두 가지를 만든다.
    - ``target_price``  : horizon 일 후의 종가 (지도 회귀 학습용)
    - ``target_return`` : horizon 일 후까지의 수익률
    - ``target_up``     : horizon 일 후 가격 상승 여부 (1/0, 분류용)

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV 데이터프레임.
    horizon : int
        며칠 후를 예측할지 (기본 1일 후).

    Returns
    -------
    pd.DataFrame
        특징 컬럼 + 타깃 컬럼을 가진 데이터프레임 (NaN 행 제거됨).
    """
    out = pd.DataFrame(index=df.index)
    close = df["Close"]

    # 과거 수익률
    out["return_1d"] = close.pct_change(1)
    out["return_5d"] = close.pct_change(5)
    out["return_10d"] = close.pct_change(10)

    # 이동평균 대비 현재가 비율 (1보다 크면 평균보다 높음)
    ma5 = close.rolling(5).mean()
    ma20 = close.rolling(20).mean()
    out["ma_ratio_5"] = close / ma5 - 1.0
    out["ma_ratio_20"] = close / ma20 - 1.0
    out["ma_cross"] = ma5 / ma20 - 1.0  # 골든/데드 크로스 신호

    # 변동성 (수익률의 표준편차)
    out["volatility_10"] = out["return_1d"].rolling(10).std()
    out["volatility_20"] = out["return_1d"].rolling(20).std()

    # 모멘텀 지표
    out["rsi_14"] = _rsi(close, 14)
    macd_line, signal_line = _macd(close)
    out["macd"] = macd_line
    out["macd_hist"] = macd_line - signal_line

    # 거래량 및 일중 변동
    out["volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
    out["high_low_ratio"] = (df["High"] - df["Low"]) / close
    out["close_open_ratio"] = (df["Close"] - df["Open"]) / df["Open"]

    # 예측 타깃
    out["target_price"] = close.shift(-horizon)
    out["target_return"] = close.shift(-horizon) / close - 1.0
    out["target_up"] = (out["target_return"] > 0).astype(int)

    # 현재 종가도 보관 (예측 결과를 가격으로 환산할 때 사용)
    out["current_close"] = close

    return out.replace([np.inf, -np.inf], np.nan).dropna()
