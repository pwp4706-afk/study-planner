"""주가 데이터 로딩 및 생성 모듈.

- CSV 파일에서 OHLCV 데이터를 읽거나
- 인터넷이 없는 환경을 위해 기하 브라운 운동(GBM) 기반의
  현실적인 합성 주가 데이터를 생성한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def load_prices(csv_path: str, date_column: str = "Date") -> pd.DataFrame:
    """CSV 파일에서 주가 데이터를 읽어온다.

    CSV는 최소한 Date, Close 컬럼을 포함해야 하며
    Open/High/Low/Volume 이 없으면 Close 로부터 합리적으로 채운다.

    Parameters
    ----------
    csv_path : str
        OHLCV 데이터가 담긴 CSV 경로.
    date_column : str
        날짜 컬럼 이름.

    Returns
    -------
    pd.DataFrame
        DatetimeIndex 를 가지며 OHLCV 컬럼을 갖는 데이터프레임.
    """
    df = pd.read_csv(csv_path)

    if date_column in df.columns:
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.sort_values(date_column).set_index(date_column)

    if "Close" not in df.columns:
        raise ValueError("CSV 파일에는 최소한 'Close' 컬럼이 있어야 합니다.")

    # 누락된 OHLCV 컬럼을 Close 기준으로 보완
    if "Open" not in df.columns:
        df["Open"] = df["Close"].shift(1).fillna(df["Close"])
    if "High" not in df.columns:
        df["High"] = df[["Open", "Close"]].max(axis=1)
    if "Low" not in df.columns:
        df["Low"] = df[["Open", "Close"]].min(axis=1)
    if "Volume" not in df.columns:
        df["Volume"] = 0.0

    return df[REQUIRED_COLUMNS].astype(float).dropna()


def generate_synthetic_prices(
    n_days: int = 1000,
    start_price: float = 100.0,
    annual_drift: float = 0.08,
    annual_volatility: float = 0.2,
    seed: int | None = 42,
    start_date: str = "2020-01-01",
) -> pd.DataFrame:
    """기하 브라운 운동 + 변동성 국면(regime) 변화를 가진 합성 주가 생성.

    실제 주식처럼 추세장/횡보장/급락장이 번갈아 나타나도록
    구간별로 드리프트와 변동성을 바꿔준다. 이렇게 하면
    비지도 학습(국면 군집화)이 의미 있는 패턴을 찾을 수 있다.

    Parameters
    ----------
    n_days : int
        생성할 거래일 수.
    start_price : float
        시작 종가.
    annual_drift : float
        연 환산 평균 기대수익률.
    annual_volatility : float
        연 환산 변동성.
    seed : int | None
        난수 시드 (재현성).
    start_date : str
        시작 날짜.

    Returns
    -------
    pd.DataFrame
        OHLCV 데이터프레임.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252.0  # 거래일 기준 하루

    # 시장 국면을 무작위로 전환하면서 드리프트/변동성을 변화시킨다.
    drifts = []
    vols = []
    day = 0
    while day < n_days:
        block = int(rng.integers(30, 120))  # 한 국면이 30~120일 지속
        regime = rng.choice(["bull", "bear", "sideways"], p=[0.45, 0.2, 0.35])
        if regime == "bull":
            d, v = annual_drift * 2.0, annual_volatility * 0.8
        elif regime == "bear":
            d, v = -annual_drift * 2.5, annual_volatility * 1.6
        else:  # sideways
            d, v = 0.0, annual_volatility * 0.9
        drifts.extend([d] * block)
        vols.extend([v] * block)
        day += block
    drifts = np.array(drifts[:n_days])
    vols = np.array(vols[:n_days])

    # GBM: S_t = S_{t-1} * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    shocks = rng.standard_normal(n_days)
    log_returns = (drifts - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * shocks
    close = start_price * np.exp(np.cumsum(log_returns))

    # OHLC 를 종가 주위로 그럴듯하게 구성
    open_ = np.empty(n_days)
    open_[0] = start_price
    open_[1:] = close[:-1]
    intraday = np.abs(rng.standard_normal(n_days)) * vols * np.sqrt(dt) * close
    high = np.maximum(open_, close) + intraday * 0.5
    low = np.minimum(open_, close) - intraday * 0.5
    # 거래량은 변동성이 클수록 증가하는 경향
    volume = (1e6 * (1 + 3 * np.abs(shocks) * vols / annual_volatility)).round()

    dates = pd.bdate_range(start=start_date, periods=n_days)
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )
