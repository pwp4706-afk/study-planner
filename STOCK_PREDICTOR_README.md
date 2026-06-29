# 📈 주가 예측 프로그램 (지도 + 비지도 학습)

지도 학습(회귀)과 비지도 학습(PCA + KMeans 군집화)을 **결합**하여
다음 거래일의 주가를 예측하는 Python 프로그램입니다.

> ⚠️ **교육·연구 목적 전용입니다.** 실제 투자 판단에 사용하지 마세요.
> 주가는 본질적으로 예측이 매우 어려우며, 이 프로그램은 머신러닝
> 기법을 학습하기 위한 예제입니다.

---

## 🧠 어떻게 동작하나요?

```
OHLCV 데이터
   │
   ▼
① 특징 공학 (features.py)
   수익률 · 이동평균 · 변동성 · RSI · MACD · 거래량 비율 ...
   │
   ▼
② 비지도 학습 (unsupervised.py)   ← 정답 없이 패턴 발견
   PCA 로 차원 축소 → KMeans 로 "시장 국면" 군집화
   (강세장 / 약세장 / 횡보장 자동 분류)
   │
   ▼
③ 국면 라벨을 특징에 추가 (원-핫 인코딩)
   │
   ▼
④ 지도 학습 (supervised.py)        ← 정답(다음날 수익률)으로 학습
   RandomForest / GradientBoosting / Ridge 회귀
   │
   ▼
⑤ 시계열 분할 평가 (pipeline.py)
   과거로 학습 → 미래로 테스트 (미래 정보 누수 방지)
```

### 지도 학습 vs 비지도 학습의 역할

| 구분 | 사용 기법 | 역할 |
|------|-----------|------|
| **비지도 학습** | PCA, KMeans | 정답 없이 데이터에서 "지금이 어떤 시장인가(국면)"를 스스로 발견 |
| **지도 학습** | RandomForest, GradientBoosting, Ridge | "다음 거래일 수익률"이라는 정답을 보고 예측 규칙 학습 |

비지도 학습이 찾아낸 **시장 국면**을 지도 학습 모델의 추가 입력으로
넣어, "지금이 약세장이냐 강세장이냐"에 따라 예측을 다르게 합니다.

---

## 🚀 설치 및 실행

```bash
# 1) 의존성 설치
pip install -r requirements.txt

# 2) 합성 데이터로 데모 실행 (인터넷 불필요)
python predict_stock.py --demo

# 3) 결과 그래프 저장
python predict_stock.py --demo --plot result.png

# 4) 내 CSV 데이터로 예측 (최소 Date, Close 컬럼 필요)
python predict_stock.py --csv my_stock.csv
```

### 주요 옵션

| 옵션 | 설명 | 기본값 |
|------|------|--------|
| `--demo` | 합성 주가 데이터로 실행 | - |
| `--csv PATH` | CSV 파일로 실행 | - |
| `--model` | `random_forest` / `gradient_boosting` / `ridge` | `random_forest` |
| `--regimes N` | 탐지할 시장 국면 수 | `3` |
| `--horizon N` | 며칠 후를 예측할지 | `1` |
| `--no-regimes` | 비지도 국면 특징 끄기 (효과 비교용) | - |
| `--days N` | 데모 데이터 일수 | `1000` |
| `--plot PATH` | 예측 결과 그래프 PNG 저장 | - |

---

## 📊 평가 지표

- **RMSE / MAE / MAPE** : 예측 가격과 실제 가격의 오차
- **R²** : 모델이 가격 변동을 설명하는 정도
- **방향 정확도(Directional Accuracy)** : 상승/하락 **방향**을 맞춘 비율
  (트레이딩에서는 절대 가격보다 방향이 더 중요합니다)
- **naive 베이스라인 대비 개선율** : "내일 가격 = 오늘 가격"이라는
  단순 가정보다 얼마나 나은지 비교

> 💡 가격 자체의 R²는 높게 나오기 쉽지만(가격은 천천히 변하므로),
> **방향 정확도**가 50%를 의미 있게 넘기는 것은 매우 어렵습니다.
> 이것이 주가 예측의 본질적 한계를 보여줍니다.

---

## 📁 CSV 입력 형식

```csv
Date,Open,High,Low,Close,Volume
2023-01-02,100.0,101.5,99.2,100.8,1500000
2023-01-03,100.8,102.0,100.1,101.5,1320000
...
```

- 필수: `Date`, `Close`
- 선택: `Open`, `High`, `Low`, `Volume` (없으면 `Close`에서 자동 보완)
- 야후 파이낸스 등에서 받은 CSV를 그대로 사용할 수 있습니다.

---

## 🗂 파일 구조

```
predict_stock.py            # CLI 진입점
stock_predictor/
├── __init__.py
├── data.py                 # 데이터 로딩 / 합성 데이터 생성
├── features.py             # 기술적 지표 특징 공학
├── unsupervised.py         # PCA + KMeans 시장 국면 탐지 (비지도)
├── supervised.py           # 회귀 모델 + 평가 (지도)
└── pipeline.py             # 전체 파이프라인 결합
requirements.txt
```
