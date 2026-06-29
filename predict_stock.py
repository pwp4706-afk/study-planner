#!/usr/bin/env python3
"""주가 예측 프로그램 — CLI 진입점.

지도 학습(회귀)과 비지도 학습(PCA + KMeans 국면 탐지)을 결합하여
다음 거래일의 주가를 예측한다.

사용 예시
---------
# 합성 데이터로 데모 실행 (인터넷 불필요)
python predict_stock.py --demo

# 내 CSV 파일로 예측 (Date, Close 컬럼 필요)
python predict_stock.py --csv my_stock.csv

# 모델 선택 및 결과 그래프 저장
python predict_stock.py --demo --model gradient_boosting --plot result.png

# 국면(비지도) 사용 여부 비교
python predict_stock.py --demo --no-regimes
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from stock_predictor import (
    StockPredictionPipeline,
    generate_synthetic_prices,
    load_prices,
)


def _print_header(text: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def _print_results(results: dict) -> None:
    m = results["metrics"]
    _print_header("📊 모델 평가 결과 (테스트 구간 = 미래 데이터)")
    print(f"  모델               : {results['model_name']}")
    print(f"  예측 시계(horizon) : {results['horizon']}일 후")
    print(f"  학습/테스트 샘플   : {results['n_train']} / {results['n_test']}")
    print(f"  국면(비지도) 사용  : {'예' if results['use_regimes'] else '아니오'}")
    print("-" * 60)
    print(f"  RMSE (가격 오차)      : {m['rmse']:.4f}")
    print(f"  MAE  (가격 오차)      : {m['mae']:.4f}")
    print(f"  MAPE (%)              : {m['mape']:.2f}%")
    print(f"  R²   (설명력)         : {m['r2']:.4f}")
    print(f"  방향 정확도           : {m['directional_accuracy'] * 100:.2f}%")
    print(f"  베이스라인(naive) RMSE: {results['naive_rmse']:.4f}")
    improve = (results["naive_rmse"] - m["rmse"]) / results["naive_rmse"] * 100
    print(f"  → naive 대비 개선      : {improve:+.2f}%")

    if results["use_regimes"]:
        _print_header("🔍 비지도 학습: 탐지된 시장 국면(regime)")
        ev = results["explained_variance"]
        print(f"  PCA 주성분 설명 분산: {[f'{v:.1%}' for v in ev]} "
              f"(누적 {sum(ev):.1%})")
        names = results["regime_names"]
        prof = results["regime_profiles"]
        for regime in sorted(names):
            cnt = int(prof.loc[regime, "_count"])
            ret = prof.loc[regime, "return_5d"] * 100
            vol = prof.loc[regime, "volatility_20"] * 100
            print(f"  • 국면 {regime} = {names[regime]:<14} "
                  f"(샘플 {cnt}개, 평균 5일수익률 {ret:+.2f}%, 변동성 {vol:.2f}%)")

    fi = results["feature_importance"]
    if fi is not None:
        _print_header("⭐ 특징 중요도 Top 8 (지도 학습)")
        for name, val in fi.head(8).items():
            bar = "█" * int(val / fi.max() * 30)
            print(f"  {name:<18} {val:.4f} {bar}")


def _print_next_prediction(pred: dict) -> None:
    _print_header("🔮 다음 거래일 예측")
    print(f"  기준일      : {pred['as_of'].date()}")
    print(f"  현재 종가   : {pred['current_close']:.2f}")
    print(f"  예측 종가   : {pred['predicted_price']:.2f}")
    print(f"  예측 수익률 : {pred['predicted_return'] * 100:+.2f}%")
    print(f"  방향        : {pred['direction']}")
    print(f"  현재 국면   : {pred['current_regime']}")
    print("\n  ⚠️  주의: 이 예측은 교육·연구용입니다. 실제 투자 판단에 "
          "사용하지 마세요.")


def _save_plot(results: dict, path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib 가 없어 그래프를 건너뜁니다. (pip install matplotlib)")
        return

    idx = results["test_index"]
    fig, ax = plt.subplots(figsize=(12, 6))
    # 환경에 한글 폰트가 없을 수 있어 차트 라벨은 영문으로 표기한다.
    ax.plot(idx, results["test_true_price"], label="Actual Close", linewidth=1.8)
    ax.plot(idx, results["test_pred_price"], label="Predicted Close",
            linewidth=1.4, alpha=0.85, linestyle="--")
    ax.set_title(f"Stock Price Prediction - {results['model_name']} "
                 f"(Directional Acc {results['metrics']['directional_accuracy']*100:.1f}%)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\n📈 그래프를 저장했습니다: {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="지도 + 비지도 학습 기반 주가 예측 프로그램",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="OHLCV CSV 파일 경로 (Date, Close 컬럼 필요)")
    src.add_argument("--demo", action="store_true",
                     help="합성 데이터로 데모 실행 (인터넷 불필요)")

    parser.add_argument("--model", default="random_forest",
                        choices=["random_forest", "gradient_boosting", "ridge"],
                        help="지도 학습 회귀 모델 (기본: random_forest)")
    parser.add_argument("--regimes", type=int, default=3,
                        help="비지도 학습으로 탐지할 시장 국면 수 (기본: 3)")
    parser.add_argument("--horizon", type=int, default=1,
                        help="며칠 후를 예측할지 (기본: 1)")
    parser.add_argument("--no-regimes", action="store_true",
                        help="비지도 국면 특징을 사용하지 않음")
    parser.add_argument("--days", type=int, default=1000,
                        help="데모 데이터 일수 (기본: 1000)")
    parser.add_argument("--plot", metavar="PATH",
                        help="예측 결과 그래프를 PNG 로 저장")

    args = parser.parse_args(argv)

    # 데이터 로딩
    if args.demo:
        print(f"합성 주가 데이터 생성 중... ({args.days}일)")
        df = generate_synthetic_prices(n_days=args.days)
    else:
        print(f"CSV 로딩 중: {args.csv}")
        try:
            df = load_prices(args.csv)
        except (FileNotFoundError, ValueError) as e:
            print(f"오류: {e}", file=sys.stderr)
            return 1

    print(f"데이터 기간: {df.index[0].date()} ~ {df.index[-1].date()} "
          f"({len(df)} 거래일)")

    # 파이프라인 실행
    pipeline = StockPredictionPipeline(
        model_name=args.model,
        n_regimes=args.regimes,
        horizon=args.horizon,
        use_regimes=not args.no_regimes,
    )
    try:
        results = pipeline.run(df)
    except ValueError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1

    _print_results(results)

    next_pred = pipeline.predict_next(df)
    _print_next_prediction(next_pred)

    if args.plot:
        _save_plot(results, args.plot)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
