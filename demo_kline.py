"""
用外部数据（如 K 线 CSV）测试预测引擎。

用法:
    python demo_kline.py data.csv                  # 默认取 'close' 列
    python demo_kline.py data.csv --col mid        # 取指定列
    python demo_kline.py data.csv --horizon 20     # 预测跨度
    python demo_kline.py data.csv --no-header      # 无表头的纯数据文件

CSV 格式支持:
  - OHLCV: 包含 open,high,low,close,volume 列 → 默认取 close
  - 单列: 每行一个数值 → --col 0 --no-header
"""

import argparse
import sys
import numpy as np
from prediction_engine import (
    load_csv_series, normalize_series, estimate_parameters,
    run_engine_on_series, PhysicalModel, KalmanFilter, Predictor, evaluate
)


def main():
    parser = argparse.ArgumentParser(description='Test prediction engine on CSV data')
    parser.add_argument('file', help='CSV file path')
    parser.add_argument('--col', default='close', help='Column name or index (default: close)')
    parser.add_argument('--horizon', type=int, default=30, help='Prediction horizon in steps')
    parser.add_argument('--no-header', action='store_true', help='CSV has no header row')
    parser.add_argument('--normalize', action='store_true', help='Normalize series before running')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (for simulate mode)')
    args = parser.parse_args()

    np.random.seed(args.seed)

    # 1. 加载数据
    print(f"Loading: {args.file}")
    raw = load_csv_series(args.file, column=args.col, has_header=not args.no_header)
    print(f"  Loaded {len(raw)} data points, range: [{raw.min():.4f}, {raw.max():.4f}]")

    # 2. 可选：标准化（保留波动特征，去掉绝对价格差异）
    if args.normalize:
        series = normalize_series(raw)
        print(f"  Normalized: mean={series.mean():.4f}, std={series.std():.4f}")
    else:
        series = raw

    # 3. 估计物理参数
    params = estimate_parameters(series)
    print(f"\nEstimated Parameters:")
    print(f"  gamma (damping)  = {params['gamma']:.6f}")
    print(f"  omega (restoring) = {params['omega']:.6f}")
    print(f"  y_eq (equilibrium)= {params['y_eq']:.4f}")
    print(f"  sigma (noise)    = {params['sigma']:.6f}")

    # 4. 运行预测引擎
    print(f"\nRunning prediction engine (horizon={args.horizon} steps)...")
    predictions, kalman_states, eval_result, params = run_engine_on_series(
        series, horizon_steps=args.horizon, params=params
    )

    # 5. 结果
    print(f"\n{'='*50}")
    print(f"Results")
    print(f"{'='*50}")
    print(f"  Total predictions:    {eval_result['total_predictions']}")
    print(f"  Overall accuracy:     {eval_result['accuracy']:.1%}")
    print(f"  High-confidence acc:  {eval_result['high_confidence_accuracy']:.1%}")
    print(f"  High-confidence ratio:{eval_result['high_confidence_ratio']:.1%}")

    # 6. 和朴素基线对比
    from prediction_engine import naive_predict
    naive_preds = []
    for i in range(len(series)):
        d, c = naive_predict(series[max(0, i-20):i+1], args.horizon)
        naive_preds.append((d, c))
    naive_eval = evaluate(series, np.array(naive_preds), args.horizon)
    print(f"\n  Baseline (naive diff): {naive_eval['accuracy']:.1%}")

    improvement = eval_result['accuracy'] - naive_eval['accuracy']
    print(f"  Improvement:           {improvement:+.1%}")

    # 7. 方向分布
    pred_dirs = np.array([p[0] for p in predictions])
    up_ratio = (pred_dirs == 1).mean()
    print(f"\n  Predicted UP ratio:   {up_ratio:.1%}")

    # 8. 保存结果
    out = np.column_stack([
        series,
        kalman_states[:, 0],
        kalman_states[:, 1],
        [p[0] for p in predictions],
        [p[1] for p in predictions],
    ])
    header = 'actual,kalman_y,kalman_v,pred_direction,confidence'
    out_path = args.file.rsplit('.', 1)[0] + '_predictions.csv'
    np.savetxt(out_path, out, delimiter=',', header=header, comments='', fmt='%.6f')
    print(f"\nDetailed results saved: {out_path}")


if __name__ == '__main__':
    main()