"""
演示脚本：生成小球轨迹 -> 卡尔曼滤波跟踪 -> 方向预测 -> 评估准确率
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from prediction_engine import (
    PhysicalModel, KalmanFilter, Predictor, naive_predict, evaluate
)

# ─── 参数设置 ──────────────────────────────────────────────────

GAMMA = 0.08
OMEGA = 0.06
SIGMA = 0.12
Y_EQ = 10.0
LOWER_BOUND = 0.0   # 第一象限下界

DT = 1.0
N_STEPS = 2000
HORIZON = 30
OBS_NOISE = 0.1

# ─── 生成数据 ──────────────────────────────────────────────────

print("=" * 60)
print("Ball Motion Prediction Engine")
print("=" * 60)
print(f"\nPhysics: gamma={GAMMA}, omega={OMEGA}, sigma={SIGMA}, y_eq={Y_EQ}")
print(f"dt={DT}, steps={N_STEPS}, horizon={HORIZON}\n")

np.random.seed(42)

model = PhysicalModel(gamma=GAMMA, omega=OMEGA, y_eq=Y_EQ, sigma=SIGMA,
                      lower_bound=LOWER_BOUND)
y_true, v_true, y_obs = model.generate_trajectory(
    y0=Y_EQ, v0=0.5, dt=DT, n_steps=N_STEPS, observe_noise_std=OBS_NOISE
)

print(f"True trajectory: y in [{y_true.min():.2f}, {y_true.max():.2f}], "
      f"mean={y_true.mean():.2f}")

# ─── 卡尔曼滤波 ─────────────────────────────────

kf = KalmanFilter(model, DT, obs_noise_std=OBS_NOISE)
predictor = Predictor(model, DT, mode='analytic')

kalman_states = np.zeros((N_STEPS, 2))
kalman_covs = np.zeros((N_STEPS, 2, 2))
predictions = []

for i in range(N_STEPS):
    state, cov = kf.step(y_obs[i])
    kalman_states[i] = state
    kalman_covs[i] = cov
    direction, confidence = predictor.predict(state, cov, HORIZON)
    predictions.append((direction, confidence))

predictions = np.array(predictions)

# ─── 朴素基线 ──────────────────────────────────

naive_preds = []
for i in range(N_STEPS):
    d, c = naive_predict(y_obs[max(0, i-20):i+1], HORIZON, smooth_window=5)
    naive_preds.append((d, c))

# ─── 评估 ──────────────────────────────────────

kalman_eval = evaluate(y_true, predictions, HORIZON)
naive_eval = evaluate(y_true, naive_preds, HORIZON)

print("Prediction Accuracy")
print("-" * 50)
print(f"{'':20} {'Kalman':>12} {'Naive Diff':>12}")
print(f"{'Overall':20} {kalman_eval['accuracy']:>11.1%} {naive_eval['accuracy']:>11.1%}")
print(f"{'High-conf':20} {kalman_eval['high_confidence_accuracy']:>11.1%} "
      f"{naive_eval['high_confidence_accuracy']:>11.1%}")
print(f"{'High-conf ratio':20} {kalman_eval['high_confidence_ratio']:>11.1%} "
      f"{naive_eval['high_confidence_ratio']:>11.1%}")

# ─── 可视化 ────────────────────────────────────

fig = plt.figure(figsize=(16, 12))
gs = GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.3)

# 1. Trajectory overview
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(y_true, 'k-', linewidth=0.8, alpha=0.7, label='True Position')
ax1.plot(y_obs, 'b-', linewidth=0.3, alpha=0.4, label='Observed (noisy)')
ax1.plot(kalman_states[:, 0], 'r-', linewidth=1.0, label='Kalman Estimate')
ax1.axhline(y=Y_EQ, color='gray', linestyle='--', linewidth=0.8, label=f'Equilibrium y_eq={Y_EQ}')
if LOWER_BOUND is not None:
    ax1.axhline(y=LOWER_BOUND, color='orange', linestyle=':', linewidth=0.8, label=f'Lower Bound={LOWER_BOUND}')
ax1.set_xlabel('Time Step')
ax1.set_ylabel('Position y')
ax1.set_title('Ball Trajectory vs Kalman Filter Tracking')
ax1.legend(loc='upper right', fontsize=8)
ax1.set_xlim(0, N_STEPS)

# 2. Velocity tracking
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(v_true, 'k-', linewidth=0.8, alpha=0.6, label='True Velocity')
ax2.plot(kalman_states[:, 1], 'r-', linewidth=0.8, label='Kalman Velocity Est.')
ax2.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax2.set_xlabel('Time Step')
ax2.set_ylabel('Velocity v')
ax2.set_title('Velocity Estimation (Hidden -> Kalman Inference)')
ax2.legend(fontsize=8)
ax2.set_xlim(0, N_STEPS)

# 3. Cumulative accuracy
ax3 = fig.add_subplot(gs[1, 1])
actual_dirs = []
for i in range(N_STEPS - HORIZON):
    d = 1 if y_true[i + HORIZON] > y_true[i] else -1
    actual_dirs.append(d)
actual_dirs = np.array(actual_dirs)

pred_dirs = predictions[:len(actual_dirs), 0].astype(int)
match = (pred_dirs == actual_dirs).astype(float)

cum_acc = np.cumsum(match) / np.arange(1, len(match) + 1)
ax3.plot(cum_acc, 'b-', linewidth=1.0, label='Cumulative Accuracy')
ax3.axhline(y=0.5, color='gray', linestyle='--', linewidth=0.5, label='Random Guess 50%')
ax3.set_xlabel('Time Step')
ax3.set_ylabel('Cumulative Accuracy')
ax3.set_title(f'Online Prediction Accuracy (final: {cum_acc[-1]:.1%})')
ax3.legend(fontsize=8)
ax3.set_ylim(0.3, 1.0)

# 4. Confidence distribution
ax4 = fig.add_subplot(gs[2, 0])
confs = np.array([c for _, c in predictions[:len(actual_dirs)]])
correct_mask = pred_dirs == actual_dirs

bins = np.linspace(0.5, 1.0, 11)
for mask, label, color in [(correct_mask, 'Correct', 'green'),
                             (~correct_mask, 'Wrong', 'red')]:
    ax4.hist(confs[mask], bins=bins, alpha=0.6, color=color, label=label, edgecolor='white')
ax4.set_xlabel('Confidence')
ax4.set_ylabel('Count')
ax4.set_title('Confidence vs Correctness Distribution')
ax4.legend(fontsize=8)

# 5. Zoomed view with prediction arrows
ax5 = fig.add_subplot(gs[2, 1])
zoom_start, zoom_len = 300, 150
zoom_end = zoom_start + zoom_len

ax5.plot(range(zoom_start, zoom_end), y_true[zoom_start:zoom_end],
         'k.-', markersize=3, linewidth=0.8, label='True')
ax5.plot(range(zoom_start, zoom_end), kalman_states[zoom_start:zoom_end, 0],
         'r-', linewidth=1.2, label='Kalman Est.')

for i in [zoom_start + 20, zoom_start + 50, zoom_start + 80, zoom_start + 110]:
    if i + HORIZON < N_STEPS:
        pred = predictions[i]
        arrow_color = 'green' if pred[0] == 1 else 'red'
        ax5.annotate('', xy=(i + HORIZON, y_true[i + HORIZON]),
                     xytext=(i, kalman_states[i, 0]),
                     arrowprops=dict(arrowstyle='->', color=arrow_color,
                                     alpha=0.6, lw=1.5))

ax5.set_xlabel('Time Step')
ax5.set_ylabel('Position y')
ax5.set_title('Zoom: Predictions (green=up, red=down)')
ax5.legend(fontsize=8)

plt.savefig('prediction_demo.png', dpi=120, bbox_inches='tight')
plt.close()
print("\nChart saved: prediction_demo.png")

# ─── 多时间维度对比 ──────────────────────────

print("\n" + "=" * 60)
print("Multi-Timeframe Comparison")
print("=" * 60)

timeframes = {
    'second': {'dt': 0.02, 'gamma': 0.005, 'omega': 0.003, 'horizon': 100},
    'minute': {'dt': 1.0,  'gamma': 0.08,  'omega': 0.06,  'horizon': 30},
    'hour':   {'dt': 60.0, 'gamma': 0.3,   'omega': 0.2,   'horizon': 15},
}

print(f"\n{'Scale':<10} {'dt':<8} {'gamma':<8} {'omega':<8} {'horizon':<8} {'Accuracy':<10}")
print("-" * 56)

for name, cfg in timeframes.items():
    m = PhysicalModel(gamma=cfg['gamma'], omega=cfg['omega'], y_eq=Y_EQ, sigma=0.1,
                      lower_bound=LOWER_BOUND)
    yt, vt, yo = m.generate_trajectory(y0=Y_EQ, v0=0.3, dt=cfg['dt'],
                                        n_steps=800, observe_noise_std=0.08)

    kf = KalmanFilter(m, cfg['dt'], obs_noise_std=0.08)
    pred = Predictor(m, cfg['dt'], mode='analytic')

    preds = []
    for i in range(800):
        s, cov = kf.step(yo[i])
        d, c = pred.predict(s, cov, cfg['horizon'])
        preds.append((d, c))

    ev = evaluate(yt, np.array(preds), cfg['horizon'])
    print(f"{name:<10} {cfg['dt']:<8.2f} {cfg['gamma']:<8.3f} {cfg['omega']:<8.3f} "
          f"{cfg['horizon']:<8} {ev['accuracy']:<10.1%}")

print("\nSame engine, different time scales. Only gamma and omega need adjusting.")