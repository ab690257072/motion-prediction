"""
小球惯性运动预测引擎

物理模型：带阻尼的随机简谐振动
  dv/dt = -γ·v - ω²·(y - y_eq) + σ·η(t)

观测：只能看到位置 y，速度 v 不可见
预测：未来一段时间内平均方向（向上/向下）
"""

import numpy as np
from numpy.linalg import inv


# ─── 物理模型：阻尼简谐振动 + 随机扰动 ───────────────────────────

class PhysicalModel:
    """
    带阻尼的随机简谐振动。

    参数:
        gamma : 阻尼系数，越大惯性越弱（速度衰减越快）
        omega : 自然频率，越大回复力越强（越难偏离均衡）
        y_eq  : 均衡位置（可通过 set_equilibrium 动态更新）
        sigma : 随机扰动强度
    """

    def __init__(self, gamma=0.1, omega=0.05, y_eq=0.0, sigma=0.15, lower_bound=None):
        self.gamma = gamma
        self.omega = omega
        self.y_eq = y_eq
        self.sigma = sigma
        self.lower_bound = lower_bound  # 第一象限下界，None 表示无限制

    def set_equilibrium(self, y_eq):
        """动态更新均衡位置（接入外部数据用，如订单簿加权价）。"""
        self.y_eq = y_eq

    def transition_matrix(self, dt):
        """状态转移矩阵 F，[y_{t+1}, v_{t+1}]^T = F @ [y_t, v_t]^T + B·y_eq + noise"""
        return np.array([
            [1.0, dt],
            [-self.omega ** 2 * dt, 1.0 - self.gamma * dt]
        ])

    def control_vector(self, dt):
        """控制输入 B*u，其中 u = y_eq，将回复力中的均衡项分离出来。"""
        return np.array([0.0, self.omega ** 2 * dt])

    def process_noise_cov(self, dt):
        """过程噪声协方差 Q，来源于连续时间白噪声的离散化。"""
        q = (self.sigma ** 2) * dt
        return np.array([
            [dt ** 2 / 3, dt / 2],
            [dt / 2, 1.0]
        ]) * q

    def step(self, state, dt):
        """单步演化。"""
        y, v = state
        F = self.transition_matrix(dt)
        Bu = self.control_vector(dt) * self.y_eq
        noise = np.random.multivariate_normal([0.0, 0.0], self.process_noise_cov(dt))
        new_state = F @ np.array([y, v]) + Bu + noise
        new_y, new_v = new_state[0], new_state[1]

        # 软边界：触碰下界时弹性反弹
        if self.lower_bound is not None and new_y < self.lower_bound:
            new_y = self.lower_bound + (self.lower_bound - new_y) * 0.5
            new_v = abs(new_v) * 0.5

        return new_y, new_v

    def generate_trajectory(self, y0, v0, dt, n_steps, observe_noise_std=0.0):
        """生成一条轨迹，返回真值 (y, v) 和带噪声的观测值 y_obs。"""
        y_true, v_true = np.zeros(n_steps), np.zeros(n_steps)
        y_obs = np.zeros(n_steps)
        y, v = y0, v0

        for i in range(n_steps):
            y_true[i], v_true[i] = y, v
            y_obs[i] = y + np.random.normal(0, observe_noise_std)
            y, v = self.step((y, v), dt)

        return y_true, v_true, y_obs


# ─── 卡尔曼滤波：从位置观测估计隐藏状态 ──────────────────────────

class KalmanFilter:
    """
    线性卡尔曼滤波，从仅含噪声的位置观测中估计 [位置, 速度]。
    """

    def __init__(self, model, dt, obs_noise_std=0.05):
        self.model = model
        self.dt = dt
        self.H = np.array([[1.0, 0.0]])          # 只观测位置
        self.R = np.array([[obs_noise_std ** 2]])  # 观测噪声协方差

        self.x = np.array([0.0, 0.0])             # 状态估计 [y, v]
        self.P = np.eye(2) * 1.0                  # 估计协方差

    def predict(self):
        """先验预测。"""
        F = self.model.transition_matrix(self.dt)
        Bu = self.model.control_vector(self.dt) * self.model.y_eq
        Q = self.model.process_noise_cov(self.dt)

        self.x = F @ self.x + Bu
        self.P = F @ self.P @ F.T + Q
        self.P = (self.P + self.P.T) / 2

        # 防止数值漂移
        if not np.all(np.isfinite(self.x)):
            self.x = np.array([0.0, 0.0])
            self.P = np.eye(2)
        if not np.all(np.isfinite(self.P)):
            self.P = np.eye(2)

    def update(self, z):
        """用观测值 z 更新后验估计。"""
        y_pred = self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T / S[0, 0]

        innovation = z - y_pred[0]
        if not np.isfinite(innovation):
            return self.x.copy(), self.P.copy()

        self.x = self.x + K.flatten() * innovation
        self.P = self.P - np.outer(K, self.H @ self.P)
        self.P = (self.P + self.P.T) / 2
        self.P += np.eye(2) * 1e-12

    def step(self, z):
        """先预测再更新，返回当前估计。"""
        self.predict()
        self.update(z)
        return self.x.copy(), self.P.copy()


# ─── 预测器：前向投影判断平均方向 ────────────────────────────────

class Predictor:
    """
    基于卡尔曼滤波的状态估计，预测未来一段时间内的平均方向。

    两种模式：
      - 'analytic' : 用状态转移矩阵解析投影（快，确定性）
      - 'simulate' : 蒙特卡洛采样（慢，给出概率置信度）
    """

    def __init__(self, model, dt, mode='analytic', n_simulations=200):
        self.model = model
        self.dt = dt
        self.mode = mode
        self.n_simulations = n_simulations

    def predict(self, kalman_state, kalman_cov, horizon_steps):
        """
        预测 horizon_steps 步内的平均方向。

        返回: (direction, confidence)
          direction  : +1 = 向上, -1 = 向下
          confidence : 预测正确的估计概率 (0.5 ~ 1.0)
        """
        if self.mode == 'analytic':
            return self._predict_analytic(kalman_state, kalman_cov, horizon_steps)
        else:
            return self._predict_simulate(kalman_state, kalman_cov, horizon_steps)

    def _predict_analytic(self, x, P, horizon):
        """解析投影：计算期望终态位置，由协方差传播得置信度。"""
        F = self.model.transition_matrix(self.dt)
        Bu = self.model.control_vector(self.dt) * self.model.y_eq
        Q = self.model.process_noise_cov(self.dt)

        # 期望终态
        F_h = np.linalg.matrix_power(F, horizon)
        F_sum = sum(np.linalg.matrix_power(F, k) for k in range(horizon))
        x_h = F_h @ x + F_sum @ Bu

        # 协方差传播
        P_h = F_h @ P @ F_h.T
        for k in range(horizon):
            Fk = np.linalg.matrix_power(F, horizon - 1 - k)
            P_h += Fk @ Q @ Fk.T

        expected_displacement = x_h[0] - x[0]
        displacement_std = np.sqrt(P_h[0, 0])

        # 方向
        direction = 1 if expected_displacement > 0 else -1

        # 置信度 = 位移符号正确的概率（假设正态）
        z_score = abs(expected_displacement) / max(displacement_std, 1e-10)
        confidence = 0.5 + 0.5 * self._erf_approx(z_score / np.sqrt(2))
        confidence = np.clip(confidence, 0.5, 0.99)

        return direction, confidence

    def _predict_simulate(self, x, P, horizon):
        """蒙特卡洛：从当前估计采样初始状态，加噪声前向模拟。"""
        ups = 0
        for _ in range(self.n_simulations):
            state = np.random.multivariate_normal(x, P)
            y_start = state[0]
            for _ in range(horizon):
                state = self.model.step((state[0], state[1]), self.dt)
            if state[0] > y_start:
                ups += 1

        prob_up = ups / self.n_simulations
        direction = 1 if prob_up >= 0.5 else -1
        confidence = max(prob_up, 1 - prob_up)
        return direction, confidence

    def set_mode(self, mode):
        self.mode = mode

    @staticmethod
    def _erf_approx(x):
        """误差函数的数值近似。"""
        ax = min(abs(x), 8.0)  # 防止 exp(-x²) 溢出
        t = 1.0 / (1.0 + 0.47047 * ax)
        poly = t * (0.3480242 + t * (-0.0958798 + t * 0.7478556))
        return np.sign(x) * (1 - poly * np.exp(-ax * ax))


# ─── 朴素基线：差分法估计速度 ──────────────────────────────────

def naive_predict(positions, horizon_steps, smooth_window=5):
    """
    朴素方法：用最近几个点的平均差分估计速度，直接外推。
    作为对照基线，衡量卡尔曼滤波的提升幅度。
    """
    if len(positions) < smooth_window + 1:
        return 0, 0.5

    recent = np.array(positions[-smooth_window:])
    velocity = (recent[-1] - recent[0]) / (smooth_window - 1)
    displacement = velocity * horizon_steps
    direction = 1 if displacement > 0 else -1
    confidence = 0.5 + 0.1 * min(abs(displacement), 5)  # 简单映射
    return direction, confidence


# ─── 评估工具 ──────────────────────────────────────────────────

def evaluate(y_true, predictions, horizon_steps):
    """
    在线评估预测准确率。
    predictions: [(direction, confidence), ...] 每个时间步的预测
    返回: 准确率, 高置信度准确率, 方向分布
    """
    n = len(predictions)
    correct = 0
    high_conf_correct = 0
    high_conf_total = 0

    for i, (pred_dir, conf) in enumerate(predictions):
        if i + horizon_steps >= n:
            break
        actual_start = y_true[i]
        actual_end = y_true[i + horizon_steps]
        actual_dir = 1 if actual_end > actual_start else -1

        if pred_dir == actual_dir:
            correct += 1
            if conf > 0.65:
                high_conf_correct += 1
        if conf > 0.65:
            high_conf_total += 1

    total = n - horizon_steps
    accuracy = correct / total if total > 0 else 0
    high_conf_acc = high_conf_correct / high_conf_total if high_conf_total > 0 else 0

    return {
        'total_predictions': total,
        'accuracy': accuracy,
        'high_confidence_accuracy': high_conf_acc,
        'high_confidence_ratio': high_conf_total / total if total > 0 else 0,
    }


# ─── 数据加载：从外部数据源导入位置序列 ───────────────────────────

def load_csv_series(filepath, column='close', has_header=True):
    """
    从 CSV 文件加载单列作为位置序列。
    默认取 'close' 列（兼容 OHLCV 格式的 K 线数据）。

    也支持单列纯数值文件：load_csv_series('data.csv', column=0)

    返回: 1D numpy array
    """
    import csv
    rows = []
    with open(filepath) as f:
        reader = csv.reader(f)
        if has_header:
            header = next(reader)
            if isinstance(column, str) and column in header:
                col_idx = header.index(column)
            elif isinstance(column, str):
                raise ValueError(f"列 '{column}' 不存在，可用列: {header}")
            else:
                col_idx = column
        else:
            col_idx = column if isinstance(column, int) else 0

        for row in reader:
            try:
                rows.append(float(row[col_idx]))
            except (ValueError, IndexError):
                continue

    return np.array(rows)


def load_ohlc_mid(open_prices, high_prices, low_prices, close_prices, use='close'):
    """
    从 OHLC 数组构造位置序列。

    参数:
        open/high/low/close : 1D arrays
        use : 'close' | 'mid' | 'hl2' | 'ohlc4'
            close = 收盘价
            mid   = (high + low) / 2
            hl2   = (high + low) / 2
            ohlc4 = (open + high + low + close) / 4
    """
    o, h, l, c = map(np.asarray, [open_prices, high_prices, low_prices, close_prices])
    if use == 'close':
        return c
    elif use == 'mid' or use == 'hl2':
        return (h + l) / 2
    elif use == 'ohlc4':
        return (o + h + l + c) / 4
    else:
        raise ValueError(f"未知模式: {use}")


def normalize_series(series):
    """
    标准化到合理范围，保持波动特征。
    对于 K 线数据：去均值，缩放到标准差约等于 1 的范围。
    """
    s = np.asarray(series, dtype=float)
    return (s - s.mean()) / s.std()


def estimate_parameters(series, dt=1.0):
    """
    从实际数据估计物理模型参数（用于对真实数据运行预测引擎）。

    方法:
      - ω: 从自相关衰减估计（回复力越强，自相关衰减越快）
      - γ: 从速度自相关估计（阻尼越强，速度反转越快）
      - σ: 从残差方差估计
      - y_eq: 取序列均值

    返回: dict(gamma, omega, y_eq, sigma, dt)
    """
    s = np.asarray(series, dtype=float)
    n = len(s)

    # 差分（速度）
    v = np.diff(s)

    # y_eq = 均值
    y_eq = s.mean()

    # ω: 自相关 decay → 回复力
    # 一阶自回归系数 ρ₁ 与 ω 的关系（离散化后）: ρ₁ ≈ 1 - ω²·dt²
    acf1 = np.corrcoef(s[:-1], s[1:])[0, 1]
    acf1 = max(min(acf1, 0.999), -0.999)
    omega_sq = max((1 - acf1) / (dt * dt), 0.0001)
    omega = np.sqrt(omega_sq)

    # γ: 速度符号反转概率 → 阻尼
    v_sign_changes = np.mean(np.abs(np.sign(v[1:]) - np.sign(v[:-1]))) / 2
    gamma = max(v_sign_changes / dt, 0.001)

    # σ: 速度残差方差
    # 拟合简单 AR(1) 后的残差
    v_lag = v[:-1]
    v_cur = v[1:]
    if len(v_lag) > 1:
        beta = np.cov(v_lag, v_cur)[0, 1] / np.var(v_lag) if np.var(v_lag) > 0 else 0
        residuals = v_cur - beta * v_lag
        sigma = np.std(residuals)
    else:
        sigma = np.std(v)

    return {
        'gamma': gamma,
        'omega': omega,
        'y_eq': y_eq,
        'sigma': sigma,
        'dt': dt,
    }


def run_engine_on_series(series, horizon_steps, dt=1.0, params=None):
    """
    对外部数据序列运行预测引擎的便捷函数。

    参数:
        series       : 1D 位置序列
        horizon_steps: 预测跨度（步数）
        dt           : 时间步长
        params       : 手动指定参数 dict，None 则自动估计

    返回:
        predictions : [(direction, confidence), ...]
        kalman_states : (n, 2) 滤波状态
        evaluation  : dict 评估结果
    """
    s = np.asarray(series, dtype=float)
    n = len(s)

    if params is None:
        params = estimate_parameters(s, dt)

    model = PhysicalModel(
        gamma=params['gamma'],
        omega=params['omega'],
        y_eq=params['y_eq'],
        sigma=params['sigma'],
    )
    kf = KalmanFilter(model, dt)
    predictor = Predictor(model, dt, mode='analytic')

    kalman_states = np.zeros((n, 2))
    predictions = []

    for i in range(n):
        state, cov = kf.step(s[i])
        kalman_states[i] = state
        direction, confidence = predictor.predict(state, cov, horizon_steps)
        predictions.append((direction, confidence))

    eval_result = evaluate(s, np.array(predictions), horizon_steps)
    return predictions, kalman_states, eval_result, params