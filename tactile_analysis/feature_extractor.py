"""
触觉特征提取模块

输入：(N, W, 12, 6) 的滑动窗口（N 个样本，W 帧历史）
输出：
  - 图像通道特征 (N, W, 4, 12, 6)  -> 用于 CNN 类模型
  - 统计特征向量 (N, D_stat)         -> 用于 Random Forest / XGBoost / MLP
"""

import numpy as np


CONTACT_THRESHOLD = 0.05   # 判断 taxel 是否激活的压力阈值（归一化后）


# ── 图像通道构造 ─────────────────────────────────────────────────────────────

def build_image_channels(windows: np.ndarray) -> np.ndarray:
    """
    构造 P / M / D / L 四通道图像特征。

    输入:  (N, W, H, W_finger)  原始压力窗口（NaN 视为 0）
    输出:  (N, W, 4, H, W_finger)
    """
    arr = np.nan_to_num(windows, nan=0.0)   # (N, W, 12, 6)

    P = arr                                         # 原始压力
    M = (arr > CONTACT_THRESHOLD).astype(np.float32)  # 接触 mask
    D = np.diff(arr, axis=1, prepend=arr[:, :1])   # 时间差分
    L = np.log1p(arr)                               # 对数压缩

    return np.stack([P, M, D, L], axis=2)           # (N, W, 4, 12, 6)


# ── 单帧统计量 ────────────────────────────────────────────────────────────────

def _finger_stats(mat: np.ndarray) -> np.ndarray:
    """
    对单根手指的单帧压力矩阵 (12, 6) 提取统计特征。
    返回 10 维向量。
    """
    p = np.nan_to_num(mat, nan=0.0).ravel()
    total    = p.sum()
    peak     = p.max()
    active_n = (p > CONTACT_THRESHOLD).sum()
    variance = p.var()

    # 压力中心 CoP (基于矩阵行列索引加权)
    H, W = mat.shape
    rows = np.arange(H).reshape(-1, 1) * np.ones((1, W))
    cols = np.ones((H, 1)) * np.arange(W).reshape(1, -1)
    p2d  = np.nan_to_num(mat, nan=0.0)
    denom = p2d.sum() + 1e-8
    cop_r = (p2d * rows).sum() / denom          # 前后方向
    cop_c = (p2d * cols).sum() / denom          # 左右方向

    # 左右 / 前后 不平衡度
    left  = p2d[:, :W//2].sum()
    right = p2d[:, W//2:].sum()
    front = p2d[:H//2, :].sum()
    back  = p2d[H//2:, :].sum()
    lr_imbalance = (left - right) / (left + right + 1e-8)
    fb_imbalance = (front - back) / (front + back + 1e-8)

    return np.array([
        total, peak, active_n, variance,
        cop_r, cop_c,
        lr_imbalance, fb_imbalance,
        left + right,   # 等于 total，但保持对称
        front + back,
    ], dtype=np.float32)


# ── 窗口级统计特征 ─────────────────────────────────────────────────────────────

def extract_stat_features(
    thumb_wins: np.ndarray,
    index_wins: np.ndarray,
) -> np.ndarray:
    """
    从触觉窗口提取统计特征向量，适合 Random Forest / XGBoost / MLP。

    输入:  thumb_wins, index_wins  各 (N, W, 12, 6)
    输出:  (N, D)  特征矩阵

    每个样本的特征 = 对窗口内每帧提取统计量，再取 mean / std / last 聚合
    """
    N, W, H, Wf = thumb_wins.shape
    features = []

    for i in range(N):
        per_frame_thumb = np.stack([_finger_stats(thumb_wins[i, t]) for t in range(W)])  # (W, 10)
        per_frame_index = np.stack([_finger_stats(index_wins[i, t]) for t in range(W)])  # (W, 10)

        # 额外特征：帧间 CoP 位移（滑移指标）
        cop_thumb = per_frame_thumb[:, 4:6]   # (W, 2)  cop_r, cop_c
        cop_index = per_frame_index[:, 4:6]
        cop_drift_thumb = np.linalg.norm(np.diff(cop_thumb, axis=0), axis=1).mean() if W > 1 else 0.0
        cop_drift_index = np.linalg.norm(np.diff(cop_index, axis=0), axis=1).mean() if W > 1 else 0.0

        # 总压力变化量
        total_thumb = per_frame_thumb[:, 0]
        total_index = per_frame_index[:, 0]
        delta_total_thumb = np.abs(np.diff(total_thumb)).mean() if W > 1 else 0.0
        delta_total_index = np.abs(np.diff(total_index)).mean() if W > 1 else 0.0

        # 聚合：均值、标准差、最后一帧
        feat = np.concatenate([
            per_frame_thumb.mean(0),          # 10
            per_frame_thumb.std(0),           # 10
            per_frame_thumb[-1],              # 10  最后一帧（当前状态）
            per_frame_index.mean(0),          # 10
            per_frame_index.std(0),           # 10
            per_frame_index[-1],              # 10
            [cop_drift_thumb, cop_drift_index,
             delta_total_thumb, delta_total_index],  # 4
        ])
        features.append(feat)

    return np.stack(features).astype(np.float32)   # (N, 64)


# ── 特征标准化 ────────────────────────────────────────────────────────────────

class FeatureScaler:
    """简单的 z-score 标准化，分开 fit / transform"""

    def __init__(self):
        self.mean_ = None
        self.std_  = None

    def fit(self, X: np.ndarray) -> "FeatureScaler":
        self.mean_ = X.mean(0)
        self.std_  = X.std(0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: str):
        np.savez(path, mean=self.mean_, std=self.std_)

    def load(self, path: str) -> "FeatureScaler":
        d = np.load(path)
        self.mean_ = d["mean"]
        self.std_  = d["std"]
        return self
