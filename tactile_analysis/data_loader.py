"""
触觉数据加载与预处理模块

输入格式假设（每条演示为一个目录）：
  demo_0001/
    meta.json
    tactile.npz       -> timestamp, thumb_matrix(T,12,6), index_matrix(T,12,6), *_valid_mask
    events.json       -> contact_start, slip_start, over_force, release  (时间戳列表)
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


LABELS = {
    "no_contact": 0,
    "contact":    1,
    "slip":       2,
    "over_force": 3,
}
LABEL_NAMES = {v: k for k, v in LABELS.items()}

WINDOW_SIZE = 8   # 帧数，对应 20Hz 下 0.4s
TARGET_HZ   = 20  # 重采样目标频率


@dataclass
class TactileDemo:
    """单条演示的完整数据"""
    demo_id:      str
    timestamp:    np.ndarray          # (T,)
    thumb:        np.ndarray          # (T, 12, 6)
    index:        np.ndarray          # (T, 12, 6)
    thumb_mask:   Optional[np.ndarray] = None   # (T, 12, 6) bool
    index_mask:   Optional[np.ndarray] = None
    frame_labels: Optional[np.ndarray] = None   # (T,) int，逐帧标签
    meta:         dict = field(default_factory=dict)


def load_demo(demo_dir: str | Path) -> TactileDemo:
    demo_dir = Path(demo_dir)

    with open(demo_dir / "meta.json") as f:
        meta = json.load(f)

    tac = np.load(demo_dir / "tactile.npz")
    timestamp    = tac["timestamp"].astype(np.float64)
    thumb_raw    = tac["thumb_matrix"].astype(np.float32)   # (T,12,6)
    index_raw    = tac["index_matrix"].astype(np.float32)
    thumb_mask   = tac.get("thumb_valid_mask", None)
    index_mask   = tac.get("index_valid_mask", None)

    # -1 表示缺失，转为 NaN
    thumb_raw = np.where(thumb_raw < 0, np.nan, thumb_raw)
    index_raw = np.where(index_raw < 0, np.nan, index_raw)

    with open(demo_dir / "events.json") as f:
        events = json.load(f)

    frame_labels = _build_frame_labels(timestamp, events)

    return TactileDemo(
        demo_id=meta.get("demo_id", demo_dir.name),
        timestamp=timestamp,
        thumb=thumb_raw,
        index=index_raw,
        thumb_mask=thumb_mask,
        index_mask=index_mask,
        frame_labels=frame_labels,
        meta=meta,
    )


def _build_frame_labels(timestamp: np.ndarray, events: dict) -> np.ndarray:
    """按事件时间戳给每帧打标签，优先级：over_force > slip > contact > no_contact"""
    labels = np.zeros(len(timestamp), dtype=np.int64)  # 默认 no_contact

    def _apply(event_key, label_id, end_key=None):
        starts = events.get(event_key, [])
        ends   = events.get(end_key, []) if end_key else []
        if isinstance(starts, (int, float)):
            starts = [starts]
        for i, t_start in enumerate(starts):
            t_end = ends[i] if i < len(ends) else timestamp[-1] + 1.0
            mask = (timestamp >= t_start) & (timestamp < t_end)
            labels[mask] = label_id

    _apply("contact_start", LABELS["contact"],    end_key="release")
    _apply("slip_start",    LABELS["slip"])
    _apply("over_force",    LABELS["over_force"])
    return labels


def load_all_demos(data_root: str | Path) -> list[TactileDemo]:
    data_root = Path(data_root)
    demos = []
    for demo_dir in sorted(data_root.iterdir()):
        if demo_dir.is_dir() and (demo_dir / "tactile.npz").exists():
            try:
                demos.append(load_demo(demo_dir))
            except Exception as e:
                print(f"[WARN] 跳过 {demo_dir.name}: {e}")
    print(f"加载 {len(demos)} 条演示")
    return demos


def resample_demo(demo: TactileDemo, target_hz: int = TARGET_HZ) -> TactileDemo:
    """将演示重采样到目标频率（线性插值）"""
    t_orig = demo.timestamp
    t_new  = np.arange(t_orig[0], t_orig[-1], 1.0 / target_hz)

    def interp_matrix(arr):
        T, H, W = arr.shape
        out = np.zeros((len(t_new), H, W), dtype=arr.dtype)
        for h in range(H):
            for w in range(W):
                col = arr[:, h, w]
                valid = ~np.isnan(col)
                if valid.sum() < 2:
                    out[:, h, w] = np.nan
                else:
                    out[:, h, w] = np.interp(t_new, t_orig[valid], col[valid])
        return out

    def interp_labels(labels):
        # 最近邻插值保持整数标签
        idx = np.searchsorted(t_orig, t_new, side="right") - 1
        idx = np.clip(idx, 0, len(labels) - 1)
        return labels[idx]

    return TactileDemo(
        demo_id=demo.demo_id,
        timestamp=t_new,
        thumb=interp_matrix(demo.thumb),
        index=interp_matrix(demo.index),
        frame_labels=interp_labels(demo.frame_labels) if demo.frame_labels is not None else None,
        meta=demo.meta,
    )


def slice_windows(
    demo: TactileDemo,
    window_size: int = WINDOW_SIZE,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    把单条演示切成滑动窗口。
    返回:
        thumb_wins:  (N, W, 12, 6)
        index_wins:  (N, W, 12, 6)
        labels:      (N,)  每个窗口取最后一帧标签
    """
    T = len(demo.timestamp)
    H, W = demo.thumb.shape[1:]
    thumb_wins, index_wins, labels = [], [], []

    if T < window_size:
        empty = np.empty((0, window_size, H, W), dtype=demo.thumb.dtype)
        empty_labels = np.empty((0,), dtype=np.int64) if demo.frame_labels is not None else None
        return empty, empty.copy(), empty_labels

    for start in range(0, T - window_size + 1, stride):
        end = start + window_size
        thumb_wins.append(demo.thumb[start:end])
        index_wins.append(demo.index[start:end])
        if demo.frame_labels is not None:
            labels.append(demo.frame_labels[end - 1])

    return (
        np.stack(thumb_wins),
        np.stack(index_wins),
        np.array(labels, dtype=np.int64) if labels else None,
    )


def build_dataset(
    demos: list[TactileDemo],
    window_size: int = WINDOW_SIZE,
    stride: int = 4,
    resample: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    从所有演示构建 (thumb_windows, index_windows, labels)。
    stride=4 在 20Hz 下每 0.2s 一个样本，避免过度重叠。
    """
    all_thumb, all_index, all_labels = [], [], []

    for demo in demos:
        if resample:
            demo = resample_demo(demo)
        t, i, l = slice_windows(demo, window_size, stride)
        if t.shape[0] == 0:
            print(f"[WARN] 跳过 {demo.demo_id}: 长度不足以切出窗口")
            continue
        all_thumb.append(t)
        all_index.append(i)
        if l is not None:
            all_labels.append(l)

    if not all_thumb:
        raise ValueError("没有可用窗口，请检查演示长度或 window_size 设置")

    thumb  = np.concatenate(all_thumb,  axis=0)
    index  = np.concatenate(all_index,  axis=0)
    labels = np.concatenate(all_labels, axis=0) if all_labels else None

    if labels is None:
        print(f"数据集: {thumb.shape[0]} 个窗口，无标签")
    else:
        print(f"数据集: {thumb.shape[0]} 个窗口，标签分布: "
              + str({LABEL_NAMES[k]: int(v) for k, v in zip(*np.unique(labels, return_counts=True))}))
    return thumb, index, labels
