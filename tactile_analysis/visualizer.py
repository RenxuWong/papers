"""
触觉可视化模块

提供三类图：
  1. 压力图（单帧或动图）
  2. 压力中心轨迹
  3. 总压力 / 峰值 / 激活数时间曲线
  4. 分类结果混淆矩阵
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize

from data_loader import LABEL_NAMES


# ── 1. 单帧压力图 ──────────────────────────────────────────────────────────────

def plot_pressure_frame(
    thumb: np.ndarray,
    index: np.ndarray,
    title: str = "",
    vmax: float = None,
    ax=None,
):
    """画单帧两指压力图（12x6）"""
    fig_created = ax is None
    if fig_created:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    else:
        axes = ax

    vmax = vmax or max(
        np.nan_to_num(thumb).max(),
        np.nan_to_num(index).max(),
        1e-3,
    )
    norm = Normalize(vmin=0, vmax=vmax)

    for ax_, mat, name in zip(axes, [thumb, index], ["拇指", "食指"]):
        im = ax_.imshow(
            np.nan_to_num(mat), cmap="hot", norm=norm,
            aspect="auto", origin="upper",
        )
        ax_.set_title(f"{name}  max={np.nan_to_num(mat).max():.2f}")
        ax_.set_xlabel("列 (左←→右)")
        ax_.set_ylabel("行 (近→远)")
        plt.colorbar(im, ax=ax_)

    if title:
        plt.suptitle(title)
    if fig_created:
        plt.tight_layout()
        plt.show()


def animate_pressure(
    thumb_seq: np.ndarray,
    index_seq: np.ndarray,
    labels: np.ndarray = None,
    interval_ms: int = 100,
    save_path: str = None,
):
    """生成压力图动图，用于直观核查数据"""
    T = thumb_seq.shape[0]
    vmax = max(np.nan_to_num(thumb_seq).max(), np.nan_to_num(index_seq).max(), 1e-3)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    norm = Normalize(vmin=0, vmax=vmax)

    im_t = axes[0].imshow(np.zeros((12, 6)), cmap="hot", norm=norm, aspect="auto")
    im_i = axes[1].imshow(np.zeros((12, 6)), cmap="hot", norm=norm, aspect="auto")
    axes[0].set_title("拇指")
    axes[1].set_title("食指")
    title = fig.suptitle("")

    def update(frame):
        im_t.set_data(np.nan_to_num(thumb_seq[frame]))
        im_i.set_data(np.nan_to_num(index_seq[frame]))
        lbl = f"  [{LABEL_NAMES.get(labels[frame], '?')}]" if labels is not None else ""
        title.set_text(f"帧 {frame}/{T-1}{lbl}")
        return im_t, im_i, title

    ani = animation.FuncAnimation(fig, update, frames=T, interval=interval_ms, blit=False)
    if save_path:
        ani.save(save_path, writer="pillow", fps=1000 // interval_ms)
        print(f"动图已保存: {save_path}")
    else:
        plt.show()


# ── 2. 压力中心轨迹 ────────────────────────────────────────────────────────────

def _compute_cop(seq: np.ndarray) -> np.ndarray:
    """(T, 12, 6) -> (T, 2)  [cop_row, cop_col]"""
    T, H, W = seq.shape
    rows = np.arange(H).reshape(1, -1, 1)
    cols = np.arange(W).reshape(1, 1, -1)
    p = np.nan_to_num(seq, nan=0.0)
    total = p.sum((1, 2), keepdims=True) + 1e-8
    cop_r = (p * rows).sum((1, 2)) / total[:, 0, 0]
    cop_c = (p * cols).sum((1, 2)) / total[:, 0, 0]
    return np.stack([cop_r, cop_c], axis=1)


def plot_cop_trajectory(
    thumb_seq: np.ndarray,
    index_seq: np.ndarray,
    labels: np.ndarray = None,
    timestamp: np.ndarray = None,
):
    """压力中心随时间的轨迹，滑移时应有明显漂移"""
    cop_t = _compute_cop(thumb_seq)
    cop_i = _compute_cop(index_seq)
    t = timestamp if timestamp is not None else np.arange(thumb_seq.shape[0])

    label_colors = {0: "gray", 1: "green", 2: "orange", 3: "red"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    fig.suptitle("压力中心 (CoP) 轨迹")

    for ax, cop, dim, finger in [
        (axes[0, 0], cop_t, 0, "拇指 - 前后方向 (cop_row)"),
        (axes[0, 1], cop_t, 1, "拇指 - 左右方向 (cop_col)"),
        (axes[1, 0], cop_i, 0, "食指 - 前后方向 (cop_row)"),
        (axes[1, 1], cop_i, 1, "食指 - 左右方向 (cop_col)"),
    ]:
        if labels is not None:
            for lbl, color in label_colors.items():
                mask = labels == lbl
                if mask.any():
                    ax.scatter(t[mask], cop[mask, dim], c=color, s=4,
                               label=LABEL_NAMES.get(lbl, str(lbl)), alpha=0.7)
            ax.legend(markerscale=3, fontsize=7)
        else:
            ax.plot(t, cop[:, dim], lw=0.8)
        ax.set_title(finger)
        ax.set_xlabel("时间")
        ax.set_ylabel("CoP")

    plt.tight_layout()
    plt.show()


# ── 3. 总压力时间曲线 ──────────────────────────────────────────────────────────

def plot_pressure_timeseries(
    thumb_seq: np.ndarray,
    index_seq: np.ndarray,
    labels: np.ndarray = None,
    timestamp: np.ndarray = None,
):
    """总压力、峰值压力、激活 taxel 数随时间变化"""
    p_t = np.nan_to_num(thumb_seq, nan=0.0).reshape(thumb_seq.shape[0], -1)
    p_i = np.nan_to_num(index_seq, nan=0.0).reshape(index_seq.shape[0], -1)
    t   = timestamp if timestamp is not None else np.arange(thumb_seq.shape[0])

    total  = p_t.sum(1) + p_i.sum(1)
    peak   = np.maximum(p_t.max(1), p_i.max(1))
    active = ((p_t > 0.05).sum(1) + (p_i > 0.05).sum(1)).astype(float)

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    fig.suptitle("触觉时间序列")

    for ax, signal, ylabel in zip(
        axes,
        [total, peak, active],
        ["总压力 sum(P)", "峰值压力 max(P)", "激活 taxel 数"],
    ):
        ax.plot(t, signal, lw=0.8, color="steelblue")
        if labels is not None:
            _shade_label_regions(ax, t, labels)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)

    axes[-1].set_xlabel("时间 (s)")
    _add_label_legend(axes[0])
    plt.tight_layout()
    plt.show()


def _shade_label_regions(ax, t, labels):
    """用背景色标记不同标签区段"""
    colors = {0: "white", 1: "lightgreen", 2: "lightyellow", 3: "lightcoral"}
    changes = np.where(np.diff(labels) != 0)[0] + 1
    boundaries = [0] + list(changes) + [len(labels)]
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        lbl = labels[a]
        ax.axvspan(t[a], t[min(b, len(t)-1)], alpha=0.3,
                   color=colors.get(lbl, "white"), lw=0)


def _add_label_legend(ax):
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="lightgreen",  alpha=0.5, label="contact"),
        Patch(facecolor="lightyellow", alpha=0.5, label="slip"),
        Patch(facecolor="lightcoral",  alpha=0.5, label="over_force"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)


# ── 4. 混淆矩阵 ───────────────────────────────────────────────────────────────

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str = "混淆矩阵"):
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    labels_order = sorted(set(y_true) | set(y_pred))
    label_names  = [LABEL_NAMES.get(l, str(l)) for l in labels_order]
    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()
    return cm
