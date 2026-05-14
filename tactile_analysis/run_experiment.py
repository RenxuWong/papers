"""
纯触觉分析实验主入口

运行顺序：
  python run_experiment.py --data_root /path/to/demos --stage vis
  python run_experiment.py --data_root /path/to/demos --stage rule
  python run_experiment.py --data_root /path/to/demos --stage rf
  python run_experiment.py --data_root /path/to/demos --stage gru
  python run_experiment.py --data_root /path/to/demos --stage all
"""

import argparse
import os
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report

HEADLESS = not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
if HEADLESS:
    import matplotlib
    matplotlib.use("Agg")

from data_loader import load_all_demos, build_dataset, LABEL_NAMES
from feature_extractor import extract_stat_features
from classifiers import RuleClassifier, TraditionalClassifier, GRUClassifier
from visualizer import (
    plot_pressure_timeseries,
    plot_cop_trajectory,
    plot_confusion_matrix,
    animate_pressure,
)


# ── 评估工具 ──────────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred, title="", show_plots=True):
    label_ids   = sorted(set(y_true))
    target_names = [LABEL_NAMES.get(i, str(i)) for i in label_ids]
    print(f"\n{'='*50}")
    if title:
        print(f"  {title}")
    print(classification_report(y_true, y_pred, labels=label_ids,
                                 target_names=target_names, zero_division=0))
    if show_plots:
        plot_confusion_matrix(y_true, y_pred, title=title)


def cross_validate(clf_factory, thumb, index, labels, n_splits=5):
    """5 折交叉验证，返回 macro-F1 均值"""
    from sklearn.metrics import f1_score
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    f1s = []
    for fold, (train_idx, val_idx) in enumerate(skf.split(thumb, labels)):
        clf = clf_factory()
        clf.fit(thumb[train_idx], index[train_idx], labels[train_idx])
        preds = clf.predict(thumb[val_idx], index[val_idx])
        f1 = f1_score(labels[val_idx], preds, average="macro", zero_division=0)
        f1s.append(f1)
        print(f"  Fold {fold+1}  macro-F1 = {f1:.3f}")
    mean_f1 = np.mean(f1s)
    print(f"  平均 macro-F1 = {mean_f1:.3f} ± {np.std(f1s):.3f}")
    return mean_f1


# ── 各阶段实验 ────────────────────────────────────────────────────────────────

def stage_vis(demos, show_plots=True):
    """阶段 0：可视化，直接看数据质量"""
    if not show_plots:
        print("\n[VIS] 当前环境关闭绘图，跳过可视化。")
        return
    print("\n[VIS] 可视化第一条演示...")
    demo = demos[0]
    plot_pressure_timeseries(demo.thumb, demo.index, demo.frame_labels, demo.timestamp)
    plot_cop_trajectory(demo.thumb, demo.index, demo.frame_labels, demo.timestamp)


def stage_rule(thumb, index, labels, show_plots=True):
    """阶段 A：规则分类器"""
    print("\n[RULE] 规则分类器...")
    clf = RuleClassifier()
    preds = clf.predict(thumb, index)
    evaluate(labels, preds, title="规则分类器", show_plots=show_plots)
    return clf


def stage_rf(thumb, index, labels, show_plots=True):
    """阶段 B：Random Forest（5 折交叉验证）"""
    print("\n[RF] Random Forest 5 折交叉验证...")
    cross_validate(
        lambda: TraditionalClassifier("rf"),
        thumb, index, labels,
    )
    # 用全量数据训练最终模型
    clf = TraditionalClassifier("rf")
    clf.fit(thumb, index, labels)
    preds = clf.predict(thumb, index)
    evaluate(labels, preds, title="RF (train set refit)", show_plots=show_plots)

    imp = clf.feature_importance()
    if imp is not None:
        top_idx = np.argsort(imp)[::-1][:10]
        print("  Top-10 特征重要性 index:", top_idx.tolist())

    return clf


def stage_xgb(thumb, index, labels):
    """阶段 B-2：XGBoost（5 折交叉验证）"""
    print("\n[XGB] XGBoost 5 折交叉验证...")
    cross_validate(
        lambda: TraditionalClassifier("xgb"),
        thumb, index, labels,
    )


def stage_gru(thumb, index, labels, epochs=50, show_plots=True):
    """阶段 C：MLP+GRU 时序网络"""
    print("\n[GRU] MLP+GRU 时序分类器...")
    from sklearn.model_selection import train_test_split

    idx_tr, idx_val = train_test_split(
        np.arange(len(labels)), test_size=0.2,
        stratify=labels, random_state=42,
    )
    try:
        clf = GRUClassifier()
    except ImportError as exc:
        print(f"[GRU] 跳过: {exc}")
        return None
    clf.fit(
        thumb[idx_tr], index[idx_tr], labels[idx_tr],
        epochs=epochs,
    )
    preds = clf.predict(thumb[idx_val], index[idx_val])
    evaluate(labels[idx_val], preds, title="GRU 验证集", show_plots=show_plots)
    return clf


# ── 主函数 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="纯触觉分析实验")
    parser.add_argument("--data_root", type=str, required=True,
                        help="演示数据根目录（包含 demo_xxxx/ 子目录）")
    parser.add_argument("--stage", type=str, default="all",
                        choices=["vis", "rule", "rf", "xgb", "gru", "all"],
                        help="运行阶段")
    parser.add_argument("--window", type=int, default=8,
                        help="时间窗口帧数（默认 8 帧 @ 20Hz = 0.4s）")
    parser.add_argument("--stride", type=int, default=4,
                        help="窗口滑动步长（默认 4）")
    parser.add_argument("--epochs", type=int, default=50,
                        help="GRU 训练轮数（默认 50）")
    parser.add_argument("--save_dir", type=str, default="./outputs",
                        help="模型和结果保存目录")
    parser.add_argument("--no_plots", action="store_true",
                        help="禁用 matplotlib 绘图，适合服务器或批处理环境")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    show_plots = not args.no_plots and not HEADLESS

    # 加载数据
    demos = load_all_demos(args.data_root)
    if not demos:
        print("[ERROR] 未找到任何演示数据，请检查 --data_root 路径")
        return

    # 可视化阶段不需要切窗口
    if args.stage == "vis":
        stage_vis(demos, show_plots=show_plots)
        return

    # 构建窗口数据集
    thumb, index, labels = build_dataset(
        demos, window_size=args.window, stride=args.stride
    )
    if labels is None:
        print("[ERROR] 未找到标签，请检查 events.json")
        return

    # 过滤无效窗口（NaN 超过 50%）
    valid = (np.isnan(thumb).mean((1,2,3)) < 0.5) & \
            (np.isnan(index).mean((1,2,3)) < 0.5)
    thumb, index, labels = thumb[valid], index[valid], labels[valid]
    print(f"有效窗口: {valid.sum()} / {len(valid)}")

    # 执行选定阶段
    if args.stage in ("rule", "all"):
        stage_rule(thumb, index, labels, show_plots=show_plots)

    if args.stage in ("rf", "all"):
        clf_rf = stage_rf(thumb, index, labels, show_plots=show_plots)
        clf_rf.save(str(save_dir / "rf_model"))

    if args.stage in ("xgb", "all"):
        stage_xgb(thumb, index, labels)

    if args.stage in ("gru", "all"):
        clf_gru = stage_gru(thumb, index, labels, epochs=args.epochs, show_plots=show_plots)
        if clf_gru is not None:
            clf_gru.save(str(save_dir / "gru_model.pt"))

    print(f"\n完成。产出保存在 {save_dir}")


if __name__ == "__main__":
    main()
