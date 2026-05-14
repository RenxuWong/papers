"""
触觉接触状态分类器

三档 baseline，按复杂度递增：
  A. 规则法       - 人工阈值，零训练，先验证可分性
  B. 传统机器学习 - Random Forest / XGBoost，统计特征输入
  C. 轻量时序网络 - MLP+GRU，端到端输入统计特征序列
"""

import numpy as np
import joblib
from pathlib import Path

from data_loader import LABELS, LABEL_NAMES, WINDOW_SIZE
from feature_extractor import extract_stat_features, FeatureScaler, CONTACT_THRESHOLD


# ── A. 规则分类器 ─────────────────────────────────────────────────────────────

class RuleClassifier:
    """
    纯规则法。用于快速验证触觉信号是否包含可分结构。
    阈值建议通过可视化先大致确定，再微调。
    """

    def __init__(
        self,
        contact_thresh: float = 0.5,     # sum(P) 超过此值认为接触
        over_force_thresh: float = 8.0,  # peak(P) 超过此值认为过力
        cop_drift_thresh: float = 1.5,   # CoP 帧间漂移超过此值认为滑移
    ):
        self.contact_thresh    = contact_thresh
        self.over_force_thresh = over_force_thresh
        self.cop_drift_thresh  = cop_drift_thresh

    def predict(self, thumb_wins: np.ndarray, index_wins: np.ndarray) -> np.ndarray:
        """
        输入: (N, W, 12, 6)
        输出: (N,) int 标签
        """
        N = thumb_wins.shape[0]
        preds = np.zeros(N, dtype=np.int64)

        for i in range(N):
            thumb_last = np.nan_to_num(thumb_wins[i, -1], nan=0.0)
            index_last = np.nan_to_num(index_wins[i, -1], nan=0.0)

            total = thumb_last.sum() + index_last.sum()
            peak  = max(thumb_last.max(), index_last.max())

            # CoP 漂移（最后两帧）
            drift = 0.0
            if thumb_wins.shape[1] >= 2:
                def cop(mat):
                    p = np.nan_to_num(mat, nan=0.0)
                    H, W = p.shape
                    rows = np.arange(H).reshape(-1, 1) * np.ones((1, W))
                    cols = np.ones((H, 1)) * np.arange(W)
                    d = p.sum() + 1e-8
                    return np.array([( p * rows).sum() / d, (p * cols).sum() / d])

                d_t = np.linalg.norm(cop(thumb_wins[i, -1]) - cop(thumb_wins[i, -2]))
                d_i = np.linalg.norm(cop(index_wins[i, -1]) - cop(index_wins[i, -2]))
                drift = max(d_t, d_i)

            if total < self.contact_thresh:
                preds[i] = LABELS["no_contact"]
            elif peak > self.over_force_thresh:
                preds[i] = LABELS["over_force"]
            elif drift > self.cop_drift_thresh:
                preds[i] = LABELS["slip"]
            else:
                preds[i] = LABELS["contact"]

        return preds


# ── B. 传统机器学习分类器 ──────────────────────────────────────────────────────

class TraditionalClassifier:
    """
    封装 sklearn / xgboost 模型，统一接口。
    model_type: 'rf' | 'xgb' | 'lr'
    """

    def __init__(self, model_type: str = "rf", **model_kwargs):
        self.model_type = model_type
        self.scaler = FeatureScaler()
        self.model  = self._build(model_type, **model_kwargs)

    def _build(self, model_type, **kw):
        if model_type == "rf":
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier(
                n_estimators=kw.get("n_estimators", 200),
                max_depth=kw.get("max_depth", None),
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            )
        elif model_type == "xgb":
            from xgboost import XGBClassifier
            return XGBClassifier(
                n_estimators=kw.get("n_estimators", 200),
                max_depth=kw.get("max_depth", 6),
                learning_rate=kw.get("learning_rate", 0.1),
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=42,
            )
        elif model_type == "lr":
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            )
        else:
            raise ValueError(f"未知 model_type: {model_type}")

    def fit(
        self,
        thumb_wins: np.ndarray,
        index_wins: np.ndarray,
        labels: np.ndarray,
    ) -> "TraditionalClassifier":
        X = extract_stat_features(thumb_wins, index_wins)
        X = self.scaler.fit_transform(X)
        self.model.fit(X, labels)
        return self

    def predict(self, thumb_wins: np.ndarray, index_wins: np.ndarray) -> np.ndarray:
        X = extract_stat_features(thumb_wins, index_wins)
        X = self.scaler.transform(X)
        return self.model.predict(X)

    def predict_proba(self, thumb_wins: np.ndarray, index_wins: np.ndarray) -> np.ndarray:
        X = extract_stat_features(thumb_wins, index_wins)
        X = self.scaler.transform(X)
        return self.model.predict_proba(X)

    def feature_importance(self) -> np.ndarray | None:
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        return None

    def save(self, path: str):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path / "model.pkl")
        self.scaler.save(str(path / "scaler.npz"))

    def load(self, path: str) -> "TraditionalClassifier":
        path = Path(path)
        self.model = joblib.load(path / "model.pkl")
        self.scaler.load(str(path / "scaler.npz"))
        return self


# ── C. 轻量时序网络 ────────────────────────────────────────────────────────────

class GRUClassifier:
    """
    MLP + GRU 时序分类器（PyTorch）。
    输入：(N, W, D_stat_per_frame) 每帧统计特征序列
    """

    def __init__(
        self,
        input_dim: int = 20,    # 每帧 thumb+index 各 10 维统计量
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_classes: int = 4,
        dropout: float = 0.3,
        lr: float = 1e-3,
        device: str = "cpu",
    ):
        try:
            import torch
            import torch.nn as nn
        except ModuleNotFoundError as exc:
            raise ImportError(
                "GRUClassifier 需要安装 PyTorch；当前环境缺少 `torch`。"
            ) from exc

        self.device = torch.device(device)
        self.scaler = FeatureScaler()

        class _Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.gru = nn.GRU(
                    input_dim, hidden_dim, num_layers,
                    batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
                )
                self.head = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.ReLU(),
                    nn.Linear(hidden_dim // 2, num_classes),
                )

            def forward(self, x):
                out, _ = self.gru(x)        # (B, W, hidden)
                return self.head(out[:, -1])  # 取最后一帧

        self.net = _Net().to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.criterion = torch.nn.CrossEntropyLoss()
        self._torch = torch

    def _prepare_seq(self, thumb_wins, index_wins):
        """把 (N, W, 12, 6) 转成每帧统计量序列 (N, W, D)"""
        import torch
        N, W = thumb_wins.shape[:2]
        seq = []
        for t in range(W):
            t_feat = np.stack([
                self._finger_stats_flat(thumb_wins[:, t]),   # (N, 10)
                self._finger_stats_flat(index_wins[:, t]),   # (N, 10)
            ], axis=1).reshape(N, -1)                         # (N, 20)
            seq.append(t_feat)
        X = np.stack(seq, axis=1)   # (N, W, 20)
        return torch.tensor(X, dtype=torch.float32).to(self.device)

    @staticmethod
    def _finger_stats_flat(mats: np.ndarray) -> np.ndarray:
        """批量统计量，输入 (N, 12, 6)，输出 (N, 10)"""
        p = np.nan_to_num(mats, nan=0.0)
        N, H, W = p.shape
        total    = p.reshape(N, -1).sum(1)
        peak     = p.reshape(N, -1).max(1)
        active_n = (p.reshape(N, -1) > CONTACT_THRESHOLD).sum(1).astype(np.float32)
        var_      = p.reshape(N, -1).var(1)
        rows = np.arange(H).reshape(1, -1, 1)
        cols = np.arange(W).reshape(1, 1, -1)
        denom = total + 1e-8
        cop_r = (p * rows).sum((1, 2)) / denom
        cop_c = (p * cols).sum((1, 2)) / denom
        lr_imb = (p[:, :, :W//2].sum((1,2)) - p[:, :, W//2:].sum((1,2))) / (total + 1e-8)
        fb_imb = (p[:, :H//2, :].sum((1,2)) - p[:, H//2:, :].sum((1,2))) / (total + 1e-8)
        left  = p[:, :, :W//2].sum((1,2))
        front = p[:, :H//2, :].sum((1,2))
        return np.stack([total, peak, active_n, var_, cop_r, cop_c,
                         lr_imb, fb_imb, left, front], axis=1)

    def fit(
        self,
        thumb_wins: np.ndarray,
        index_wins: np.ndarray,
        labels: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        val_split: float = 0.1,
    ) -> "GRUClassifier":
        import torch
        from torch.utils.data import TensorDataset, DataLoader, random_split

        X = self._prepare_seq(thumb_wins, index_wins)
        y = torch.tensor(labels, dtype=torch.long).to(self.device)

        dataset = TensorDataset(X, y)
        n_val   = max(1, int(len(dataset) * val_split))
        train_ds, val_ds = random_split(dataset, [len(dataset) - n_val, n_val])
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        for epoch in range(1, epochs + 1):
            self.net.train()
            total_loss = 0.0
            for xb, yb in train_loader:
                self.optimizer.zero_grad()
                loss = self.criterion(self.net(xb), yb)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item() * len(xb)

            if epoch % 10 == 0:
                self.net.eval()
                with torch.no_grad():
                    val_x = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
                    val_y = torch.stack([val_ds[i][1] for i in range(len(val_ds))])
                    val_pred = self.net(val_x.to(self.device)).argmax(1)
                    acc = (val_pred == val_y.to(self.device)).float().mean().item()
                avg_loss = total_loss / len(train_ds)
                print(f"Epoch {epoch:3d}  loss={avg_loss:.4f}  val_acc={acc:.3f}")

        return self

    def predict(self, thumb_wins: np.ndarray, index_wins: np.ndarray) -> np.ndarray:
        import torch
        self.net.eval()
        with torch.no_grad():
            X = self._prepare_seq(thumb_wins, index_wins)
            return self.net(X).argmax(1).cpu().numpy()

    def save(self, path: str):
        self._torch.save(self.net.state_dict(), path)

    def load(self, path: str) -> "GRUClassifier":
        self.net.load_state_dict(self._torch.load(path, map_location=self.device))
        return self
