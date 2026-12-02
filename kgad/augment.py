"""KG 残差通道增广（方向 B）。

思路：不再后处理分数，而是把 KG 条件残差 `ε_c/σ_c` 作为**额外通道**拼到原始
序列后面，让底座检测器自己在"原始通道 + 残差通道"上学。

- 幅值型异常：原始通道和残差通道同时偏离 → 信息不丢
- 关系型异常：原始通道正常、残差通道爆表 → 底座获得新信息
- 不改底座架构，只改输入维度
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .residuals import ConditionalResidual, _window_mean


class ResidualAugmenter:
    """把 KG 条件残差展开成时间序列通道。

    参数
    ----
    edges   : [(parent, child)] 或 [(parent, child, lag)]
    lag     : 默认滞后
    mode    : "signed"（有符号 ε/σ）| "abs"（|ε|/σ）| "both"（两者都加）
    include_raw : 是否保留原始通道（False 则为"纯残差空间"）
    """

    def __init__(self, edges: Sequence[Tuple], lag: int = 1,
                 ridge: float = 1e-6, mode: str = "signed",
                 include_raw: bool = True) -> None:
        self.edges = list(edges)
        self.lag = int(lag)
        self.ridge = ridge
        self.mode = mode
        self.include_raw = include_raw
        self.model: ConditionalResidual | None = None
        self.children: List[int] = []
        self._sigma: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X_normal: np.ndarray, W: int, S: int) -> "ResidualAugmenter":
        V = _window_mean(X_normal, W, S)
        self.model = ConditionalResidual(self.edges, lag=self.lag,
                                         ridge=self.ridge).fit(V)
        self.children = list(self.model.children)
        self._sigma = np.array([self.model.sigma[c] for c in self.children])
        return self

    # ------------------------------------------------------------- internal
    def _residual_channels(self, X: np.ndarray, W: int, S: int) -> np.ndarray:
        """返回 (T, n_children) 的残差通道（窗口残差按时间展开取平均）。"""
        V = _window_mean(X, W, S)
        R = self.model._residual_matrix(V)             # (n, C)
        Z = R[:, self.children] / self._sigma[None, :]  # (n, k)
        n, k = Z.shape
        T = len(X)
        out = np.zeros((T, k))
        cnt = np.zeros(T)
        for i in range(n):
            t0 = i * S
            out[t0:t0 + W] += Z[i]
            cnt[t0:t0 + W] += 1.0
        return out / np.maximum(cnt, 1.0)[:, None]

    # -------------------------------------------------------------- predict
    def transform(self, X: np.ndarray, W: int, S: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("先 fit")
        R = self._residual_channels(X, W, S)
        parts = []
        if self.include_raw:
            parts.append(np.asarray(X, float))
        if self.mode == "abs":
            parts.append(np.abs(R))
        elif self.mode == "both":
            parts.append(R)
            parts.append(np.abs(R))
        else:
            parts.append(R)
        return np.concatenate(parts, axis=1)

    def n_channels(self, C: int) -> int:
        k = len(self.children)
        extra = {"signed": k, "abs": k, "both": 2 * k}[self.mode]
        return (C if self.include_raw else 0) + extra
