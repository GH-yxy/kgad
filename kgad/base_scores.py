"""底座检测器（base detectors）：只依赖 numpy / sklearn，全部无监督。

约定：
  - 输入 X: (T, C) 原始多变量序列
  - 输出 s: (n,) 窗口级分数，越大越异常
  - 所有模型只用正常训练段 fit
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# --------------------------------------------------------------------------- 工具


def windows(X: np.ndarray, W: int, S: int) -> np.ndarray:
    """把 (T, C) 切成 (n, W, C) 的窗口视图（复制版，非 stride trick）。"""
    n = (len(X) - W) // S + 1
    if n <= 0:
        raise ValueError("序列太短：T=%d, W=%d, S=%d" % (len(X), W, S))
    idx = np.arange(W)[None, :] + S * np.arange(n)[:, None]
    return X[idx]


def window_labels(y: np.ndarray, W: int, S: int) -> np.ndarray:
    """窗口标签：窗口内任一点异常则记 1。"""
    y = np.asarray(y).ravel()
    n = (len(y) - W) // S + 1
    idx = np.arange(W)[None, :] + S * np.arange(n)[:, None]
    return (y[idx].max(axis=1) > 0.5).astype(np.int8)


class Standardizer:
    """逐通道 z 标准化（统计量来自训练段）。"""

    def __init__(self) -> None:
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mu = np.asarray(X, float).mean(0)
        self.sd = np.asarray(X, float).std(0) + 1e-9
        return self

    def z(self, X: np.ndarray) -> np.ndarray:
        if self.mu is None:
            raise RuntimeError("先 fit")
        return (np.asarray(X, float) - self.mu) / self.sd


# --------------------------------------------------------------------------- 底座


class MaxSqrtZ:
    """B1: max-sqrt-z ≡ max|z|。

    mode="point"：窗口内逐点 |z| 的最大值（B1a，与 max|z| 排序等价）
    mode="mean" ：先对窗口求均值再取 |z| 的最大值（B1b，更平滑）
    """

    name = "max-sqrt-z"

    def __init__(self, W: int, S: int, mode: str = "point") -> None:
        self.W, self.S, self.mode = W, S, mode
        self.std = Standardizer()

    def fit(self, X_train: np.ndarray) -> "MaxSqrtZ":
        self.std.fit(X_train)
        return self

    def score(self, X_test: np.ndarray) -> np.ndarray:
        win = windows(np.abs(self.std.z(X_test)), self.W, self.S)   # (n, W, C)
        if self.mode == "point":
            return win.max(axis=(1, 2))
        return win.mean(axis=1).max(axis=1)


class MeanAbsZ:
    """B2: 窗口内 |z| 的均值。"""

    name = "mean-abs-z"

    def __init__(self, W: int, S: int) -> None:
        self.W, self.S = W, S
        self.std = Standardizer()

    def fit(self, X_train: np.ndarray) -> "MeanAbsZ":
        self.std.fit(X_train)
        return self

    def score(self, X_test: np.ndarray) -> np.ndarray:
        win = windows(np.abs(self.std.z(X_test)), self.W, self.S)
        return win.mean(axis=(1, 2))


class RMSZ:
    """B3: sqrt(mean z^2)，马氏距离的对角近似。"""

    name = "rms-z"

    def __init__(self, W: int, S: int) -> None:
        self.W, self.S = W, S
        self.std = Standardizer()

    def fit(self, X_train: np.ndarray) -> "RMSZ":
        self.std.fit(X_train)
        return self

    def score(self, X_test: np.ndarray) -> np.ndarray:
        win = windows(self.std.z(X_test), self.W, self.S)
        return np.sqrt((win ** 2).mean(axis=(1, 2)))


class PCAMahalanobis:
    """B4: PCA 降到 k 维后在主成分空间算马氏距离，窗口内取最大。

    这是"无 KG 的多变量方法"最直接的对照 —— 用于证明我们的增益不是
    "多变量相关性信息"带来的。
    """

    name = "pca-mahalanobis"

    def __init__(self, W: int, S: int, var_ratio: float = 0.95,
                 max_components: int = 20, reg: float = 1e-6) -> None:
        self.W, self.S = W, S
        self.var_ratio, self.max_components, self.reg = var_ratio, max_components, reg
        self.std = Standardizer()
        self.P: Optional[np.ndarray] = None
        self.inv_lam: Optional[np.ndarray] = None

    def fit(self, X_train: np.ndarray) -> "PCAMahalanobis":
        self.std.fit(X_train)
        Z = self.std.z(X_train)
        # SVD 做主成分
        _, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        ev = (s ** 2) / max(1, len(Z) - 1)
        ratio = np.cumsum(ev) / ev.sum()
        k = int(np.searchsorted(ratio, self.var_ratio) + 1)
        k = min(max(k, 1), self.max_components, len(ev))
        self.P = Vt[:k].T                      # (C, k)
        lam = ev[:k] + self.reg
        self.inv_lam = 1.0 / lam
        return self

    def score(self, X_test: np.ndarray) -> np.ndarray:
        if self.P is None:
            raise RuntimeError("先 fit")
        Z = self.std.z(X_test)
        Y = Z @ self.P                         # (T, k)
        d = np.sqrt((Y ** 2) @ self.inv_lam)   # (T,)
        return windows(d[:, None], self.W, self.S).max(axis=(1, 2))


class GMMScore:
    """B5: 窗口特征（均值+标准差）上的高斯混合，分数 = -log p。"""

    name = "gmm"

    def __init__(self, W: int, S: int, n_components: int = 8,
                 random_state: int = 0, reg_covar: float = 1e-4) -> None:
        self.W, self.S = W, S
        self.n_components, self.random_state = n_components, random_state
        self.reg_covar = reg_covar
        self.std = Standardizer()
        self.gmm = None

    def _feats(self, X: np.ndarray) -> np.ndarray:
        Z = self.std.z(X)
        win = windows(Z, self.W, self.S)
        return np.concatenate([win.mean(axis=1), win.std(axis=1)], axis=1)

    def fit(self, X_train: np.ndarray) -> "GMMScore":
        from sklearn.mixture import GaussianMixture

        self.std.fit(X_train)
        V = self._feats(X_train)
        # 去掉零方差特征，避免 EM 失败
        self._keep = V.std(0) > 1e-9
        self.gmm = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            reg_covar=self.reg_covar,
            n_init=3,
            random_state=self.random_state,
        ).fit(V[:, self._keep])
        return self

    def score(self, X_test: np.ndarray) -> np.ndarray:
        V = self._feats(X_test)
        return -self.gmm.score_samples(V[:, self._keep])


# --------------------------------------------------------------------------- 注册表

REGISTRY = {
    "max-sqrt-z": MaxSqrtZ,
    "mean-abs-z": MeanAbsZ,
    "rms-z": RMSZ,
    "pca-mahalanobis": PCAMahalanobis,
    "gmm": GMMScore,
}


def build(name: str, W: int, S: int, **kw):
    if name not in REGISTRY:
        raise KeyError("未知底座 %s，可选：%s" % (name, sorted(REGISTRY)))
    return REGISTRY[name](W=W, S=S, **kw)
