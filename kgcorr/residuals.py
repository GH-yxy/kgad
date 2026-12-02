"""KG 条件残差：给每个子节点用其父节点做回归，得到残差与逐通道阈值。

产物（窗口级，长度 n）：
  v           : 违反通道占比（关系断裂的广度）
  causal_sig  : 标准化聚合偏离（多通道同向的系统性偏离）
  gate        : 结构置信 g（解释度 R² 的均值，clip 到 [0,1]）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _window_mean(X: np.ndarray, W: int, S: int) -> np.ndarray:
    n = (len(X) - W) // S + 1
    idx = np.arange(W)[None, :] + S * np.arange(n)[:, None]
    return np.asarray(X, float)[idx].mean(axis=1)


def _mad(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


@dataclass
class ResidualScores:
    v: np.ndarray
    causal_sig: np.ndarray
    gate: float
    start: int
    n_children: int
    n_edges: int
    report: Dict[str, float] = field(default_factory=dict)


class ConditionalResidual:
    """对每条 KG 边做（多父节点）联合岭回归，得到逐通道条件残差。

    参数
    ----
    edges     : [(parent, child), ...] 列下标对；可选 (parent, child, lag) 三元组
    lag       : 默认滞后（窗口数），1 Hz 数据用 1，分钟级用 3
    ridge     : 岭回归系数（相对 trace(G)/d）
    tail_alpha: 逐通道分位阈值（0.01 → 99% 分位）
    """

    def __init__(self, edges: Sequence[Tuple], lag: int = 1,
                 ridge: float = 1e-6, tail_alpha: float = 0.01) -> None:
        self.edges = [tuple(e) for e in edges]
        self.lag = int(lag)
        self.ridge = float(ridge)
        self.tail_alpha = float(tail_alpha)
        self.children: List[int] = []
        self.parents: Dict[int, List[Tuple[int, int]]] = {}
        self.beta: Dict[int, np.ndarray] = {}
        self.sigma: Dict[int, float] = {}
        self.tau: Dict[int, float] = {}
        self.r2: Dict[int, float] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, V: np.ndarray, V_val: np.ndarray | None = None) -> "ConditionalResidual":
        """V: (n, C) 窗口特征（正常数据）。V_val 用于标定 τ_c。"""
        V = np.asarray(V, float)
        lag = self.lag
        if len(V) <= lag + 5:
            raise ValueError("正常窗口太少：%d" % len(V))

        self.parents = {}
        for e in self.edges:
            p, c = int(e[0]), int(e[1])
            l = int(e[2]) if len(e) > 2 else lag
            self.parents.setdefault(c, []).append((p, l))
        self.children = sorted(self.parents)
        if not self.children:
            raise ValueError("没有可用的 KG 边")

        start = lag
        y_all = V[start:]
        for c in self.children:
            plist = self.parents[c]
            cols = [np.ones(len(y_all))]
            for p, l in plist:
                cols.append(V[start - l: len(V) - l, p])
            X = np.column_stack(cols)
            y = y_all[:, c]
            G = X.T @ X
            G[np.diag_indices_from(G)] += max(np.trace(G) / len(G), 1e-12) * self.ridge
            beta = np.linalg.lstsq(G, X.T @ y, rcond=None)[0]
            resid = y - X @ beta
            self.beta[c] = beta
            self.sigma[c] = max(_mad(resid), 1e-9)
            ss_tot = float(((y - y.mean()) ** 2).sum())
            self.r2[c] = float(1.0 - (resid ** 2).sum() / max(ss_tot, 1e-12))

        # 在验证段上标定逐通道分位阈值
        Vc = V if V_val is None else np.asarray(V_val, float)
        self._calibrate(Vc)
        return self

    def _calibrate(self, Vc: np.ndarray) -> None:
        lag = self.lag
        if len(Vc) <= lag + 5:
            for c in self.children:
                self.tau[c] = 3.0
            return
        R = self._residual_matrix(Vc)
        for c in self.children:
            self.tau[c] = float(np.quantile(np.abs(R[:, c]) / self.sigma[c],
                                            1.0 - self.tail_alpha))

    # ------------------------------------------------------------- internal
    def _residual_matrix(self, V: np.ndarray) -> np.ndarray:
        """返回 (n, C) 残差矩阵（前 lag 行为 0）。"""
        V = np.asarray(V, float)
        n, C = V.shape
        lag = self.lag
        R = np.zeros((n, C))
        if n <= lag:
            return R
        y_all = V[lag:]
        for c in self.children:
            cols = [np.ones(len(y_all))]
            for p, l in self.parents[c]:
                cols.append(V[lag - l: n - l, p])
            X = np.column_stack(cols)
            R[lag:, c] = y_all[:, c] - X @ self.beta[c]
        return R

    # ---------------------------------------------------------------- score
    def scores(self, V: np.ndarray) -> ResidualScores:
        """V: (n, C) 窗口特征（可为测试/正常），返回长度 n 的三个分数。"""
        V = np.asarray(V, float)
        n = len(V)
        lag = self.lag
        R = self._residual_matrix(V)

        v = np.zeros(n)
        csig = np.zeros(n)
        if n > lag:
            Z = np.zeros_like(R)
            for c in self.children:
                Z[:, c] = R[:, c] / self.sigma[c]
            tau = np.array([self.tau.get(c, 3.0) for c in self.children])
            viol = np.zeros((n, len(self.children)))
            for j, c in enumerate(self.children):
                viol[:, j] = (np.abs(Z[:, c]) > tau[j]).astype(float)
            v[lag:] = viol[lag:].mean(axis=1)

            # causal_sig：每个子节点上，父边标准化残差的和 / sqrt(边长)
            sig = np.zeros(n)
            cnt = np.zeros(n)
            for c in self.children:
                plist = self.parents[c]
                if not plist:
                    continue
                zs = np.zeros((n, len(plist)))
                for j, (p, _l) in enumerate(plist):
                    zs[:, j] = Z[:, p]
                num = np.abs(zs.sum(axis=1))
                den = np.sqrt(len(plist))
                sig = np.maximum(sig, num / den)
                cnt += 1
            csig[lag:] = sig[lag:]

        gate = float(np.clip(np.mean([self.r2[c] for c in self.children]), 0.0, 1.0))
        return ResidualScores(v=v, causal_sig=csig, gate=gate, start=lag,
                              n_children=len(self.children), n_edges=len(self.edges),
                              report={"mean_r2": gate,
                                      "min_tau": float(min(self.tau.values())) if self.tau else 0.0,
                                      "max_tau": float(max(self.tau.values())) if self.tau else 0.0})
