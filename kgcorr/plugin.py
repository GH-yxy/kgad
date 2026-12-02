"""KGPlugin：把任意底座分数用 KG 条件残差校正。

用法
----
>>> plugin = KGPlugin(edges, lag=1, mode="rerank").fit(X_normal, W=100, S=50)
>>> s_out = plugin.transform(X_test, s_base, W=100, S=50)
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from .fusion import bands, conformal_fuse, rank01, rerank
from .residuals import ConditionalResidual, _window_mean


class KGPlugin:
    """物理 KG 校正插件（与底座解耦）。

    参数
    ----
    edges     : [(parent, child)] 或 [(parent, child, lag)]，列下标
    lag       : 默认滞后（窗口数）
    mode      : "rerank"（模式 A）| "conformal"（模式 B）| "both"
    p_hi      : 模式 A 的高分段比例
    p_lo      : 模式 A 的低分段比例
    tail_alpha: 逐通道分位阈值（0.01 = 99% 分位）
    kg_signal : 用哪个 KG 信号做重排键（"causal_sig" | "v"）
    """

    def __init__(self, edges: Sequence[Tuple], lag: int = 1, mode: str = "rerank",
                 p_hi: float = 0.05, p_lo: float = 0.50, tail_alpha: float = 0.01,
                 kg_signal: str = "causal_sig", ridge: float = 1e-6) -> None:
        self.edges = list(edges)
        self.lag = int(lag)
        self.mode = mode
        self.p_hi, self.p_lo = float(p_hi), float(p_lo)
        self.tail_alpha = float(tail_alpha)
        self.kg_signal = kg_signal
        self.ridge = ridge
        self.model: ConditionalResidual | None = None
        self.gate: float = 0.0
        self._val_kg: np.ndarray | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, X_normal: np.ndarray, W: int, S: int,
            X_val: np.ndarray | None = None,
            s_base_val: np.ndarray | None = None) -> "KGPlugin":
        """X_normal: (T, C) 正常序列；X_val: 正常验证段；s_base_val: 底座在验证段上的分数。"""
        V = _window_mean(X_normal, W, S)
        V_val = _window_mean(X_val, W, S) if X_val is not None else None
        self._val_base = None if s_base_val is None else np.asarray(s_base_val, float).ravel()

        self.model = ConditionalResidual(self.edges, lag=self.lag,
                                         ridge=self.ridge,
                                         tail_alpha=self.tail_alpha).fit(V, V_val)
        sc = self.model.scores(V)
        self.gate = float(sc.gate)
        self._report = dict(sc.report)
        if V_val is not None:
            self._val_kg = self._signal(self.model.scores(V_val))
        return self

    # ------------------------------------------------------------- internal
    def _signal(self, sc) -> np.ndarray:
        return sc.causal_sig if self.kg_signal == "causal_sig" else sc.v

    # -------------------------------------------------------------- predict
    def transform(self, X_test: np.ndarray, s_base: np.ndarray, W: int, S: int) -> np.ndarray:
        """返回校正后的窗口分数（与 s_base 等长）。"""
        if self.model is None:
            raise RuntimeError("先 fit")
        V = _window_mean(X_test, W, S)
        sc = self.model.scores(V)
        s_kg = self._signal(sc)
        n = min(len(s_base), len(s_kg))
        s_base = np.asarray(s_base, float)[:n]
        s_kg = s_kg[:n]

        if self.mode == "conformal":
            if self._val_kg is None:
                raise RuntimeError("conformal 模式需要 fit 时提供 X_val")
            if self._val_base is None:
                raise RuntimeError("conformal 模式需要 fit 时提供 s_base_val")
            return conformal_fuse(self._val_base, s_base, self._val_kg, s_kg)
        if self.mode == "both":
            # 先按模式 B 融合两个 p 值，再把结果作为 mid 段的排序键
            if self._val_kg is None:
                raise RuntimeError("both 模式需要 fit 时提供 X_val")
            fused = conformal_fuse(self._val_kg, s_base, self._val_kg, s_kg)
            return rerank(s_base, fused, self.gate, self.p_hi, self.p_lo)
        return rerank(s_base, s_kg, self.gate, self.p_hi, self.p_lo)

    # --------------------------------------------------------------- report
    def report(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        return {"gate": self.gate, "n_edges": len(self.edges),
                "n_children": len(self.model.children), **getattr(self, "_report", {})}
