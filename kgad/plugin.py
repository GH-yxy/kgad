"""KGPlugin：把任意底座分数用 KG 条件残差校正。

用法
----
>>> plugin = KGPlugin(edges, lag=1, mode="rerank").fit(X_normal, W=100, S=50)
>>> s_out = plugin.transform(X_test, s_base, W=100, S=50)
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np

from .fusion import bands, conformal_fuse, rank01, rerank, rerank_promote
from .residuals import ConditionalResidual, _window_mean


def _perturbation_gate(V: np.ndarray, model, n_perturb: int = 200,
                       seed: int = 0) -> Tuple[float, float]:
    """用"人为打断 KG 边"的伪异常校准门控。

    做法：取正常窗口，随机挑一个子节点，把它的值替换成另一个随机窗口的值
    （父节点不变 → 关系被破坏），得到"关系型伪异常"。
    用 causal_sig 区分伪异常与正常窗口，AUC 越高说明该 KG 在这份数据上越有用。
    g = clip(2*AUC - 1, 0, 1)。
    """
    from sklearn.metrics import roc_auc_score

    V = np.asarray(V, float)
    n = len(V)
    if n < 30 or not model.children:
        return 0.0, 0.5
    rng = np.random.default_rng(seed)
    base = model.scores(V).causal_sig
    idx = rng.integers(0, n, n_perturb)
    Vp = V[idx].copy()
    kids = list(model.children)
    for i in range(n_perturb):
        c = int(kids[rng.integers(0, len(kids))])
        j = int(rng.integers(0, n))
        Vp[i, c] = V[j, c]
    pert = model.scores(Vp).causal_sig
    y = np.r_[np.zeros(n), np.ones(n_perturb)]
    sc = np.r_[base, pert]
    ok = np.isfinite(sc)
    if y[ok].sum() == 0 or y[ok].sum() == ok.sum():
        return 0.0, 0.5
    auc = float(roc_auc_score(y[ok], sc[ok]))
    return float(np.clip(2.0 * auc - 1.0, 0.0, 1.0)), auc


class KGPlugin:
    """物理 KG 校正插件（与底座解耦）。

    参数
    ----
    edges       : [(parent, child)] 或 [(parent, child, lag)]，列下标
    lag         : 默认滞后（窗口数）
    mode        : "rerank"（模式 A）| "promote"（单向提升）| "conformal"（模式 B）| "both"
    p_hi        : 高分段比例
    p_lo        : 低分段比例
    p_promote   : promote 模式下 mid 段被上移的比例
    tail_alpha  : 逐通道分位阈值（0.01 = 99% 分位）
    kg_signal   : 重排键使用哪个 KG 信号（"causal_sig" | "v"）
    gate_mode   : 门控来源（"r2" 残差解释度 | "perturb" 扰动校准 | "both"）
    """

    def __init__(self, edges: Sequence[Tuple], lag: int = 1, mode: str = "rerank",
                 p_hi: float = 0.05, p_lo: float = 0.50, p_promote: float = 0.30,
                 tail_alpha: float = 0.01, kg_signal: str = "causal_sig",
                 ridge: float = 1e-6, gate_mode: str = "r2") -> None:
        self.edges = list(edges)
        self.lag = int(lag)
        self.mode = mode
        self.p_hi, self.p_lo = float(p_hi), float(p_lo)
        self.p_promote = float(p_promote)
        self.tail_alpha = float(tail_alpha)
        self.kg_signal = kg_signal
        self.ridge = ridge
        self.gate_mode = gate_mode
        self.model: ConditionalResidual | None = None
        self.gate: float = 0.0
        self.gate_info: Dict[str, float] = {}
        self._val_kg: np.ndarray | None = None
        self._val_base: np.ndarray | None = None
        self._report: Dict[str, float] = {}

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
        g_r2 = float(sc.gate)
        g_pert, auc_pert = _perturbation_gate(V, self.model)
        if self.gate_mode == "perturb":
            self.gate = g_pert
        elif self.gate_mode == "both":
            self.gate = 0.5 * (g_r2 + g_pert)
        else:
            self.gate = g_r2
        self.gate_info = {"g_r2": g_r2, "g_perturb": float(g_pert),
                          "perturb_auc": float(auc_pert)}
        self._report = dict(sc.report)

        if V_val is not None:
            self._val_kg = self._signal(self.model.scores(V_val))
            if self._val_base is not None:
                m = min(len(self._val_base), len(self._val_kg))
                self._val_base, self._val_kg = self._val_base[:m], self._val_kg[:m]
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
            if self._val_kg is None or self._val_base is None:
                raise RuntimeError("conformal 模式需要 fit 时提供 X_val 与 s_base_val")
            return conformal_fuse(self._val_base, s_base, self._val_kg, s_kg)
        if self.mode == "promote":
            return rerank_promote(s_base, s_kg, self.gate, self.p_hi, self.p_lo,
                                  self.p_promote)
        if self.mode == "both":
            if self._val_kg is None or self._val_base is None:
                raise RuntimeError("both 模式需要 fit 时提供 X_val 与 s_base_val")
            fused = conformal_fuse(self._val_base, s_base, self._val_kg, s_kg)
            return rerank(s_base, fused, self.gate, self.p_hi, self.p_lo)
        return rerank(s_base, s_kg, self.gate, self.p_hi, self.p_lo)

    # --------------------------------------------------------------- report
    def report(self) -> Dict[str, float]:
        if self.model is None:
            return {}
        return {"gate": self.gate, **self.gate_info,
                "n_edges": len(self.edges),
                "n_children": len(self.model.children), **self._report}
