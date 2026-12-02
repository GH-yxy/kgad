"""两种融合模式：

  模式 A  排序校正（rerank）：只重排 mid 段，hi/lo 不动 → g→0 时严格保序
  模式 B  保形 p 值融合（conformal）：两个分数各自转 p 值，Bonferroni 组合
"""
from __future__ import annotations

import numpy as np


def rank01(s: np.ndarray) -> np.ndarray:
    """把分数转成 [0,1] 秩（并列取平均秩），对单调变换不变。"""
    s = np.asarray(s, float).ravel()
    order = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort")
    return order / max(1, len(s) - 1)


def bands(s_base: np.ndarray, p_hi: float = 0.05, p_lo: float = 0.50) -> np.ndarray:
    """返回 0=lo / 1=mid / 2=hi 的分段标签。"""
    s = np.asarray(s_base, float).ravel()
    q_hi = np.quantile(s, 1.0 - p_hi)
    q_lo = np.quantile(s, p_lo)
    lab = np.ones(len(s), dtype=np.int8)
    lab[s >= q_hi] = 2
    lab[s <= q_lo] = 0
    return lab


def rerank(s_base: np.ndarray, s_kg: np.ndarray, gate: float,
           p_hi: float = 0.05, p_lo: float = 0.50) -> np.ndarray:
    """模式 A：hi/lo 段保持原序，mid 段用凸组合键重排。

    性质：gate=0 时输出与 s_base 排序完全一致。
    """
    s_base = np.asarray(s_base, float).ravel()
    s_kg = np.asarray(s_kg, float).ravel()
    n = min(len(s_base), len(s_kg))
    s_base, s_kg = s_base[:n], s_kg[:n]

    lab = bands(s_base, p_hi, p_lo)
    mid = np.flatnonzero(lab == 1)
    if len(mid) < 2:
        return s_base.copy()

    g = float(np.clip(gate, 0.0, 1.0))
    r_base = rank01(s_base)
    r_kg = rank01(s_kg)
    key = g * r_kg[mid] + (1.0 - g) * r_base[mid]

    # 把 mid 段映射回 (q_lo, q_hi) 开区间，保证与 hi/lo 段严格不交叉
    q_lo = float(s_base[lab == 1].min())
    q_hi = float(s_base[lab == 2].min()) if (lab == 2).any() else float(s_base.max()) + 1e-6
    span = max(q_hi - q_lo, 1e-9)
    frac = (key - key.min()) / max(key.max() - key.min(), 1e-12)
    out = s_base.copy()
    out[mid] = q_lo + span * (1e-3 + 9.98e-1 * frac)
    return out


def conformal_pvalues(val_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """保形 p 值（越大越异常 → p 越小）。

    p(t) = (1 + #{i: val_i >= test_t}) / (n_val + 1)
    """
    val = np.asarray(val_scores, float).ravel()
    test = np.asarray(test_scores, float).ravel()
    if len(val) == 0:
        return np.full(len(test), 0.5)
    # 升序排列后用 searchsorted 数 ">= test" 的个数
    v = np.sort(val)
    cnt = len(v) - np.searchsorted(v, test, side="left")
    return (1.0 + cnt) / (len(v) + 1.0)


def conformal_fuse(val_base: np.ndarray, test_base: np.ndarray,
                   val_kg: np.ndarray, test_kg: np.ndarray,
                   alpha: float = 0.05, mode: str = "bonferroni") -> np.ndarray:
    """模式 B：返回 p 值意义下的异常分数（越大越异常）。

    mode="bonferroni"：p_comb = min(1, 2 * min(p_base, p_kg))，任意相依下 FWER 受控
    mode="fisher"    ：需独立性假设，仅作对照
    """
    p_base = conformal_pvalues(val_base, test_base)
    p_kg = conformal_pvalues(val_kg, test_kg)
    if mode == "fisher":
        from scipy.stats import chi2

        stat = -2.0 * (np.log(np.clip(p_base, 1e-12, 1)) + np.log(np.clip(p_kg, 1e-12, 1)))
        p_comb = 1.0 - chi2.cdf(stat, df=4)
    else:
        p_comb = np.minimum(1.0, 2.0 * np.minimum(p_base, p_kg))
    return 1.0 - p_comb


def rerank_promote(s_base: np.ndarray, s_kg: np.ndarray, gate: float,
                   p_hi: float = 0.05, p_lo: float = 0.50,
                   p_promote: float = 0.30) -> np.ndarray:
    """模式 A 的单向提升版（rescue-only）。

    只在 mid 段内把 key 最高的 p_promote 比例窗口上移到 mid 顶部，
    其余窗口保持原有相对顺序 —— 不把任何窗口下调，减少误伤。

    性质：gate=0 时输出与 s_base 排序完全一致。
    """
    s_base = np.asarray(s_base, float).ravel()
    s_kg = np.asarray(s_kg, float).ravel()
    n = min(len(s_base), len(s_kg))
    s_base, s_kg = s_base[:n], s_kg[:n]

    lab = bands(s_base, p_hi, p_lo)
    mid = np.flatnonzero(lab == 1)
    if len(mid) < 2:
        return s_base.copy()

    g = float(np.clip(gate, 0.0, 1.0))
    key = g * rank01(s_kg)[mid] + (1.0 - g) * rank01(s_base)[mid]
    k = max(1, int(round(p_promote * len(mid))))
    promote = mid[np.argsort(-key, kind="mergesort")[:k]]
    rest = mid[~np.isin(mid, promote)]
    promote = promote[np.argsort(-s_base[promote], kind="mergesort")]
    rest = rest[np.argsort(-s_base[rest], kind="mergesort")]
    order = np.concatenate([promote, rest])

    q_lo = float(s_base[lab == 1].min())
    q_hi = float(s_base[lab == 2].min()) if (lab == 2).any() else float(s_base.max()) + 1e-6
    span = max(q_hi - q_lo, 1e-9)
    out = s_base.copy()
    out[order] = q_lo + span * (1e-3 + 9.98e-1 * np.linspace(1.0, 0.0, len(order)))
    return out
