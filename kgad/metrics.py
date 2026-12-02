"""指标与评测工具：窗口化、AP/AUC、bootstrap 置信区间、排名。"""
from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate(y: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    """返回 AP / AUC / 基础统计。"""
    y = np.asarray(y).ravel().astype(np.int8)
    s = np.asarray(s, float).ravel()
    n = min(len(y), len(s))
    y, s = y[:n], s[:n]
    out = {"n": int(n), "rate": float(y.mean())}
    if 0 < y.sum() < n:
        out["AP"] = float(average_precision_score(y, s))
        out["AUC"] = float(roc_auc_score(y, s))
    else:
        out["AP"] = float("nan")
        out["AUC"] = float("nan")
    return out


def delta_ap(y: np.ndarray, s_base: np.ndarray, s_new: np.ndarray) -> float:
    """ΔAP = AP(s_new) − AP(s_base)。"""
    return evaluate(y, s_new)["AP"] - evaluate(y, s_base)["AP"]


def bootstrap_delta_ap(y: np.ndarray, s_base: np.ndarray, s_new: np.ndarray,
                       n_boot: int = 1000, seed: int = 0,
                       alpha: float = 0.05) -> Tuple[float, float, float]:
    """窗口级配对 bootstrap：返回 (ΔAP, 下限, 上限)。"""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).ravel().astype(np.int8)
    s_base = np.asarray(s_base, float).ravel()
    s_new = np.asarray(s_new, float).ravel()
    n = min(len(y), len(s_base), len(s_new))
    y, s_base, s_new = y[:n], s_base[:n], s_new[:n]
    point = delta_ap(y, s_base, s_new)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.sum() == 0 or yy.sum() == n:
            continue
        vals.append(delta_ap(yy, s_base[idx], s_new[idx]))
    if not vals:
        return point, float("nan"), float("nan")
    lo = float(np.percentile(vals, 100 * alpha / 2))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return point, lo, hi


def rank01(s: np.ndarray) -> np.ndarray:
    """把分数转成 [0,1] 的秩（并列取平均秩）。用于无尺度融合。"""
    s = np.asarray(s, float).ravel()
    order = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort")
    return order / max(1, len(s) - 1)


def paired_wilcoxon(a: Iterable[float], b: Iterable[float]) -> Dict[str, float]:
    """配对 Wilcoxon 符号秩检验（跨种子/跨配置）。"""
    from scipy.stats import wilcoxon

    a = np.asarray(list(a), float)
    b = np.asarray(list(b), float)
    if len(a) < 5:
        return {"stat": float("nan"), "p": float("nan"), "n": int(len(a))}
    stat, p = wilcoxon(a, b)
    return {"stat": float(stat), "p": float(p), "n": int(len(a))}
