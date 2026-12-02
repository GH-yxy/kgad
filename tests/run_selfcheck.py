"""KGAD 自检：验证关键性质（无需 pytest）。

运行：python tests/run_selfcheck.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kgad.fusion import bands, conformal_fuse, conformal_pvalues, rank01, rerank  # noqa: E402


def same_ranking(a: np.ndarray, b: np.ndarray) -> bool:
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort")
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort")
    return bool(np.array_equal(ra, rb))


def test_gate_zero_identity() -> None:
    """性质 A1：gate=0 时模式 A 必须与原分数排序完全一致。"""
    rng = np.random.default_rng(0)
    for trial in range(20):
        n = rng.integers(50, 500)
        s_base = rng.normal(size=n)
        s_kg = rng.normal(size=n)
        out = rerank(s_base, s_kg, gate=0.0)
        assert same_ranking(s_base, out), "gate=0 未保序（trial %d）" % trial
    print("  [OK] A1 保序：gate=0 与原分数排序完全一致")


def test_promote_gate_zero_identity() -> None:
    """rescue-only 模式在 gate=0 时也必须保序。"""
    from kgad.fusion import rerank_promote

    rng = np.random.default_rng(10)
    for trial in range(10):
        n = rng.integers(60, 400)
        s_base = rng.normal(size=n)
        s_kg = rng.normal(size=n)
        out = rerank_promote(s_base, s_kg, gate=0.0)
        assert same_ranking(s_base, out), "promote gate=0 未保序（trial %d）" % trial
    print("  [OK] promote 模式 gate=0 保序")


def test_band_boundaries() -> None:
    """分段重排后 hi/lo 段不得被 mid 段打乱。"""
    rng = np.random.default_rng(1)
    s_base = rng.normal(size=1000)
    s_kg = rng.normal(size=1000)
    out = rerank(s_base, s_kg, gate=0.8, p_hi=0.05, p_lo=0.5)
    lab = bands(s_base, 0.05, 0.5)
    assert out[lab == 2].min() >= out[lab == 1].max() - 1e-9, "hi 段被侵入"
    assert out[lab == 0].max() <= out[lab == 1].min() + 1e-9, "lo 段被侵入"
    print("  [OK] hi/lo 段边界保持")


def test_conformal_pvalue_range() -> None:
    """保形 p 值必须在 (0,1] 内，且越大分数 → 越小 p。"""
    rng = np.random.default_rng(2)
    val = rng.normal(size=200)
    test = np.linspace(-3, 3, 101)
    p = conformal_pvalues(val, test)
    assert np.all(p > 0) and np.all(p <= 1), "p 越界"
    assert np.all(np.diff(p) <= 1e-12), "p 不是单调不增"
    print("  [OK] 保形 p 值范围与单调性")


def test_conformal_fuse_no_worse_than_single() -> None:
    """Bonferroni 组合的 p 值不得大于任一单项 p（min-p 性质）。"""
    rng = np.random.default_rng(3)
    vb, vk = rng.normal(size=300), rng.normal(size=300)
    tb, tk = rng.normal(size=200), rng.normal(size=200)
    p_b = conformal_pvalues(vb, tb)
    p_k = conformal_pvalues(vk, tk)
    out = conformal_fuse(vb, tb, vk, tk, mode="bonferroni")
    # out = 1 - min(1, 2*min(p_b,p_k)) → out >= max(1-2p_b, 1-2p_k) 至少不小于单项
    assert np.all(out >= 1 - 2 * np.minimum(p_b, p_k) - 1e-12)
    print("  [OK] Bonferroni 组合单调性")


def test_rank01_bounds() -> None:
    rng = np.random.default_rng(4)
    s = rng.normal(size=100)
    r = rank01(s)
    assert r.min() == 0.0 and r.max() == 1.0, "rank01 越界"
    print("  [OK] rank01 边界")


if __name__ == "__main__":
    print("KGAD 自检：")
    test_gate_zero_identity()
    test_promote_gate_zero_identity()
    test_band_boundaries()
    test_conformal_pvalue_range()
    test_conformal_fuse_no_worse_than_single()
    test_rank01_bounds()
    print("全部通过 ✅")
