"""诊断：KG 信号与底座分数的冗余度是否预测校正增益。

假设：csig 与 s_base 在正常窗口上越相关（冗余），加权后越容易伤害排序。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_matrix import CFG, load_dataset, load_kg  # noqa: E402
from kgad.base_scores import build as build_base, window_labels  # noqa: E402
from kgad.metrics import evaluate  # noqa: E402
from kgad.plugin import KGPlugin  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"


def main() -> int:
    ds = "SWaT"
    W, S, lag = CFG[ds]
    Xtr, Xte, y_all, keep = load_dataset(ds)
    edges = load_kg(ds, keep)
    cut = int(len(Xtr) * 0.8)
    yw = window_labels(y_all, W, S)

    print("%-18s %-8s %-10s %-10s %-10s" % ("base", "AP", "rho_norm", "rho_all", "dAP@g=.2"))
    rows = []
    for base_name in ("max-sqrt-z", "mean-abs-z", "rms-z", "pca-mahalanobis", "gmm"):
        base = build_base(base_name, W, S).fit(Xtr[:cut])
        s_base = base.score(Xte)
        ap0 = evaluate(yw, s_base)["AP"]

        plugin = KGPlugin(edges, lag=lag, mode="rerank", gate_mode="perturb")
        plugin.fit(Xtr[:cut], W, S)
        V = plugin._model_windows(Xte, W, S) if hasattr(plugin, "_model_windows") else None
        # 用残差模型在测试窗口上的 csig
        from kgad.residuals import _window_mean

        Vt = _window_mean(Xte, W, S)
        sc = plugin.model.scores(Vt)
        csig = sc.causal_sig
        n = min(len(csig), len(s_base))
        csig, sb, yy = csig[:n], s_base[:n], yw[:n]
        rho_norm = spearmanr(csig[yy == 0], sb[yy == 0]).correlation
        rho_all = spearmanr(csig, sb).correlation

        plugin.gate = 0.2
        s_out = plugin.transform(Xte, s_base, W, S)
        d = evaluate(yw, s_out)["AP"] - ap0
        print("%-18s %.4f   %.3f      %.3f      %+.4f" % (base_name, ap0, rho_norm, rho_all, d))
        rows.append(dict(base=base_name, AP=ap0, rho_normal=float(rho_norm),
                         rho_all=float(rho_all), delta_g02=float(d)))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "redundancy-diag-SWaT.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / "redundancy-diag-SWaT.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
