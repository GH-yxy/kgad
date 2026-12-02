"""E3.2：KG 边数消融 —— 定量"KG 密度 → 增益"曲线。

对每个边数比例 frac ∈ {0, 0.1, 0.25, 0.5, 0.75, 1.0}：
  - 随机抽取 frac 比例的物理边（多个子集种子重复）
  - 用这些边构造残差通道，喂给各底座
  - 报告 ΔAP（相对无 KG 基线）

用法：python experiments/run_edge_ablation.py --datasets HAI --subsets 3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_matrix import CFG, load_dataset, load_kg  # noqa: E402
from kgad.augment import ResidualAugmenter  # noqa: E402
from kgad.base_scores import build as build_base, window_labels  # noqa: E402
from kgad.metrics import evaluate  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
FRACS = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="HAI")
    ap.add_argument("--bases", default="max-sqrt-z,mean-abs-z,rms-z,pca-mahalanobis,gmm")
    ap.add_argument("--subsets", type=int, default=3, help="每个 frac 的随机子集数")
    ap.add_argument("--mode", default="abs", choices=["signed", "abs"])
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    reg = RESULTS / "edge-ablation-registry.jsonl"

    for ds_name in args.datasets.split(","):
        W, S, lag = CFG[ds_name]
        Xtr, Xte, y_all, keep = load_dataset(ds_name)
        edges = load_kg(ds_name, keep)
        cut = int(len(Xtr) * 0.8)
        X_fit, X_te = Xtr[:cut], Xte
        yw = window_labels(y_all, W, S)
        bases = args.bases.split(",")

        # 无 KG 基线
        base_ap = {}
        for b in bases:
            s = build_base(b, W, S).fit(X_fit).score(X_te)
            base_ap[b] = evaluate(yw, s)["AP"]
        print("== %s | 物理边 %d | 基线 AP: %s" %
              (ds_name, len(edges), {b: round(v, 4) for b, v in base_ap.items()}), flush=True)

        for frac in FRACS:
            k = int(round(frac * len(edges)))
            for sub in range(args.subsets if frac not in (0.0, 1.0) else 1):
                rng = np.random.default_rng(1000 + sub)
                if frac == 0.0:
                    sub_edges = []
                elif frac == 1.0:
                    sub_edges = list(edges)
                else:
                    idx = rng.choice(len(edges), size=max(1, k), replace=False)
                    sub_edges = [edges[i] for i in sorted(idx)]
                if sub_edges:
                    aug = ResidualAugmenter(sub_edges, lag=lag, mode=args.mode,
                                            include_raw=True)
                    aug.fit(X_fit, W, S)
                    Xf = aug.transform(X_fit, W, S)
                    Xt = aug.transform(X_te, W, S)
                else:
                    Xf, Xt = X_fit, X_te
                for b in bases:
                    s = build_base(b, W, S).fit(Xf).score(Xt)
                    a = evaluate(yw, s)["AP"]
                    row = dict(dataset=ds_name, base=b, frac=frac, k=k,
                               subset=sub, AP=a, AP_base=base_ap[b],
                               delta=float(a - base_ap[b]))
                    with reg.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    print("  %-18s frac=%.2f (k=%2d, sub=%d) AP %.4f  ΔAP %+.4f"
                          % (b, frac, k, sub, a, row["delta"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
