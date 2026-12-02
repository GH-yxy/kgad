"""E1-B：KG 残差通道增广实验。

对比：
  1) base      —— 只用原始通道
  2) +res      —— 原始通道 + KG 条件残差通道（signed）
  3) +res_abs  —— 原始通道 + |残差| 通道
  4) res_only  —— 纯残差空间（去掉原始通道）

用法：
  python experiments/run_augment.py --datasets SWaT --bases max-sqrt-z,gmm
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
from kgad.metrics import bootstrap_delta_ap, evaluate  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="SWaT")
    ap.add_argument("--bases", default="max-sqrt-z,mean-abs-z,rms-z,pca-mahalanobis,gmm")
    ap.add_argument("--kg", default="phys",
                    choices=["phys", "random", "rand_parent", "shuffle"])
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    reg = RESULTS / "augment-registry.jsonl"

    for ds_name in args.datasets.split(","):
        W, S, lag = CFG[ds_name]
        Xtr, Xte, y_all, keep = load_dataset(ds_name)
        edges = load_kg(ds_name, keep)
        C = Xtr.shape[1]
        rng = np.random.default_rng(0)
        if args.kg == "random":
            edges = [tuple(int(v) for v in rng.choice(C, 2, replace=False))
                     for _ in range(len(edges) or 20)]
        elif args.kg == "rand_parent":
            # 同子节点、随机父节点：检验"父节点身份"是否重要
            new = []
            for _p, c in edges:
                pp = int(rng.integers(0, C))
                while pp == c:
                    pp = int(rng.integers(0, C))
                new.append((pp, c))
            edges = sorted(set(new))
        elif args.kg == "shuffle":
            # 打乱父节点：保留"父节点集合"的分布，但重新指派给子节点
            parents = [p_ for p_, _c in edges]
            rng.shuffle(parents)
            edges = [(parents[i], edges[i][1]) for i in range(len(edges))]
        if not edges:
            print("  [跳过] %s 没有可用 KG 边" % ds_name, flush=True)
            continue
        cut = int(len(Xtr) * 0.8)
        X_fit, X_va = Xtr[:cut], Xtr[cut:]
        yw = window_labels(y_all, W, S)
        print("== %s | KG 边 %d | 通道 %d ==" % (ds_name, len(edges), Xtr.shape[1]), flush=True)

        # 三种增广配置
        variants = {
            "base": None,
            "+res": ResidualAugmenter(edges, lag=lag, mode="signed", include_raw=True),
            "+res_abs": ResidualAugmenter(edges, lag=lag, mode="abs", include_raw=True),
            "res_only": ResidualAugmenter(edges, lag=lag, mode="signed", include_raw=False),
        }
        for base_name in args.bases.split(","):
            res = {}
            for vname, aug in variants.items():
                if aug is not None:
                    aug.fit(X_fit, W, S)
                    X_fit_v = aug.transform(X_fit, W, S)
                    X_te_v = aug.transform(Xte, W, S)
                else:
                    X_fit_v, X_te_v = X_fit, Xte
                base = build_base(base_name, W, S).fit(X_fit_v)
                s = base.score(X_te_v)
                r = evaluate(yw, s)
                res[vname] = (r["AP"], r["AUC"], s)
                print("  [%s] %-9s AP %.4f AUC %.4f (输入维度 %d)"
                      % (base_name, vname, r["AP"], r["AUC"], X_fit_v.shape[1]), flush=True)

            s0 = res["base"][2]
            for vname in ("+res", "+res_abs", "res_only"):
                d, lo, hi = bootstrap_delta_ap(yw, s0, res[vname][2], n_boot=300)
                row = dict(dataset=ds_name, base=base_name, variant=vname, kg=args.kg,
                           AP_base=res["base"][0], AP=res[vname][0],
                           AUC_base=res["base"][1], AUC=res[vname][1],
                           delta=float(d), ci_lo=lo, ci_hi=hi)
                print("    %-9s ΔAP %+.4f [%+.4f, %+.4f]" % (vname, d, lo, hi), flush=True)
                with reg.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
