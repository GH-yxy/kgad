"""门控强度扫描：对每个底座扫 gate，看是否存在通用安全权重。

用法：python experiments/sweep_gate.py --dataset SWaT --bases max-sqrt-z,gmm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.run_matrix import CFG, load_dataset, load_kg  # noqa: E402
from kgad.base_scores import build as build_base, window_labels  # noqa: E402
from kgad.metrics import evaluate  # noqa: E402
from kgad.plugin import KGPlugin  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="SWaT")
    ap.add_argument("--bases", default="max-sqrt-z,mean-abs-z,rms-z,pca-mahalanobis,gmm")
    ap.add_argument("--gates", default="0.0,0.1,0.2,0.3,0.46,0.7,1.0")
    ap.add_argument("--modes", default="rerank")
    args = ap.parse_args()

    W, S, lag = CFG[args.dataset]
    Xtr, Xte, y_all, keep = load_dataset(args.dataset)
    edges = load_kg(args.dataset, keep)
    cut = int(len(Xtr) * 0.8)
    X_fit = Xtr[:cut]
    yw = window_labels(y_all, W, S)
    gates = [float(g) for g in args.gates.split(",")]

    print("%-18s %-8s %s" % ("base", "AP_base", " ".join("g=%.2f" % g for g in gates)))
    rows = []
    for base_name in args.bases.split(","):
        base = build_base(base_name, W, S).fit(X_fit)
        s_base = base.score(Xte)
        ap0 = evaluate(yw, s_base)["AP"]
        line = ["%.4f" % ap0]
        for g in gates:
            plugin = KGPlugin(edges, lag=lag, mode="rerank", gate_mode="perturb")
            plugin.fit(X_fit, W, S)
            plugin.gate = g            # 强制使用指定 gate
            s_out = plugin.transform(Xte, s_base, W, S)
            d = evaluate(yw, s_out)["AP"] - ap0
            line.append("%+.4f" % d)
            rows.append(dict(dataset=args.dataset, base=base_name, gate=g,
                             AP=ap0 + d, AP_base=ap0, delta=d))
        print("%-18s %s" % (base_name, " ".join(line)))

    out = Path(__file__).resolve().parents[1] / "results" / ("gate-sweep-%s.json" % args.dataset)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
