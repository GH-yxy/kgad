"""E1 主矩阵：数据集 × 底座 × 融合模式，报告 AP/AUC 与 ΔAP。

用法：
  python experiments/run_matrix.py --datasets SWaT --bases max-sqrt-z,mean-abs-z --modes rerank
  python experiments/run_matrix.py --datasets SWaT,HAI,BATADAL,WADI,TEP --bases max-sqrt-z,mean-abs-z,rms-z,pca-mahalanobis,gmm
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

# ---- 路径：项目根（含 exp/ 与 data_processed/）与本仓库根
ROOT = Path(os.environ.get("KGAD_ROOT",
                           r"C:\Users\mrdg\Desktop\因果多质心的知识图谱锚定与校正夹"))
sys.path.insert(0, str(ROOT / "exp"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kgad.base_scores import build as build_base, window_labels  # noqa: E402
from kgad.metrics import bootstrap_delta_ap, evaluate  # noqa: E402
from kgad.plugin import KGPlugin  # noqa: E402

CFG = {  # dataset: (W, S, lag)
    "SWaT": (100, 50, 1),
    "BATADAL": (24, 6, 1),
    "WADI": (100, 50, 1),
    "HAI": (100, 50, 1),
    "TEP": (20, 1, 1),
}
RESULTS = Path(__file__).resolve().parents[1] / "results"


# --------------------------------------------------------------------- 数据集
def load_dataset(name: str):
    import datasets as D

    ds = D.load(name)
    Xtr, Xte, y = ds.X_train, ds.X_test, ds.y_test
    keep = Xtr.std(0) > 1e-8
    return Xtr[:, keep], Xte[:, keep], y, keep


def load_kg(name: str, keep: np.ndarray):
    """返回列下标边表 [(p, c), ...]（已映射到剔除常数列后的下标）。"""
    remap = -np.ones(len(keep), dtype=int)
    remap[np.flatnonzero(keep)] = np.arange(int(keep.sum()))

    def m(i, j):
        if i < len(remap) and j < len(remap) and remap[i] >= 0 and remap[j] >= 0:
            return int(remap[i]), int(remap[j])
        return None

    edges = []
    if name == "SWaT":
        import l0_gate as G

        for a, b in G.build_edges("true", None):
            if a in G.IDX and b in G.IDX:
                e = m(G.IDX[a], G.IDX[b])
                if e:
                    edges.append(e)
    elif name == "WADI":
        import kg_wadi as K

        _cols_txt = Path(str(K.COLS)).read_text(encoding="utf-8").splitlines()
        _idx = {c: i for i, c in enumerate(_cols_txt)}
        for a, b in K.build_edges():
            if a in _idx and b in _idx:
                e = m(_idx[a], _idx[b])
                if e:
                    edges.append(e)
    elif name == "BATADAL":
        import datasets as _D
        import pandas as pd

        _cp = Path(str(_D.ROOT)) / "BATADAL" / "columns.csv"
        cols = pd.read_csv(_cp)["column"].tolist() if _cp.exists() else None \
            if (ROOT / "数据集" / "BATADAL" / "columns.csv").exists() else None
        if cols is not None:
            idx = {c: i for i, c in enumerate(cols)}
            for i in range(1, 12):
                for a, b in ((f"S_PU{i}", f"F_PU{i}"),):
                    if a in idx and b in idx:
                        e = m(idx[a], idx[b])
                        if e:
                            edges.append(e)
            for a, b in (("S_V2", "F_V2"),):
                if a in idx and b in idx:
                    e = m(idx[a], idx[b])
                    if e:
                        edges.append(e)
    elif name == "HAI":
        import datasets as D2  # noqa: F401

        import gzip

        import pandas as pd

        src = Path(r"C:\Users\mrdg\Desktop\tsad\数据集\hai-master\hai-21.03\train1.csv.gz")
        with gzip.open(src, "rt") as f:
            cols = [c for c in pd.read_csv(f, nrows=2).columns
                    if c not in ("time", "attack", "attack_P1", "attack_P2", "attack_P3")]
        gpath = ROOT / ".." / ".." / "Research"  # 占位，真正路径下面给
        gp = Path(r"D:\Research\projects\kg-anchored-multi-centroid\tables\graph-hai-phys.json")
        if gp.exists():
            g = json.loads(gp.read_text(encoding="utf-8"))
            for i, j in g["edges"]:
                e = m(int(i), int(j))
                if e:
                    edges.append(e)
    elif name == "TEP":
        import tep_experiment as TE

        n2i = {n: i for i, n in enumerate(TE.NAMES)}
        for a, b, *_ in TE.EDGES:
            if a in n2i and b in n2i:
                e = m(n2i[a], n2i[b])
                if e:
                    edges.append(e)
    return sorted(set(edges))


# ------------------------------------------------------------------------- 主
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="SWaT")
    ap.add_argument("--bases", default="max-sqrt-z,mean-abs-z,rms-z,pca-mahalanobis")
    ap.add_argument("--modes", default="rerank")
    ap.add_argument("--kg", default="phys", choices=["phys", "random", "none"])
    ap.add_argument("--gate-mode", default="r2", choices=["r2", "perturb", "both"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    reg = RESULTS / "registry.jsonl"

    for ds_name in args.datasets.split(","):
        W, S, lag = CFG[ds_name]
        Xtr, Xte, y_all, keep = load_dataset(ds_name)
        edges = load_kg(ds_name, keep)
        cut = int(len(Xtr) * 0.8)
        X_fit, X_val = Xtr[:cut], Xtr[cut:]
        yw = window_labels(y_all, W, S)

        if args.kg == "none":
            edges = []
        elif args.kg == "random":
            rng = np.random.default_rng(0)
            C = Xtr.shape[1]
            edges = [tuple(int(v) for v in rng.choice(C, 2, replace=False))
                     for _ in range(len(edges) or 20)]

        for base_name in args.bases.split(","):
            base = build_base(base_name, W, S).fit(X_fit)
            s_base = base.score(Xte)
            r = evaluate(yw, s_base)
            row = dict(dataset=ds_name, base=base_name, kg=args.kg,
                       n_edges=len(edges), mode="base",
                       AP=r["AP"], AUC=r["AUC"], delta=0.0)
            print("[%s] %-16s base  AP %.4f AUC %.4f (%d 边)"
                  % (ds_name, base_name, r["AP"], r["AUC"], len(edges)), flush=True)
            with reg.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

            if not edges:
                continue
            for mode in args.modes.split(","):
                if mode == "conformal" and len(X_val) < W + 10:
                    continue
                plugin = KGPlugin(edges, lag=lag, mode=mode,
                                  gate_mode=args.gate_mode)
                if mode in ("conformal", "both"):
                    plugin.fit(X_fit, W, S, X_val, base.score(X_val))
                else:
                    plugin.fit(X_fit, W, S)
                s_out = plugin.transform(Xte, s_base, W, S)
                r2 = evaluate(yw, s_out)
                d, lo, hi = bootstrap_delta_ap(yw, s_base, s_out, n_boot=300)
                row = dict(dataset=ds_name, base=base_name, kg=args.kg, mode=mode,
                           n_edges=len(edges), AP=r2["AP"], AUC=r2["AUC"],
                           delta=float(r2["AP"] - r["AP"]),
                           ci_lo=lo, ci_hi=hi)
                row.update({k: v for k, v in plugin.report().items() if k not in row})
                print("[%s] %-16s %-9s AP %.4f AUC %.4f  ΔAP %+.4f [%.4f, %.4f] g=%.3f"
                      % (ds_name, base_name, mode, r2["AP"], r2["AUC"],
                         row["delta"], lo, hi, plugin.gate), flush=True)
                with reg.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
