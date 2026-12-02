"""构造 HAI_AUGRAND：与 HAI_AUG 同维度（81 通道），但残差来自随机父节点。

用于深度底座的"加通道"对照：
  - 若 HAI_AUG（物理 KG）≫ HAI_AUGRAND（随机父节点），说明增益来自 KG 结构
  - 若两者相当，说明只是"多 21 个通道"的通用效应
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WS = Path(r"C:\Users\mrdg\Desktop\因果多质心的知识图谱锚定与校正夹")
sys.path.insert(0, str(WS / "exp"))
sys.path.insert(0, str(WS / "kgad"))

from experiments.run_matrix import CFG, load_dataset, load_kg  # noqa: E402
from kgad.augment import ResidualAugmenter  # noqa: E402

W, S, lag = CFG["HAI"]
Xtr, Xte, y, keep = load_dataset("HAI")
edges = load_kg("HAI", keep)

# 同子节点、随机父节点（与物理图同样数量的边）
rng = np.random.default_rng(0)
C = Xtr.shape[1]
rand_edges = []
for _p, c in edges:
    pp = int(rng.integers(0, C))
    while pp == c:
        pp = int(rng.integers(0, C))
    rand_edges.append((pp, c))
rand_edges = sorted(set(rand_edges))
print("物理边 %d -> 随机父边 %d" % (len(edges), len(rand_edges)), flush=True)

cut = int(len(Xtr) * 0.8)
aug = ResidualAugmenter(rand_edges, lag=lag, mode="abs", include_raw=True).fit(Xtr[:cut], W, S)
Xtr_a = aug.transform(Xtr, W, S).astype(np.float32)
Xte_a = aug.transform(Xte, W, S).astype(np.float32)
print("增广后 train %s test %s" % (Xtr_a.shape, Xte_a.shape), flush=True)

out = WS / "data_processed" / "HAI_AUGRAND"
out.mkdir(parents=True, exist_ok=True)
np.save(out / "HAI_AUGRAND_train.npy", Xtr_a)
np.save(out / "HAI_AUGRAND_test.npy", Xte_a)
np.save(out / "HAI_AUGRAND_test_label.npy", y.astype(np.int8))
print("saved", out, flush=True)
