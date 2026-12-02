"""为深度底座预计算 HAI 的残差增广数据（+res_abs）。

产物：
  data_processed/HAI_AUG/{HAI_AUG_train.npy, ...}      （datasets.load 用）
  baseline_data/HAI_AUG/{train.npy, test.npy, ...}     （AT 官方 loader 用）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WS = Path(r"C:\Users\mrdg\Desktop\因果多质心的知识图谱锚定与校正夹")
sys.path.insert(0, str(WS / "exp"))
sys.path.insert(0, str(WS / "kgad"))

import datasets as D  # noqa: E402
from experiments.run_matrix import CFG, load_dataset, load_kg  # noqa: E402
from kgad.augment import ResidualAugmenter  # noqa: E402

W, S, lag = CFG["HAI"]
Xtr, Xte, y, keep = load_dataset("HAI")
edges = load_kg("HAI", keep)
cut = int(len(Xtr) * 0.8)
print("HAI 通道 %d | KG 边 %d | train %d test %d" % (Xtr.shape[1], len(edges), len(Xtr), len(Xte)), flush=True)

aug = ResidualAugmenter(edges, lag=lag, mode="abs", include_raw=True).fit(Xtr[:cut], W, S)
Xtr_a = aug.transform(Xtr, W, S).astype(np.float32)
Xte_a = aug.transform(Xte, W, S).astype(np.float32)
print("增广后: train %s test %s" % (Xtr_a.shape, Xte_a.shape), flush=True)

# 1) data_processed/HAI_AUG
out = WS / "data_processed" / "HAI_AUG"
out.mkdir(parents=True, exist_ok=True)
np.save(out / "HAI_AUG_train.npy", Xtr_a)
np.save(out / "HAI_AUG_test.npy", Xte_a)
np.save(out / "HAI_AUG_test_label.npy", y.astype(np.int8))

# 2) baseline_data/HAI_AUG（AT 官方 loader）
bd = WS / "baseline_data" / "HAI_AUG"
bd.mkdir(parents=True, exist_ok=True)
np.save(bd / "train.npy", Xtr_a.astype(np.float64))
np.save(bd / "test.npy", Xte_a.astype(np.float64))
np.save(bd / "test_label.npy", y.reshape(-1, 1).astype(np.float64))
np.save(bd / "labels.npy", np.repeat(y.reshape(-1, 1), Xte_a.shape[1], 1).astype(np.float64))
print("saved:", out, "|", bd, flush=True)
