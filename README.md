# KGAD

**Knowledge-Graph Residual Correction** — 一个与底座检测器解耦的、基于物理知识图谱（KG）的异常分数校正插件。

> 核心主张：物理 KG 提供的"跨通道关系是否破裂"这一信息，与任何单变量/重构型检测器的分数**互补**。
> 把它作为后处理校正器，可在**不修改、不重训**底座的前提下提升检测性能，且在 KG 无信息时**自动退化为底座**。

---

## 为什么是插件

旧方案把 KG 嵌在自研管线里（对比学习编码器 → 质心距离 → KG 校正），导致：
- 无法归因：性能差时分不清是编码器的问题还是 KG 的问题；
- 审稿人质疑："为什么用对比学习？"；
- 无法证明 KG 本身的价值。

KGAD 把底座换成**任意主流无监督检测器**，只保留 KG 校正作为唯一贡献点：

```
任意底座 ──→ s_base ──┐
                      ├──→ KGAD ──→ s_out
正常数据 + KG ────────┘
```

这样每一组实验都是**受控的**：底座不变，只变 KG。

---

## 两条不劣化保证

| 模式 | 机制 | 保证 |
|---|---|---|
| **A 排序校正** | 只重排中间模糊段，hi/lo 段不动 | `g → 0` 时 `s_out` 与 `s_base` **排序完全一致**（严格保序） |
| **B 保形融合** | 两个分数各自转成 conformal p 值，Bonferroni 组合 | H0 下 **FWER ≤ α**（分布无关，任意相依下成立） |

---

## 底座集合

| 编号 | 名称 | 类型 | 需要训练 |
|---|---|---|---|
| B1 | `max-sqrt-z`（= max\|z\|） | 逐点统计 | 否 |
| B2 | `mean-|z|` | 逐点统计 | 否 |
| B3 | `rms-z` | 逐点统计 | 否 |
| B4 | `pca-mahalanobis` | 线性密度 | 否（拟合协方差） |
| B5 | `gmm` | 混合密度 | 是（EM，秒级） |
| B6 | `usad` | 深度重构 | 是（外接） |
| B7 | `anomaly-transformer` | 深度重构 | 是（外接） |

---

## 快速开始

```python
from kgad.base_scores import MaxSqrtZ
from kgad.plugin import KGPlugin

base = MaxSqrtZ(W=100, S=50).fit(X_train)
s_base = base.score(X_test)                       # (n,) 窗口分数

plugin = KGPlugin(edges=kg_edges, mode="rerank").fit(X_normal)
s_out = plugin.transform(X_test, s_base)          # (n,) 校正分数
```

---

## 目录

```
kgad/
├── docs/
│   ├── experiment-design.md    # 完整实验设计（E0–E7、消融、合成实验、判定标准）
│   └── kg-plugin-design.md     # 插件设计细节
├── kgad/
│   ├── base_scores.py          # B1–B5 底座
│   ├── residuals.py            # KG 条件残差（待实现）
│   ├── plugin.py               # KGPlugin（待实现）
│   ├── fusion.py               # 模式 A / 模式 B（待实现）
│   └── metrics.py              # 窗口化与指标
├── experiments/                # 实验脚本（待实现）
├── configs/                    # 数据集与 KG 配置
└── results/                    # 结果登记（gitignore）
```

---

## 数据与 KG

只使用**能构建物理 KG** 的数据集：

| 数据集 | 通道 | KG 来源 | 边数 |
|---|---|---|---|
| SWaT | 51 | 试验台 P&ID | 47 |
| BATADAL | 43 | EPANET INP | 12 |
| WADI | 93 | ISA-5.1 命名规范 | 95 |
| HAI 21.03 | 79 | DCS 控制图 JSON | 88 |
| TEP | 52 | 化工流程 | 25 |

无物理 KG 的数据集（SMD/MSL/SMAP/PSM/SKAB）不使用。

---

## 状态

| 阶段 | 状态 |
|---|---|
| 设计文档 | ✅ 完成 |
| 底座 B1–B5 | ✅ 实现 |
| 底座 B6–B7 接入 | ⬜ 待办 |
| KG 残差模块 | ✅ (residuals.py) |
| 插件模式 A（后处理重排） | ✅ 已实现，强底座有害 |
| 插件模式 B（保形融合） | ✅ 已实现，适合阈值指标 |
| **方向 B：残差通道增广** | ✅ **HAI +0.06~+0.13（KG 特异性成立）** |

---

## 引用

若使用本代码，请引用课题论文（待补）。
