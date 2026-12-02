"""深度底座 3 seed × {物理残差, 随机残差} 驱动。

对 USAD 与 Anomaly Transformer 分别跑 3 个种子，解析 AUPRC/AUROC，
写入 results/deep-aug-registry.jsonl。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

WS = Path(r"C:\Users\mrdg\Desktop\因果多质心的知识图谱锚定与校正夹")
RESULTS = Path(__file__).resolve().parents[1] / "results"
PY = sys.executable

USAD = WS / "exp" / "run_official_usad.py"
AT = WS / "exp" / "run_anomaly_transformer.py"
PAT_AP = re.compile(r"AUPRC\s+([0-9.]+)")
PAT_AUC = re.compile(r"AUROC\s+([0-9.]+)")
PAT_F1 = re.compile(r"best-F1\s+([0-9.]+)")


def run(cmd) -> dict:
    out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore")
    txt = (out.stdout or "") + (out.stderr or "")
    ap = PAT_AP.search(txt)
    auc = PAT_AUC.search(txt)
    f1 = PAT_F1.search(txt)
    return {"ok": bool(ap and auc),
            "AP": float(ap.group(1)) if ap else None,
            "AUC": float(auc.group(1)) if auc else None,
            "F1": float(f1.group(1)) if f1 else None,
            "tail": txt.strip().splitlines()[-3:]}


def main() -> int:
    RESULTS.mkdir(parents=True, exist_ok=True)
    reg = RESULTS / "deep-aug-registry.jsonl"
    for data in ("HAI_AUG", "HAI_AUGRAND"):
        for seed in range(3):
            cmd = [PY, "-u", str(USAD), "--data", data, "--seed", str(seed)]
            r = run(cmd)
            row = dict(method="usad", dataset=data, seed=seed, **{k: r[k] for k in ("AP", "AUC", "F1")})
            print("[USAD] %-11s seed=%d  AP %s AUC %s" % (data, seed, r["AP"], r["AUC"]), flush=True)
            with reg.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        for seed in range(3):
            cmd = [PY, "-u", str(AT), "--data", data, "--seed", str(seed),
                   "--batch", "128", "--epochs", "10"]
            r = run(cmd)
            row = dict(method="at", dataset=data, seed=seed, **{k: r[k] for k in ("AP", "AUC", "F1")})
            print("[AT]   %-11s seed=%d  AP %s AUC %s" % (data, seed, r["AP"], r["AUC"]), flush=True)
            with reg.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
