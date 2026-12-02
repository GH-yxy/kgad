"""从 EPANET `CTOWN.INP` 构建 BATADAL 物理 KG。

拓扑事实（来自 INP）：
  - 泵 PUi: 上游节点 → 下游节点；传感器 S_PUi（状态）、F_PUi（流量）
  - 阀 V2: J14 → J422；传感器 S_V2、F_V2
  - 压力传感器 P_Jxxx 装在 12 个节点上，恰好覆盖 PU2/PU5/PU6/PU9/PU10/V2 的进出口
  - 液位传感器 L_Ti 装在 7 个水塔上

边类型：
  1. 控制关系：S_PUi → F_PUi、S_V2 → F_V2
  2. 上游压力 → 泵/阀流量：P_Jx → F_PUy
  3. 泵/阀流量 → 下游压力：F_PUy → P_Jx
  4. 无传感器泵：沿管网 BFS 找最近传感器（≤3 跳）
  5. 水塔液位 → 下游最近压力传感器
"""
from __future__ import annotations

import re
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

INP = Path(r"C:\Users\mrdg\Desktop\tsad\数据集\BATADAL\CTOWN.INP")

SENSOR_NODES = ["J280", "J269", "J300", "J256", "J289", "J415",
                "J302", "J306", "J307", "J317", "J14", "J422"]


def _sections() -> Dict[str, List[List[str]]]:
    out: Dict[str, List[List[str]]] = {}
    sec = None
    for line in INP.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith(";"):
            continue
        m = re.match(r"^\[(\w+)\]", s)
        if m:
            sec = m.group(1)
            out.setdefault(sec, [])
            continue
        if sec is None:
            continue
        body = s.split(";")[0].strip()
        toks = body.split()
        if toks:
            out[sec].append(toks)
    return out


def build_edges() -> List[Tuple[str, str]]:
    sec = _sections()
    pipes = [(t[1], t[2]) for t in sec.get("PIPES", []) if len(t) >= 3]
    pumps = [(t[0], t[1], t[2]) for t in sec.get("PUMPS", []) if len(t) >= 3]
    valves = [(t[0], t[1], t[2]) for t in sec.get("VALVES", []) if len(t) >= 3]
    tanks = [t[0] for t in sec.get("TANKS", []) if t]

    # 无向邻接（管道）
    adj: Dict[str, List[str]] = {}
    for a, b in pipes:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    node_sensor = {n: "P_" + n for n in SENSOR_NODES}

    def nearest_sensor(start: str, max_hops: int = 3):
        seen = {start}
        q = deque([(start, 0)])
        while q:
            cur, d = q.popleft()
            if cur in node_sensor and cur != start:
                return node_sensor[cur], d
            if d >= max_hops:
                continue
            for nb in adj.get(cur, []):
                if nb not in seen:
                    seen.add(nb)
                    q.append((nb, d + 1))
        return None, None

    edges: List[Tuple[str, str]] = []

    # 1) 泵
    for name, up, down in pumps:
        idx = name.replace("PU", "")
        s_name, f_name = f"S_PU{idx}", f"F_PU{idx}"
        edges.append((s_name, f_name))                     # 状态 → 流量
        if up in node_sensor:
            edges.append((node_sensor[up], f_name))        # 上游压力 → 流量
        else:
            sn, _ = nearest_sensor(up)
            if sn:
                edges.append((sn, f_name))
        if down in node_sensor:
            edges.append((f_name, node_sensor[down]))      # 流量 → 下游压力
        else:
            sn, _ = nearest_sensor(down)
            if sn:
                edges.append((f_name, sn))

    # 2) 阀（只取有传感器记录的 V2）
    for name, up, down in valves:
        if name.upper() != "V2":
            continue
        edges.append(("S_V2", "F_V2"))
        if up in node_sensor:
            edges.append((node_sensor[up], "F_V2"))
        if down in node_sensor:
            edges.append(("F_V2", node_sensor[down]))

    # 3) 水塔液位 → 下游最近压力传感器
    tank_pipes = {t[1]: t[2] for t in sec.get("PIPES", []) if len(t) >= 3}
    tank_conn: Dict[str, List[str]] = {}
    for a, b in pipes:
        if a in tanks:
            tank_conn.setdefault(a, []).append(b)
        if b in tanks:
            tank_conn.setdefault(b, []).append(a)
    for tnum, tank in enumerate(sorted(tanks), start=1):
        # 水塔编号与 L_Ti 的对应按 INP 中的顺序（T1..T7）
        try:
            li = int(tank[1:])
        except ValueError:
            li = tnum
        for j in tank_conn.get(tank, [])[:2]:
            sn, _ = nearest_sensor(j)
            if sn:
                edges.append((f"L_T{li}", sn))

    return sorted(set(edges))


if __name__ == "__main__":
    e = build_edges()
    print("BATADAL KG 边数:", len(e))
    for x in e[:20]:
        print("  ", x)
