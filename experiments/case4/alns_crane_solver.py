from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
from itertools import permutations
import copy
import math
import os
import pickle
import random
import time
import pandas as pd


# 时间传播定点迭代的扫描上限。fast / full 两套评估器共用，保证口径一致。
PROPAGATE_MAX_SWEEPS = 100

# ---------------------------------------------------------------------------
# 死锁（时间约束图正权环）语义
#
# 时间约束图存在环路：
#     f[j] -> d[i]（列车 i 发车）-> a[i+1] = d[i] + 10 -> 同车 job 的 x -> f[j'] -> d[i+1]
# 当某条 crane 路径先访问「后发列车」的箱、再访问「先发列车」的箱时（列车顺序倒挂），
# 该环闭合且权重为正 -> max-plus 系统无不动点，时间值随扫描轮数线性发散。
# 此时 obj 只是 PROPAGATE_MAX_SWEEPS 的产物，与工期无关；且原单趟实现会把这种
# 死锁漏报为 0 违反，使搜索/强化学习的奖励信号在死锁区完全失效。
#
# DEADLOCK_MODE：
#   "relax"    松弛列车耦合边 D[i] -> A[i+1]（a[i] 退回粗估值），图变无环、一次收敛，
#              obj 有限且与扫描上限无关；被违反的耦合量以 penalty 显式记账，
#              obj 与 penalty 都连续可导向。
#   "sentinel" 检出环即返回哨兵分数，不再传播；完全上限无关，但死锁区内只保留
#              倒挂对数这一维信息。
# 两种模式对「无倒挂解」的取值完全相同，故不影响既有可行解的目标值。
# ---------------------------------------------------------------------------
DEADLOCK_MODE = "relax"
# sentinel 模式的基线，计入 penalty（调用方会再乘 penalty_weight），
# 需使死锁解的 score 高于任何可行解
DEADLOCK_SENTINEL_BASE = 1.0e4
# sentinel 模式下每一对列车顺序倒挂的边际 penalty，提供逃离死锁区的下降方向
DEADLOCK_INVERSION_WEIGHT = 1.0e2
# relax 模式下，列车耦合约束 a[i] >= d[i-1] + 10 被违反量的惩罚系数
TRAIN_COUPLING_PENALTY_WEIGHT = 1.0


def deadlock_penalty(deadlock: bool, n_inversions: int, coupling_violation: float) -> float:
    """死锁惩罚项。fast / full 两套评估器共用同一实现，保证口径一致。

    无死锁时恒为 0，因此不影响任何可行解的目标值。
    两种取值都与 PROPAGATE_MAX_SWEEPS 无关，且随死锁严重程度单调递增。
    """
    if not deadlock:
        return 0.0
    if DEADLOCK_MODE == "sentinel":
        return DEADLOCK_SENTINEL_BASE + DEADLOCK_INVERSION_WEIGHT * float(n_inversions)
    return TRAIN_COUPLING_PENALTY_WEIGHT * coupling_violation


def count_train_order_inversions(
    data: "ProblemData",
    routes: Dict[int, List[int]],
    tra_by_job: Dict[int, int],
    real_train_ids: List[int],
) -> int:
    """统计 crane 路径与列车服务顺序的倒挂对数。

    倒挂即「路径上靠后的 job 属于服务顺序更早的列车」，是正权环的成因。
    该计数单调反映死锁严重程度，可作为逃离死锁区的下降方向。
    """
    order_idx = {i: k for k, i in enumerate(real_train_ids)}
    total = 0
    for q in data.cranes:
        prev_ord = None
        for j in routes.get(q, ()):
            i = tra_by_job.get(j)
            if i is None:
                continue
            o = order_idx.get(i)
            if o is None:
                continue
            if prev_ord is not None and o < prev_ord:
                total += 1
            prev_ord = o
    return total


def detect_time_deadlock(
    data: "ProblemData",
    routes: Dict[int, List[int]],
    tra_by_job: Dict[int, int],
    gamma_pair: Dict[int, int],
    real_train_ids: List[int],
) -> Tuple[bool, int]:
    """检测时间约束图是否含环，并返回 (has_cycle, 倒挂对数)。

    图中节点为 J(job)=x[j]、A(i)=列车 i 到达、D(i)=列车 i 发车；边 u -> v 表示
    t[v] >= t[u] + w（w >= 0）。任何经过 A/D 节点的环都必然含 +10 的列车间隔边与
    +1 的到达边，故一定是正权环。用 Kahn 拓扑排序判环，O(V+E)。
    """
    adj: Dict[Tuple[str, int], List[Tuple[str, int]]] = {}
    indeg: Dict[Tuple[str, int], int] = {}
    real_set = set(real_train_ids)

    def node(kind: str, idx: int) -> Tuple[str, int]:
        key = (kind, idx)
        indeg.setdefault(key, 0)
        adj.setdefault(key, [])
        return key

    def add(u: Tuple[str, int], v: Tuple[str, int]) -> None:
        adj[u].append(v)
        indeg[v] += 1

    for j in data.jobs:
        node("J", j)
    for i in real_train_ids:
        node("A", i)
        node("D", i)

    for q in data.cranes:
        seq = list(routes.get(q, ()))
        for cur, nxt in zip(seq, seq[1:]):
            if cur != nxt:
                add(node("J", cur), node("J", nxt))
    for j_mapped, src in gamma_pair.items():
        if src != j_mapped:
            add(node("J", src), node("J", j_mapped))
    for j, i in tra_by_job.items():
        if i in real_set:
            add(node("A", i), node("J", j))
            add(node("J", j), node("D", i))
    for i_cur, i_nxt in zip(real_train_ids, real_train_ids[1:]):
        add(node("D", i_cur), node("A", i_nxt))

    queue = [u for u, deg in indeg.items() if deg == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    has_cycle = visited < len(indeg)
    return has_cycle, count_train_order_inversions(data, routes, tra_by_job, real_train_ids)


def get_crane_zones(num_cranes: int, total_width: int) -> Tuple[Dict[int, int], Dict[int, List[int]]]:
    zone_map: Dict[int, int] = {}
    crane_zones: Dict[int, List[int]] = {q: [] for q in range(num_cranes)}
    if num_cranes <= 0 or total_width <= 0:
        return zone_map, crane_zones
    base = total_width // num_cranes
    rem = total_width % num_cranes
    cur = 0
    for q in range(num_cranes):
        width = base + (1 if q < rem else 0)
        xs = list(range(cur, cur + width))
        crane_zones[q] = xs
        for x in xs:
            zone_map[x] = q
        cur += width
    return zone_map, crane_zones


@dataclass
class ProblemData:
    num_cranes: int = 3
    jobs: Tuple[int, ...] = tuple(range(76))
    start_job: int = 0
    end_job: int = 8
    yard_train_jobs: Tuple[int, ...] = (1, 2, 9, 10, 11,12,13,14,15,16,17,18,21,*range(26,76))
    yard_truck_jobs: Tuple[int, ...] = (3,19,20,)
    pickup_jobs: Tuple[int, ...] = (4,24,)
    pickup_mapped_jobs: Tuple[int, ...] = (6,25,)
    train_task_jobs: Tuple[int, ...] = (5,22,)
    train_task_mapped_jobs: Tuple[int, ...] = (7,23,)
    truck_ids: Tuple[int, ...] = tuple(range(7))
    train_ids: Tuple[int, ...] = tuple(range(8))
    processing_time: float = 2.0
    big_m: float = 100.0
    penalty_weight: float = 100.0
    truck_wait_weight: float = 20.0
    l1x_size: int = 30
    l1y_size: int = 5
    cargo_path: str = "yard_containers.CSV"
    pickup_time_path: str = "pickup_time1.csv"
    pickup_location_path: str = "pickup_location.CSV"
    train_capacity_path: str = "train_capacity(1).CSV"

    def __post_init__(self):
        self.yard_train_jobs = self._normalize_tuple(self.yard_train_jobs)
        self.yard_truck_jobs = self._normalize_tuple(self.yard_truck_jobs)
        self.pickup_jobs = self._normalize_tuple(self.pickup_jobs)
        self.pickup_mapped_jobs = self._normalize_tuple(self.pickup_mapped_jobs)
        self.train_task_jobs = self._normalize_tuple(self.train_task_jobs)
        self.train_task_mapped_jobs = self._normalize_tuple(self.train_task_mapped_jobs)
        self.truck_ids = self._normalize_tuple(self.truck_ids)
        self.train_ids = self._normalize_tuple(self.train_ids)

    @staticmethod
    def _normalize_tuple(value):
        if isinstance(value, range):
            return tuple(value)
        if isinstance(value, tuple):
            return value
        if isinstance(value, list):
            return tuple(value)
        return (int(value),)

    @property
    def cranes(self) -> List[int]:
        return list(range(self.num_cranes))

    @property
    def real_jobs(self) -> List[int]:
        return [j for j in self.jobs if j not in {self.start_job, self.end_job}]

    @property
    def real_train_ids(self) -> List[int]:
        return [i for i in self.train_ids if i not in {0, 3}]

    @property
    def mapped_jobs(self) -> List[int]:
        return list(self.pickup_mapped_jobs) + list(self.train_task_mapped_jobs)

    @property
    def mapped_source_by_job(self) -> Dict[int, int]:
        mapping: Dict[int, int] = {}
        for src, dst in zip(self.pickup_jobs, self.pickup_mapped_jobs):
            mapping[dst] = src
        for src, dst in zip(self.train_task_jobs, self.train_task_mapped_jobs):
            mapping[dst] = src
        return mapping

    @property
    def truck_finish_jobs(self) -> List[int]:
        return list(self.yard_truck_jobs) + list(self.train_task_jobs) + list(self.train_task_mapped_jobs)

    @property
    def truck_all_jobs(self) -> List[int]:
        return list(self.yard_truck_jobs) + list(self.pickup_jobs) + list(self.train_task_jobs) + list(self.train_task_mapped_jobs)


@dataclass
class DecisionVariables:
    x: Dict[int, float]
    f: Dict[int, float]
    h: Dict[Tuple[int, int, int], int]
    z1: Dict[Tuple[int, int], float]
    z2: Dict[Tuple[int, int], float]
    z3: Dict[int, float]
    z4: Dict[int, float]
    z: Dict[Tuple[int, int], int]
    s: Dict[int, int]
    p: Dict[Tuple[int, int], int]
    o: Dict[int, float]
    gamma: Dict[Tuple[int, int], int]
    tra: Dict[Tuple[int, int], int]
    k: Dict[Tuple[int, int], int]
    a: Dict[int, float]
    d: Dict[int, float]
    tc: Dict[int, float]
    pt: Dict[int, float]
    pl_x: Dict[int, float]
    pai_x: Dict[int, float]
    pai_y: Dict[int, float]
    rou_x: Dict[int, float]
    rou_y: Dict[int, float]
    train_task_by_train: Dict[int, int]
    pickup_task_by_truck: Dict[int, int]
    cargo_loc: Dict[int, Tuple[float, float]]
    # 时间约束图是否含正权环（crane 路径与列车服务顺序死锁）
    deadlock: bool = False
    # 列车顺序倒挂对数
    n_train_order_inversions: int = 0
    # relax 模式下被松弛的列车耦合约束违反量
    coupling_violation: float = 0.0


@dataclass
class FastState:
    """ALNS 内循环使用的紧凑状态。
    删除稠密字典 h/z1/z2/gamma/z，改用 route_pred/succ 与稀疏映射，
    评估复杂度从 O(m·n^3) 降到 O(n)。仅在最终返回结果时通过
    原版 build_decision_variables 重新展开为完整 DecisionVariables，
    以保证下游打印/导出与原实现严格一致。"""
    x: Dict[int, float]
    f: Dict[int, float]
    a: Dict[int, float]
    d: Dict[int, float]
    o: Dict[int, float]
    s: Dict[int, int]
    gamma_pair: Dict[int, int]              # mapped_j -> src_j (仅存激活对)
    tra_by_job: Dict[int, int]              # j -> train_id (未分配则不在键中)
    p_by_job: Dict[int, int]                # j -> truck_id
    route_pred: Dict[int, Tuple[int, int]]  # j -> (crane_q, prev_j)
    route_succ: Dict[int, Tuple[int, int]]  # j -> (crane_q, next_j)
    job_to_crane: Dict[int, int]            # real_job -> crane_q
    pai_x: Dict[int, float]
    pai_y: Dict[int, float]
    rou_x: Dict[int, float]
    rou_y: Dict[int, float]
    z3: Dict[int, float]
    z4: Dict[int, float]
    tc: Dict[int, float]
    pt: Dict[int, float]
    pl_x: Dict[int, float]
    # 时间约束图是否含正权环（crane 路径与列车服务顺序死锁）
    deadlock: bool = False
    # 列车顺序倒挂对数，死锁严重程度的单调度量
    n_train_order_inversions: int = 0
    # relax 模式下被松弛的列车耦合约束违反量
    coupling_violation: float = 0.0


def load_inputs(data: ProblemData) -> Dict[str, pd.DataFrame]:
    module_dir = os.path.dirname(os.path.abspath(__file__))

    def resolve(path: str) -> str:
        # 保留调用者显式给出的绝对路径或当前目录文件；默认 CSV 则相对本程序定位，
        # 因而可从任意终端工作目录启动。
        if os.path.isabs(path) or os.path.exists(path):
            return path
        return os.path.join(module_dir, path)

    return {
        "cargo": pd.read_csv(resolve(data.cargo_path)),
        "pickup_time": pd.read_csv(resolve(data.pickup_time_path)),
        "pickup_location": pd.read_csv(resolve(data.pickup_location_path)),
        "train_capacity": pd.read_csv(resolve(data.train_capacity_path)),
    }


def build_static_inputs(data: ProblemData, frames: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
    cargo_loc: Dict[int, Tuple[float, float]] = {}
    cargo_df = frames["cargo"]
    for _, row in cargo_df.iterrows():
        try:
            j = int(row["j"])
            x = float(int(row["h1"]) + 1)
            y = float(int(row["h2"]) + 1)
        except Exception:
            continue
        if j in data.jobs:
            cargo_loc[j] = (x, y)

    train_task_by_train: Dict[int, int] = {}
    train_capacity_by_train: Dict[int, float] = {}
    train_df = frames["train_capacity"]
    for _, row in train_df.iterrows():
        try:
            i = int(row["i"])
        except Exception:
            continue
        try:
            train_capacity_by_train[i] = float(row["capacity"])
        except Exception:
            pass
        task_raw = row.get("task", None)
        if task_raw is None or str(task_raw).strip() == "" or pd.isna(task_raw):
            continue
        try:
            task = int(float(task_raw))
        except Exception:
            continue
        if i in data.real_train_ids and task in data.jobs:
            train_task_by_train[i] = task

    pickup_loc_x_by_truck: Dict[int, float] = {}
    pickup_loc_df = frames["pickup_location"]
    for _, row in pickup_loc_df.iterrows():
        try:
            n = int(row["n"])
            x = float(int(row["l1x"]) + 1)
        except Exception:
            continue
        if n in data.truck_ids:
            pickup_loc_x_by_truck[n] = x

    pickup_time_by_truck: Dict[int, float] = {}
    pickup_task_by_truck: Dict[int, int] = {}
    pickup_time_df = frames["pickup_time"]
    for _, row in pickup_time_df.iterrows():
        try:
            n = int(row["n"])
            t = float(row["t"])
        except Exception:
            continue
        if n in data.truck_ids:
            pickup_time_by_truck[n] = t
            task_raw = row.get("task", None)
            if task_raw is not None and str(task_raw).strip() != "" and not pd.isna(task_raw):
                try:
                    task = int(float(task_raw))
                except Exception:
                    continue
                if task in data.jobs:
                    pickup_task_by_truck[n] = task

    return {
        "cargo_loc": cargo_loc,
        "train_task_by_train": train_task_by_train,
        "train_capacity_by_train": train_capacity_by_train,
        "pickup_loc_x_by_truck": pickup_loc_x_by_truck,
        "pickup_time_by_truck": pickup_time_by_truck,
        "pickup_task_by_truck": pickup_task_by_truck,
    }


def initial_routes(data: ProblemData) -> Dict[int, List[int]]:
    routes = {q: [] for q in data.cranes}
    for idx, j in enumerate(data.real_jobs):
        q = idx % data.num_cranes
        routes[q].append(j)
    return routes


def manhattan(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _allowed_x_values_for_job(data: ProblemData, routes: Dict[int, List[int]], job: int) -> List[float]:
    """Return internal 1-based x values covered by the crane currently serving job."""
    _, crane_zones = get_crane_zones(data.num_cranes, data.l1x_size)
    for q, seq in routes.items():
        if job in seq:
            values = [float(x0 + 1) for x0 in crane_zones.get(q, [])]
            return values if values else [float(x) for x in range(1, data.l1x_size + 1)]
    return [float(x) for x in range(1, data.l1x_size + 1)]


def _dynamic_pickup_x(
    data: ProblemData,
    routes: Dict[int, List[int]],
    job: int,
    truck_x_hints: Dict[int, float],
    default_x: float,
) -> float:
    """Choose a feasible x for a truck-carried pickup job inside its assigned crane zone."""
    allowed = _allowed_x_values_for_job(data, routes, job)
    target = float(truck_x_hints.get(job, default_x))
    return min(allowed, key=lambda x: abs(x - target))


def _assign_train_top_slots(
    data: ProblemData,
    routes: Dict[int, List[int]],
    tra_by_job: Dict[int, int],
    rou_x: Dict[int, float],
    rou_y: Dict[int, float],
) -> None:
    """Assign unique top-slot x positions for train-loading tasks within crane zones."""
    train_loading_jobs = set(data.yard_train_jobs) | set(data.pickup_jobs) | set(data.pickup_mapped_jobs)
    occupied: Dict[int, Set[int]] = {}
    route_order: List[int] = []
    for q in data.cranes:
        route_order.extend(routes[q])

    for j in route_order:
        if j not in train_loading_jobs or j not in tra_by_job:
            continue
        if abs(rou_y.get(j, 0.0) - float(data.l1y_size)) > 1e-6:
            continue
        i_train = tra_by_job[j]
        used = occupied.setdefault(i_train, set())
        candidates = _allowed_x_values_for_job(data, routes, j)
        if not candidates:
            continue
        current_x = rou_x.get(j, candidates[0])
        ranked = sorted(candidates, key=lambda x: (int(round(x)) in used, abs(x - current_x)))
        chosen = ranked[0]
        rou_x[j] = chosen
        used.add(int(round(chosen)))


def _normalize_train_order(data: ProblemData, train_order: Optional[List[int]] = None) -> List[int]:
    real_set = set(data.real_train_ids)
    ordered: List[int] = []
    if train_order is not None:
        for i in train_order:
            if i in real_set and i not in ordered:
                ordered.append(i)
    for i in sorted(real_set):
        if i not in ordered:
            ordered.append(i)
    return ordered


def _estimate_train_arrivals(data: ProblemData, train_order: Optional[List[int]] = None) -> Dict[int, float]:
    arrivals = {i: 1.0 for i in data.train_ids}
    ordered_real = _normalize_train_order(data, train_order)
    prev_d = 1.0
    for idx, i in enumerate(ordered_real):
        if idx == 0:
            arrivals[i] = prev_d
        else:
            arrivals[i] = prev_d + 10.0
        prev_d = arrivals[i] + 1.0
    arrivals[0] = 1.0
    arrivals[3] = prev_d
    return arrivals


def _task_release_lb(
    j: int,
    data: ProblemData,
    cargo_loc: Dict[int, Tuple[float, float]],
    pickup_time_by_truck: Dict[int, float],
    pickup_task_by_truck: Dict[int, int],
    train_task_by_train: Dict[int, int],
    train_arrivals: Dict[int, float],
) -> float:
    release = 0.0
    truck_by_task = {task: n for n, task in pickup_task_by_truck.items()}
    if j in truck_by_task:
        release = max(release, pickup_time_by_truck.get(truck_by_task[j], 0.0) + 1.0)
    train_by_task = {task: i for i, task in train_task_by_train.items()}
    if j in train_by_task:
        i = train_by_task[j]
        release = max(release, train_arrivals.get(i, 1.0) + 1.0)
    if j in data.yard_train_jobs or j in data.pickup_jobs:
        first_train = min(data.real_train_ids, key=lambda i: train_arrivals.get(i, 1.0)) if len(data.real_train_ids) > 0 else 0
        release = max(release, train_arrivals.get(first_train, 1.0) + 1.0)
    return release


def polish_routes_for_early_start(
    routes: Dict[int, List[int]],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    train_order: Optional[List[int]] = None,
) -> Dict[int, List[int]]:
    nxt = {k: list(v) for k, v in routes.items()}
    cargo_loc = static_inputs["cargo_loc"]
    pickup_time_by_truck = static_inputs["pickup_time_by_truck"]
    pickup_task_by_truck = static_inputs["pickup_task_by_truck"]
    train_task_by_train = static_inputs["train_task_by_train"]
    train_arrivals = _estimate_train_arrivals(data, train_order=train_order)
    for q in data.cranes:
        if len(nxt[q]) <= 1:
            continue
        best_idx = 0
        best_score = float("inf")
        for idx, j in enumerate(nxt[q]):
            score = _task_release_lb(
                j=j,
                data=data,
                cargo_loc=cargo_loc,
                pickup_time_by_truck=pickup_time_by_truck,
                pickup_task_by_truck=pickup_task_by_truck,
                train_task_by_train=train_task_by_train,
                train_arrivals=train_arrivals,
            )
            if score < best_score:
                best_score = score
                best_idx = idx
        if best_idx != 0:
            head_job = nxt[q].pop(best_idx)
            nxt[q].insert(0, head_job)
    return nxt


def enforce_route_dependencies(
    routes: Dict[int, List[int]],
    data: ProblemData,
) -> Dict[int, List[int]]:
    nxt = {k: list(v) for k, v in routes.items()}
    for q in data.cranes:
        route = nxt[q]
        changed = True
        max_pass = max(1, len(route) * 2)
        pass_count = 0
        while changed and pass_count < max_pass:
            changed = False
            pass_count += 1
            pos = {j: idx for idx, j in enumerate(route)}
            for j_mapped, j_src in data.mapped_source_by_job.items():
                if j_src in pos and j_mapped in pos and pos[j_mapped] < pos[j_src]:
                    mapped_idx = pos[j_mapped]
                    src_idx = pos[j_src]
                    job = route.pop(mapped_idx)
                    if mapped_idx < src_idx:
                        src_idx -= 1
                    route.insert(src_idx + 1, job)
                    changed = True
                    break
    return nxt


def reorder_routes_by_train_order(
    routes: Dict[int, List[int]],
    data: ProblemData,
    tra_by_job: Dict[int, int],
    real_train_ids: List[int],
) -> Dict[int, List[int]]:
    """确定性去死锁算子：每条 crane 路径内部按所属列车的服务顺序稳定重排，
    消除「路径靠后 job 属于服务更早列车」的倒挂 -> 断开时间约束图的正权环。

    无列车的 job（卡车/堆场等）以前一个有列车 job 的序号为键，保持相对位置不变；
    同键位置用原下标做稳定排序，故不打乱无关 job 的次序。重排后需再调
    enforce_route_dependencies 修复 mapped 依赖。
    """
    order_idx = {i: k for k, i in enumerate(real_train_ids)}
    new_routes: Dict[int, List[int]] = {}
    for q in data.cranes:
        seq = routes.get(q, [])
        keys: List[int] = []
        last = -1
        for j in seq:
            i = tra_by_job.get(j)
            o = order_idx.get(i) if i is not None else None
            if o is not None:
                last = o
            keys.append(last)
        new_routes[q] = [
            j for _k, _pos, j in sorted(
                (k, pos, j) for pos, (k, j) in enumerate(zip(keys, seq))
            )
        ]
    return new_routes


def _propagate_times_fast(
    data: ProblemData,
    routes: Dict[int, List[int]],
    pai_x: Dict[int, float],
    pai_y: Dict[int, float],
    rou_x: Dict[int, float],
    rou_y: Dict[int, float],
    z3: Dict[int, float],
    z4: Dict[int, float],
    tra_by_job: Dict[int, int],
    p_by_job: Dict[int, int],
    gamma_pair: Dict[int, int],
    route_succ: Dict[int, Tuple[int, int]],
    pickup_time_by_truck: Dict[int, float],
    train_task_by_train: Dict[int, int],
    train_order: Optional[List[int]] = None,
    relax_coupling: bool = False,
) -> Tuple[Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], Dict[int, float], float]:
    """迭代松弛计算 x/f/a/d/o，返回 (x, f, a, d, o, coupling_violation)。

    约束图并非无环。存在环路
        f[j] -> d[i]（列车 i 发车）-> a[i+1] = d[i] + 10 -> 同车 job 的 x -> f[j'] -> d[i+1]
    因此单趟拓扑扫描不足以到达不动点，(2)~(4) 必须反复扫描。

    relax_coupling=True 时松弛列车耦合边 D[i] -> A[i+1]：a[i] 固定为 (1) 阶段的
    粗估值 1 + 10*idx，不再随 d[i-1] 上抬。去掉这条边后图变无环，一定收敛，
    故 obj 有限且与 PROPAGATE_MAX_SWEEPS 无关；被违反的耦合量
        coupling_violation = sum_i max(0, d[i-1] + 10 - a[i])
    作为连续量返回，由 penalty 显式记账。仅在检出死锁时启用，因此无倒挂解的
    取值逐位不变。

    修复 A：inactive mapped（gamma=0）视为透明节点——不占 crane 时间、不产生位置
    切换 travel，x=f 直接对齐其前驱的 f（消除 route 里 inactive mapped 造成的
    时间轴虚占）。
    """
    x = {j: 0.0 for j in data.jobs}
    f = {j: 0.0 for j in data.jobs}
    real_train_ids = _normalize_train_order(data, train_order)
    mapped_jobs_set = set(data.mapped_jobs)

    def _is_inactive_mapped(j: int) -> bool:
        return j in mapped_jobs_set and j not in gamma_pair

    # (1) 列车 a/d 粗初值：按 real_train_ids 顺序 + 10 单位间隔
    a = {i: 1.0 for i in data.train_ids}
    d = {i: 1.0 for i in data.train_ids}
    prev = 1.0
    for idx, i in enumerate(real_train_ids):
        a[i] = max(1.0, prev if idx == 0 else prev + 10.0)
        d[i] = a[i]
        prev = a[i]

    # 本轮扫描是否抬升过任何时间值，用于驱动外层定点迭代
    _chg = [False]
    
    def _raise_x(j: int, lb: float) -> None:
        if lb > x[j] + 1e-9:
            x[j] = lb
            f[j] = x[j] + z3.get(j, 0.0) + z4.get(j, 0.0)
            _chg[0] = True
    
    def _push_forward(start_job: int) -> None:
        anchor = start_job  # 最近 active 节点作为 travel 起点
        cur = start_job
        while cur in route_succ:
            _, nxt = route_succ[cur]
            if nxt == data.end_job:
                break
            if _is_inactive_mapped(nxt):
                # 透明节点：随锜点 f 拉齐，anchor 不动
                base = f[anchor] if anchor != data.start_job else 0.0
                if x[nxt] < base - 1e-9 or f[nxt] < base - 1e-9:
                    x[nxt] = base
                    f[nxt] = base
                    _chg[0] = True
                cur = nxt
                continue
            travel = manhattan((rou_x[anchor], rou_y[anchor]), (pai_x[nxt], pai_y[nxt]))
            lb = f[anchor] + travel
            n_ = p_by_job.get(nxt)
            if n_ is not None:
                lb = max(lb, pickup_time_by_truck.get(n_, 0.0) + 1.0)
            i_ = tra_by_job.get(nxt)
            if i_ is not None:
                lb = max(lb, a[i_] + 1.0)
            # 原实现在此处遇到无需抬升的节点即 return，使整条后继链停止传播；
            # 下游节点可能另有列车到达约束需要抬升，故必须走完整条链。
            _raise_x(nxt, lb)
            anchor = nxt
            cur = nxt
    
    # (2)~(4) 反复扫描至不动点，上限与 full 口径共用同一常量。
    for _sweep in range(PROPAGATE_MAX_SWEEPS):
        _chg[0] = False
    
        # (2) 按每条 crane 路径自然顺序做前向松弛
        for q in data.cranes:
            seq = [data.start_job] + routes[q] + [data.end_job]
            # 维护本 crane 最近的 active anchor（用于 travel 计算，跳过 inactive mapped）
            anchor = data.start_job
            for cur, nxt in zip(seq, seq[1:]):
                if nxt == data.end_job:
                    continue
                if _is_inactive_mapped(nxt):
                    # 透明节点：x=f=当前锜点 f，不占用 crane 时间、不切换 crane 位置
                    base = f[anchor] if anchor != data.start_job else 0.0
                    if x[nxt] < base - 1e-9:
                        x[nxt] = base
                        f[nxt] = base
                        _chg[0] = True
                    # anchor 不更新（inactive mapped 不改变 crane 实际位置）
                    continue
                if anchor == data.start_job:
                    travel = 0.0
                else:
                    travel = manhattan((rou_x[anchor], rou_y[anchor]), (pai_x[nxt], pai_y[nxt]))
                lb = f[anchor] + travel
                n_ = p_by_job.get(nxt)
                if n_ is not None:
                    lb = max(lb, pickup_time_by_truck.get(n_, 0.0) + 1.0)
                i_ = tra_by_job.get(nxt)
                if i_ is not None:
                    lb = max(lb, a[i_] + 1.0)
                _raise_x(nxt, lb)
                anchor = nxt
    
        # (3) mapped 依赖 (src -> mapped) push，然后沿 crane 后继链续推
        for j_mapped, src in gamma_pair.items():
            if x[j_mapped] < f[src] - 1e-9:
                x[j_mapped] = f[src]
                f[j_mapped] = x[j_mapped] + z3.get(j_mapped, 0.0) + z4.get(j_mapped, 0.0)
                _chg[0] = True
                _push_forward(j_mapped)
    
        # (3.5) cons63 (条件时序): 若 j2 分配到 loaded train i 且 j2 的目标箱位
        # 恰好是 j1 (=loaded task) 腾出的箱位 (rou[j2] == pai[j1])，则 x[j2] >= f[j1]。
        # 目标箱位不同的 j2 与 j1 互不阻塞。
        for i_train, j1_loaded in train_task_by_train.items():
            if j1_loaded not in data.jobs:
                continue
            f_j1 = f[j1_loaded]
            anchor_x = pai_x.get(j1_loaded)
            anchor_y = pai_y.get(j1_loaded)
            if anchor_x is None or anchor_y is None:
                continue
            for j2, ji in tra_by_job.items():
                if ji != i_train or j2 == j1_loaded:
                    continue
                if j2 not in data.yard_train_jobs and j2 not in data.pickup_jobs and j2 not in data.pickup_mapped_jobs:
                    continue
                # 仅当箱位重合时激活时序约束
                if abs(rou_x.get(j2, 0.0) - anchor_x) > 1e-6:
                    continue
                if abs(rou_y.get(j2, 0.0) - anchor_y) > 1e-6:
                    continue
                if x[j2] < f_j1 - 1e-9:
                    x[j2] = f_j1
                    f[j2] = x[j2] + z3.get(j2, 0.0) + z4.get(j2, 0.0)
                    _chg[0] = True
                    _push_forward(j2)
    
        # (4) 反向抬升 d[i] → 触发下游列车 a[i']，再前推受影响 job
        for idx, i in enumerate(real_train_ids):
            new_d = a[i]
            for j, ji in tra_by_job.items():
                if ji != i:
                    continue
                if j in data.yard_train_jobs or j in data.pickup_jobs or j in data.pickup_mapped_jobs:
                    new_d = max(new_d, f[j] + 1.0)
                elif i in train_task_by_train and j == train_task_by_train[i]:
                    new_d = max(new_d, x[j] + 1.0)
            # 与 full 口径一致：d[i] 单调不减（原实现的无条件赋值会在迭代中回退）
            if d[i] < new_d - 1e-9:
                d[i] = new_d
                _chg[0] = True
            if idx + 1 < len(real_train_ids):
                nxt_i = real_train_ids[idx + 1]
                new_a = d[i] + 10.0
                # relax_coupling：不抬 a[nxt_i]（即断开 D[i] -> A[i+1] 这条成环边），
                # 使图无环、一定收敛；违反量在循环结束后统一累加。
                if not relax_coupling and a[nxt_i] < new_a - 1e-9:
                    a[nxt_i] = new_a
                    _chg[0] = True
                    for j, ji in tra_by_job.items():
                        if ji == nxt_i:
                            _raise_x(j, new_a + 1.0)
                            _push_forward(j)
    
        if not _chg[0]:
            break
    
    coupling_violation = 0.0
    if relax_coupling:
        for idx, i in enumerate(real_train_ids):
            if idx == 0:
                continue
            gap = d[real_train_ids[idx - 1]] + 10.0 - a[i]
            if gap > 0.0:
                coupling_violation += gap
    
    if real_train_ids:
        a[3] = d[real_train_ids[-1]]
        d[3] = a[3]

    # (5) 卡车完成时间 o[n]
    o = {n: pickup_time_by_truck.get(n, 0.0) for n in data.truck_ids}
    for j, n in p_by_job.items():
        if j in data.truck_finish_jobs:
            o[n] = max(o[n], f[j] + 1.0)
        if j in data.pickup_jobs:
            o[n] = max(o[n], x[j] + 1.0)

    x[data.start_job] = 0.0
    f[data.start_job] = 0.0
    mx = max(f.values()) if f else 0.0
    x[data.end_job] = mx
    f[data.end_job] = mx
    return x, f, a, d, o, coupling_violation


def build_fast_state(
    data: ProblemData,
    routes: Dict[int, List[int]],
    static_inputs: Dict[str, Dict],
    activation_hints: Optional[Set[int]] = None,
    truck_x_hints: Optional[Dict[int, float]] = None,
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> FastState:
    """ALNS 内循环用的快速评估状态构造。
    保持与原 build_decision_variables 的分配语义（train/truck 贪心策略、
    s/gamma 派生规则、位置与 z3/z4 赋值顺序）严格一致，仅使用稀疏字典避免
    O(n^2) 分配开销。

    activation_hints：强制走 yard 中转的 src job 集合。这些 job 将被从
    train/truck 分配中排除，令 s[src]=1，从而激活对应 mapped。
    """
    if activation_hints is None:
        activation_hints = set()
    if truck_x_hints is None:
        truck_x_hints = {}
    if train_assignment_hints is None:
        train_assignment_hints = {}
    cargo_loc = static_inputs["cargo_loc"]
    train_task_by_train = static_inputs["train_task_by_train"]
    train_capacity_by_train = static_inputs["train_capacity_by_train"]
    pickup_time_by_truck = static_inputs["pickup_time_by_truck"]
    pickup_task_by_truck = static_inputs["pickup_task_by_truck"]

    pai_x = {j: float(cargo_loc.get(j, (1.0, 1.0))[0]) for j in data.jobs}
    pai_y = {j: float(cargo_loc.get(j, (1.0, 1.0))[1]) for j in data.jobs}
    rou_x = dict(pai_x)
    rou_y = dict(pai_y)

    # 列车任务预分配（loaded train）
    tra_by_job: Dict[int, int] = {}
    train_used_cap = {i: 0.0 for i in data.train_ids}
    for i, task in train_task_by_train.items():
        if task in data.jobs and i in data.train_ids:
            tra_by_job[task] = i
            train_used_cap[i] += 1.0

    real_train_ids = _normalize_train_order(data, train_order)
    if len(real_train_ids) > 0:
        train_arrivals = _estimate_train_arrivals(data, train_order=train_order)
        train_ready = {i: train_arrivals.get(i, 1.0) for i in real_train_ids}
        truck_by_pickup_job = {j: n for n, j in pickup_task_by_truck.items()}

        def _ready_time(job_id: int) -> float:
            ready = 0.0
            if job_id in truck_by_pickup_job:
                n_ = truck_by_pickup_job[job_id]
                ready = max(ready, pickup_time_by_truck.get(n_, 0.0) + 1.0)
            return ready

        train_assignable_jobs = set(data.yard_train_jobs) | set(data.pickup_jobs)
        for j in sorted(train_assignment_hints):
            i_hint = train_assignment_hints[j]
            if j not in train_assignable_jobs or j not in data.jobs or j in activation_hints:
                continue
            if i_hint not in real_train_ids or j in tra_by_job:
                continue
            if train_used_cap[i_hint] >= train_capacity_by_train.get(i_hint, len(data.jobs)):
                continue
            ready_j = _ready_time(j)
            tra_by_job[j] = i_hint
            train_used_cap[i_hint] += 1.0
            train_ready[i_hint] = max(train_ready[i_hint], ready_j) + 1.0

        unassigned_train_jobs = [
            j for j in sorted(list(data.yard_train_jobs) + list(data.pickup_jobs))
            if j in data.jobs and j not in tra_by_job and j not in activation_hints
        ]

        for j in unassigned_train_jobs:
            ready_j = _ready_time(j)
            feasible_trains = [
                i for i in real_train_ids
                if train_used_cap[i] < train_capacity_by_train.get(i, len(data.jobs))
            ]
            if len(feasible_trains) == 0:
                continue

            def _train_choice_key(i: int, _ready=ready_j):
                new_ready = max(train_ready[i], _ready)
                align_cost = abs(train_arrivals.get(i, 1.0) - _ready)
                return (new_ready, align_cost, -i)

            best_i = min(feasible_trains, key=_train_choice_key)
            tra_by_job[j] = best_i
            train_used_cap[best_i] += 1.0
            train_ready[best_i] = max(train_ready[best_i], ready_j) + 1.0

    # 卡车固定分配 + 顺序补齐（严格保持原 sorted 顺序）
    truck_all_jobs = [j for j in data.truck_all_jobs if j in data.jobs]
    p_by_job: Dict[int, int] = {}
    assigned_jobs: set = set()
    for n in data.truck_ids:
        fixed_j = pickup_task_by_truck.get(n)
        if fixed_j is not None and fixed_j in truck_all_jobs and fixed_j not in assigned_jobs and fixed_j not in activation_hints:
            p_by_job[fixed_j] = n
            assigned_jobs.add(fixed_j)

    assigned_trucks = set(p_by_job.values())
    unassigned_trucks = sorted([n for n in data.truck_ids if n not in assigned_trucks])
    unassigned_jobs = sorted([
        j for j in truck_all_jobs
        if j not in assigned_jobs and j not in activation_hints
    ])
    for j, n in zip(unassigned_jobs, unassigned_trucks):
        p_by_job[j] = n
        assigned_jobs.add(j)

    # s / gamma 派生（初次）
    s = {j: 0 for j in data.jobs}
    for j in data.pickup_jobs:
        if j in data.jobs:
            s[j] = 1 if j not in tra_by_job else 0
    for j in data.train_task_jobs:
        if j in data.jobs:
            s[j] = 1 if j not in p_by_job else 0
    gamma_pair: Dict[int, int] = {}
    for j_mapped, j_src in data.mapped_source_by_job.items():
        if j_src in data.jobs and j_mapped in data.jobs and s.get(j_src, 0) == 1:
            gamma_pair[j_mapped] = j_src

    # 不活跃 mapped 释放卡车
    inactive_mapped_jobs = [
        j for j in data.mapped_jobs
        if j in data.jobs and j not in gamma_pair
    ]
    for j in inactive_mapped_jobs:
        if j in p_by_job:
            del p_by_job[j]

    # 剩余卡车重新填充 active_truck_jobs（与原实现同构，同时排除 hints）
    active_truck_jobs = [
        j for j in truck_all_jobs
        if j not in inactive_mapped_jobs and j not in activation_hints
    ]
    truck_assigned_job: Dict[int, int] = {}
    used_jobs: set = set()
    for n in data.truck_ids:
        for j in active_truck_jobs:
            if p_by_job.get(j) == n and j not in used_jobs:
                truck_assigned_job[n] = j
                used_jobs.add(j)
                break
    for n in data.truck_ids:
        if n in truck_assigned_job:
            continue
        for j in active_truck_jobs:
            if j not in used_jobs:
                p_by_job[j] = n
                truck_assigned_job[n] = j
                used_jobs.add(j)
                break

    # 重新同步 s / gamma_pair
    for j in data.pickup_jobs:
        if j in data.jobs:
            s[j] = 1 if j not in tra_by_job else 0
    for j in data.train_task_jobs:
        if j in data.jobs:
            s[j] = 1 if j not in p_by_job else 0
    gamma_pair = {}
    for j_mapped, j_src in data.mapped_source_by_job.items():
        if j_src in data.jobs and j_mapped in data.jobs and s.get(j_src, 0) == 1:
            gamma_pair[j_mapped] = j_src

    # 最终 mapped 一致性：非激活的 mapped 清除资源占用
    for j in data.mapped_jobs:
        if j in data.jobs and j not in gamma_pair:
            if j in p_by_job:
                del p_by_job[j]
            if j in tra_by_job:
                del tra_by_job[j]

    tc = {i: float(train_capacity_by_train.get(i, len(data.jobs))) for i in data.train_ids}
    pt = {n: float(pickup_time_by_truck.get(n, 0.0)) for n in data.truck_ids}

    # 卡车拾取点位置（用于 pai/rou_x 对齐）
    pl_x = {n: 1.0 for n in data.truck_ids}
    truck_to_finish_job: Dict[int, int] = {}
    for j in data.truck_finish_jobs:
        if j in data.jobs and j in p_by_job:
            n = p_by_job[j]
            if n not in truck_to_finish_job:
                truck_to_finish_job[n] = j
                pl_x[n] = pai_x[j]

    # 对 pickup_jobs（集卡携带箱）开放 x 决策：箱子跟着集卡到达，可在负责该任务的
    # 场桥 zone 内选择初始 x。yard_truck_jobs 仍保持原始堆场箱位，不进入这里。
    dynamic_pickup_x: Dict[int, float] = {}
    for j in data.pickup_jobs:
        if j in data.jobs and j in p_by_job:
            n = p_by_job[j]
            chosen_x = _dynamic_pickup_x(data, routes, j, truck_x_hints, pl_x.get(n, pai_x[j]))
            dynamic_pickup_x[j] = chosen_x
            pl_x[n] = chosen_x

    # 位置最终修正（与原 build_decision_variables 语义严格一致）
    for j in data.yard_train_jobs:
        if j in data.jobs:
            rou_y[j] = float(data.l1y_size)
    for j in data.yard_truck_jobs:
        if j in data.jobs:
            rou_y[j] = 1.0
            n = p_by_job.get(j)
            if n is not None:
                rou_x[j] = pl_x[n]
    for j in data.train_task_jobs:
        if j in data.jobs:
            n = p_by_job.get(j)
            if n is not None:
                rou_x[j] = pl_x[n]
                rou_y[j] = 1.0
            else:
                rou_y[j] = 2.0
    for j in data.pickup_jobs:
        if j in data.jobs:
            n = p_by_job.get(j)
            if n is not None:
                pai_x[j] = dynamic_pickup_x.get(j, pl_x[n])
                pai_y[j] = 1.0
                rou_x[j] = dynamic_pickup_x.get(j, pl_x[n])
            if j in tra_by_job:
                rou_y[j] = float(data.l1y_size)
            else:
                rou_y[j] = 2.0
    for j in data.train_task_mapped_jobs:
        if j in data.jobs:
            src = data.mapped_source_by_job.get(j)
            if src is not None and src in data.jobs:
                rou_x[j] = rou_x[src]
                rou_y[j] = 1.0 if gamma_pair.get(j) == src else rou_y[src]
                pai_x[j] = rou_x[src]
                pai_y[j] = rou_y[src]
    for j in data.pickup_mapped_jobs:
        if j in data.jobs:
            src = data.mapped_source_by_job.get(j)
            if src is not None and src in data.jobs:
                rou_x[j] = rou_x[src]
                rou_y[j] = float(data.l1y_size) if gamma_pair.get(j) == src else rou_y[src]
                pai_x[j] = rou_x[src]
                pai_y[j] = rou_y[src]

    _assign_train_top_slots(data, routes, tra_by_job, rou_x, rou_y)

    # z3/z4（自 O(n) 计算）
    z3 = {j: abs(pai_x[j] - rou_x[j]) for j in data.jobs}
    z4 = {j: abs(pai_y[j] - rou_y[j]) for j in data.jobs}
    for j in data.mapped_jobs:
        if j in data.jobs and j not in gamma_pair:
            z3[j] = 0.0
            z4[j] = 0.0

    # 路径前驱/后继（稀疏，替代 h）
    route_pred: Dict[int, Tuple[int, int]] = {}
    route_succ: Dict[int, Tuple[int, int]] = {}
    job_to_crane: Dict[int, int] = {}
    for q in data.cranes:
        seq = [data.start_job] + routes[q] + [data.end_job]
        for cur, nxt in zip(seq, seq[1:]):
            route_succ[cur] = (q, nxt)
            route_pred[nxt] = (q, cur)
        for j in routes[q]:
            job_to_crane[j] = q

    # 先结构性判环（O(V+E)）。含环时 max-plus 无不动点，不能直接传播：
    # 否则 x/f 会随扫描轮数线性发散，obj 退化成 PROPAGATE_MAX_SWEEPS 的函数。
    # 两种 DEADLOCK_MODE 都先松弛耦合边再传播，以保证 x/f/a/d/o 在下游
    # 打印与导出时仍是有限、有意义的值；MODE 只影响 obj/penalty 的计分方式。
    deadlock, n_inv = detect_time_deadlock(
        data, routes, tra_by_job, gamma_pair, _normalize_train_order(data, train_order)
    )

    x, f, a, d, o, coupling_violation = _propagate_times_fast(
        data, routes, pai_x, pai_y, rou_x, rou_y, z3, z4,
        tra_by_job, p_by_job, gamma_pair, route_succ,
        pickup_time_by_truck, train_task_by_train,
        train_order=train_order,
        relax_coupling=deadlock,
    )

    return FastState(
        x=x, f=f, a=a, d=d, o=o, s=s,
        gamma_pair=gamma_pair, tra_by_job=tra_by_job, p_by_job=p_by_job,
        route_pred=route_pred, route_succ=route_succ, job_to_crane=job_to_crane,
        pai_x=pai_x, pai_y=pai_y, rou_x=rou_x, rou_y=rou_y,
        z3=z3, z4=z4, tc=tc, pt=pt, pl_x=pl_x,
        deadlock=deadlock, n_train_order_inversions=n_inv,
        coupling_violation=coupling_violation,
    )


def objective_value_fast(data: ProblemData, st: FastState) -> float:
    """基于 FastState 的目标函数，与原 objective_value 数值等价。"""
    total_processing = sum(st.f[j] - st.x[j] for j in data.real_jobs)
    total_train = st.d.get(3, 0.0)
    total_pickup = sum(st.o[n] - st.pt[n] for n in data.truck_ids)
    total_store = 0.0
    for j_mapped, src in st.gamma_pair.items():
        if j_mapped in data.pickup_mapped_jobs or j_mapped in data.train_task_mapped_jobs:
            total_store += (st.x[j_mapped] - st.f[src])
    for j in data.yard_train_jobs:
        if j in data.jobs:
            total_store += st.x[j]
    for j in data.yard_truck_jobs:
        if j in data.jobs:
            total_store += st.x[j]
    return total_train + total_processing + data.truck_wait_weight * total_pickup + total_store


def penalty_value_fast(data: ProblemData, st: FastState) -> float:
    """基于 FastState 的惩罚函数，O(n)。
    与原 penalty_value 在数学语义上等价：h 的非零项等于 route_pred/succ 的边集，
    zone 约束、mapped 激活一致性完全对应。
    """
    p = 0.0
    p += abs(st.x[data.start_job]) + abs(st.f[data.start_job])
    p += abs(st.x[data.end_job] - st.f[data.end_job])

    # h 的行/列和约束：由 routes 保证 real_job 恰好被访问一次
    # 若 destroy/repair 中间态破坏该性质，用覆盖检查兜底
    covered_out: Dict[int, int] = {}
    covered_in: Dict[int, int] = {}
    for j, _pair in st.route_succ.items():
        if j == data.end_job:
            continue
        covered_out[j] = covered_out.get(j, 0) + 1
    for j, _pair in st.route_pred.items():
        if j == data.start_job:
            continue
        covered_in[j] = covered_in.get(j, 0) + 1
    for j in data.real_jobs:
        p += abs(covered_out.get(j, 0) - 1)
        p += abs(covered_in.get(j, 0) - 1)

    for j in data.jobs:
        if st.x[j] > st.f[j] + 1e-9:
            p += st.x[j] - st.f[j]

    fixed_jobs = {data.start_job, data.end_job} | set(data.mapped_jobs)
    msb = data.mapped_source_by_job

    # 只遍历真正的相邻边 (j1 -> j2)：O(|jobs|)
    for j2, (_q, j1) in st.route_pred.items():
        if j1 == j2:
            continue
        z1 = abs(st.pai_x[j2] - st.rou_x[j1])
        z2 = abs(st.pai_y[j2] - st.rou_y[j1])
        if {j1, j2}.isdisjoint(fixed_jobs):
            rhs = st.f[j1] + z1 + z2
            if rhs > st.x[j2]:
                p += rhs - st.x[j2]
        if j2 in data.mapped_jobs and j1 not in {data.start_job, data.end_job}:
            src = msb.get(j2)
            if src is not None:
                gamma_v = 1 if st.gamma_pair.get(j2) == src else 0
                rhs = st.f[j1] + z1 + z2
                lhs = st.x[j2] + data.big_m * (1 - gamma_v)
                if rhs > lhs:
                    p += rhs - lhs

    # zone 约束
    zone_map, crane_zones = get_crane_zones(data.num_cranes, data.l1x_size)
    for q in data.cranes:
        allowed_coord = {float(l1x + 1) for l1x in crane_zones.get(q, [])}
        # 只遍历分配到 crane q 的 real_jobs
        for j in data.real_jobs:
            if st.job_to_crane.get(j) != q:
                continue
            valid_origin = 1 if st.pai_x[j] in allowed_coord else 0
            valid_dest = 1 if st.rou_x[j] in allowed_coord else 0
            if valid_origin == 0 and valid_dest == 0:
                p += 100.0

    for j in data.real_jobs:
        origin_l1x = int(round(st.pai_x[j] - 1))
        if 0 <= origin_l1x < data.l1x_size:
            assigned_q = zone_map.get(origin_l1x)
            if assigned_q is not None:
                if st.job_to_crane.get(j) != assigned_q:
                    p += 100.0
        dest_l1x = int(round(st.rou_x[j] - 1))
        if 0 <= dest_l1x < data.l1x_size:
            assigned_q = zone_map.get(dest_l1x)
            if assigned_q is not None:
                if st.job_to_crane.get(j) != assigned_q:
                    p += 100.0

    # mapped 激活一致性
    real_train_ids = data.real_train_ids
    for j_src in data.pickup_jobs:
        if j_src in data.jobs:
            lhs = (1 if j_src in st.tra_by_job else 0) + st.s.get(j_src, 0)
            p += 500.0 * abs(lhs - 1.0)
    for j_src in data.train_task_jobs:
        if j_src in data.jobs:
            lhs = (1 if j_src in st.p_by_job else 0) + st.s.get(j_src, 0)
            p += 500.0 * abs(lhs - 1.0)
    for j_mapped in data.pickup_mapped_jobs:
        if j_mapped in data.jobs:
            src = msb.get(j_mapped)
            if src is None:
                continue
            lhs_tra = 1 if j_mapped in st.tra_by_job else 0
            g = 1 if st.gamma_pair.get(j_mapped) == src else 0
            p += 1000.0 * abs(lhs_tra - st.s.get(src, 0))
            p += 1000.0 * abs(g - st.s.get(src, 0))
    for j_mapped in data.train_task_mapped_jobs:
        if j_mapped in data.jobs:
            src = msb.get(j_mapped)
            if src is None:
                continue
            lhs_p = 1 if j_mapped in st.p_by_job else 0
            g = 1 if st.gamma_pair.get(j_mapped) == src else 0
            p += 1000.0 * abs(lhs_p - st.s.get(src, 0))
            p += 1000.0 * abs(g - st.s.get(src, 0))

    # Train top-slot capacity: for each train and x position, at most one train-loading
    # task may target l1y=5 (0-based exact-model index 4), preventing stacked containers.
    train_loading_jobs = set(data.yard_train_jobs) | set(data.pickup_jobs) | set(data.pickup_mapped_jobs)
    top_slot_count: Dict[Tuple[int, int], int] = {}
    for j, i_train in st.tra_by_job.items():
        if j not in train_loading_jobs:
            continue
        if abs(st.rou_y.get(j, 0.0) - float(data.l1y_size)) > 1e-6:
            continue
        h1 = int(round(st.rou_x.get(j, 0.0)))
        key = (i_train, h1)
        top_slot_count[key] = top_slot_count.get(key, 0) + 1
    for count in top_slot_count.values():
        if count > 1:
            p += 1000.0 * (count - 1)

    # cons63 (条件时序) 惩罚：仅当 j2 分配到 loaded train i 且 rou[j2]==pai[j1] 时
    # 才要求 x[j2] >= f[j1]。箱位不重合的 j2 不受此约束。
    for j1 in data.train_task_jobs:
        i_train = st.tra_by_job.get(j1)
        if i_train is None:
            continue
        f_j1 = st.f.get(j1, 0.0)
        anchor_x = st.pai_x.get(j1)
        anchor_y = st.pai_y.get(j1)
        if anchor_x is None or anchor_y is None:
            continue
        for j2, ji in st.tra_by_job.items():
            if ji != i_train or j2 == j1:
                continue
            if j2 not in data.yard_train_jobs and j2 not in data.pickup_jobs and j2 not in data.pickup_mapped_jobs:
                continue
            if abs(st.rou_x.get(j2, 0.0) - anchor_x) > 1e-6:
                continue
            if abs(st.rou_y.get(j2, 0.0) - anchor_y) > 1e-6:
                continue
            if st.x.get(j2, 0.0) < f_j1 - 1e-9:
                p += (f_j1 - st.x[j2])

    p += deadlock_penalty(st.deadlock, st.n_train_order_inversions, st.coupling_violation)
    return p


def build_decision_variables(
    data: ProblemData,
    routes: Dict[int, List[int]],
    static_inputs: Dict[str, Dict],
    activation_hints: Optional[Set[int]] = None,
    truck_x_hints: Optional[Dict[int, float]] = None,
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> DecisionVariables:
    if activation_hints is None:
        activation_hints = set()
    if truck_x_hints is None:
        truck_x_hints = {}
    if train_assignment_hints is None:
        train_assignment_hints = {}
    x = {j: 0.0 for j in data.jobs}
    f = {j: 0.0 for j in data.jobs}
    h = {(q, j1, j2): 0 for q in data.cranes for j1 in data.jobs for j2 in data.jobs}
    cargo_loc = static_inputs["cargo_loc"]
    train_task_by_train = static_inputs["train_task_by_train"]
    train_capacity_by_train = static_inputs["train_capacity_by_train"]
    pickup_loc_x_by_truck = static_inputs["pickup_loc_x_by_truck"]
    pickup_time_by_truck = static_inputs["pickup_time_by_truck"]
    pickup_task_by_truck = static_inputs["pickup_task_by_truck"]

    pai_x = {j: float(cargo_loc.get(j, (1.0, 1.0))[0]) for j in data.jobs}
    pai_y = {j: float(cargo_loc.get(j, (1.0, 1.0))[1]) for j in data.jobs}
    rou_x = {j: float(cargo_loc.get(j, (1.0, 1.0))[0]) for j in data.jobs}
    rou_y = {j: float(cargo_loc.get(j, (1.0, 1.0))[1]) for j in data.jobs}

    gamma = {(j1, j2): 0 for j1 in data.jobs for j2 in data.jobs}

    tra = {(j, i): 0 for j in data.jobs for i in data.train_ids}
    train_used_cap = {i: 0.0 for i in data.train_ids}
    for i, task in train_task_by_train.items():
        if task in data.jobs and i in data.train_ids:
            tra[(task, i)] = 1
            train_used_cap[i] += 1.0

    real_train_ids = _normalize_train_order(data, train_order)
    if len(real_train_ids) > 0:
        train_arrivals = _estimate_train_arrivals(data, train_order=train_order)
        train_ready = {i: train_arrivals.get(i, 1.0) for i in real_train_ids}
        truck_by_pickup_job = {j: n for n, j in pickup_task_by_truck.items()}

        def _job_ready_time(job_id: int) -> float:
            ready = 0.0
            if job_id in truck_by_pickup_job:
                n = truck_by_pickup_job[job_id]
                ready = max(ready, pickup_time_by_truck.get(n, 0.0) + 1.0)
            return ready

        train_assignable_jobs = set(data.yard_train_jobs) | set(data.pickup_jobs)
        for j in sorted(train_assignment_hints):
            i_hint = train_assignment_hints[j]
            if j not in train_assignable_jobs or j not in data.jobs or j in activation_hints:
                continue
            if i_hint not in real_train_ids or sum(tra[(j, i)] for i in real_train_ids) > 0:
                continue
            if train_used_cap[i_hint] >= train_capacity_by_train.get(i_hint, len(data.jobs)):
                continue
            ready_j = _job_ready_time(j)
            tra[(j, i_hint)] = 1
            train_used_cap[i_hint] += 1.0
            train_ready[i_hint] = max(train_ready[i_hint], ready_j) + 1.0

        unassigned_train_jobs = [
            j for j in sorted(list(data.yard_train_jobs) + list(data.pickup_jobs))
            if j in data.jobs and sum(tra[(j, i)] for i in real_train_ids) == 0 and j not in activation_hints
        ]

        for j in unassigned_train_jobs:
            ready_j = _job_ready_time(j)
            feasible_trains = [
                i for i in real_train_ids
                if train_used_cap[i] < train_capacity_by_train.get(i, len(data.jobs))
            ]
            if len(feasible_trains) == 0:
                continue

            def _train_choice_key(i: int):
                new_ready = max(train_ready[i], ready_j)
                align_cost = abs(train_arrivals.get(i, 1.0) - ready_j)
                return (new_ready, align_cost, -i)

            best_i = min(feasible_trains, key=_train_choice_key)
            tra[(j, best_i)] = 1
            train_used_cap[best_i] += 1.0
            train_ready[best_i] = max(train_ready[best_i], ready_j) + 1.0

    p = {(j, n): 0 for j in data.jobs for n in data.truck_ids}
    truck_all_jobs = [j for j in data.truck_all_jobs if j in data.jobs]
    assigned_jobs = set()
    for n in data.truck_ids:
        fixed_j = pickup_task_by_truck.get(n)
        if fixed_j is not None and fixed_j in truck_all_jobs and fixed_j not in assigned_jobs and fixed_j not in activation_hints:
            p[(fixed_j, n)] = 1
            assigned_jobs.add(fixed_j)
            
    unassigned_trucks = sorted([n for n in data.truck_ids if sum(p.get((j, n), 0) for j in truck_all_jobs) == 0])
    unassigned_jobs = sorted([j for j in truck_all_jobs if j not in assigned_jobs and j not in activation_hints])
    for j, n in zip(unassigned_jobs, unassigned_trucks):
        p[(j, n)] = 1

    s = {j: 0 for j in data.jobs}
    for j in data.pickup_jobs:
        if j in data.jobs:
            s[j] = max(0, 1 - sum(tra[(j, i)] for i in real_train_ids))
    for j in data.train_task_jobs:
        if j in data.jobs:
            s[j] = max(0, 1 - sum(p[(j, n)] for n in data.truck_ids))
    for j_mapped, j_src in data.mapped_source_by_job.items():
        if j_src in data.jobs and j_mapped in data.jobs:
            gamma[(j_src, j_mapped)] = s[j_src]

    inactive_mapped_jobs = []
    for j in data.mapped_jobs:
        src = data.mapped_source_by_job.get(j)
        if src is not None and gamma.get((src, j), 0) == 0:
            inactive_mapped_jobs.append(j)
            for n in data.truck_ids:
                p[(j, n)] = 0

    active_truck_jobs = [
        j for j in truck_all_jobs
        if j not in inactive_mapped_jobs and j not in activation_hints
    ]
    truck_assigned_job: Dict[int, int] = {}
    used_jobs = set()
    for n in data.truck_ids:
        for j in active_truck_jobs:
            if p.get((j, n), 0) == 1 and j not in used_jobs:
                truck_assigned_job[n] = j
                used_jobs.add(j)
                break
    for n in data.truck_ids:
        if n in truck_assigned_job:
            continue
        for j in active_truck_jobs:
            if j not in used_jobs:
                p[(j, n)] = 1
                truck_assigned_job[n] = j
                used_jobs.add(j)
                break

    # Re-sync s/gamma after truck reassignment to avoid stale states.
    for j in data.pickup_jobs:
        if j in data.jobs:
            s[j] = max(0, 1 - sum(tra[(j, i)] for i in real_train_ids))
    for j in data.train_task_jobs:
        if j in data.jobs:
            s[j] = max(0, 1 - sum(p[(j, n)] for n in data.truck_ids))
    for j_mapped, j_src in data.mapped_source_by_job.items():
        if j_src in data.jobs and j_mapped in data.jobs:
            gamma[(j_src, j_mapped)] = s[j_src]

    # Enforce final mapped activation consistency using refreshed gamma.
    for j in data.mapped_jobs:
        src = data.mapped_source_by_job.get(j)
        if src is not None and gamma.get((src, j), 0) == 0:
            for n in data.truck_ids:
                p[(j, n)] = 0
            for i in real_train_ids:
                tra[(j, i)] = 0

    for q in data.cranes:
        seq = [data.start_job] + routes[q] + [data.end_job]
        for cur, nxt in zip(seq, seq[1:]):
            h[(q, cur, nxt)] = 1

    tc = {i: float(train_capacity_by_train.get(i, len(data.jobs))) for i in data.train_ids}
    pt = {n: float(pickup_time_by_truck.get(n, 0.0)) for n in data.truck_ids}

    pl_x = {n: 1.0 for n in data.truck_ids}
    for n in data.truck_ids:
        for j in data.truck_finish_jobs:
            if j in data.jobs and p.get((j, n), 0) == 1:
                pl_x[n] = pai_x[j]
                break

    # 对 pickup_jobs（集卡携带箱）开放 x 决策；空集卡出口任务不变。
    dynamic_pickup_x: Dict[int, float] = {}
    for j in data.pickup_jobs:
        if j not in data.jobs:
            continue
        assigned = [n for n in data.truck_ids if p.get((j, n), 0) == 1]
        if not assigned:
            continue
        n = assigned[0]
        chosen_x = _dynamic_pickup_x(data, routes, j, truck_x_hints, pl_x.get(n, pai_x[j]))
        dynamic_pickup_x[j] = chosen_x
        pl_x[n] = chosen_x

    for j in data.yard_train_jobs:
        if j in data.jobs:
            rou_y[j] = float(data.l1y_size)
    for j in data.yard_truck_jobs:
        if j in data.jobs:
            rou_y[j] = 1.0
            assigned = [n for n in data.truck_ids if p.get((j, n), 0) == 1]
            if len(assigned) > 0:
                rou_x[j] = pl_x[assigned[0]]
    for j in data.train_task_jobs:
        if j in data.jobs:
            assigned = [n for n in data.truck_ids if p.get((j, n), 0) == 1]
            if len(assigned) > 0:
                rou_x[j] = pl_x[assigned[0]]
                rou_y[j] = 1.0
            else:
                rou_y[j] = 2.0
    for j in data.pickup_jobs:
        if j in data.jobs:
            assigned = [n for n in data.truck_ids if p.get((j, n), 0) == 1]
            if len(assigned) > 0:
                pai_x[j] = dynamic_pickup_x.get(j, pl_x[assigned[0]])
                pai_y[j] = 1.0
                rou_x[j] = dynamic_pickup_x.get(j, pl_x[assigned[0]])
            if sum(tra.get((j, i), 0) for i in real_train_ids) >= 1:
                rou_y[j] = float(data.l1y_size)
            else:
                rou_y[j] = 2.0
    for j in data.train_task_mapped_jobs:
        if j in data.jobs:
            src = data.mapped_source_by_job.get(j)
            if src is not None and src in data.jobs:
                rou_x[j] = rou_x[src]
                rou_y[j] = 1.0 if gamma.get((src, j), 0) == 1 else rou_y[src]
                pai_x[j] = rou_x[src]
                pai_y[j] = rou_y[src]
    for j in data.pickup_mapped_jobs:
        if j in data.jobs:
            src = data.mapped_source_by_job.get(j)
            if src is not None and src in data.jobs:
                rou_x[j] = rou_x[src]
                rou_y[j] = float(data.l1y_size) if gamma.get((src, j), 0) == 1 else rou_y[src]
                pai_x[j] = rou_x[src]
                pai_y[j] = rou_y[src]

    tra_by_job = {
        j: i for j in data.jobs for i in real_train_ids
        if tra.get((j, i), 0) == 1
    }
    _assign_train_top_slots(data, routes, tra_by_job, rou_x, rou_y)

    z3 = {}
    z4 = {}
    z1 = {}
    z2 = {}
    for j in data.jobs:
        z3[j] = abs(pai_x[j] - rou_x[j])
        z4[j] = abs(pai_y[j] - rou_y[j])
    for j in data.mapped_jobs:
        if j in data.jobs:
            src = data.mapped_source_by_job.get(j)
            if src is not None and gamma.get((src, j), 0) == 0:
                z3[j] = 0.0
                z4[j] = 0.0
    for j1 in data.jobs:
        for j2 in data.jobs:
            z1[(j1, j2)] = abs(pai_x[j2] - rou_x[j1])
            z2[(j1, j2)] = abs(pai_y[j2] - rou_y[j1])

    x = {j: 0.0 for j in data.jobs}
    f = {j: 0.0 for j in data.jobs}
    for j in data.jobs:
        if j != data.start_job:
            f[j] = x[j] + z3.get(j, 0.0) + z4.get(j, 0.0)

    a = {i: 1.0 for i in data.train_ids}
    d = {i: 1.0 for i in data.train_ids}
    k = {(i1, i2): 0 for i1 in data.train_ids for i2 in data.train_ids}

    if len(real_train_ids) > 0:
        ordered_real = list(real_train_ids)
        k[(0, ordered_real[0])] = 1
        for prev_i, next_i in zip(ordered_real, ordered_real[1:]):
            k[(prev_i, next_i)] = 1
        k[(ordered_real[-1], 3)] = 1

    truck_all_jobs = [j for j in data.truck_all_jobs if j in data.jobs]

    real_train_set = set(real_train_ids)
    # 与 fast 口径共用同一死锁检测：含环时 max-plus 无不动点，下方定点迭代会在
    # PROPAGATE_MAX_SWEEPS 处被截断，使 obj 退化成扫描轮数的线性函数。
    tra_by_job_detect = {
        j: i for (j, i), val in tra.items()
        if val == 1 and i in real_train_set
    }
    gamma_pair_detect = {j: src for (src, j), val in gamma.items() if val == 1}
    deadlock, n_inv = detect_time_deadlock(
        data, routes, tra_by_job_detect, gamma_pair_detect, list(real_train_ids)
    )
    relax_coupling = deadlock

    for _ in range(PROPAGATE_MAX_SWEEPS):
        changed = False
        
        for q in data.cranes:
            seq = [data.start_job] + routes[q] + [data.end_job]
            for cur, nxt in zip(seq, seq[1:]):
                if cur == data.start_job:
                    travel = 0.0
                else:
                    prev_pos = (rou_x[cur], rou_y[cur])
                    nxt_pos = (pai_x[nxt], pai_y[nxt]) if nxt != data.end_job else prev_pos
                    travel = manhattan(prev_pos, nxt_pos)
                if x[nxt] < f[cur] + travel:
                    x[nxt] = f[cur] + travel
                    f[nxt] = x[nxt] + z3.get(nxt, 0.0) + z4.get(nxt, 0.0)
                    changed = True
                    
        for j in data.mapped_jobs:
            if j in data.jobs:
                src = data.mapped_source_by_job.get(j)
                if src is not None and src in data.jobs:
                    if gamma.get((src, j), 0) == 1 and x[j] < f[src]:
                        x[j] = f[src]
                        f[j] = x[j] + z3.get(j, 0.0) + z4.get(j, 0.0)
                        changed = True
                        
        for j in truck_all_jobs:
            for n in data.truck_ids:
                if p.get((j, n), 0) == 1:
                    if x[j] < pt[n] + 1.0:
                        x[j] = pt[n] + 1.0
                        f[j] = x[j] + z3.get(j, 0.0) + z4.get(j, 0.0)
                        changed = True
                        
        if len(real_train_ids) > 0:
            ordered_real = list(real_train_ids)
            prev_d = 1.0
            for idx, i in enumerate(ordered_real):
                if relax_coupling:
                    # 断开 D[i-1] -> A[i] 成环边：a[i] 固定为与 fast 口径一致的粗估值
                    new_a = 1.0 + 10.0 * idx
                elif idx == 0:
                    new_a = max(1.0, prev_d)
                else:
                    new_a = max(1.0, prev_d + 10.0)
                if a[i] < new_a:
                    a[i] = new_a
                    changed = True
                    
                for j in data.jobs:
                    if tra.get((j, i), 0) == 1:
                        if x[j] < a[i] + 1.0:
                            x[j] = a[i] + 1.0
                            f[j] = x[j] + z3.get(j, 0.0) + z4.get(j, 0.0)
                            changed = True
                
                new_d = a[i]
                for j in data.jobs:
                    if tra.get((j, i), 0) == 1:
                        if j in data.yard_train_jobs or j in data.pickup_jobs or j in data.pickup_mapped_jobs:
                            new_d = max(new_d, f[j] + 1.0)
                        elif i in train_task_by_train and j == train_task_by_train[i]:
                            new_d = max(new_d, x[j] + 1.0)
                            
                if d[i] < new_d:
                    d[i] = new_d
                    changed = True
                    
                prev_d = d[i]
                
            new_a3 = prev_d
            if a[3] < new_a3:
                a[3] = new_a3
                d[3] = new_a3
                changed = True

        if not changed:
            break

    coupling_violation = 0.0
    if relax_coupling:
        for idx, i in enumerate(real_train_ids):
            if idx == 0:
                continue
            gap = d[real_train_ids[idx - 1]] + 10.0 - a[i]
            if gap > 0.0:
                coupling_violation += gap

    x[data.start_job] = 0.0
    f[data.start_job] = 0.0
    max_end = max(f.values()) if f else 0.0
    x[data.end_job] = max_end
    f[data.end_job] = max_end

    z = {(j1, j2): 0 for j1 in data.jobs for j2 in data.jobs}
    for j1 in data.real_jobs:
        for j2 in data.real_jobs:
            if j1 == j2:
                continue
            if x[j1] < x[j2] or (abs(x[j1] - x[j2]) < 1e-9 and j1 < j2):
                z[(j1, j2)] = 1

    o = {n: pt[n] for n in data.truck_ids}
    for n in data.truck_ids:
        for j in data.truck_finish_jobs:
            if j in data.jobs and p.get((j, n), 0) == 1:
                o[n] = max(o[n], f[j] + 1.0)
        for j in data.pickup_jobs:
            if j in data.jobs and p.get((j, n), 0) == 1:
                o[n] = max(o[n], x[j] + 1.0)

    return DecisionVariables(
        x=x,
        f=f,
        h=h,
        z1=z1,
        z2=z2,
        z3=z3,
        z4=z4,
        z=z,
        gamma=gamma,
        s=s,
        p=p,
        o=o,
        tra=tra,
        k=k,
        a=a,
        d=d,
        tc=tc,
        pt=pt,
        pai_x=pai_x,
        pl_x=pl_x,
        pai_y=pai_y,
        rou_x=rou_x,
        rou_y=rou_y,
        train_task_by_train=train_task_by_train,
        pickup_task_by_truck=pickup_task_by_truck,
        cargo_loc=cargo_loc,
        deadlock=deadlock,
        n_train_order_inversions=n_inv,
        coupling_violation=coupling_violation,
    )


def check_basic_constraints(data: ProblemData, v: DecisionVariables) -> bool:
    if abs(v.x[data.start_job]) > 1e-9:
        return False
    if abs(v.f[data.start_job]) > 1e-9:
        return False
    if abs(v.x[data.end_job] - v.f[data.end_job]) > 1e-9:
        return False
    for j in data.real_jobs:
        lhs_out = sum(v.h[(q, j, j1)] for q in data.cranes for j1 in data.jobs if j1 != j)
        lhs_in = sum(v.h[(q, j2, j)] for q in data.cranes for j2 in data.jobs if j2 != j)
        if lhs_out != 1 or lhs_in != 1:
            return False
    for q in data.cranes:
        if sum(v.h[(q, data.start_job, j1)] for j1 in data.jobs if j1 != data.start_job) != 1:
            return False
        if sum(v.h[(q, j2, data.start_job)] for j2 in data.jobs if j2 != data.start_job) != 0:
            return False
        if sum(v.h[(q, data.end_job, j1)] for j1 in data.jobs if j1 != data.end_job) != 0:
            return False
        if sum(v.h[(q, j2, data.end_job)] for j2 in data.jobs if j2 != data.end_job) != 1:
            return False
    for q in data.cranes:
        for j in data.jobs:
            if v.h[(q, j, j)] != 0:
                return False
    for j in data.jobs:
        if v.x[j] > v.f[j] + 1e-9:
            return False
    return True


def objective_value(data: ProblemData, v: DecisionVariables) -> float:
    total_processing = sum(v.f[j] - v.x[j] for j in data.real_jobs)
    total_train = v.d[3] if 3 in v.d else 0.0
    total_pickup = sum(v.o[n] - v.pt[n] for n in data.truck_ids)
    
    total_store = 0.0
    for j_mapped in data.pickup_mapped_jobs:
        if j_mapped in data.jobs:
            src = data.mapped_source_by_job.get(j_mapped)
            if src is not None and src in data.jobs:
                if v.gamma.get((src, j_mapped), 0) == 1:
                    total_store += (v.x[j_mapped] - v.f[src])
                
    for j_mapped in data.train_task_mapped_jobs:
        if j_mapped in data.jobs:
            src = data.mapped_source_by_job.get(j_mapped)
            if src is not None and src in data.jobs:
                if v.gamma.get((src, j_mapped), 0) == 1:
                    total_store += (v.x[j_mapped] - v.f[src])
                
    for j in data.yard_train_jobs:
        if j in data.jobs:
            total_store += v.x[j]
            
    for j in data.yard_truck_jobs:
        if j in data.jobs:
            total_store += v.x[j]
            
    return total_train + total_processing + data.truck_wait_weight * total_pickup + total_store


def penalty_value(data: ProblemData, v: DecisionVariables) -> float:
    p = 0.0
    p += abs(v.x[data.start_job])
    p += abs(v.f[data.start_job])
    p += abs(v.x[data.end_job] - v.f[data.end_job])
    for j in data.real_jobs:
        lhs_out = sum(v.h[(q, j, j1)] for q in data.cranes for j1 in data.jobs if j1 != j)
        lhs_in = sum(v.h[(q, j2, j)] for q in data.cranes for j2 in data.jobs if j2 != j)
        p += abs(lhs_out - 1)
        p += abs(lhs_in - 1)
    for q in data.cranes:
        p += abs(sum(v.h[(q, data.start_job, j1)] for j1 in data.jobs if j1 != data.start_job) - 1)
        p += abs(sum(v.h[(q, j2, data.start_job)] for j2 in data.jobs if j2 != data.start_job))
        p += abs(sum(v.h[(q, data.end_job, j1)] for j1 in data.jobs if j1 != data.end_job))
        p += abs(sum(v.h[(q, j2, data.end_job)] for j2 in data.jobs if j2 != data.end_job) - 1)
    for q in data.cranes:
        for j in data.jobs:
            p += abs(v.h[(q, j, j)])
    for j in data.jobs:
        p += max(0.0, v.x[j] - v.f[j])

    fixed_jobs = {data.start_job, data.end_job} | set(data.mapped_jobs)
    mapped_source_by_job = data.mapped_source_by_job
    for q in data.cranes:
        for j1 in data.jobs:
            for j2 in data.jobs:
                if j1 == j2:
                    continue
                if v.h[(q, j1, j2)] != 1:
                    continue
                if {j1, j2}.isdisjoint(fixed_jobs):
                    rhs = v.f[j1] + v.z1[(j1, j2)] + v.z2[(j1, j2)]
                    p += max(0.0, rhs - v.x[j2])
                if j2 in data.mapped_jobs and j1 not in {data.start_job, data.end_job}:
                    src = mapped_source_by_job.get(j2)
                    if src is not None:
                        rhs = v.f[j1] + v.z1[(j1, j2)] + v.z2[(j1, j2)]
                        lhs = v.x[j2] + data.big_m * (1 - v.gamma[(src, j2)])
                        p += max(0.0, rhs - lhs)

    zone_map, crane_zones = get_crane_zones(data.num_cranes, data.l1x_size)
    for q in data.cranes:
        allowed_x = crane_zones.get(q, [])
        allowed_coord = {float(l1x + 1) for l1x in allowed_x}
        for j in data.real_jobs:
            assigned_to_q = sum(v.h[(q, i, j)] for i in data.jobs if i != j)
            if assigned_to_q > 0:
                valid_origin = 1 if v.pai_x[j] in allowed_coord else 0
                valid_dest = 1 if v.rou_x[j] in allowed_coord else 0
                if valid_origin == 0 and valid_dest == 0:
                    p += 100.0 * assigned_to_q

    for j in data.real_jobs:
        origin_l1x = int(round(v.pai_x[j] - 1))
        if 0 <= origin_l1x < data.l1x_size:
            assigned_q = zone_map.get(origin_l1x)
            if assigned_q is not None:
                assigned_to_q = sum(v.h[(assigned_q, i, j)] for i in data.jobs if i != j)
                if assigned_to_q < 1:
                    p += 100.0 * (1 - assigned_to_q)
        dest_l1x = int(round(v.rou_x[j] - 1))
        if 0 <= dest_l1x < data.l1x_size:
            assigned_q = zone_map.get(dest_l1x)
            if assigned_q is not None:
                assigned_to_q = sum(v.h[(assigned_q, i, j)] for i in data.jobs if i != j)
                if assigned_to_q < 1:
                    p += 100.0 * (1 - assigned_to_q)

    # Mapped-task activation consistency (align with exact model semantics):
    # mapped task can use vehicle resources only when source task selects yard path (s[src] = 1).
    mapped_source_by_job = data.mapped_source_by_job
    real_train_ids = data.real_train_ids
    for j_src in data.pickup_jobs:
        if j_src in data.jobs:
            lhs = sum(v.tra[(j_src, i)] for i in real_train_ids) + v.s.get(j_src, 0)
            p += 500.0 * abs(lhs - 1.0)
    for j_src in data.train_task_jobs:
        if j_src in data.jobs:
            lhs = sum(v.p[(j_src, n)] for n in data.truck_ids) + v.s.get(j_src, 0)
            p += 500.0 * abs(lhs - 1.0)

    for j_mapped in data.pickup_mapped_jobs:
        if j_mapped in data.jobs:
            src = mapped_source_by_job.get(j_mapped)
            if src is None:
                continue
            # key rule: if source is directly served (s[src]=0), mapped must not take train
            lhs = sum(v.tra[(j_mapped, i)] for i in real_train_ids)
            p += 1000.0 * abs(lhs - v.s.get(src, 0))
            p += 1000.0 * abs(v.gamma.get((src, j_mapped), 0) - v.s.get(src, 0))

    for j_mapped in data.train_task_mapped_jobs:
        if j_mapped in data.jobs:
            src = mapped_source_by_job.get(j_mapped)
            if src is None:
                continue
            # key rule: if source is directly served (s[src]=0), mapped must not take truck
            lhs = sum(v.p[(j_mapped, n)] for n in data.truck_ids)
            p += 1000.0 * abs(lhs - v.s.get(src, 0))
            p += 1000.0 * abs(v.gamma.get((src, j_mapped), 0) - v.s.get(src, 0))

    # Train top-slot capacity: same as MILP train_top_slot_unique.
    train_loading_jobs = set(data.yard_train_jobs) | set(data.pickup_jobs) | set(data.pickup_mapped_jobs)
    top_slot_count: Dict[Tuple[int, int], int] = {}
    for j in train_loading_jobs:
        if j not in data.jobs:
            continue
        if abs(v.rou_y.get(j, 0.0) - float(data.l1y_size)) > 1e-6:
            continue
        h1 = int(round(v.rou_x.get(j, 0.0)))
        for i_train in real_train_ids:
            if v.tra.get((j, i_train), 0) == 1:
                key = (i_train, h1)
                top_slot_count[key] = top_slot_count.get(key, 0) + 1
    for count in top_slot_count.values():
        if count > 1:
            p += 1000.0 * (count - 1)

    # cons63 (条件时序) 惩罚：仅当 rou[j2]==pai[j1] 时 x[j2] >= f[j1]
    for j1 in data.train_task_jobs:
        assigned_train = [i for i in real_train_ids if v.tra.get((j1, i), 0) == 1]
        if not assigned_train:
            continue
        i_train = assigned_train[0]
        f_j1 = v.f.get(j1, 0.0)
        anchor_x = v.pai_x.get(j1)
        anchor_y = v.pai_y.get(j1)
        if anchor_x is None or anchor_y is None:
            continue
        for j2 in data.jobs:
            if j2 == j1:
                continue
            if v.tra.get((j2, i_train), 0) != 1:
                continue
            if j2 not in data.yard_train_jobs and j2 not in data.pickup_jobs and j2 not in data.pickup_mapped_jobs:
                continue
            if abs(v.rou_x.get(j2, 0.0) - anchor_x) > 1e-6:
                continue
            if abs(v.rou_y.get(j2, 0.0) - anchor_y) > 1e-6:
                continue
            if v.x.get(j2, 0.0) < f_j1 - 1e-9:
                p += (f_j1 - v.x[j2])

    if not check_basic_constraints(data, v):
        p += 100.0

    p += deadlock_penalty(v.deadlock, v.n_train_order_inversions, v.coupling_violation)
    return p


def _evaluate_routes(
    routes: Dict[int, List[int]],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    activation_hints: Optional[Set[int]] = None,
    truck_x_hints: Optional[Dict[int, float]] = None,
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> Tuple[float, float, float, FastState]:
    """ALNS 内循环使用的快速评估。返回 FastState 而非完整 DecisionVariables，
    避免每次评估都分配 O(m·n^2) 稠密字典。"""
    st = build_fast_state(
        data, routes, static_inputs,
        activation_hints=activation_hints,
        truck_x_hints=truck_x_hints,
        train_order=train_order,
        train_assignment_hints=train_assignment_hints,
    )
    obj_now = objective_value_fast(data, st)
    penalty_now = penalty_value_fast(data, st)
    score_now = obj_now + data.penalty_weight * penalty_now
    return obj_now, penalty_now, score_now, st


def _all_route_jobs(routes: Dict[int, List[int]]) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for q, seq in routes.items():
        for idx, j in enumerate(seq):
            pairs.append((q, idx))
    return pairs


def destroy_random(
    routes: Dict[int, List[int]],
    data: ProblemData,
    remove_count: int,
) -> Tuple[Dict[int, List[int]], List[int]]:
    nxt = {k: list(v) for k, v in routes.items()}
    pairs = _all_route_jobs(nxt)
    if len(pairs) == 0:
        return nxt, []
    take = min(remove_count, len(pairs))
    removed_pairs = random.sample(pairs, take)
    removed_pairs = sorted(removed_pairs, key=lambda x: (x[0], -x[1]))
    removed_jobs: List[int] = []
    for q, idx in removed_pairs:
        removed_jobs.append(nxt[q].pop(idx))
    return nxt, removed_jobs


def destroy_worst_time(
    routes: Dict[int, List[int]],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    remove_count: int,
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> Tuple[Dict[int, List[int]], List[int]]:
    nxt = {k: list(v) for k, v in routes.items()}
    _, _, _, v = _evaluate_routes(nxt, data, static_inputs, train_order=train_order, train_assignment_hints=train_assignment_hints)
    jobs = [j for q in data.cranes for j in nxt[q]]
    ranked = sorted(jobs, key=lambda j: (v.x.get(j, 0.0), v.f.get(j, 0.0)), reverse=True)
    removed_jobs: List[int] = []
    for j in ranked[:min(remove_count, len(ranked))]:
        for q in data.cranes:
            if j in nxt[q]:
                nxt[q].remove(j)
                removed_jobs.append(j)
                break
    return nxt, removed_jobs


def destroy_related(
    routes: Dict[int, List[int]],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    remove_count: int,
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> Tuple[Dict[int, List[int]], List[int]]:
    nxt = {k: list(v) for k, v in routes.items()}
    pairs = _all_route_jobs(nxt)
    if len(pairs) == 0:
        return nxt, []
    seed_q, seed_idx = random.choice(pairs)
    seed_job = nxt[seed_q][seed_idx]
    _, _, _, v = _evaluate_routes(nxt, data, static_inputs, train_order=train_order, train_assignment_hints=train_assignment_hints)
    candidates = [j for q in data.cranes for j in nxt[q]]
    def _rel(j: int) -> Tuple[float, float]:
        dist = abs(v.pai_x.get(j, 1.0) - v.pai_x.get(seed_job, 1.0)) + abs(v.pai_y.get(j, 1.0) - v.pai_y.get(seed_job, 1.0))
        time_gap = abs(v.x.get(j, 0.0) - v.x.get(seed_job, 0.0))
        return dist, time_gap
    ranked = sorted(candidates, key=_rel)
    removed_jobs: List[int] = []
    for j in ranked[:min(remove_count, len(ranked))]:
        for q in data.cranes:
            if j in nxt[q]:
                nxt[q].remove(j)
                removed_jobs.append(j)
                break
    return nxt, removed_jobs


def repair_random_insertion(
    partial_routes: Dict[int, List[int]],
    removed_jobs: List[int],
    data: ProblemData,
) -> Dict[int, List[int]]:
    nxt = copy.deepcopy(partial_routes)
    jobs = list(removed_jobs)
    random.shuffle(jobs)
    for j in jobs:
        q = random.choice(data.cranes)
        idx = random.randrange(len(nxt[q]) + 1)
        nxt[q].insert(idx, j)
    return nxt


def repair_greedy_insertion(
    partial_routes: Dict[int, List[int]],
    removed_jobs: List[int],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> Dict[int, List[int]]:
    nxt = copy.deepcopy(partial_routes)
    pending = list(removed_jobs)
    while len(pending) > 0:
        j = pending.pop(0)
        best_routes = None
        best_score = float("inf")
        for q in data.cranes:
            for idx in range(len(nxt[q]) + 1):
                cand = copy.deepcopy(nxt)
                cand[q].insert(idx, j)
                cand = enforce_route_dependencies(cand, data)
                _, _, cand_score, _ = _evaluate_routes(cand, data, static_inputs, train_order=train_order, train_assignment_hints=train_assignment_hints)
                if cand_score < best_score:
                    best_score = cand_score
                    best_routes = cand
        if best_routes is None:
            q = random.choice(data.cranes)
            nxt[q].append(j)
        else:
            nxt = best_routes
    return nxt


def repair_regret_insertion(
    partial_routes: Dict[int, List[int]],
    removed_jobs: List[int],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> Dict[int, List[int]]:
    nxt = copy.deepcopy(partial_routes)
    pending = list(removed_jobs)
    while len(pending) > 0:
        best_job = pending[0]
        best_job_routes = None
        best_regret = -1.0
        for j in pending:
            candidates: List[Tuple[float, Dict[int, List[int]]]] = []
            for q in data.cranes:
                for idx in range(len(nxt[q]) + 1):
                    cand = copy.deepcopy(nxt)
                    cand[q].insert(idx, j)
                    cand = enforce_route_dependencies(cand, data)
                    _, _, cand_score, _ = _evaluate_routes(cand, data, static_inputs, train_order=train_order, train_assignment_hints=train_assignment_hints)
                    candidates.append((cand_score, cand))
            if len(candidates) == 0:
                continue
            candidates.sort(key=lambda x: x[0])
            best_score = candidates[0][0]
            second_score = candidates[1][0] if len(candidates) > 1 else best_score + 1.0
            regret = second_score - best_score
            if regret > best_regret:
                best_regret = regret
                best_job = j
                best_job_routes = candidates[0][1]
        if best_job_routes is None:
            q = random.choice(data.cranes)
            nxt[q].append(best_job)
        else:
            nxt = best_job_routes
        pending.remove(best_job)
    return nxt


def _roulette_select(weights: Dict[str, float]) -> str:
    keys = list(weights.keys())
    total = sum(max(1e-9, w) for w in weights.values())
    pick = random.random() * total
    acc = 0.0
    for k in keys:
        acc += max(1e-9, weights[k])
        if pick <= acc:
            return k
    return keys[-1]


def _perturb_train_order(train_order: List[int]) -> List[int]:
    nxt = list(train_order)
    if len(nxt) <= 1:
        return nxt
    if random.random() < 0.5:
        i, j = random.sample(range(len(nxt)), 2)
        nxt[i], nxt[j] = nxt[j], nxt[i]
    else:
        i, j = random.sample(range(len(nxt)), 2)
        item = nxt.pop(i)
        nxt.insert(j, item)
    return nxt


def front_block_local_search(
    routes: Dict[int, List[int]],
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    block_size: int = 3,
    activation_hints: Optional[Set[int]] = None,
    truck_x_hints: Optional[Dict[int, float]] = None,
    train_order: Optional[List[int]] = None,
    train_assignment_hints: Optional[Dict[int, int]] = None,
) -> Dict[int, List[int]]:
    best_routes = enforce_route_dependencies(routes, data)
    best_st = build_fast_state(
        data, best_routes, static_inputs,
        activation_hints=activation_hints,
        truck_x_hints=truck_x_hints,
        train_order=train_order,
        train_assignment_hints=train_assignment_hints,
    )
    best_obj = objective_value_fast(data, best_st)
    best_pen = penalty_value_fast(data, best_st)
    best_score = best_obj + data.penalty_weight * best_pen
    improved = True
    while improved:
        improved = False
        for q in data.cranes:
            route = best_routes[q]
            if len(route) <= 1:
                continue
            k = min(block_size, len(route))
            prefix = route[:k]
            suffix = route[k:]
            for perm in permutations(prefix):
                candidate_routes = dict(best_routes)
                candidate_routes[q] = list(perm) + suffix
                candidate_routes = enforce_route_dependencies(candidate_routes, data)
                cand_st = build_fast_state(
                    data, candidate_routes, static_inputs,
                    activation_hints=activation_hints,
                    truck_x_hints=truck_x_hints,
                    train_order=train_order,
                    train_assignment_hints=train_assignment_hints,
                )
                cand_obj = objective_value_fast(data, cand_st)
                cand_pen = penalty_value_fast(data, cand_st)
                cand_score = cand_obj + data.penalty_weight * cand_pen
                if cand_score + 1e-9 < best_score:
                    best_routes = candidate_routes
                    best_score = cand_score
                    improved = True
                    break
            if improved:
                break
    return best_routes


def alns_solve(data: ProblemData, iterations: int = 500, seed: int = 42, log_each_iteration: bool = True,
               warm_start: Optional[Dict[str, object]] = None,
               warm_start_temperature_frac: float = 0.02,
               time_budget_s: float = 0.0,
               checkpoint_path: str = "",
               checkpoint_every_s: float = 300.0) -> Dict[str, object]:
    """warm_start 非空时从外部解（如 DQN 输出）起步，而不是 initial_routes。

    需要的键：routes / activation_hints / truck_x_hints / train_order /
    train_assignment_hints，即 DQN 的 SolutionSnapshot 字段。

    warm_start_temperature_frac：初始温度相对 temperature_base 的比例。必须很小，
    否则预热没意义：高温下 SA 会大概率接受劣化候选，把好解随机化掉；且
    remove_count 由温度线性推导，高温 => 大破坏 => 单次迭代昂贵。直接进入低温
    精修期（remove_count=1）才是预热的目的。

    time_budget_s>0 时按墙钟提前结束（仍正常返回结果）。只能在迭代边界检查，
    故必然超预算至多一次迭代；冷启动单次迭代可达十几秒，短预算下超出明显。

    checkpoint_path 非空时每 checkpoint_every_s 秒把当前 best 落盘一次（含 routes
    与各 hints，足以离线重算 obj/penalty）。数小时的长跑若只在结束时落盘，中途任何
    中断都会让整段机时归零。落盘失败被吞掉且只提示一次：检查点是附加保障，不该有
    资格中断求解本身。

    【原优化版本预热实测（case4，总预算 10s，学习器一半 / 预热 ALNS 一半）】
      单次迭代耗时：冷启动 ~12.7s，预热（frac=0.02，remove_count=1）2.7~4.0s，
        即降到约 1/4——温度低 => 破坏小 => 修复便宜，这是预热省时的来源。
      同预算三臂 seed=1：冷 ALNS score=579491(obj 54591, pen 5249, 2 轮)、
        学习器单跑 119825(obj 15025, pen 1048)、混合 17987(obj 17987, pen 0)。
      增益归因（_p5_penalty_decomp，seed 1/2/3 一致）：学习器的惩罚 100% 是
        deadlock（列车耦合违反 957~1171），任务覆盖本身是完整的（74/74，无重复）。
        预热 ALNS 的第 1 轮就把 deadlock 清零，代价是 obj 变动（+2962/-1665/+18837）。
        所以混合的巨大 score 优势来自“修死锁”，不是来自目标值精修——说成
        “提升 85%”会误导。
      切分点（学习器占比 30/50/70%）得 23879/17987/20740，只要 ALNS 拿得到 1 次
        迭代就行，切分点本身在这个预算下是噪声级差异，不必调。
    """
    random.seed(seed)
    static_inputs = build_static_inputs(data, load_inputs(data))
    train_order_now: List[int] = _normalize_train_order(data)
    if warm_start is None:
        routes = initial_routes(data)
        routes = enforce_route_dependencies(routes, data)
        routes = polish_routes_for_early_start(routes, data, static_inputs, train_order=train_order_now)
        routes = enforce_route_dependencies(routes, data)
    else:
        # 不重跑 polish / front_block_local_search：保留外部解原样，否则无法归因
        # “ALNS 到底在学习器解上改进了多少”。enforce 是幂等的，作为防御保留。
        routes = copy.deepcopy(warm_start["routes"])
        routes = enforce_route_dependencies(routes, data)
        _ws_order = warm_start.get("train_order")
        if _ws_order:
            train_order_now = list(_ws_order)
    # 可翻转的 mapped-activation 候选：pickup / train_task 中真实存在的 src job
    flippable_src: List[int] = sorted([
        j for j in list(data.pickup_jobs) + list(data.train_task_jobs)
        if j in data.jobs and j in data.mapped_source_by_job.values()
    ])
    dynamic_pickup_jobs: List[int] = sorted([j for j in data.pickup_jobs if j in data.jobs])
    train_assignable_jobs: List[int] = sorted([
        j for j in list(data.yard_train_jobs) + list(data.pickup_jobs)
        if j in data.jobs
    ])
    hints_now: Set[int] = set()
    truck_x_now: Dict[int, float] = {}
    train_assignment_now: Dict[int, int] = {}
    if warm_start is None:
        routes = front_block_local_search(
            routes, data, static_inputs,
            block_size=5,
            activation_hints=hints_now,
            truck_x_hints=truck_x_now,
            train_order=train_order_now,
            train_assignment_hints=train_assignment_now,
        )
    else:
        hints_now = set(warm_start.get("activation_hints") or ())
        truck_x_now = dict(warm_start.get("truck_x_hints") or {})
        train_assignment_now = dict(warm_start.get("train_assignment_hints") or {})
    obj_now, penalty_now, score_now, _st_now = _evaluate_routes(
        routes, data, static_inputs,
        activation_hints=hints_now,
        truck_x_hints=truck_x_now,
        train_order=train_order_now,
        train_assignment_hints=train_assignment_now,
    )
    best_routes = copy.deepcopy(routes)
    best_hints: Set[int] = set(hints_now)
    best_truck_x_hints: Dict[int, float] = dict(truck_x_now)
    best_train_order: List[int] = list(train_order_now)
    best_train_assignment_hints: Dict[int, int] = dict(train_assignment_now)
    best_obj = obj_now
    best_penalty = penalty_now
    best_score = score_now
    # (1) 温度基线：按 penalty_weight 自动缩放，使 penalty 一个单位违反的抖动
    # 在初始温度下有非零接受概率（大约 exp(-1) ≈ 0.37）。
    temperature_base = max(100.0, float(data.penalty_weight))
    temperature = temperature_base
    if warm_start is not None:
        temperature = temperature_base * max(1e-6, float(warm_start_temperature_frac))
    temperature_init = temperature
    cooling = 0.995
    iter_log: List[Dict[str, float]] = []
    # (2) 自适应 destroy 力度：基线降低到 1/8，并随温度线性缩小。
    remove_count_max = max(1, len(data.real_jobs) // 8)
    remove_count_min = 1
    remove_count = remove_count_max
    # (3) 停滞重启参数
    stagnation_limit = 200
    no_improve_count = 0
    reheat_factor = 2.0
    # 每轮 mapped-activation 翻转概率
    p_hint_flip = 0.3
    # 每轮集卡携带箱 x 位置扰动概率
    p_truck_x_flip = 0.5
    # 每轮列车服务顺序扰动概率
    p_train_order_flip = 0.35
    # 每轮任务-列车分配扰动概率
    p_train_assign_flip = 0.45

    destroy_ops = {
        "random": lambda r, order, assign: destroy_random(r, data, remove_count),
        "worst_time": lambda r, order, assign: destroy_worst_time(r, data, static_inputs, remove_count, train_order=order, train_assignment_hints=assign),
        "related": lambda r, order, assign: destroy_related(r, data, static_inputs, remove_count, train_order=order, train_assignment_hints=assign),
    }
    repair_ops = {
        "random_insert": lambda r, rem, order, assign: repair_random_insertion(r, rem, data),
        "greedy_insert": lambda r, rem, order, assign: repair_greedy_insertion(r, rem, data, static_inputs, train_order=order, train_assignment_hints=assign),
        "regret_insert": lambda r, rem, order, assign: repair_regret_insertion(r, rem, data, static_inputs, train_order=order, train_assignment_hints=assign),
    }
    destroy_weights = {k: 1.0 for k in destroy_ops.keys()}
    repair_weights = {k: 1.0 for k in repair_ops.keys()}
    destroy_scores = {k: 0.0 for k in destroy_ops.keys()}
    repair_scores = {k: 0.0 for k in repair_ops.keys()}
    destroy_counts = {k: 0 for k in destroy_ops.keys()}
    repair_counts = {k: 0 for k in repair_ops.keys()}
    rho = 0.2
    sigma_global_best = 8.0
    sigma_improve = 4.0
    sigma_accept = 1.0
    segment_length = 50

    if log_each_iteration:
        print(f"Iter 0: obj={obj_now:.3f}, penalty={penalty_now:.3f}, score={score_now:.3f}, best={best_score:.3f}")

    _t_start = time.time()
    _stopped_early = 0
    _ckpt_last = _t_start
    _ckpt_failed = False
    for it in range(1, iterations + 1):
        # (2) 按温度线性缩放 destroy 力度：温度高时大破坏、温度低时小微调。
        temp_ratio = min(1.0, max(0.0, temperature / max(temperature_base, 1e-9)))
        remove_count = max(remove_count_min, int(round(
            remove_count_min + (remove_count_max - remove_count_min) * temp_ratio
        )))
        destroy_name = _roulette_select(destroy_weights)
        repair_name = _roulette_select(repair_weights)
        cand_train_order: List[int] = list(train_order_now)
        if len(cand_train_order) > 1 and random.random() < p_train_order_flip:
            cand_train_order = _perturb_train_order(cand_train_order)
        cand_train_assignment: Dict[int, int] = dict(train_assignment_now)
        if train_assignable_jobs and data.real_train_ids and random.random() < p_train_assign_flip:
            j_assign = random.choice(train_assignable_jobs)
            if j_assign in cand_train_assignment and random.random() < 0.25:
                del cand_train_assignment[j_assign]
            else:
                candidates = [i for i in cand_train_order if i in data.real_train_ids]
                if candidates:
                    current_i = cand_train_assignment.get(j_assign)
                    other = [i for i in candidates if i != current_i]
                    cand_train_assignment[j_assign] = random.choice(other if other else candidates)
        partial_routes, removed_jobs = destroy_ops[destroy_name](routes, cand_train_order, cand_train_assignment)
        cand_routes = repair_ops[repair_name](partial_routes, removed_jobs, cand_train_order, cand_train_assignment)
        cand_routes = enforce_route_dependencies(cand_routes, data)
        cand_routes = polish_routes_for_early_start(cand_routes, data, static_inputs, train_order=cand_train_order)
        cand_routes = enforce_route_dependencies(cand_routes, data)
        # 候选 hints：以概率 p_hint_flip 翻转一个 flippable src 的激活状态
        cand_hints: Set[int] = set(hints_now)
        if flippable_src and random.random() < p_hint_flip:
            j_flip = random.choice(flippable_src)
            if j_flip in cand_hints:
                cand_hints.discard(j_flip)
            else:
                cand_hints.add(j_flip)
        cand_truck_x: Dict[int, float] = dict(truck_x_now)
        if dynamic_pickup_jobs and random.random() < p_truck_x_flip:
            j_move = random.choice(dynamic_pickup_jobs)
            allowed_x = _allowed_x_values_for_job(data, cand_routes, j_move)
            if allowed_x:
                cand_truck_x[j_move] = random.choice(allowed_x)
        if it % 1 == 0:
            cand_routes = front_block_local_search(
                cand_routes, data, static_inputs,
                block_size=5,
                activation_hints=cand_hints,
                truck_x_hints=cand_truck_x,
                train_order=cand_train_order,
                train_assignment_hints=cand_train_assignment,
            )

        cand_obj, cand_penalty, cand_score, cand_st = _evaluate_routes(
            cand_routes, data, static_inputs,
            activation_hints=cand_hints,
            truck_x_hints=cand_truck_x,
            train_order=cand_train_order,
            train_assignment_hints=cand_train_assignment,
        )

        # 去死锁修复：候选一旦落入死锁区（时间约束图含正权环），按列车服务顺序
        # 确定性重排以断环；仅当重排后 score 更优才采纳，避免误伤非死锁候选。
        if cand_st.deadlock:
            reordered = reorder_routes_by_train_order(
                cand_routes, data, cand_st.tra_by_job,
                _normalize_train_order(data, cand_train_order),
            )
            reordered = enforce_route_dependencies(reordered, data)
            r_obj, r_penalty, r_score, r_st = _evaluate_routes(
                reordered, data, static_inputs,
                activation_hints=cand_hints,
                truck_x_hints=cand_truck_x,
                train_order=cand_train_order,
                train_assignment_hints=cand_train_assignment,
            )
            if r_score + 1e-9 < cand_score:
                cand_routes = reordered
                cand_obj, cand_penalty, cand_score, cand_st = r_obj, r_penalty, r_score, r_st

        # (4) 分层接受准则：penalty 更小直接接受；penalty 相同再比 obj；
        # penalty 更大则退回原 score 模拟退火判定。这样可行域内的抖动
        # 不会被巨大的 penalty_weight 压制。
        if cand_penalty + 1e-9 < penalty_now:
            accept = True
        elif abs(cand_penalty - penalty_now) <= 1e-9:
            accept = cand_obj < obj_now
            if not accept:
                delta = cand_obj - obj_now
                prob = math.exp(min(0.0, -delta / max(temperature, 1e-9)))
                accept = random.random() < prob
        else:
            # delta 可能为负（penalty 更差但 score 更优），此时指数为正会让
            # math.exp 溢出；接受概率本就不应超过 1，故把指数夹到 <= 0。
            delta = cand_score - score_now
            prob = math.exp(min(0.0, -delta / max(temperature, 1e-9)))
            accept = random.random() < prob
        reward = 0.0
        if cand_score < best_score:
            reward = sigma_global_best
        elif cand_score < score_now:
            reward = sigma_improve
        elif accept:
            reward = sigma_accept
        destroy_scores[destroy_name] += reward
        repair_scores[repair_name] += reward
        destroy_counts[destroy_name] += 1
        repair_counts[repair_name] += 1

        if accept:
            routes = cand_routes
            hints_now = cand_hints
            truck_x_now = cand_truck_x
            train_order_now = cand_train_order
            train_assignment_now = cand_train_assignment
            obj_now = cand_obj
            penalty_now = cand_penalty
            score_now = cand_score
            if cand_score < best_score:
                best_obj = cand_obj
                best_penalty = cand_penalty
                best_score = cand_score
                best_routes = copy.deepcopy(cand_routes)
                best_hints = set(cand_hints)
                best_truck_x_hints = dict(cand_truck_x)
                best_train_order = list(cand_train_order)
                best_train_assignment_hints = dict(cand_train_assignment)
                no_improve_count = 0
            else:
                no_improve_count += 1
        else:
            no_improve_count += 1

        if it % segment_length == 0:
            for k in destroy_weights.keys():
                if destroy_counts[k] > 0:
                    avg = destroy_scores[k] / float(destroy_counts[k])
                    destroy_weights[k] = max(0.1, (1 - rho) * destroy_weights[k] + rho * avg)
                destroy_scores[k] = 0.0
                destroy_counts[k] = 0
            for k in repair_weights.keys():
                if repair_counts[k] > 0:
                    avg = repair_scores[k] / float(repair_counts[k])
                    repair_weights[k] = max(0.1, (1 - rho) * repair_weights[k] + rho * avg)
                repair_scores[k] = 0.0
                repair_counts[k] = 0

        temperature *= cooling
        # (3) 停滞重启：连续 stagnation_limit 轮 best_score 无改进，重置
        # 当前解为历史最优并升温，恢复邻域探索能力。
        if no_improve_count >= stagnation_limit:
            routes = copy.deepcopy(best_routes)
            hints_now = set(best_hints)
            truck_x_now = dict(best_truck_x_hints)
            train_order_now = list(best_train_order)
            train_assignment_now = dict(best_train_assignment_hints)
            obj_now = best_obj
            penalty_now = best_penalty
            score_now = best_score
            temperature = max(temperature * reheat_factor, temperature_base * 0.5)
            if warm_start is not None:
                # 重启升温的下限是 temperature_base*0.5，对预热来说那是直接跳回高温、
                # 把精修期毁掉。封顶到预热初温，保留升温语义但不越界。
                temperature = min(temperature, temperature_init)
            no_improve_count = 0
        iter_log.append({
            "iter": float(it),
            "obj": float(obj_now),
            "penalty": float(penalty_now),
            "score": float(score_now),
            "best_score": float(best_score),
            "destroy_op": float(list(destroy_ops.keys()).index(destroy_name)),
            "repair_op": float(list(repair_ops.keys()).index(repair_name)),
            # 墙钟时间戳与当前 remove_count：没这两项就无法判定“预算花在哪”。
            # 单次迭代成本在冷/预热下差十倍以上，而 remove_count 由温度推导，
            # 两者合起来才能解释轮数差异。
            "t": float(time.time() - _t_start),
            "remove_count": float(remove_count),
        })
        if log_each_iteration:
            print(f"Iter {it}: obj={obj_now:.3f}, penalty={penalty_now:.3f}, score={score_now:.3f}, best={best_score:.3f}")
        if checkpoint_path and (time.time() - _ckpt_last) >= checkpoint_every_s:
            _ckpt_last = time.time()
            try:
                with open(checkpoint_path, "wb") as _cf:
                    pickle.dump({
                        "iter": it,
                        "t": _ckpt_last - _t_start,
                        "best_score_fast": float(best_score),
                        "best_routes": best_routes,
                        "best_hints": best_hints,
                        "best_truck_x_hints": best_truck_x_hints,
                        "best_train_order": best_train_order,
                        "best_train_assignment_hints": best_train_assignment_hints,
                        "iteration_log": iter_log,
                    }, _cf)
            except Exception as _e:
                if not _ckpt_failed:
                    _ckpt_failed = True
                    print(f"[Checkpoint] 落盘失败，后续不再提示: {_e}")
        if time_budget_s > 0.0 and (time.time() - _t_start) >= time_budget_s:
            _stopped_early = it
            break

    # 一次性用原版 build_decision_variables 展开最优路径，得到与原实现严格一致的
    # 完整 DecisionVariables 供下游 print/export/兼容代码使用。
    best_vars = build_decision_variables(
        data, best_routes, static_inputs,
        activation_hints=best_hints,
        truck_x_hints=best_truck_x_hints,
        train_order=best_train_order,
        train_assignment_hints=best_train_assignment_hints,
    )
    best_obj = objective_value(data, best_vars)
    best_penalty = penalty_value(data, best_vars)
    best_score = best_obj + data.penalty_weight * best_penalty

    return {
        "best_obj": best_obj,
        "best_penalty": best_penalty,
        "best_score": best_score,
        "iteration_log": iter_log,
        "best_routes": best_routes,
        "best_vars": best_vars,
        "best_hints": best_hints,
        "best_truck_x_hints": best_truck_x_hints,
        "best_train_order": best_train_order,
        "best_train_assignment_hints": best_train_assignment_hints,
        "iterations_done": len(iter_log),
        "stopped_early_at": _stopped_early,
    }


def _format_transport(v: DecisionVariables, j: int) -> str:
    truck = "-"
    for n in sorted(v.pt.keys()):
        if v.p[(j, n)] == 1:
            truck = f"Truck {n}"
            break
    train = "-"
    for i in sorted(v.a.keys()):
        if v.tra[(j, i)] == 1:
            train = f"Train {i}"
            break
    return f"{truck}/{train}"


def _task_op_label(data: ProblemData, j: int) -> str:
    if j in data.mapped_jobs:
        return f"Task {j}-Op2"
    if j in data.real_jobs:
        return f"Task {j}-Op1"
    return f"Task {j}"


def print_sensitivity_like_schedule(data: ProblemData, result: Dict[str, object], solver_time_s: float):
    v: DecisionVariables = result["best_vars"]
    zone_map, crane_zones = get_crane_zones(data.num_cranes, data.l1x_size)
    _ = zone_map
    print("--- Detailed Crane Schedule ---")
    for q in data.cranes:
        zone = crane_zones.get(q, [])
        print(f"  Crane {q} (Zone: {zone}):")
        for j in result["best_routes"][q]:
            sx = int(round(v.pai_x[j]))
            sy = int(round(v.pai_y[j]))
            ex = int(round(v.rou_x[j]))
            ey = int(round(v.rou_y[j]))
            transport = _format_transport(v, j)
            task_label = _task_op_label(data, j)
            debug_info = ""
            if j in data.mapped_jobs:
                src = data.mapped_source_by_job.get(j)
                if src is not None:
                    gamma_val = int(v.gamma.get((src, j), 0))
                    s_val = int(v.s.get(src, 0))
                    debug_info = f", Debug: src={src}, gamma={gamma_val}, s[src]={s_val}"
            print(
                f"    {task_label}: Start={v.x[j]:.1f}, End={v.f[j]:.1f}, "
                f"Loc: ({sx},{sy})->({ex},{ey}), Transport: {transport}{debug_info}"
            )
    print("")
    print("  --- Mapped Task Debug ---")
    for j in data.mapped_jobs:
        if j not in data.jobs:
            continue
        src = data.mapped_source_by_job.get(j)
        if src is None:
            continue
        assigned_trains = [i for i in data.train_ids if v.tra.get((j, i), 0) == 1]
        assigned_trucks = [n for n in data.truck_ids if v.p.get((j, n), 0) == 1]
        print(
            f"    Mapped Task {j}: src={src}, gamma={int(v.gamma.get((src, j), 0))}, "
            f"s[src]={int(v.s.get(src, 0))}, trains={assigned_trains}, trucks={assigned_trucks}"
        )
    print("")
    print("  --- Train Capacity Debug ---")
    for i in data.real_train_ids:
        used = sum(v.tra.get((j, i), 0) for j in data.jobs)
        cap = v.tc.get(i, 0.0)
        print(f"    Train {i}: Used={used:.1f}, Capacity={cap:.1f}")
    print("")
    print("  --- Transport Schedule ---")
    print("  Trucks:")
    for n in sorted(data.truck_ids):
        print(f"    Truck {n}: Arrival={v.pt[n]:.1f}, Departure={v.o[n]:.1f}")
    print("  Trains:")
    for i in sorted(data.train_ids):
        print(f"    Train {i}: Arrival={v.a[i]:.1f}, Departure={v.d[i]:.1f}")
    print("  -------------------------------")
    print("")
    print("")
    print("=== Sensitivity Analysis Results ===")
    print("                    Scenario  w  Cranes  Objective  Raw Objective  Processing Time  Train Wait  Truck Wait  Container Dwell  Raw Container Dwell                   Zone Assignment  Solver Time (s)  Scenario Time (s)  Penalty  Feasible")
    processing_time = sum(v.f[j] - v.x[j] for j in data.real_jobs)
    train_wait = v.d[3] if 3 in v.d else 0.0
    truck_wait = sum(v.o[n] - v.pt[n] for n in data.truck_ids)
    
    container_dwell = 0.0
    for j_mapped in data.pickup_mapped_jobs:
        if j_mapped in data.jobs:
            src = data.mapped_source_by_job.get(j_mapped)
            if src is not None and src in data.jobs:
                if v.gamma.get((src, j_mapped), 0) == 1:
                    container_dwell += (v.x[j_mapped] - v.f[src])
                
    for j_mapped in data.train_task_mapped_jobs:
        if j_mapped in data.jobs:
            src = data.mapped_source_by_job.get(j_mapped)
            if src is not None and src in data.jobs:
                if v.gamma.get((src, j_mapped), 0) == 1:
                    container_dwell += (v.x[j_mapped] - v.f[src])
                
    for j in data.yard_train_jobs:
        if j in data.jobs:
            container_dwell += v.x[j]
            
    for j in data.yard_truck_jobs:
        if j in data.jobs:
            container_dwell += v.x[j]

    raw_objective = train_wait + processing_time + truck_wait + container_dwell

    # Penalty/Feasible 两列是补上的：原实现只打印 Objective，一张表无法区分可行解与
    # 不可行解——6723 那次输出就因此无法判定可行性，而 ALNS 是允许把带惩罚的解记成
    # best 的。penalty 直接从上面打印的这份 v 重算，保证表里的数字和 Detailed Crane
    # Schedule 展示的是同一个解；若与 result 记录值不符则显式标出，不让表里出现与调度
    # 不一致的数。两列追加在末尾，原有列位置不变，便于与历史输出逐列对照。
    penalty_now = penalty_value(data, v)
    _recorded = result.get("best_penalty")
    _mismatch = ""
    if _recorded is not None and abs(float(_recorded) - penalty_now) > 1e-6:
        _mismatch = f"  (!! result 记录 {float(_recorded):.1f}，与重算不符)"
    feasible = "Yes" if penalty_now <= 1e-9 else "No"

    print(
        f"Default_Weights_W=1_Cranes={data.num_cranes}  1       {data.num_cranes}      {result['best_obj']:.1f}          {raw_objective:.1f}             "
        f"{processing_time:.1f}        {train_wait:.1f}        {truck_wait:.1f}             {container_dwell:.1f}                 {container_dwell:.1f} "
        f"{crane_zones}         {solver_time_s:.6f}           {solver_time_s:.6f}        "
        f"{penalty_now:.1f}      {feasible}{_mismatch}"
    )


def export_convergence_curve(result: Dict[str, object], csv_path: str = "alns_convergence.csv", png_path: str = "alns_convergence.png"):
    logs = result.get("iteration_log", [])
    if len(logs) == 0:
        return
    df = pd.DataFrame(logs)
    df.to_csv(csv_path, index=False)
    try:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(10, 5))
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(df["iter"], df["score"], label="Current Score", linewidth=1.0)
        ax.plot(df["iter"], df["best_score"], label="Best Score", linewidth=1.5)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Score")
        ax.set_title("ALNS Convergence Curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path, dpi=20000)
        plt.close(fig)
        print(f"Convergence CSV saved to: {csv_path}")
        print(f"Convergence PNG saved to: {png_path}")
    except Exception:
        print(f"Convergence CSV saved to: {csv_path}")


if __name__ == "__main__":
    data = ProblemData()
    start_t = time.time()
    result = alns_solve(data)
    solver_time_s = time.time() - start_t
    print_sensitivity_like_schedule(data, result, solver_time_s)
    export_convergence_curve(result)
