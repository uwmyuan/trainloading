from dataclasses import dataclass, field, fields as dataclass_fields
from typing import Dict, List, Optional, Tuple
import argparse
import copy
import os
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@dataclass
class SchedulingData:
    num_cranes: int = 3
    jobs: Tuple[int, ...] = tuple(range(26))
    start_job: int = 0
    end_job: int = 8
    special_jobs: Tuple[int, ...] = (6, 7)
    big_m: float = 100.0
    transition_time: float = 1.0
    processing_time: float = 2.0
    l1x_size: int = 6
    l1y_size: int = 5
    n_size: int = 7
    empty_truck_ids: Tuple[int, ...] = (1,2,3,5,6,)
    i_size: int = 6
    train_start_id: int = 0
    train_end_id: int = 3
    empty_train_ids: Tuple[int, ...] = (2,4,)
    j_yard_train: Tuple[int, ...] = (1, 2, 9, 10, 11,12,13,14,15,16,17,18,21,)
    j_yard_truck: Tuple[int, ...] = (3,19,20,)
    j_pickup: Tuple[int, ...] = (4,24,)
    j_pickup_mapped: Tuple[int, ...] = (6,25,)
    j_train_task: Tuple[int, ...] = (5,22,)
    j_train_task_mapped: Tuple[int, ...] = (7,23,)
    cargo_path: str = "cargo.csv"
    pickup_path: str = "pickup.csv"
    train_capacity_path: str = "train_capacity.csv"
    alpha: float = 1.0
    beta: float = 1.0
    obj_w_proc_sum: float = 1.0
    obj_w_start_sum: float = 1.0
    obj_w_mapped_gap: float = 1.0
    obj_w_truck_stay: float = 1.0
    _pickup_task_by_truck: Dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _pickup_loaded: bool = field(default=False, init=False, repr=False)
    _pickup_arrival_by_truck: Dict[int, float] = field(default_factory=dict, init=False, repr=False)
    _pickup_arrival_loaded: bool = field(default=False, init=False, repr=False)
    _train_task_by_train: Dict[int, int] = field(default_factory=dict, init=False, repr=False)
    _train_task_loaded: bool = field(default=False, init=False, repr=False)

    @property
    def real_jobs(self) -> List[int]:
        return [j for j in self.jobs if j not in {self.start_job, self.end_job}]

    @property
    def train_ids(self) -> List[int]:
        return list(range(self.i_size))

    @property
    def real_train_ids(self) -> List[int]:
        return [i for i in self.train_ids if i not in {self.train_start_id, self.train_end_id}]

    @property
    def empty_real_train_ids(self) -> List[int]:
        empty_set = set(self.empty_train_ids)
        return [i for i in self.real_train_ids if i in empty_set]

    @property
    def truck_ids(self) -> List[int]:
        return list(range(self.n_size))

    @property
    def empty_real_truck_ids(self) -> List[int]:
        empty_set = set(self.empty_truck_ids)
        return [n for n in self.truck_ids if n in empty_set]

    @property
    def loaded_pickup_task_map(self) -> Dict[int, int]:
        return {
            n: task
            for n, task in self.pickup_task_by_truck.items()
            if n in self.truck_ids and task in self.jobs
        }

    @property
    def loaded_truck_ids(self) -> List[int]:
        return [n for n in self.truck_ids if n in self.loaded_pickup_task_map]

    @property
    def loaded_pickup_jobs(self) -> List[int]:
        return sorted({task for task in self.loaded_pickup_task_map.values() if task in self.jobs})

    @property
    def pickup_active_jobs(self) -> List[int]:
        return self.loaded_pickup_jobs if len(self.loaded_pickup_jobs) > 0 else self.pickup_jobs

    @property
    def loaded_train_task_map(self) -> Dict[int, int]:
        return {
            i: task
            for i, task in self.train_task_by_train.items()
            if i in self.real_train_ids and task in self.jobs
        }

    @property
    def loaded_real_train_ids(self) -> List[int]:
        return [i for i in self.real_train_ids if i in self.loaded_train_task_map]

    @property
    def cons17_jobs(self) -> List[int]:
        excluded = {self.start_job, self.end_job} | set(self.pickup_mapped_jobs) | set(self.train_task_mapped_jobs)
        return [j for j in self.jobs if j not in excluded]

    @property
    def yard_truck_jobs(self) -> List[int]:
        yard_set = set(self.j_yard_truck)
        return [j for j in self.jobs if j in yard_set]

    @property
    def truck_jobs(self) -> List[int]:
        truck_set = set(self.j_yard_truck) | set(self.pickup_active_jobs) | set(self.train_task_jobs) | set(self.train_task_mapped_jobs)
        return [j for j in self.jobs if j in truck_set]

    @property
    def truck_finish_jobs(self) -> List[int]:
        finish_set = set(self.j_yard_truck) | set(self.train_task_jobs) | set(self.train_task_mapped_jobs)
        return [j for j in self.jobs if j in finish_set]

    @property
    def truck_priority_jobs(self) -> List[int]:
        pickup_priority = self.pickup_active_jobs
        priority = [j for j in pickup_priority if j in self.jobs]
        priority.extend([j for j in self.train_task_jobs if j in self.jobs])
        priority.extend(self.yard_truck_jobs)
        priority.extend([j for j in self.train_task_mapped_jobs if j in self.jobs])
        return priority

    @property
    def pickup_jobs(self) -> List[int]:
        pickup_set = set(self.j_pickup)
        return [j for j in self.jobs if j in pickup_set]

    @property
    def pickup_mapped_jobs(self) -> List[int]:
        mapped_set = set(self.j_pickup_mapped)
        return [j for j in self.jobs if j in mapped_set]

    @property
    def pickup_pairs(self) -> List[Tuple[int, int]]:
        pairs = []
        for src, dst in zip(self.j_pickup, self.j_pickup_mapped):
            if src in self.jobs and dst in self.jobs:
                pairs.append((src, dst))
        return pairs

    @property
    def pickup_source_by_mapped(self) -> Dict[int, int]:
        return {dst: src for src, dst in self.pickup_pairs}

    @property
    def pickup_task_by_truck(self) -> Dict[int, int]:
        if not self._pickup_loaded:
            self._pickup_task_by_truck = load_pickup_task_assignments(self.n_size, self.pickup_path)
            self._pickup_loaded = True
        return self._pickup_task_by_truck

    @property
    def pickup_arrival_by_truck(self) -> Dict[int, float]:
        if not self._pickup_arrival_loaded:
            self._pickup_arrival_by_truck = load_pickup_arrival_times(self.n_size, self.pickup_path)
            self._pickup_arrival_loaded = True
        return self._pickup_arrival_by_truck

    @property
    def train_task_jobs(self) -> List[int]:
        task_set = set(self.j_train_task)
        return [j for j in self.jobs if j in task_set]

    @property
    def train_task_mapped_jobs(self) -> List[int]:
        mapped_set = set(self.j_train_task_mapped)
        return [j for j in self.jobs if j in mapped_set]

    @property
    def train_task_pairs(self) -> List[Tuple[int, int]]:
        pairs = []
        for src, dst in zip(self.j_train_task, self.j_train_task_mapped):
            if src in self.jobs and dst in self.jobs:
                pairs.append((src, dst))
        return pairs

    @property
    def train_task_source_by_mapped(self) -> Dict[int, int]:
        return {dst: src for src, dst in self.train_task_pairs}

    @property
    def train_task_by_train(self) -> Dict[int, int]:
        if not self._train_task_loaded:
            self._train_task_by_train = load_train_task_assignments(self.i_size, self.train_capacity_path)
            self._train_task_loaded = True
        return self._train_task_by_train


def get_crane_zones(num_cranes: int, total_width: int = 6) -> Dict[int, List[int]]:
    base_width = total_width // num_cranes
    remainder = total_width % num_cranes
    widths = [base_width] * num_cranes
    for i in range(remainder):
        widths[i] += 1
    zones = {q: [] for q in range(num_cranes)}
    idx = 0
    for q in range(num_cranes):
        for _ in range(widths[q]):
            zones[q].append(idx)
            idx += 1
    return zones


def load_task_locations(jobs: Tuple[int, ...], cargo_path: str = "cargo.csv") -> Dict[int, Tuple[int, int]]:
    loc = {}
    try:
        data = np.genfromtxt(cargo_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.ndim == 0:
            data = np.array([data], dtype=data.dtype)
        for row in data:
            j = int(row["j"])
            if j in jobs:
                loc[j] = (int(row["h1"]), int(row["h2"]))
    except Exception:
        pass
    return loc


def load_train_capacity(
    i_size: int,
    capacity_path: str = "train_capacity.csv",
    train_start_id: int = 0,
    train_end_id: int = 3,
) -> np.ndarray:
    tc = np.zeros(i_size, dtype=np.float32)
    try:
        data = np.genfromtxt(capacity_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.ndim == 0:
            data = np.array([data], dtype=data.dtype)
        for row in data:
            i = int(row["i"])
            if 0 <= i < i_size:
                tc[i] = float(row["capacity"])
    except Exception:
        for i in range(i_size):
            if i not in {train_start_id, train_end_id}:
                tc[i] = 999.0
    return tc


def load_train_task_assignments(i_size: int, capacity_path: str = "train_capacity.csv") -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    try:
        data = np.genfromtxt(capacity_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.ndim == 0:
            data = np.array([data], dtype=data.dtype)
        for row in data:
            train_id_raw = row["i"]
            task_raw = row["task"]
            task_text = str(task_raw).strip()
            if task_text == "" or task_text.lower() == "nan":
                continue
            try:
                train_id = int(train_id_raw)
                task_id = int(float(task_raw))
            except Exception:
                continue
            if 0 <= train_id < i_size:
                mapping[train_id] = task_id
    except Exception:
        pass
    return mapping


def load_pickup_task_assignments(n_size: int, pickup_path: str = "pickup.csv") -> Dict[int, int]:
    mapping: Dict[int, int] = {}
    try:
        data = np.genfromtxt(pickup_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.ndim == 0:
            data = np.array([data], dtype=data.dtype)
        for row in data:
            truck_id_raw = row["i"]
            task_raw = row["task"]
            task_text = str(task_raw).strip()
            if task_text == "" or task_text.lower() == "nan":
                continue
            try:
                truck_id = int(truck_id_raw)
                task_id = int(float(task_raw))
            except Exception:
                continue
            if 0 <= truck_id < n_size:
                mapping[truck_id] = task_id
    except Exception:
        pass
    return mapping


def load_pickup_arrival_times(n_size: int, pickup_path: str = "pickup.csv") -> Dict[int, float]:
    mapping: Dict[int, float] = {}
    try:
        data = np.genfromtxt(pickup_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
        if data.ndim == 0:
            data = np.array([data], dtype=data.dtype)
        for row in data:
            truck_id_raw = row["i"]
            arr_raw = row["arr"]
            arr_text = str(arr_raw).strip()
            if arr_text == "" or arr_text.lower() == "nan":
                continue
            try:
                truck_id = int(truck_id_raw)
                arr_time = float(arr_raw)
            except Exception:
                continue
            if 0 <= truck_id < n_size:
                mapping[truck_id] = arr_time
    except Exception:
        pass
    return mapping


@dataclass
class AuxState:
    pai0: np.ndarray
    pai: np.ndarray
    rou: np.ndarray
    p: np.ndarray
    tra: np.ndarray
    s: np.ndarray
    gamma: np.ndarray
    pl_var: np.ndarray
    tc: np.ndarray
    pt: np.ndarray
    o: np.ndarray
    k: np.ndarray
    a: np.ndarray
    d: np.ndarray
    z1: np.ndarray
    z2: np.ndarray
    z3: np.ndarray
    z4: np.ndarray
    pai_x: np.ndarray
    pai_y: np.ndarray
    rou_x: np.ndarray
    rou_y: np.ndarray


def serialize_aux_state(aux: AuxState) -> Dict[str, np.ndarray]:
    payload: Dict[str, np.ndarray] = {}
    for f in dataclass_fields(AuxState):
        payload[f.name] = np.array(getattr(aux, f.name), copy=True)
    return payload


def deserialize_aux_state(payload: Dict[str, np.ndarray]) -> AuxState:
    aux_kwargs: Dict[str, np.ndarray] = {}
    for f in dataclass_fields(AuxState):
        if f.name not in payload:
            raise KeyError(f"aux payload missing field {f.name}")
        aux_kwargs[f.name] = np.array(payload[f.name], copy=True)
    return AuxState(**aux_kwargs)


def _location_value_from_one_hot(one_hot_2d: np.ndarray, axis: str) -> float:
    idx = np.argwhere(one_hot_2d > 0.5)
    if idx.size == 0:
        return 1.0
    x_idx, y_idx = int(idx[0, 0]), int(idx[0, 1])
    return float(x_idx + 1 if axis == "x" else y_idx + 1)


def _set_job_location(one_hot_3d: np.ndarray, j: int, x_idx: int, y_idx: int):
    one_hot_3d[j, :, :] = 0
    one_hot_3d[j, x_idx, y_idx] = 1


def refresh_transport_state(aux: AuxState, data: SchedulingData, x_decision: Dict[int, int] = None) -> None:
    max_j = max(data.jobs) + 1
    pickup_task_by_truck = data.loaded_pickup_task_map
    non_empty_candidates = [n for n in data.truck_ids if n not in set(data.empty_real_truck_ids)]
    if len(data.loaded_truck_ids) > 0:
        fallback_candidates = data.loaded_truck_ids
    elif len(non_empty_candidates) > 0:
        fallback_candidates = non_empty_candidates
    else:
        fallback_candidates = data.truck_ids
    fallback_truck = int(np.random.choice(fallback_candidates)) if len(fallback_candidates) > 0 else 0
    pickup_jobs_active = data.pickup_active_jobs
    for j_pickup in pickup_jobs_active:
        if j_pickup >= max_j or data.n_size <= 0:
            continue
        target_truck = None
        for n, task in pickup_task_by_truck.items():
            if task == j_pickup and 0 <= n < data.n_size:
                target_truck = n
                break
        aux.p[j_pickup, :] = 0
        if target_truck is not None:
            aux.p[j_pickup, target_truck] = 1
        else:
            aux.p[j_pickup, fallback_truck] = 1
    for j in data.truck_jobs:
        if j < max_j:
            row = aux.p[j, :]
            if float(np.sum(row > 0.5)) > 1.0:
                active = np.where(row > 0.5)[0].tolist()
                keep = int(np.random.choice(active))
                aux.p[j, :] = 0
                aux.p[j, keep] = 1
    aux.s[:] = 0
    tra_targets = data.real_train_ids
    for j_pickup in pickup_jobs_active:
        if j_pickup >= max_j:
            continue
        tra_sum_pickup = float(np.sum(aux.tra[j_pickup, tra_targets])) if len(tra_targets) > 0 else 0.0
        aux.s[j_pickup] = float(np.clip(1.0 - tra_sum_pickup, 0.0, 1.0))
    for j_train in data.train_task_jobs:
        if j_train >= max_j:
            continue
        p_sum_train = float(np.sum(aux.p[j_train, :]))
        aux.s[j_train] = float(np.clip(1.0 - p_sum_train, 0.0, 1.0))

    aux.gamma[:, :] = 0
    for src, dst in data.pickup_pairs:
        if src < max_j and dst < max_j:
            aux.gamma[src, dst] = aux.s[src]
    for src, dst in data.train_task_pairs:
        if src < max_j and dst < max_j:
            aux.gamma[src, dst] = aux.s[src]

    for pair_idx, (src, dst) in enumerate(data.pickup_pairs):
        if dst < max_j and len(tra_targets) > 0:
            aux.tra[dst, :] = 0
            if aux.s[src] > 0.5:
                src_assigned = [i for i in tra_targets if aux.tra[src, i] > 0.5]
                if len(src_assigned) > 0:
                    target_train = int(np.random.choice(src_assigned))
                else:
                    tra_loads = {i: float(np.sum(aux.tra[:, i])) for i in tra_targets}
                    min_load = min(tra_loads.values())
                    best_trains = [i for i in tra_targets if tra_loads[i] == min_load]
                    target_train = int(np.random.choice(best_trains))
                aux.tra[dst, target_train] = 1
    for pair_idx, (src, dst) in enumerate(data.train_task_pairs):
        if dst < max_j:
            aux.p[dst, :] = 0
            if aux.s[src] > 0.5 and data.n_size > 0:
                empty_pool = data.empty_real_truck_ids if len(data.empty_real_truck_ids) > 0 else list(range(data.n_size))
                pool_loads = {n: float(np.sum(aux.p[:, n])) for n in empty_pool}
                min_load = min(pool_loads.values())
                best_trucks = [n for n in empty_pool if pool_loads[n] == min_load]
                empty_target = int(np.random.choice(best_trucks))
                aux.p[dst, empty_target] = 1
    if data.n_size > 0:
        for j_truck in data.yard_truck_jobs:
            if j_truck >= max_j:
                continue
            aux.p[j_truck, :] = 0
            occupied = np.zeros(data.n_size, dtype=np.float32)
            for j_fix in data.truck_jobs:
                if j_fix < max_j and j_fix != j_truck:
                    occupied = np.maximum(occupied, aux.p[j_fix, :])
            free = [n for n in range(data.n_size) if occupied[n] < 0.5]
            if len(free) > 0:
                aux.p[j_truck, int(np.random.choice(free))] = 1
            else:
                truck_loads = {n: float(np.sum(aux.p[:, n])) for n in range(data.n_size)}
                min_load = min(truck_loads.values())
                best_trucks = [n for n in range(data.n_size) if truck_loads[n] == min_load]
                aux.p[j_truck, int(np.random.choice(best_trucks))] = 1

    aux.pai[:, :, :] = np.copy(aux.pai0)
    aux.rou[:, :, :] = np.copy(aux.pai)
    crane_zones = get_crane_zones(data.num_cranes, total_width=data.l1x_size)
    zone_map = {}
    for q, xs in crane_zones.items():
        for x in xs:
            zone_map[x] = q
    job_fixed_zone = {}
    for j in data.jobs:
        init_xy = np.argwhere(aux.pai0[j] > 0.5)
        if init_xy.size > 0:
            init_x = int(init_xy[0, 0])
            fixed_q = zone_map.get(init_x)
            if fixed_q is not None:
                job_fixed_zone[j] = fixed_q
    for j in data.jobs:
        base_xy = np.argwhere(aux.pai[j] > 0.5)
        if base_xy.size == 0:
            x_idx, y_idx = 0, 0
        else:
            x_idx, y_idx = int(base_xy[0, 0]), int(base_xy[0, 1])
        if x_decision is not None and j in x_decision:
            x_idx = int(np.clip(x_decision[j], 0, data.l1x_size - 1))
        fixed_q = job_fixed_zone.get(j)
        if fixed_q is not None:
            allowed_x = crane_zones.get(fixed_q, [])
            if len(allowed_x) > 0:
                x_idx = int(np.clip(x_idx, min(allowed_x), max(allowed_x)))
        tra_sum_j = float(np.sum(aux.tra[j, :])) if j < aux.tra.shape[0] else 0.0
        p_sum_j = float(np.sum(aux.p[j, :])) if j < aux.p.shape[0] else 0.0
        if j in data.j_yard_train:
            y_idx = 4
        if j in data.yard_truck_jobs:
            y_idx = 0
        if j in pickup_jobs_active and tra_sum_j > 0.5:
            y_idx = 4
        if j in data.train_task_jobs and p_sum_j > 0.5:
            y_idx = 0
        if j in pickup_jobs_active and aux.s[j] > 0.5:
            y_idx = int(np.clip(y_idx, 1, 3))
        if j in data.train_task_jobs and aux.s[j] > 0.5:
            y_idx = int(np.clip(y_idx, 1, 3))
        pickup_src = data.pickup_source_by_mapped.get(j)
        if pickup_src is not None and aux.gamma[pickup_src, j] > 0.5:
            y_idx = 4
        train_src = data.train_task_source_by_mapped.get(j)
        if train_src is not None and aux.gamma[train_src, j] > 0.5:
            y_idx = 0
        _set_job_location(aux.rou, j, x_idx, y_idx)

    for src, dst in data.pickup_pairs:
        aux.pai[dst, :, :] = aux.rou[src, :, :]
    for src, dst in data.train_task_pairs:
        aux.pai[dst, :, :] = aux.rou[src, :, :]

    aux.pai_x[:] = 0
    aux.pai_y[:] = 0
    aux.rou_x[:] = 0
    aux.rou_y[:] = 0
    for j in data.jobs:
        aux.pai_x[j] = _location_value_from_one_hot(aux.pai[j], "x")
        aux.pai_y[j] = _location_value_from_one_hot(aux.pai[j], "y")
        aux.rou_x[j] = _location_value_from_one_hot(aux.rou[j], "x")
        aux.rou_y[j] = _location_value_from_one_hot(aux.rou[j], "y")

    aux.z1[:, :] = 0
    aux.z2[:, :] = 0
    aux.z3[:] = 0
    aux.z4[:] = 0
    job_idx = np.array(data.jobs, dtype=int)
    aux.z3[job_idx] = np.abs(aux.pai_x[job_idx] - aux.rou_x[job_idx])
    aux.z4[job_idx] = np.abs(aux.pai_y[job_idx] - aux.rou_y[job_idx])
    aux.z1[np.ix_(job_idx, job_idx)] = np.abs(aux.pai_x[job_idx][None, :] - aux.rou_x[job_idx][:, None])
    aux.z2[np.ix_(job_idx, job_idx)] = np.abs(aux.pai_y[job_idx][None, :] - aux.rou_y[job_idx][:, None])


def build_aux_state(data: SchedulingData) -> AuxState:
    max_j = max(data.jobs) + 1
    pai = np.zeros((max_j, data.l1x_size, data.l1y_size), dtype=np.float32)
    cargo_loc = load_task_locations(data.jobs, data.cargo_path)
    for src, dst in data.pickup_pairs:
        if src in cargo_loc and dst not in cargo_loc:
            cargo_loc[dst] = cargo_loc[src]
    for src, dst in data.train_task_pairs:
        if src in cargo_loc and dst not in cargo_loc:
            cargo_loc[dst] = cargo_loc[src]
    cargo_loc.setdefault(data.start_job, (0, 0))
    cargo_loc.setdefault(data.end_job, (0, 0))
    for j in data.jobs:
        x0, y0 = cargo_loc.get(j, (0, 0))
        x0 = int(np.clip(x0, 0, data.l1x_size - 1))
        y0 = int(np.clip(y0, 0, data.l1y_size - 1))
        pai[j, x0, y0] = 1

    rou = np.copy(pai)
    p = np.zeros((max_j, data.n_size), dtype=np.float32)
    tra = np.zeros((max_j, data.i_size), dtype=np.float32)
    s = np.zeros(max_j, dtype=np.float32)
    gamma = np.zeros((max_j, max_j), dtype=np.float32)
    pl_var = np.zeros((data.n_size, data.l1x_size), dtype=np.float32)
    tc = load_train_capacity(
        data.i_size,
        data.train_capacity_path,
        train_start_id=data.train_start_id,
        train_end_id=data.train_end_id,
    )
    pt = np.zeros(data.n_size, dtype=np.float32)
    o = np.zeros(data.n_size, dtype=np.float32)
    k = np.zeros((data.i_size, data.i_size), dtype=np.float32)
    a = np.zeros(data.i_size, dtype=np.float32)
    d = np.zeros(data.i_size, dtype=np.float32)

    truck_x_idx = [min(data.l1x_size - 1, 2 + n) for n in range(data.n_size)]
    for n in range(data.n_size):
        pl_var[n, truck_x_idx[n]] = 1

    if data.i_size > 0:
        a[0] = 1
        d[0] = 1

    pai_x = np.zeros(max_j, dtype=np.float32)
    pai_y = np.zeros(max_j, dtype=np.float32)
    rou_x = np.zeros(max_j, dtype=np.float32)
    rou_y = np.zeros(max_j, dtype=np.float32)
    z1 = np.zeros((max_j, max_j), dtype=np.float32)
    z2 = np.zeros((max_j, max_j), dtype=np.float32)
    z3 = np.zeros(max_j, dtype=np.float32)
    z4 = np.zeros(max_j, dtype=np.float32)

    aux = AuxState(
        pai0=np.copy(pai),
        pai=np.copy(pai),
        rou=rou,
        p=p,
        tra=tra,
        s=s,
        gamma=gamma,
        pl_var=pl_var,
        tc=tc,
        pt=pt,
        o=o,
        k=k,
        a=a,
        d=d,
        z1=z1,
        z2=z2,
        z3=z3,
        z4=z4,
        pai_x=pai_x,
        pai_y=pai_y,
        rou_x=rou_x,
        rou_y=rou_y,
    )
    refresh_transport_state(aux, data)
    return aux


def build_h_from_action(
    assign_choice: np.ndarray,
    priority_score: np.ndarray,
    data: SchedulingData,
    aux: AuxState,
) -> np.ndarray:
    assign_choice = sanitize_assign_choice(assign_choice, aux, data)
    num_q = data.num_cranes
    max_j = max(data.jobs) + 1
    h = np.zeros((num_q, max_j, max_j), dtype=np.int64)
    crane_routes: Dict[int, List[int]] = {q: [] for q in range(num_q)}
    real_jobs = data.real_jobs
    for idx, j in enumerate(real_jobs):
        q = int(assign_choice[idx]) if idx < len(assign_choice) else 0
        q = int(np.clip(q, 0, num_q - 1))
        crane_routes[q].append(j)
    for q in range(num_q):
        crane_routes[q].sort(key=lambda j: priority_score[real_jobs.index(j)], reverse=True)
        route = [data.start_job] + crane_routes[q] + [data.end_job]
        for a, b in zip(route[:-1], route[1:]):
            h[q, a, b] = 1
    return h


def build_h_from_routes(crane_routes: Dict[int, List[int]], data: SchedulingData) -> np.ndarray:
    num_q = data.num_cranes
    max_j = max(data.jobs) + 1
    h = np.zeros((num_q, max_j, max_j), dtype=np.int64)
    for q in range(num_q):
        route = [data.start_job] + list(crane_routes.get(q, [])) + [data.end_job]
        for a, b in zip(route[:-1], route[1:]):
            h[q, a, b] = 1
    return h


def build_assignment_mask(aux: AuxState, data: SchedulingData) -> np.ndarray:
    num_q = data.num_cranes
    mask = np.zeros((len(data.real_jobs), num_q), dtype=bool)
    crane_zones = get_crane_zones(data.num_cranes, total_width=data.l1x_size)
    zone_map = {}
    for q, xs in crane_zones.items():
        for x in xs:
            zone_map[x] = q
    for idx, j in enumerate(data.real_jobs):
        ox = int(np.clip(max(0.0, float(aux.pai_x[j]) - 1.0), 0, data.l1x_size - 1))
        dx = int(np.clip(max(0.0, float(aux.rou_x[j]) - 1.0), 0, data.l1x_size - 1))
        costs = []
        for q in range(num_q):
            allowed = set(crane_zones.get(q, []))
            valid_origin = 1.0 if ox in allowed else 0.0
            valid_dest = 1.0 if dx in allowed else 0.0
            cost = (1.0 - valid_origin) + (1.0 - valid_dest)
            q_origin = zone_map.get(ox, q)
            q_dest = zone_map.get(dx, q)
            area_assign_cost = (1.0 if q_origin != q else 0.0) + (1.0 if q_dest != q else 0.0)
            costs.append(cost + area_assign_cost)
        best_cost = min(costs) if len(costs) > 0 else 0.0
        for q, total_cost in enumerate(costs):
            if total_cost <= best_cost + 1e-8:
                mask[idx, q] = True
        if not np.any(mask[idx]):
            mask[idx, :] = True
    return mask


def sanitize_assign_choice(assign_choice: np.ndarray, aux: AuxState, data: SchedulingData) -> np.ndarray:
    mask = build_assignment_mask(aux, data)
    crane_zones = get_crane_zones(data.num_cranes, total_width=data.l1x_size)
    zone_map = {}
    for q, xs in crane_zones.items():
        for x in xs:
            zone_map[x] = q
    safe_choice = np.zeros(len(data.real_jobs), dtype=np.int64)
    assign_choice_arr = np.asarray(assign_choice, dtype=np.int64) if len(np.asarray(assign_choice).shape) > 0 else np.array([], dtype=np.int64)
    for idx, j in enumerate(data.real_jobs):
        preferred_x = int(np.clip(max(0.0, float(aux.pai_x[j]) - 1.0), 0, data.l1x_size - 1))
        preferred_q = int(zone_map.get(preferred_x, 0))
        chosen_q = int(assign_choice_arr[idx]) if idx < len(assign_choice_arr) else preferred_q
        chosen_q = int(np.clip(chosen_q, 0, data.num_cranes - 1))
        if mask[idx, chosen_q]:
            safe_choice[idx] = chosen_q
        elif mask[idx, preferred_q]:
            safe_choice[idx] = preferred_q
        else:
            feasible = np.where(mask[idx])[0]
            safe_choice[idx] = int(feasible[0]) if len(feasible) > 0 else preferred_q
    return safe_choice


def build_x_mask(aux: AuxState, data: SchedulingData) -> np.ndarray:
    mask = np.zeros((len(data.real_jobs), data.l1x_size), dtype=bool)
    crane_zones = get_crane_zones(data.num_cranes, total_width=data.l1x_size)
    zone_map = {}
    for q, xs in crane_zones.items():
        for x in xs:
            zone_map[x] = q
    for idx, j in enumerate(data.real_jobs):
        preferred_x = int(np.clip(max(0.0, float(aux.pai_x[j]) - 1.0), 0, data.l1x_size - 1))
        preferred_q = zone_map.get(preferred_x)
        if preferred_q is not None:
            allowed_x = crane_zones.get(preferred_q, [])
            for x in allowed_x:
                if 0 <= x < data.l1x_size:
                    mask[idx, x] = True
        if not np.any(mask[idx]):
            mask[idx, :] = True
    return mask


def sanitize_x_choice(x_choice: np.ndarray, aux: AuxState, data: SchedulingData) -> np.ndarray:
    x_mask = build_x_mask(aux, data)
    x_choice_arr = np.asarray(x_choice, dtype=np.int64).reshape(-1) if np.asarray(x_choice).ndim > 0 else np.array([], dtype=np.int64)
    safe_choice = np.zeros(len(data.real_jobs), dtype=np.int64)
    for idx, j in enumerate(data.real_jobs):
        preferred_x = int(np.clip(max(0.0, float(aux.pai_x[j]) - 1.0), 0, data.l1x_size - 1))
        chosen_x = int(x_choice_arr[idx]) if idx < len(x_choice_arr) else preferred_x
        chosen_x = int(np.clip(chosen_x, 0, data.l1x_size - 1))
        if x_mask[idx, chosen_x]:
            safe_choice[idx] = chosen_x
        elif x_mask[idx, preferred_x]:
            safe_choice[idx] = preferred_x
        else:
            feasible = np.where(x_mask[idx])[0]
            safe_choice[idx] = int(feasible[0]) if len(feasible) > 0 else preferred_x
    return safe_choice


def repair_h_by_area(h: np.ndarray, aux: AuxState, data: SchedulingData) -> np.ndarray:
    repaired = np.zeros_like(h)
    tasks_by_crane = extract_crane_tasks(h, data)
    job_to_crane = {}
    for q, jobs in tasks_by_crane.items():
        for j in jobs:
            job_to_crane[j] = q

    crane_zones = get_crane_zones(data.num_cranes, total_width=data.l1x_size)
    zone_map = {}
    for q, xs in crane_zones.items():
        for x in xs:
            zone_map[x] = q

    moved = {q: [] for q in range(data.num_cranes)}
    for j in data.real_jobs:
        current_q = job_to_crane.get(j, 0)
        current_cost = float("inf")
        best_q = current_q
        best_cost = float("inf")
        for q in range(data.num_cranes):
            allowed = set(crane_zones.get(q, []))
            if len(allowed) == 0:
                continue
            ox = int(aux.pai_x[j] - 1)
            dx = int(aux.rou_x[j] - 1)
            valid_origin = 1.0 if ox in allowed else 0.0
            valid_dest = 1.0 if dx in allowed else 0.0
            cost = (1.0 - valid_origin) + (1.0 - valid_dest)
            q_origin = zone_map.get(ox, q)
            q_dest = zone_map.get(dx, q)
            area_assign_cost = (1.0 if q_origin != q else 0.0) + (1.0 if q_dest != q else 0.0)
            total_cost = cost + area_assign_cost
            if q == current_q:
                current_cost = total_cost
            if total_cost < best_cost:
                best_cost = total_cost
                best_q = q
        chosen_q = best_q if best_cost < current_cost else current_q
        moved[chosen_q].append(j)

    old_order = {j: idx for q in range(data.num_cranes) for idx, j in enumerate(tasks_by_crane.get(q, []))}
    for q in range(data.num_cranes):
        moved[q].sort(key=lambda j: old_order.get(j, 10**9))
        route = [data.start_job] + moved[q] + [data.end_job]
        for a, b in zip(route[:-1], route[1:]):
            repaired[q, a, b] = 1
    return repaired


def apply_transport_action(base_aux: AuxState, tra_choice, p_choice, data: SchedulingData) -> AuxState:
    aux = copy.deepcopy(base_aux)
    aux.tra[:, :] = 0
    aux.p[:, :] = 0
    tra_targets = data.real_train_ids
    pickup_jobs_active = data.pickup_active_jobs
    if len(pickup_jobs_active) > 0 and len(tra_targets) > 0:
        tra_arr = np.asarray(tra_choice)
        if tra_arr.ndim == 0:
            tra_scalar = int(tra_arr.item())
            if tra_scalar < len(tra_targets):
                tra_start = tra_scalar % len(tra_targets)
                for idx, j_pickup in enumerate(pickup_jobs_active):
                    target_train = tra_targets[(tra_start + idx) % len(tra_targets)]
                    aux.tra[j_pickup, target_train] = 1
        else:
            tra_flat = tra_arr.astype(np.int64).reshape(-1)
            none_idx = len(tra_targets)
            for idx, j_pickup in enumerate(pickup_jobs_active):
                choice = int(tra_flat[idx]) if idx < len(tra_flat) else none_idx
                if 0 <= choice < len(tra_targets):
                    aux.tra[j_pickup, tra_targets[choice]] = 1
    if len(data.train_task_jobs) > 0 and data.n_size > 0:
        preferred_trucks = list(data.empty_real_truck_ids) if len(data.empty_real_truck_ids) > 0 else list(data.truck_ids)
        if len(preferred_trucks) == 0:
            preferred_trucks = list(range(data.n_size))
        p_arr = np.asarray(p_choice)
        if p_arr.ndim == 0:
            p_scalar = int(p_arr.item())
            assign_to_truck = p_scalar > 0
            if assign_to_truck and len(preferred_trucks) > 0:
                truck_start = (p_scalar - 1) % len(preferred_trucks)
                for idx, j_train in enumerate(data.train_task_jobs):
                    target_truck = preferred_trucks[(truck_start + idx) % len(preferred_trucks)]
                    aux.p[j_train, target_truck] = 1
        else:
            p_flat = p_arr.astype(np.int64).reshape(-1)
            for idx, j_train in enumerate(data.train_task_jobs):
                choice = int(p_flat[idx]) if idx < len(p_flat) else 0
                truck_slot = choice - 1
                if 0 <= truck_slot < len(preferred_trucks):
                    aux.p[j_train, preferred_trucks[truck_slot]] = 1
    refresh_transport_state(aux, data)
    return aux


def apply_x_action(base_aux: AuxState, x_choice: np.ndarray, data: SchedulingData) -> AuxState:
    aux = copy.deepcopy(base_aux)
    safe_x_choice = sanitize_x_choice(x_choice, aux, data)
    x_decision = {}
    for idx, j in enumerate(data.real_jobs):
        if idx < len(safe_x_choice):
            x_decision[j] = int(safe_x_choice[idx])
    refresh_transport_state(aux, data, x_decision=x_decision)
    return aux


def apply_train_action(base_aux: AuxState, train_priority: np.ndarray, data: SchedulingData) -> AuxState:
    aux = copy.deepcopy(base_aux)
    i_set = data.train_ids
    internal = data.real_train_ids
    if len(internal) > 0:
        scores = np.array(train_priority[: len(internal)], dtype=np.float32)
        ranked = [internal[idx] for idx in np.argsort(-scores)]
    else:
        ranked = []
    order = []
    if data.train_start_id in i_set:
        order.append(data.train_start_id)
    order.extend(ranked)
    if data.train_end_id in i_set:
        order.append(data.train_end_id)
    aux.k[:, :] = 0
    for idx in range(len(order) - 1):
        i1 = order[idx]
        i2 = order[idx + 1]
        aux.k[i1, i2] = 1
    aux.a[:] = 0
    aux.d[:] = 0
    if data.train_start_id in i_set:
        aux.a[data.train_start_id] = 1
        aux.d[data.train_start_id] = 1
    for idx in range(1, len(order)):
        prev_i = order[idx - 1]
        cur_i = order[idx]
        if prev_i in data.real_train_ids and cur_i in data.real_train_ids and prev_i != cur_i:
            sep = 10.0
        else:
            sep = 0.0
        aux.a[cur_i] = aux.d[prev_i] + sep
        aux.d[cur_i] = aux.a[cur_i]
    return aux


def apply_train_container_links(aux: AuxState, x: Dict[int, float], f: Dict[int, float], data: SchedulingData) -> AuxState:
    linked = copy.deepcopy(aux)
    real_trains = data.real_train_ids
    if len(real_trains) == 0:
        return linked

    loads = {i: float(np.sum(linked.tra[:, i])) for i in real_trains}
    pickup_jobs_active = data.pickup_active_jobs
    target_jobs = [j for j in sorted(set(data.j_yard_train) | set(pickup_jobs_active) | set(data.train_task_jobs), key=lambda v: float(x.get(v, 0.0))) if j in data.jobs]
    for j in target_jobs:
        for i in real_trains:
            if linked.tra[j, i] > 0.5:
                loads[i] = max(0.0, loads[i] - 1.0)
        linked.tra[j, real_trains] = 0

        candidates = []
        for i in real_trains:
            cap_i = float(linked.tc[i]) if i < len(linked.tc) else 0.0
            cap_over = max(0.0, loads[i] + 1.0 - cap_i)
            time_violation = max(0.0, linked.a[i] + 1.0 - float(x[j]))
            slack = abs(float(x[j]) - (linked.a[i] + 1.0))
            residual_after = max(0.0, cap_i - (loads[i] + 1.0))
            candidates.append((cap_over, time_violation, float(linked.a[i]), residual_after, slack, i))
        forced_train = None
        for i, task in data.loaded_train_task_map.items():
            if task == j and i in real_trains:
                forced_train = i
                break
        chosen = forced_train if forced_train is not None else min(candidates)[-1]
        linked.tra[j, chosen] = 1
        loads[chosen] += 1.0

    for _ in range(3):
        for i in real_trains:
            assigned_jobs = [j for j in data.jobs if linked.tra[j, i] > 0.5]
            required_depart = linked.d[i]
            if len(assigned_jobs) > 0:
                required_depart = max(required_depart, max(f[j] + 1 for j in assigned_jobs))
            train_task = data.loaded_train_task_map.get(i)
            if train_task is not None and train_task in data.jobs:
                required_depart = max(required_depart, x[train_task] + 1)
            linked.d[i] = max(linked.d[i], required_depart)
            linked.a[i] = min(linked.a[i], linked.d[i])

        for i1 in range(data.i_size):
            for i2 in range(data.i_size):
                if linked.k[i1, i2] <= 0.5:
                    continue
                if i1 in data.real_train_ids and i2 in data.real_train_ids and i1 != i2:
                    linked.a[i2] = max(linked.a[i2], linked.d[i1] + 10)
                elif i1 == data.train_start_id and i2 in data.real_train_ids:
                    linked.a[i2] = max(linked.a[i2], linked.d[i1])
                elif i2 == data.train_end_id and i1 in data.real_train_ids:
                    linked.a[i2] = max(linked.a[i2], linked.d[i1])
                linked.d[i2] = max(linked.d[i2], linked.a[i2])
        if 0 <= data.train_end_id < data.i_size:
            end_time = max(linked.a[data.train_end_id], linked.d[data.train_end_id])
            linked.a[data.train_end_id] = end_time
            linked.d[data.train_end_id] = end_time
    return linked


def apply_truck_links(aux: AuxState, x: Dict[int, float], f: Dict[int, float], data: SchedulingData) -> AuxState:
    linked = copy.deepcopy(aux)
    linked.pt[:] = 0
    linked.o[:] = 0
    for n in range(data.n_size):
        linked.pt[n] = max(0.0, float(data.pickup_arrival_by_truck.get(n, 0.0)))
        assigned = [j for j in data.truck_jobs if linked.p[j, n] > 0.5]
        required = float(linked.pt[n])
        for j in data.truck_finish_jobs:
            if linked.p[j, n] > 0.5:
                required = max(required, float(f[j] + 1))
        for j_pickup in data.pickup_active_jobs:
            if linked.p[j_pickup, n] > 0.5:
                required = max(required, float(x[j_pickup] + 1))
        linked.o[n] = required
    return linked


def decode_schedule_from_h(
    h: np.ndarray,
    aux: AuxState,
    data: SchedulingData,
    min_start: Dict[int, float] = None,
) -> Tuple[Dict[int, float], Dict[int, float], float]:
    x = {j: 0.0 for j in data.jobs}
    f = {j: 0.0 for j in data.jobs}
    max_finish = 0.0
    for q in range(data.num_cranes):
        current = data.start_job
        current_time = 0.0
        visited = set()
        while True:
            next_jobs = np.where(h[q, current] == 1)[0].tolist()
            if len(next_jobs) != 1:
                break
            nxt = int(next_jobs[0])
            if nxt == data.end_job:
                x[data.end_job] = max(x[data.end_job], current_time)
                f[data.end_job] = x[data.end_job]
                max_finish = max(max_finish, f[data.end_job])
                break
            move_time = 0.0 if current == data.start_job else float(aux.z1[current, nxt] + aux.z2[current, nxt])
            lb = float(min_start.get(nxt, 0.0)) if min_start is not None else 0.0
            x[nxt] = max(x[nxt], current_time + move_time, lb)
            if nxt in {data.start_job, data.end_job}:
                duration = 0.0
            elif nxt in data.pickup_mapped_jobs:
                src = data.pickup_source_by_mapped.get(nxt)
                duration = float(aux.z3[nxt] + aux.z4[nxt]) if (src is not None and aux.gamma[src, nxt] > 0.5) else 0.0
            elif nxt in data.train_task_mapped_jobs:
                src = data.train_task_source_by_mapped.get(nxt)
                duration = float(aux.z3[nxt] + aux.z4[nxt]) if (src is not None and aux.gamma[src, nxt] > 0.5) else 0.0
            else:
                duration = float(aux.z3[nxt] + aux.z4[nxt])
            f[nxt] = max(f[nxt], x[nxt] + duration)
            current_time = f[nxt]
            max_finish = max(max_finish, f[nxt])
            if nxt in visited:
                break
            visited.add(nxt)
            current = nxt
    return x, f, max_finish


def check_cons3_to_cons9(h: np.ndarray, data: SchedulingData) -> float:
    penalty = 0.0
    for j in data.jobs:
        if j not in {data.start_job, data.end_job}:
            lhs = sum(h[q, j, j1] for q in range(data.num_cranes) for j1 in data.jobs if j1 != j)
            penalty += abs(lhs - 1)
    for j in data.jobs:
        if j not in {data.start_job, data.end_job}:
            lhs = sum(h[q, j2, j] for q in range(data.num_cranes) for j2 in data.jobs if j2 != j)
            penalty += abs(lhs - 1)
    for q in range(data.num_cranes):
        lhs = sum(h[q, data.start_job, j1] for j1 in data.jobs if j1 != data.start_job)
        penalty += abs(lhs - 1)
    for q in range(data.num_cranes):
        lhs = sum(h[q, j2, data.start_job] for j2 in data.jobs if j2 != data.start_job)
        penalty += abs(lhs - 0)
    for q in range(data.num_cranes):
        real_tasks_count = sum(
            h[q, i, j]
            for j in data.jobs
            if j not in {data.start_job, data.end_job}
            for i in data.jobs
            if i != j
        )
        rhs = data.big_m * (1 - h[q, data.start_job, data.end_job])
        penalty += max(0.0, float(real_tasks_count - rhs))
    for q in range(data.num_cranes):
        lhs = sum(h[q, data.end_job, j1] for j1 in data.jobs if j1 != data.end_job)
        penalty += abs(lhs - 0)
    for q in range(data.num_cranes):
        lhs = sum(h[q, j2, data.end_job] for j2 in data.jobs if j2 != data.end_job)
        penalty += abs(lhs - 1)
    return penalty


def check_z_constraints(aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0
    for j1 in data.jobs:
        for j2 in data.jobs:
            penalty += max(0.0, aux.pai_x[j2] - aux.rou_x[j1] - aux.z1[j1, j2])
            penalty += max(0.0, aux.rou_x[j1] - aux.pai_x[j2] - aux.z1[j1, j2])
            penalty += max(0.0, aux.pai_y[j2] - aux.rou_y[j1] - aux.z2[j1, j2])
            penalty += max(0.0, aux.rou_y[j1] - aux.pai_y[j2] - aux.z2[j1, j2])
    for j in data.jobs:
        penalty += max(0.0, aux.pai_x[j] - aux.rou_x[j] - aux.z3[j])
        penalty += max(0.0, aux.rou_x[j] - aux.pai_x[j] - aux.z3[j])
        penalty += max(0.0, aux.pai_y[j] - aux.rou_y[j] - aux.z4[j])
        penalty += max(0.0, aux.rou_y[j] - aux.pai_y[j] - aux.z4[j])
    return penalty


def check_cons17_extended(h: np.ndarray, x: Dict[int, float], f: Dict[int, float], aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0
    mapped_special_jobs = set(data.pickup_mapped_jobs) | set(data.train_task_mapped_jobs)
    fixed_jobs = {0, 8}
    for q in range(data.num_cranes):
        active_arcs = np.argwhere(h[q] > 0.5)
        for arc in active_arcs:
            j1 = int(arc[0])
            j2 = int(arc[1])
            if j1 == j2:
                continue
            h_val = float(h[q, j1, j2])
            z12 = float(aux.z1[j1, j2] + aux.z2[j1, j2])
            if {j1, j2}.isdisjoint(fixed_jobs | mapped_special_jobs):
                lhs = x[j2] + data.big_m * (1 - h_val)
                rhs = f[j1] + z12
                penalty += max(0.0, rhs - lhs)
                for i in data.real_train_ids:
                    if aux.tra[j2, i] <= 0.5:
                        continue
                    lhs_a = x[j2] + data.big_m * (2 - h_val - aux.tra[j2, i])
                    penalty += max(0.0, aux.a[i] - lhs_a)
            if (j2 in data.pickup_mapped_jobs) and {j1}.isdisjoint(fixed_jobs):
                src2 = data.pickup_source_by_mapped.get(j2)
                if src2 is not None:
                    lhs = x[j2] + data.big_m * (1 - h_val) + data.big_m * (1 - aux.gamma[src2, j2])
                    rhs = f[j1] + z12
                    penalty += max(0.0, rhs - lhs)
                    lhs5 = x[j2] + data.big_m * (1 - h_val) + data.big_m * aux.gamma[src2, j2]
                    penalty += max(0.0, f[j1] - lhs5)
            if (j1 in data.pickup_mapped_jobs) and {j2}.isdisjoint(fixed_jobs):
                src1 = data.pickup_source_by_mapped.get(j1)
                if src1 is not None:
                    lhs2 = x[j2] + data.big_m * (1 - h_val) + data.big_m * (1 - aux.gamma[src1, j1])
                    rhs2 = f[j1] + z12
                    penalty += max(0.0, rhs2 - lhs2)
                    lhs3 = x[j2] + data.big_m * (1 - h_val) + data.big_m * aux.gamma[src1, j1]
                    penalty += max(0.0, f[j1] - lhs3)
            if (j2 in data.train_task_mapped_jobs) and {j1}.isdisjoint(fixed_jobs):
                src2 = data.train_task_source_by_mapped.get(j2)
                if src2 is not None:
                    lhs = x[j2] + data.big_m * (1 - h_val) + data.big_m * (1 - aux.gamma[src2, j2])
                    rhs = f[j1] + z12
                    penalty += max(0.0, rhs - lhs)
                    lhs5 = x[j2] + data.big_m * (1 - h_val) + data.big_m * aux.gamma[src2, j2]
                    penalty += max(0.0, f[j1] - lhs5)
            if (j1 in data.train_task_mapped_jobs) and {j2}.isdisjoint(fixed_jobs):
                src1 = data.train_task_source_by_mapped.get(j1)
                if src1 is not None:
                    lhs2 = x[j2] + data.big_m * (1 - h_val) + data.big_m * (1 - aux.gamma[src1, j1])
                    rhs2 = f[j1] + z12
                    penalty += max(0.0, rhs2 - lhs2)
                    lhs3 = x[j2] + data.big_m * (1 - h_val) + data.big_m * aux.gamma[src1, j1]
                    penalty += max(0.0, f[j1] - lhs3)
        mapped_jobs = list(dict.fromkeys(data.pickup_mapped_jobs + data.train_task_mapped_jobs))
        for idx1 in range(len(mapped_jobs)):
            for idx2 in range(idx1 + 1, len(mapped_jobs)):
                m1 = mapped_jobs[idx1]
                m2 = mapped_jobs[idx2]
                penalty += max(0.0, h[q, m1, m2] + h[q, m2, m1] - 1)
    return penalty


def check_cons18_extended(x: Dict[int, float], f: Dict[int, float], aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0
    mapped_special_jobs = set(data.pickup_mapped_jobs) | set(data.train_task_mapped_jobs)
    for j in data.jobs:
        if j not in ({0, 8} | mapped_special_jobs):
            penalty += max(0.0, x[j] + aux.z3[j] + aux.z4[j] - f[j])
            penalty += max(0.0, f[j] - (x[j] + aux.z3[j] + aux.z4[j]))
        if j in data.pickup_mapped_jobs:
            src = data.pickup_source_by_mapped.get(j)
            if src is not None:
                penalty += max(0.0, x[j] + aux.z3[j] + aux.z4[j] - (f[j] + data.big_m * (1 - aux.gamma[src, j])))
                penalty += max(0.0, f[j] - (x[j] + aux.z3[j] + aux.z4[j] + data.big_m * (1 - aux.gamma[src, j])))
                penalty += max(0.0, x[j] - (f[j] + data.big_m * aux.gamma[src, j]))
                penalty += max(0.0, f[j] - (x[j] + data.big_m * aux.gamma[src, j]))
                penalty += max(0.0, f[src] - x[j])
        if j in data.train_task_mapped_jobs:
            src = data.train_task_source_by_mapped.get(j)
            if src is not None:
                penalty += max(0.0, x[j] + aux.z3[j] + aux.z4[j] - (f[j] + data.big_m * (1 - aux.gamma[src, j])))
                penalty += max(0.0, f[j] - (x[j] + aux.z3[j] + aux.z4[j] + data.big_m * (1 - aux.gamma[src, j])))
                penalty += max(0.0, x[j] - (f[j] + data.big_m * aux.gamma[src, j]))
                penalty += max(0.0, f[j] - (x[j] + data.big_m * aux.gamma[src, j]))
                penalty += max(0.0, f[src] - x[j])
        penalty += max(0.0, x[j] - f[j])
    return penalty


def check_location_rules(aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0

    def rou_y(j: int) -> float:
        return float(aux.rou_y[j])

    tra_targets = data.real_train_ids
    for src, dst in data.pickup_pairs:
        penalty += abs(float(np.sum(aux.tra[src, tra_targets])) + float(aux.s[src]) - 1.0)
        penalty += abs(float(np.sum(aux.tra[dst, tra_targets])) - float(aux.s[src]))
    for src, dst in data.train_task_pairs:
        penalty += abs(float(np.sum(aux.p[src, :])) + float(aux.s[src]) - 1.0)
        penalty += abs(float(np.sum(aux.p[dst, :])) - float(aux.s[src]))
    for src, dst in data.pickup_pairs:
        penalty += abs(float(aux.gamma[src, dst]) - float(aux.s[src]))
    for src, dst in data.train_task_pairs:
        penalty += abs(float(aux.gamma[src, dst]) - float(aux.s[src]))

    for j in data.jobs:
        if j in data.j_yard_train:
            penalty += abs(rou_y(j) - 5.0)
        if j in data.yard_truck_jobs:
            penalty += abs(rou_y(j) - 1.0)
    for j in data.jobs:
        if j in (set(data.pickup_active_jobs) | set(data.train_task_jobs)):
            penalty += max(0.0, 2.0 - (rou_y(j) + data.big_m * (1 - aux.s[j])))
            penalty += max(0.0, rou_y(j) - (4.0 + data.big_m * (1 - aux.s[j])))
    for src in data.pickup_active_jobs:
        tra_sum = float(np.sum(aux.tra[src, :]))
        penalty += max(0.0, 5.0 - (rou_y(src) + data.big_m * (1 - tra_sum)))
        penalty += max(0.0, rou_y(src) - (5.0 + data.big_m * (1 - tra_sum)))
    for src in data.train_task_jobs:
        p_sum = float(np.sum(aux.p[src, :]))
        penalty += max(0.0, 1.0 - (rou_y(src) + data.big_m * (1 - p_sum)))
        penalty += max(0.0, rou_y(src) - (1.0 + data.big_m * (1 - p_sum)))
    for src, dst in data.pickup_pairs:
        g_src_dst = float(aux.gamma[src, dst])
        penalty += max(0.0, 5.0 - (rou_y(dst) + data.big_m * (1 - g_src_dst)))
        penalty += max(0.0, rou_y(dst) - (5.0 + data.big_m * (1 - g_src_dst)))
    for src, dst in data.train_task_pairs:
        g_src_dst = float(aux.gamma[src, dst])
        penalty += max(0.0, 1.0 - (rou_y(dst) + data.big_m * (1 - g_src_dst)))
        penalty += max(0.0, rou_y(dst) - (1.0 + data.big_m * (1 - g_src_dst)))
    for src, dst in data.pickup_pairs:
        penalty += float(np.sum(np.abs(aux.pai[dst] - aux.rou[src])))
    for src, dst in data.train_task_pairs:
        penalty += float(np.sum(np.abs(aux.pai[dst] - aux.rou[src])))

    return penalty


def check_train_constraints(aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0
    k = aux.k
    a = aux.a
    d = aux.d
    i_set = list(range(data.i_size))
    for i in i_set:
        if i in data.real_train_ids:
            penalty += abs(float(np.sum(k[i, :])) - float(k[i, i]) - 1.0)
    for i in i_set:
        if i in data.real_train_ids:
            penalty += abs(float(np.sum(k[:, i])) - float(k[i, i]) - 1.0)
    if data.train_start_id in i_set:
        penalty += abs(float(np.sum(k[data.train_start_id, :])) - float(k[data.train_start_id, data.train_start_id]) - 1.0)
        penalty += abs(float(np.sum(k[:, data.train_start_id])) - float(k[data.train_start_id, data.train_start_id]) - 0.0)
        penalty += abs(float(a[data.train_start_id]) - 1.0)
        penalty += abs(float(d[data.train_start_id]) - 1.0)
    if data.train_end_id in i_set:
        penalty += abs(float(np.sum(k[data.train_end_id, :])) - float(k[data.train_end_id, data.train_end_id]) - 0.0)
        penalty += abs(float(np.sum(k[:, data.train_end_id])) - float(k[data.train_end_id, data.train_end_id]) - 1.0)
        penalty += abs(float(a[data.train_end_id]) - float(d[data.train_end_id]))
    for i1 in i_set:
        for i2 in i_set:
            if i1 in data.real_train_ids and i2 in data.real_train_ids and i1 != i2:
                lhs = a[i2] + data.big_m * (1 - k[i1, i2])
                rhs = d[i1] + 10
                penalty += max(0.0, float(rhs - lhs))
            if i1 == data.train_start_id and i2 in data.real_train_ids:
                lhs = a[i2] + data.big_m * (1 - k[i1, i2])
                rhs = d[i1]
                penalty += max(0.0, float(rhs - lhs))
            if i2 == data.train_end_id and i1 in data.real_train_ids:
                lhs = a[i2] + data.big_m * (1 - k[i1, i2])
                rhs = d[i1]
                penalty += max(0.0, float(rhs - lhs))
    return penalty


def check_train_container_link_constraints(
    x: Dict[int, float],
    f: Dict[int, float],
    aux: AuxState,
    data: SchedulingData,
) -> float:
    penalty = 0.0
    for j in data.jobs:
        for i in range(data.i_size):
            if j != data.start_job and j != data.end_job and i in data.real_train_ids:
                lhs = f[j] + 1
                rhs = float(aux.d[i] + data.big_m * (1 - aux.tra[j, i]))
                penalty += max(0.0, lhs - rhs)
            train_task_i = data.loaded_train_task_map.get(i)
            if train_task_i is not None and j == train_task_i:
                penalty += max(0.0, x[j] + 1 - float(aux.d[i]))
            if (j in data.j_yard_train) or (j in data.pickup_active_jobs) or (j in data.train_task_jobs) or ((j in data.pickup_mapped_jobs or j in data.train_task_mapped_jobs) and i in data.real_train_ids):
                lhs59 = float(aux.a[i] + 1)
                rhs59 = x[j] + float(data.big_m * (1 - aux.tra[j, i]))
                penalty += max(0.0, lhs59 - rhs59)
            if train_task_i is not None and j == train_task_i:
                penalty += max(0.0, float(aux.a[i] + 1) - x[j])
                penalty += max(0.0, float(aux.a[i]) - x[j])
                penalty += max(0.0, x[j] - float(aux.d[i]))

    for i in range(data.i_size):
        penalty += max(0.0, float(aux.a[i] - aux.d[i]))
        if i in data.real_train_ids:
            load_i = float(np.sum(aux.tra[:, i]))
            cap_i = float(aux.tc[i]) if i < len(aux.tc) else 0.0
            penalty += max(0.0, load_i - cap_i)
    for i, task in data.loaded_train_task_map.items():
        penalty += abs(float(aux.tra[task, i]) - 1.0)

    for j in data.jobs:
        if j in set(data.j_yard_train) | set(data.train_task_jobs):
            penalty += abs(float(np.sum(aux.tra[j, :])) - 1.0)
    return penalty


def check_truck_constraints(x: Dict[int, float], f: Dict[int, float], aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0
    truck_jobs = data.truck_jobs
    for j in data.jobs:
        if j in truck_jobs:
            penalty += max(0.0, float(np.sum(aux.p[j, :])) - 1.0)
    for j in data.jobs:
        for n in range(data.n_size):
            if j in truck_jobs:
                lhs42 = float(aux.pt[n] + 1)
                rhs42 = x[j] + float(data.big_m * (1 - aux.p[j, n]))
                penalty += max(0.0, lhs42 - rhs42)
            if j in data.truck_finish_jobs:
                lhs43 = f[j] + 1
                rhs43 = float(aux.o[n] + data.big_m * (1 - aux.p[j, n]))
                penalty += max(0.0, lhs43 - rhs43)
            if j in data.pickup_active_jobs:
                lhs431 = x[j] + 1
                rhs431 = float(aux.o[n] + data.big_m * (1 - aux.p[j, n]))
                penalty += max(0.0, lhs431 - rhs431)
            pickup_task = data.loaded_pickup_task_map.get(n)
            if pickup_task is not None and j == pickup_task:
                penalty += abs(float(aux.p[j, n]) - 1.0)
    for n in range(data.n_size):
        penalty += max(0.0, float(np.sum(aux.p[truck_jobs, n])) - 1.0) if len(truck_jobs) > 0 else 0.0
        penalty += max(0.0, 1.0 - float(np.sum(aux.p[truck_jobs, n]))) if len(truck_jobs) > 0 else 0.0
        penalty += max(0.0, float(aux.pt[n] - aux.o[n]))
    return penalty


def check_crane_area_constraints(h: np.ndarray, aux: AuxState, data: SchedulingData) -> float:
    penalty = 0.0
    crane_zones = get_crane_zones(data.num_cranes, total_width=data.l1x_size)
    zone_map = {}
    for q, xs in crane_zones.items():
        for x in xs:
            zone_map[x] = q

    for q in range(data.num_cranes):
        allowed_l1x = set(crane_zones.get(q, []))
        for j in data.jobs:
            if j in {0, 8}:
                continue
            assigned_to_q = float(sum(h[q, i, j] for i in data.jobs if i != j))
            if len(allowed_l1x) == 0:
                penalty += abs(assigned_to_q - 0.0)
                continue
            valid_origin = 0.0
            valid_dest = 0.0
            for l1x in allowed_l1x:
                for l1y in range(data.l1y_size):
                    valid_origin += float(aux.pai[j, l1x, l1y])
                    valid_dest += float(aux.rou[j, l1x, l1y])
            penalty += max(0.0, assigned_to_q - valid_origin)
            penalty += max(0.0, assigned_to_q - valid_dest)

    for j in data.jobs:
        if j in {0, 8}:
            continue
        for l1x in range(data.l1x_size):
            assigned_q = zone_map.get(l1x)
            if assigned_q is None:
                continue
            assigned_to_q = float(sum(h[assigned_q, i, j] for i in data.jobs if i != j))
            for l1y in range(data.l1y_size):
                penalty += max(0.0, float(aux.pai[j, l1x, l1y]) - assigned_to_q)
                penalty += max(0.0, float(aux.rou[j, l1x, l1y]) - assigned_to_q)
    return penalty


class CraneActorCritic(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        num_real_jobs: int,
        real_job_indices: List[int],
        real_train_indices: List[int],
        pickup_job_indices: List[int],
        train_task_job_indices: List[int],
        pickup_pair_indices: List[Tuple[int, int]],
        train_pair_indices: List[Tuple[int, int]],
        num_cranes: int,
        num_l1x: int,
        num_train_nodes: int,
        num_pickup_jobs: int,
        num_train_task_jobs: int,
        tra_action_dim: int,
        p_action_dim: int,
        obs_dim: int,
        node_feat_dim: int,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.node_feat_dim = node_feat_dim
        self.node_flat_dim = self.num_nodes * self.node_feat_dim
        self.relation_adj_flat_dim = self.num_relations * self.num_nodes * self.num_nodes
        job_input_dim = hidden_dim * 2
        self.node_encoder = nn.Sequential(
            nn.Linear(self.node_feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.raw_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.rel_msg_linears_1 = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh()) for _ in range(self.num_relations)]
        )
        self.rel_msg_linears_2 = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh()) for _ in range(self.num_relations)]
        )
        self.block_update_1 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.block_update_2 = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.pickup_pair_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.train_pair_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.global_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 5, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.assign_actor = nn.Sequential(
            nn.Linear(job_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_cranes),
        )
        self.tra_choice_embedding = nn.Embedding(tra_action_dim, hidden_dim)
        self.p_choice_embedding = nn.Embedding(p_action_dim, hidden_dim)
        self.x_choice_embedding = nn.Embedding(num_l1x, hidden_dim)
        self.assign_choice_embedding = nn.Embedding(num_cranes, hidden_dim)
        self.x_transport_actor = nn.Sequential(
            nn.Linear(job_input_dim + hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_l1x),
        )
        self.assign_x_actor = nn.Sequential(
            nn.Linear(job_input_dim + hidden_dim * 4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_cranes),
        )
        self.x_actor = nn.Sequential(
            nn.Linear(job_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_l1x),
        )
        self.priority_actor = nn.Sequential(
            nn.Linear(job_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.priority_cond_actor = nn.Sequential(
            nn.Linear(job_input_dim + hidden_dim * 6, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.train_priority_actor = nn.Sequential(
            nn.Linear(job_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.train_priority_cond_actor = nn.Sequential(
            nn.Linear(job_input_dim + hidden_dim * 4, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.tra_actor = nn.Sequential(
            nn.Linear(job_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, tra_action_dim),
        )
        self.p_actor = nn.Sequential(
            nn.Linear(job_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, p_action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.priority_log_std = nn.Parameter(torch.zeros(num_real_jobs))
        self.train_priority_log_std = nn.Parameter(torch.zeros(num_train_nodes))
        self.num_real_jobs = num_real_jobs
        self.num_cranes = num_cranes
        self.num_l1x = num_l1x
        self.num_train_nodes = num_train_nodes
        self.num_pickup_jobs = num_pickup_jobs
        self.num_train_task_jobs = num_train_task_jobs
        self.tra_action_dim = tra_action_dim
        self.p_action_dim = p_action_dim
        self.register_buffer("real_job_index_tensor", torch.tensor(real_job_indices, dtype=torch.long))
        self.register_buffer("real_train_index_tensor", torch.tensor(real_train_indices, dtype=torch.long))
        self.register_buffer("pickup_job_index_tensor", torch.tensor(pickup_job_indices, dtype=torch.long))
        self.register_buffer("train_task_job_index_tensor", torch.tensor(train_task_job_indices, dtype=torch.long))
        pickup_src_indices = [src for src, _ in pickup_pair_indices]
        pickup_dst_indices = [dst for _, dst in pickup_pair_indices]
        train_src_indices = [src for src, _ in train_pair_indices]
        train_dst_indices = [dst for _, dst in train_pair_indices]
        self.register_buffer("pickup_pair_src_tensor", torch.tensor(pickup_src_indices, dtype=torch.long))
        self.register_buffer("pickup_pair_dst_tensor", torch.tensor(pickup_dst_indices, dtype=torch.long))
        self.register_buffer("train_pair_src_tensor", torch.tensor(train_src_indices, dtype=torch.long))
        self.register_buffer("train_pair_dst_tensor", torch.tensor(train_dst_indices, dtype=torch.long))

    def apply_action_mask(self, logits: torch.Tensor, action_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if action_mask is None:
            return logits
        mask = action_mask.to(device=logits.device, dtype=torch.bool)
        valid = torch.any(mask, dim=-1, keepdim=True)
        mask = torch.where(valid, mask, torch.ones_like(mask, dtype=torch.bool))
        return logits.masked_fill(~mask, -1.0e9)

    def apply_assign_mask(self, assign_logits: torch.Tensor, assign_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.apply_action_mask(assign_logits, assign_mask)

    def _embed_choice(
        self,
        logits: torch.Tensor,
        choice: Optional[torch.Tensor],
        embedding: nn.Embedding,
    ) -> torch.Tensor:
        if choice is None:
            prob = torch.softmax(logits, dim=-1)
            return torch.matmul(prob, embedding.weight)
        return embedding(choice.to(device=logits.device, dtype=torch.long))

    def _build_transport_condition(
        self,
        tra_logits: torch.Tensor,
        p_logits: torch.Tensor,
        tra_choice: Optional[torch.Tensor] = None,
        p_choice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tra_local = self._embed_choice(tra_logits, tra_choice, self.tra_choice_embedding)
        p_local = self._embed_choice(p_logits, p_choice, self.p_choice_embedding)
        tra_global = torch.mean(tra_local, dim=1)
        p_global = torch.mean(p_local, dim=1)
        return torch.cat([tra_global, p_global], dim=-1)

    def _build_x_condition(self, x_logits: torch.Tensor, x_choice: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        local_x = self._embed_choice(x_logits, x_choice, self.x_choice_embedding)
        global_x = torch.mean(local_x, dim=1, keepdim=True).expand(-1, local_x.size(1), -1)
        return local_x, global_x

    def _build_assign_condition(
        self,
        assign_logits: torch.Tensor,
        assign_choice: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        local_assign = self._embed_choice(assign_logits, assign_choice, self.assign_choice_embedding)
        global_assign = torch.mean(local_assign, dim=1, keepdim=True).expand(-1, local_assign.size(1), -1)
        return local_assign, global_assign

    def build_x_logits(
        self,
        real_job_ctx: torch.Tensor,
        tra_logits: torch.Tensor,
        p_logits: torch.Tensor,
        tra_choice: Optional[torch.Tensor] = None,
        p_choice: Optional[torch.Tensor] = None,
        x_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        base_x_logits = self.x_actor(real_job_ctx)
        transport_global = self._build_transport_condition(
            tra_logits,
            p_logits,
            tra_choice=tra_choice,
            p_choice=p_choice,
        )
        transport_ctx = transport_global.unsqueeze(1).expand(-1, real_job_ctx.size(1), -1)
        x_logits = base_x_logits + self.x_transport_actor(torch.cat([real_job_ctx, transport_ctx], dim=-1))
        x_logits = self.apply_action_mask(x_logits, x_mask)
        return x_logits, transport_ctx

    def build_assign_logits(
        self,
        real_job_ctx: torch.Tensor,
        x_logits: torch.Tensor,
        transport_ctx: torch.Tensor,
        x_choice: Optional[torch.Tensor] = None,
        assign_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_assign_logits = self.assign_actor(real_job_ctx)
        local_x, global_x = self._build_x_condition(x_logits, x_choice=x_choice)
        cond_input = torch.cat([real_job_ctx, transport_ctx, local_x, global_x], dim=-1)
        assign_logits = base_assign_logits + self.assign_x_actor(cond_input)
        return self.apply_assign_mask(assign_logits, assign_mask)

    def build_priority_mean(
        self,
        real_job_ctx: torch.Tensor,
        transport_ctx: torch.Tensor,
        x_logits: torch.Tensor,
        assign_logits: torch.Tensor,
        x_choice: Optional[torch.Tensor] = None,
        assign_choice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_priority_mean = self.priority_actor(real_job_ctx).squeeze(-1)
        local_x, global_x = self._build_x_condition(x_logits, x_choice=x_choice)
        local_assign, global_assign = self._build_assign_condition(assign_logits, assign_choice=assign_choice)
        cond_input = torch.cat([real_job_ctx, transport_ctx, local_x, global_x, local_assign, global_assign], dim=-1)
        cond_priority = self.priority_cond_actor(cond_input).squeeze(-1)
        return base_priority_mean + cond_priority

    def build_train_priority_mean(
        self,
        real_train_ctx: torch.Tensor,
        transport_global: torch.Tensor,
        x_logits: torch.Tensor,
        assign_logits: torch.Tensor,
        x_choice: Optional[torch.Tensor] = None,
        assign_choice: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_train_priority_mean = self.train_priority_actor(real_train_ctx).squeeze(-1)
        _, global_x = self._build_x_condition(x_logits, x_choice=x_choice)
        _, global_assign = self._build_assign_condition(assign_logits, assign_choice=assign_choice)
        transport_expand = transport_global.unsqueeze(1).expand(-1, real_train_ctx.size(1), -1)
        global_x_expand = global_x[:, :1, :].expand(-1, real_train_ctx.size(1), -1)
        global_assign_expand = global_assign[:, :1, :].expand(-1, real_train_ctx.size(1), -1)
        cond_input = torch.cat([real_train_ctx, transport_expand, global_x_expand, global_assign_expand], dim=-1)
        cond_train_priority = self.train_priority_cond_actor(cond_input).squeeze(-1)
        return base_train_priority_mean + cond_train_priority

    def _normalize_relation(self, rel_adj: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(self.num_nodes, device=rel_adj.device, dtype=rel_adj.dtype).unsqueeze(0)
        rel_adj = torch.clamp(rel_adj + eye, min=0.0)
        deg = torch.sum(rel_adj, dim=-1, keepdim=True).clamp(min=1.0)
        return rel_adj / deg

    def _relation_message(self, h: torch.Tensor, rel_adj: torch.Tensor, rel_layers: nn.ModuleList) -> torch.Tensor:
        msg = torch.zeros_like(h)
        for rel_idx, rel_layer in enumerate(rel_layers):
            rel_norm = self._normalize_relation(rel_adj[:, rel_idx, :, :])
            msg = msg + torch.bmm(rel_norm, rel_layer(h))
        return msg

    def _apply_graph_block(
        self,
        h: torch.Tensor,
        rel_adj: torch.Tensor,
        rel_layers: nn.ModuleList,
        update_net: nn.Module,
    ) -> torch.Tensor:
        msg = self._relation_message(h, rel_adj, rel_layers)
        updated = update_net(torch.cat([h, msg], dim=-1))
        return h + updated

    def _pool_pair_context(
        self,
        node_h: torch.Tensor,
        src_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        pair_encoder: nn.Module,
    ) -> torch.Tensor:
        if src_idx.numel() == 0 or dst_idx.numel() == 0:
            return torch.zeros(node_h.size(0), node_h.size(-1), device=node_h.device, dtype=node_h.dtype)
        src_h = node_h.index_select(dim=1, index=src_idx)
        dst_h = node_h.index_select(dim=1, index=dst_idx)
        pair_h = torch.cat([src_h, dst_h, src_h - dst_h, src_h * dst_h], dim=-1)
        encoded = pair_encoder(pair_h)
        return torch.mean(encoded, dim=1)

    def encode_graph(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        node_part = obs[:, : self.node_flat_dim]
        adj_part = obs[:, self.node_flat_dim : self.node_flat_dim + self.relation_adj_flat_dim]
        nodes = node_part.view(-1, self.num_nodes, self.node_feat_dim)
        rel_adj = adj_part.view(-1, self.num_relations, self.num_nodes, self.num_nodes)
        raw_global = self.raw_encoder(obs)
        h0 = self.node_encoder(nodes)
        h1 = self._apply_graph_block(h0, rel_adj, self.rel_msg_linears_1, self.block_update_1)
        h2 = self._apply_graph_block(h1, rel_adj, self.rel_msg_linears_2, self.block_update_2)
        global_mean = torch.mean(h2, dim=1)
        global_max = torch.amax(h2, dim=1)
        pickup_pair_ctx = self._pool_pair_context(
            h2,
            self.pickup_pair_src_tensor,
            self.pickup_pair_dst_tensor,
            self.pickup_pair_encoder,
        )
        train_pair_ctx = self._pool_pair_context(
            h2,
            self.train_pair_src_tensor,
            self.train_pair_dst_tensor,
            self.train_pair_encoder,
        )
        global_h = self.global_fusion(
            torch.cat([global_mean, global_max, pickup_pair_ctx, train_pair_ctx, raw_global], dim=-1)
        )
        return h2, global_h

    def forward(
        self,
        obs: torch.Tensor,
        tra_choice: Optional[torch.Tensor] = None,
        p_choice: Optional[torch.Tensor] = None,
        x_choice: Optional[torch.Tensor] = None,
        assign_choice: Optional[torch.Tensor] = None,
        assign_mask: Optional[torch.Tensor] = None,
        x_mask: Optional[torch.Tensor] = None,
        tra_mask: Optional[torch.Tensor] = None,
        p_mask: Optional[torch.Tensor] = None,
    ):
        node_h, global_h = self.encode_graph(obs)
        real_job_h = node_h.index_select(dim=1, index=self.real_job_index_tensor)
        real_job_ctx = torch.cat([real_job_h, global_h.unsqueeze(1).expand(-1, real_job_h.size(1), -1)], dim=-1)
        if self.real_train_index_tensor.numel() > 0:
            real_train_h = node_h.index_select(dim=1, index=self.real_train_index_tensor)
            real_train_ctx = torch.cat(
                [real_train_h, global_h.unsqueeze(1).expand(-1, real_train_h.size(1), -1)],
                dim=-1,
            )
            train_priority_mean = self.train_priority_actor(real_train_ctx).squeeze(-1)
        else:
            train_priority_mean = torch.zeros(
                (obs.size(0), self.num_train_nodes),
                device=obs.device,
                dtype=obs.dtype,
            )
        train_priority_std = torch.exp(self.train_priority_log_std).unsqueeze(0).expand_as(train_priority_mean)
        if self.pickup_job_index_tensor.numel() > 0:
            pickup_job_h = node_h.index_select(dim=1, index=self.pickup_job_index_tensor)
            pickup_ctx = torch.cat([pickup_job_h, global_h.unsqueeze(1).expand(-1, pickup_job_h.size(1), -1)], dim=-1)
        else:
            pickup_ctx = torch.cat([global_h.unsqueeze(1), global_h.unsqueeze(1)], dim=-1)
        if self.train_task_job_index_tensor.numel() > 0:
            train_task_job_h = node_h.index_select(dim=1, index=self.train_task_job_index_tensor)
            train_task_ctx = torch.cat(
                [train_task_job_h, global_h.unsqueeze(1).expand(-1, train_task_job_h.size(1), -1)],
                dim=-1,
            )
        else:
            train_task_ctx = torch.cat([global_h.unsqueeze(1), global_h.unsqueeze(1)], dim=-1)
        tra_logits = self.tra_actor(pickup_ctx)
        p_logits = self.p_actor(train_task_ctx)
        tra_logits = self.apply_action_mask(tra_logits, tra_mask)
        p_logits = self.apply_action_mask(p_logits, p_mask)
        x_logits, transport_ctx = self.build_x_logits(
            real_job_ctx,
            tra_logits,
            p_logits,
            tra_choice=tra_choice,
            p_choice=p_choice,
            x_mask=x_mask,
        )
        assign_logits = self.build_assign_logits(
            real_job_ctx,
            x_logits,
            transport_ctx,
            x_choice=x_choice,
            assign_mask=assign_mask,
        )
        priority_mean = self.build_priority_mean(
            real_job_ctx,
            transport_ctx,
            x_logits,
            assign_logits,
            x_choice=x_choice,
            assign_choice=assign_choice,
        )
        priority_std = torch.exp(self.priority_log_std).unsqueeze(0).expand_as(priority_mean)
        transport_global = transport_ctx[:, 0, :]
        if self.real_train_index_tensor.numel() > 0:
            train_priority_mean = self.build_train_priority_mean(
                real_train_ctx,
                transport_global,
                x_logits,
                assign_logits,
                x_choice=x_choice,
                assign_choice=assign_choice,
            )
        value = self.critic(global_h).squeeze(-1)
        return assign_logits, x_logits, priority_mean, priority_std, train_priority_mean, train_priority_std, tra_logits, p_logits, value


class PPOCraneEnvironment:
    def __init__(self, data: SchedulingData):
        self.data = data
        self.num_jobs = len(data.jobs)
        self.num_cranes = data.num_cranes
        self.real_jobs = data.real_jobs
        self.train_ids = data.train_ids
        self.truck_ids = data.truck_ids
        self.crane_ids = list(range(data.num_cranes))
        self.job_index_map = {j: idx for idx, j in enumerate(data.jobs)}
        self.train_node_offset = self.num_jobs
        self.truck_node_offset = self.train_node_offset + len(self.train_ids)
        self.crane_node_offset = self.truck_node_offset + len(self.truck_ids)
        self.num_nodes = self.crane_node_offset + len(self.crane_ids)
        self.num_relations = 6
        self.real_job_node_indices = [self.job_index_map[j] for j in self.real_jobs]
        self.pickup_job_node_indices = [self.job_index_map[j] for j in self.data.pickup_active_jobs if j in self.job_index_map]
        self.train_task_job_node_indices = [self.job_index_map[j] for j in self.data.train_task_jobs if j in self.job_index_map]
        self.pickup_pair_node_indices = [
            (self.job_index_map[src], self.job_index_map[dst])
            for src, dst in data.pickup_pairs
            if src in self.job_index_map and dst in self.job_index_map
        ]
        self.train_pair_node_indices = [
            (self.job_index_map[src], self.job_index_map[dst])
            for src, dst in data.train_task_pairs
            if src in self.job_index_map and dst in self.job_index_map
        ]
        self.p_candidate_truck_ids = list(self.data.empty_real_truck_ids) if len(self.data.empty_real_truck_ids) > 0 else list(self.data.truck_ids)
        self.train_node_index_map = {i: self.train_node_offset + idx for idx, i in enumerate(self.train_ids)}
        self.real_train_node_indices = [self.train_node_index_map[i] for i in data.real_train_ids]
        self.truck_node_index_map = {n: self.truck_node_offset + idx for idx, n in enumerate(self.truck_ids)}
        self.crane_node_index_map = {q: self.crane_node_offset + idx for idx, q in enumerate(self.crane_ids)}
        self.aux = build_aux_state(data)
        self.node_feat_dim = 20
        self.obs_dim = len(self.build_observation(self.aux))

    def build_observation(self, aux: AuxState) -> np.ndarray:
        jobs = list(self.data.jobs)
        max_j = max(jobs) + 1 if len(jobs) > 0 else 0
        node_feat = np.zeros((self.num_nodes, self.node_feat_dim), dtype=np.float32)
        node_feat[: self.num_jobs, 0] = 1.0
        if len(self.train_ids) > 0:
            node_feat[self.train_node_offset : self.truck_node_offset, 1] = 1.0
        if len(self.truck_ids) > 0:
            node_feat[self.truck_node_offset : self.crane_node_offset, 2] = 1.0
        if len(self.crane_ids) > 0:
            node_feat[self.crane_node_offset :, 3] = 1.0
        p_sum = np.sum(aux.p[jobs, :], axis=1).astype(np.float32) if self.data.n_size > 0 else np.zeros(self.num_jobs, dtype=np.float32)
        tra_sum = np.sum(aux.tra[jobs, :], axis=1).astype(np.float32) if self.data.i_size > 0 else np.zeros(self.num_jobs, dtype=np.float32)
        gamma_out = np.sum(aux.gamma[jobs, :max_j], axis=1).astype(np.float32)
        type_sets = [
            set(self.data.pickup_active_jobs),
            set(self.data.pickup_mapped_jobs),
            set(self.data.train_task_jobs),
            set(self.data.train_task_mapped_jobs),
            {self.data.start_job},
            {self.data.end_job},
        ]
        for idx, j in enumerate(jobs):
            node_feat[idx, 4] = 1.0 if j in type_sets[0] else 0.0
            node_feat[idx, 5] = 1.0 if j in type_sets[1] else 0.0
            node_feat[idx, 6] = 1.0 if j in type_sets[2] else 0.0
            node_feat[idx, 7] = 1.0 if j in type_sets[3] else 0.0
            node_feat[idx, 8] = 1.0 if j in type_sets[4] else 0.0
            node_feat[idx, 9] = 1.0 if j in type_sets[5] else 0.0
            node_feat[idx, 10] = float(aux.pai_x[j]) / max(1.0, float(self.data.l1x_size))
            node_feat[idx, 11] = float(aux.pai_y[j]) / max(1.0, float(self.data.l1y_size))
            node_feat[idx, 12] = float(aux.rou_x[j]) / max(1.0, float(self.data.l1x_size))
            node_feat[idx, 13] = float(aux.rou_y[j]) / max(1.0, float(self.data.l1y_size))
            node_feat[idx, 16] = float(p_sum[idx])
            node_feat[idx, 17] = float(tra_sum[idx])
            node_feat[idx, 18] = float(aux.s[j])
            node_feat[idx, 19] = float(gamma_out[idx]) / max(1.0, float(self.num_jobs))
        train_capacity_scale = max(1.0, float(np.max(aux.tc)) if len(aux.tc) > 0 else 1.0)
        for i in self.train_ids:
            nidx = self.train_node_index_map[i]
            node_feat[nidx, 14] = float(aux.a[i]) / max(1.0, float(self.data.big_m))
            node_feat[nidx, 15] = float(aux.d[i]) / max(1.0, float(self.data.big_m))
            node_feat[nidx, 16] = float(np.sum(aux.tra[:, i])) / max(1.0, float(self.num_jobs))
            node_feat[nidx, 17] = float(aux.tc[i]) / train_capacity_scale if i < len(aux.tc) else 0.0
            node_feat[nidx, 18] = 1.0 if i in self.data.empty_real_train_ids else 0.0
            node_feat[nidx, 19] = 1.0 if i in {self.data.train_start_id, self.data.train_end_id} else 0.0
        for n in self.truck_ids:
            nidx = self.truck_node_index_map[n]
            node_feat[nidx, 14] = float(aux.pt[n]) / max(1.0, float(self.data.big_m))
            node_feat[nidx, 15] = float(aux.o[n]) / max(1.0, float(self.data.big_m))
            node_feat[nidx, 16] = float(np.sum(aux.p[:, n])) / max(1.0, float(self.num_jobs))
            node_feat[nidx, 17] = 1.0 if n in self.data.loaded_truck_ids else 0.0
            node_feat[nidx, 18] = 1.0 if n in self.data.empty_real_truck_ids else 0.0
            node_feat[nidx, 19] = float(self.data.pickup_arrival_by_truck.get(n, 0.0)) / max(1.0, float(self.data.big_m))
        crane_zones = get_crane_zones(self.data.num_cranes, total_width=self.data.l1x_size)
        zone_map = {}
        for q, xs in crane_zones.items():
            for x in xs:
                zone_map[x] = q
        for q in self.crane_ids:
            nidx = self.crane_node_index_map[q]
            xs = crane_zones.get(q, [])
            center = float(np.mean(xs)) if len(xs) > 0 else 0.0
            node_feat[nidx, 10] = center / max(1.0, float(self.data.l1x_size - 1))
            assigned = 0
            for j in jobs:
                x_idx = int(max(0.0, aux.rou_x[j] - 1))
                if zone_map.get(x_idx, -1) == q:
                    assigned += 1
            node_feat[nidx, 16] = float(assigned) / max(1.0, float(self.num_jobs))
            node_feat[nidx, 19] = float(q) / max(1.0, float(self.data.num_cranes - 1))
        dist = (aux.z1[np.ix_(jobs, jobs)] + aux.z2[np.ix_(jobs, jobs)]).astype(np.float32)
        rel_adj = np.zeros((self.num_relations, self.num_nodes, self.num_nodes), dtype=np.float32)
        rel_adj[0, : self.num_jobs, : self.num_jobs] = 1.0 / (1.0 + dist)
        for src, dst in self.data.pickup_pairs + self.data.train_task_pairs:
            if src in jobs and dst in jobs:
                i_src = self.job_index_map[src]
                i_dst = self.job_index_map[dst]
                rel_adj[1, i_src, i_dst] = 1.0
                rel_adj[1, i_dst, i_src] = 1.0
        for j in jobs:
            j_idx = self.job_index_map[j]
            for i in self.train_ids:
                t_idx = self.train_node_index_map[i]
                w = float(aux.tra[j, i]) if i < aux.tra.shape[1] else 0.0
                if w > 0.0:
                    rel_adj[2, j_idx, t_idx] = max(rel_adj[2, j_idx, t_idx], w)
                    rel_adj[2, t_idx, j_idx] = max(rel_adj[2, t_idx, j_idx], w)
            for n in self.truck_ids:
                tr_idx = self.truck_node_index_map[n]
                w = float(aux.p[j, n]) if n < aux.p.shape[1] else 0.0
                if w > 0.0:
                    rel_adj[3, j_idx, tr_idx] = max(rel_adj[3, j_idx, tr_idx], w)
                    rel_adj[3, tr_idx, j_idx] = max(rel_adj[3, tr_idx, j_idx], w)
            x_idx = int(max(0.0, aux.rou_x[j] - 1))
            q = zone_map.get(x_idx)
            if q is not None and q in self.crane_node_index_map:
                c_idx = self.crane_node_index_map[q]
                rel_adj[4, j_idx, c_idx] = 1.0
                rel_adj[4, c_idx, j_idx] = 1.0
        for i1 in self.train_ids:
            for i2 in self.train_ids:
                if i1 < aux.k.shape[0] and i2 < aux.k.shape[1] and aux.k[i1, i2] > 0.5:
                    n1 = self.train_node_index_map[i1]
                    n2 = self.train_node_index_map[i2]
                    rel_adj[5, n1, n2] = 1.0
                    rel_adj[5, n2, n1] = 1.0
        return np.concatenate([node_feat.reshape(-1), rel_adj.reshape(-1)], axis=0).astype(np.float32)

    def reset(self) -> np.ndarray:
        return self.build_observation(self.aux)

    def build_assignment_mask(self, aux: AuxState) -> np.ndarray:
        return build_assignment_mask(aux, self.data)

    def build_x_mask(self, aux: AuxState) -> np.ndarray:
        return build_x_mask(aux, self.data)

    def build_assignment_mask_from_choices(
        self,
        x_choice: np.ndarray,
        tra_choice: int,
        p_choice: int,
        base_aux: Optional[AuxState] = None,
    ) -> np.ndarray:
        start_aux = self.aux if base_aux is None else base_aux
        aux = apply_transport_action(start_aux, tra_choice, p_choice, self.data)
        aux = apply_x_action(aux, x_choice, self.data)
        return self.build_assignment_mask(aux)

    def build_transport_masks(self, base_aux: Optional[AuxState] = None) -> Tuple[np.ndarray, np.ndarray]:
        _ = self.aux if base_aux is None else base_aux
        tra_dim = max(1, len(self.data.real_train_ids) + 1)
        p_dim = max(1, len(self.p_candidate_truck_ids) + 1)
        tra_rows = max(1, len(self.data.pickup_active_jobs))
        p_rows = max(1, len(self.data.train_task_jobs))
        tra_mask = np.zeros((tra_rows, tra_dim), dtype=bool)
        p_mask = np.zeros((p_rows, p_dim), dtype=bool)
        tra_none_idx = min(tra_dim - 1, len(self.data.real_train_ids))
        tra_mask[:, tra_none_idx] = True
        p_mask[:, 0] = True
        if len(self.data.pickup_active_jobs) > 0 and len(self.data.real_train_ids) > 0:
            tra_mask[: len(self.data.pickup_active_jobs), : len(self.data.real_train_ids)] = True
        if len(self.data.train_task_jobs) > 0 and len(self.p_candidate_truck_ids) > 0:
            p_mask[: len(self.data.train_task_jobs), 1 : 1 + len(self.p_candidate_truck_ids)] = True
        return tra_mask, p_mask

    def _rollout_given_h(self, h: np.ndarray, aux: AuxState) -> Dict[str, float]:
        x, f, makespan = decode_schedule_from_h(h, aux, self.data)
        for _ in range(2):
            aux = apply_train_container_links(aux, x, f, self.data)
            min_start = {}
            real_trains = self.data.real_train_ids
            for j in self.data.jobs:
                for i in real_trains:
                    if aux.tra[j, i] > 0.5:
                        min_start[j] = max(min_start.get(j, 0.0), float(aux.a[i] + 1))
            for i, task in self.data.loaded_train_task_map.items():
                min_start[task] = max(min_start.get(task, 0.0), float(aux.a[i] + 1))
            x, f, makespan = decode_schedule_from_h(h, aux, self.data, min_start=min_start)
        aux = apply_truck_links(aux, x, f, self.data)
        p_flow = check_cons3_to_cons9(h, self.data)
        p_move = check_z_constraints(aux, self.data)
        p_seq = check_cons17_extended(h, x, f, aux, self.data)
        p_time = check_cons18_extended(x, f, aux, self.data)
        p_loc = check_location_rules(aux, self.data)
        p_train = check_train_constraints(aux, self.data)
        p_train_container = check_train_container_link_constraints(x, f, aux, self.data)
        p_truck = check_truck_constraints(x, f, aux, self.data)
        p_area = check_crane_area_constraints(h, aux, self.data)
        penalty = p_flow + p_move + p_seq + p_time + p_loc + p_train + p_train_container + p_truck + p_area
        end_train = min(self.data.train_end_id, self.data.i_size - 1)
        last_train_departure = float(aux.d[end_train]) if self.data.i_size > 0 else 0.0
        proc_time_sum = float(sum(max(0.0, f[j] - x[j]) for j in self.data.real_jobs))
        excluded_start_jobs = (
            set(self.data.pickup_active_jobs)
            | set(self.data.pickup_mapped_jobs)
            | set(self.data.train_task_jobs)
            | set(self.data.train_task_mapped_jobs)
        )
        start_jobs = [j for j in self.data.real_jobs if j not in excluded_start_jobs]
        start_time_sum = float(sum(x[j] for j in start_jobs))
        mapped_gap_sum = float(
            sum(max(0.0, x[dst] - f[src]) for src, dst in (self.data.pickup_pairs + self.data.train_task_pairs))
        )
        truck_stay_sum = float(np.sum(aux.o - aux.pt))
        objective = (
            self.data.alpha * last_train_departure
            + self.data.obj_w_proc_sum * proc_time_sum
            + self.data.obj_w_start_sum * start_time_sum
            + self.data.obj_w_mapped_gap * mapped_gap_sum
            + self.data.obj_w_truck_stay * truck_stay_sum
        )
        reward = -(objective + 1000.0 * penalty)
        return {
            "reward": float(reward),
            "objective": float(objective),
            "penalty": float(penalty),
            "makespan": float(makespan),
            "last_train_departure": float(last_train_departure),
            "proc_time_sum": float(proc_time_sum),
            "start_time_sum_excl_4567": float(start_time_sum),
            "mapped_gap_sum": float(mapped_gap_sum),
            "truck_stay_sum": float(truck_stay_sum),
            "penalty_breakdown": {
                "flow": float(p_flow),
                "move": float(p_move),
                "seq": float(p_seq),
                "time": float(p_time),
                "loc": float(p_loc),
                "train": float(p_train),
                "train_container": float(p_train_container),
                "truck": float(p_truck),
                "area": float(p_area),
            },
            "h": h,
            "x": x,
            "f": f,
            "aux": aux,
        }

    def _local_swap_improve(self, h: np.ndarray, aux: AuxState) -> Tuple[np.ndarray, Dict[str, float]]:
        routes = extract_crane_tasks(h, self.data)
        best_h = h
        best_eval = self._rollout_given_h(best_h, aux)
        max_passes = max(1, len(self.data.real_jobs))
        for _ in range(max_passes):
            candidates = []
            for q in range(self.data.num_cranes):
                route = routes.get(q, [])
                route_len = len(route)
                if route_len <= 1:
                    continue
                base_surrogate = self._route_surrogate_cost(route, aux)
                seen_route_keys = set()
                for i in range(route_len):
                    for j in range(i + 1, route_len):
                        cand_route = list(route)
                        cand_route[i], cand_route[j] = cand_route[j], cand_route[i]
                        route_key = tuple(cand_route)
                        if route_key in seen_route_keys:
                            continue
                        seen_route_keys.add(route_key)
                        span = j - i
                        candidates.append(
                            {
                                "move_type": "swap",
                                "q": q,
                                "i": i,
                                "j": j,
                                "span_rank": 0 if span == 1 else (1 if span <= 3 else 2),
                                "span": span,
                                "surrogate_delta": self._route_surrogate_cost(cand_route, aux) - base_surrogate,
                            }
                        )
                for i in range(route_len):
                    for j in range(route_len):
                        if i == j:
                            continue
                        cand_route = list(route)
                        node = cand_route.pop(i)
                        cand_route.insert(j, node)
                        route_key = tuple(cand_route)
                        if route_key in seen_route_keys:
                            continue
                        seen_route_keys.add(route_key)
                        span = abs(j - i)
                        candidates.append(
                            {
                                "move_type": "insert",
                                "q": q,
                                "i": i,
                                "j": j,
                                "span_rank": 0 if span == 1 else (1 if span <= 3 else 2),
                                "span": span,
                                "surrogate_delta": self._route_surrogate_cost(cand_route, aux) - base_surrogate,
                            }
                        )
            if len(candidates) == 0:
                break
            candidates.sort(
                key=lambda item: (
                    item["span_rank"],
                    0 if item["move_type"] == "swap" else 1,
                    item["surrogate_delta"],
                    item["span"],
                )
            )
            if len(candidates) <= 24:
                prescreened_candidates = candidates
            else:
                prescreen_limit = min(len(candidates), max(24, int(0.4 * len(candidates))))
                prescreened_candidates = candidates[:prescreen_limit]
            improved = False
            for cand in prescreened_candidates:
                move_type = cand["move_type"]
                q = int(cand["q"])
                i = int(cand["i"])
                j = int(cand["j"])
                cand_routes = {k: list(v) for k, v in routes.items()}
                route_q = cand_routes[q]
                if move_type == "swap":
                    route_q[i], route_q[j] = route_q[j], route_q[i]
                else:
                    node = route_q.pop(i)
                    route_q.insert(j, node)
                cand_h = build_h_from_routes(cand_routes, self.data)
                cand_eval = self._rollout_given_h(cand_h, aux)
                if (cand_eval["penalty"], cand_eval["objective"]) < (best_eval["penalty"], best_eval["objective"]):
                    routes = cand_routes
                    best_h = cand_h
                    best_eval = cand_eval
                    improved = True
                    break
            if not improved:
                break
        return best_h, best_eval

    def _route_surrogate_cost(self, route: List[int], aux: AuxState) -> float:
        if len(route) == 0:
            return 0.0
        seq = [self.data.start_job] + list(route) + [self.data.end_job]
        cost = 0.0
        max_i = aux.z1.shape[0]
        max_j = aux.z1.shape[1]
        for a, b in zip(seq[:-1], seq[1:]):
            if 0 <= a < max_i and 0 <= b < max_j:
                cost += float(aux.z1[a, b] + aux.z2[a, b])
        return cost

    def _train_reassign_improve(self, h: np.ndarray, cur_eval: Dict[str, float]) -> Dict[str, float]:
        best_eval = cur_eval
        real_trains = self.data.real_train_ids
        if len(real_trains) <= 1:
            return best_eval
        target_jobs = [j for j in sorted(set(self.data.j_yard_train) | set(self.data.pickup_active_jobs) | set(self.data.train_task_jobs)) if j in self.data.jobs]
        if len(target_jobs) == 0:
            return best_eval
        max_passes = max(1, len(target_jobs))
        for _ in range(max_passes):
            loads = {i: float(np.sum(best_eval["aux"].tra[:, i])) for i in real_trains}
            scored_jobs = []
            for j in target_jobs:
                base_assigned = [i for i in real_trains if best_eval["aux"].tra[j, i] > 0.5]
                if len(base_assigned) == 0:
                    continue
                cur_i = int(base_assigned[0])
                x_j = float(best_eval["x"].get(j, 0.0))
                cap_cur = float(best_eval["aux"].tc[cur_i]) if cur_i < len(best_eval["aux"].tc) else 0.0
                load_cur = loads[cur_i]
                cap_over_cur = max(0.0, load_cur - cap_cur)
                time_violation_cur = max(0.0, float(best_eval["aux"].a[cur_i] + 1.0 - x_j))
                slack_cur = abs(float(x_j - (best_eval["aux"].a[cur_i] + 1.0)))
                job_priority = (
                    cap_over_cur,
                    time_violation_cur,
                    slack_cur,
                    -float(x_j),
                )
                scored_jobs.append((job_priority, j, cur_i, x_j))
            if len(scored_jobs) == 0:
                break
            scored_jobs.sort(reverse=True)
            job_prescreen_k = min(len(scored_jobs), max(4, int(0.4 * len(scored_jobs))))
            prescreened_jobs = scored_jobs[:job_prescreen_k]
            improved = False
            for _, j, cur_i, x_j in prescreened_jobs:
                scored = []
                for cand_i in real_trains:
                    if cand_i == cur_i:
                        continue
                    cap_i = float(best_eval["aux"].tc[cand_i]) if cand_i < len(best_eval["aux"].tc) else 0.0
                    load_after = loads[cand_i] + 1.0
                    cap_over = max(0.0, load_after - cap_i)
                    time_violation = max(0.0, float(best_eval["aux"].a[cand_i] + 1.0 - x_j))
                    slack = abs(float(x_j - (best_eval["aux"].a[cand_i] + 1.0)))
                    scored.append((cap_over, time_violation, slack, loads[cand_i], cand_i))
                if len(scored) == 0:
                    continue
                scored.sort()
                top_candidates = [cand_i for _, _, _, _, cand_i in scored[: min(3, len(scored))]]
                for cand_i in top_candidates:
                    cand_aux = copy.deepcopy(best_eval["aux"])
                    cand_aux.tra[j, :] = 0
                    cand_aux.tra[j, cand_i] = 1
                    cand_eval = self._rollout_given_h(h, cand_aux)
                    if (cand_eval["penalty"], cand_eval["objective"]) < (best_eval["penalty"], best_eval["objective"]):
                        best_eval = cand_eval
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return best_eval

    def _truck_target_time(self, j: int, cur_eval: Dict[str, float]) -> float:
        if j in self.data.pickup_active_jobs:
            return float(cur_eval["x"].get(j, 0.0) + 1.0)
        return float(cur_eval["f"].get(j, cur_eval["x"].get(j, 0.0)) + 1.0)

    def _truck_job_priority(self, j: int, bottleneck_trucks: List[int], cur_eval: Dict[str, float]) -> Tuple[float, float, float, float]:
        assigned_trucks = [n for n in self.data.truck_ids if cur_eval["aux"].p[j, n] > 0.5]
        current_stay = 0.0
        for n in assigned_trucks:
            if n < len(cur_eval["aux"].o) and n < len(cur_eval["aux"].pt):
                current_stay = max(current_stay, float(cur_eval["aux"].o[n] - cur_eval["aux"].pt[n]))
        src = self.data.pickup_source_by_mapped.get(j, self.data.train_task_source_by_mapped.get(j))
        dst_lookup = dict(self.data.pickup_pairs + self.data.train_task_pairs)
        dst = dst_lookup.get(j)
        mapped_gap_proxy = 0.0
        if dst is not None:
            mapped_gap_proxy = max(0.0, float(cur_eval["x"].get(dst, 0.0) - cur_eval["f"].get(j, cur_eval["x"].get(j, 0.0))))
        elif src is not None:
            mapped_gap_proxy = max(0.0, float(cur_eval["x"].get(j, 0.0) - cur_eval["f"].get(src, cur_eval["x"].get(src, 0.0))))
        bottleneck_link = 1.0 if any(n in bottleneck_trucks for n in assigned_trucks) else 0.0
        return (current_stay, mapped_gap_proxy, bottleneck_link, -self._truck_target_time(j, cur_eval))

    def _truck_mode_improve(self, h: np.ndarray, cur_eval: Dict[str, float]) -> Dict[str, float]:
        best_eval = cur_eval
        if self.data.n_size <= 0:
            return best_eval
        candidate_trucks = self.data.empty_real_truck_ids if len(self.data.empty_real_truck_ids) > 0 else self.data.truck_ids
        if len(candidate_trucks) == 0 and len(self.data.truck_ids) == 0:
            return best_eval
        max_passes = max(1, len(self.data.truck_jobs))
        for _ in range(max_passes):
            truck_stays = []
            for n in self.data.truck_ids:
                if n < len(best_eval["aux"].o) and n < len(best_eval["aux"].pt):
                    stay = float(best_eval["aux"].o[n] - best_eval["aux"].pt[n])
                    if stay > 0.0:
                        truck_stays.append((stay, n))
            if len(truck_stays) == 0:
                break
            truck_stays.sort(reverse=True)
            bottleneck_k = min(len(truck_stays), max(2, min(3, int(np.ceil(0.5 * len(truck_stays))))))
            bottleneck_trucks = [n for _, n in truck_stays[:bottleneck_k]]
            related_jobs = set(j for j in self.data.train_task_jobs if j in self.data.jobs)
            pair_lookup = dict(self.data.pickup_pairs + self.data.train_task_pairs)
            reverse_pair_lookup = dict(self.data.pickup_source_by_mapped)
            reverse_pair_lookup.update(self.data.train_task_source_by_mapped)
            for n in bottleneck_trucks:
                for j in self.data.truck_jobs:
                    if best_eval["aux"].p[j, n] > 0.5:
                        related_jobs.add(j)
                        if j in pair_lookup:
                            related_jobs.add(pair_lookup[j])
                        if j in reverse_pair_lookup:
                            related_jobs.add(reverse_pair_lookup[j])
            prescreen_jobs = [j for j in related_jobs if j in self.data.truck_jobs]
            if len(prescreen_jobs) == 0:
                break
            scored_jobs = [
                (self._truck_job_priority(j, bottleneck_trucks, best_eval), j)
                for j in prescreen_jobs
            ]
            scored_jobs.sort(reverse=True)
            job_prescreen_k = min(len(scored_jobs), max(4, int(0.5 * len(scored_jobs))))
            improved = False
            for _, src in scored_jobs[:job_prescreen_k]:
                current_assigned = [n for n in self.data.truck_ids if best_eval["aux"].p[src, n] > 0.5]
                target_time = self._truck_target_time(src, best_eval)
                truck_pool = set(candidate_trucks) | set(current_assigned) | set(bottleneck_trucks)
                scored_trucks = []
                for cand_n in truck_pool:
                    if cand_n is None:
                        continue
                    pt_n = float(best_eval["aux"].pt[cand_n]) if cand_n < len(best_eval["aux"].pt) else 0.0
                    o_n = float(best_eval["aux"].o[cand_n]) if cand_n < len(best_eval["aux"].o) else pt_n
                    predicted_depart = max(o_n, target_time)
                    predicted_stay = max(0.0, predicted_depart - pt_n)
                    stay_now = max(0.0, o_n - pt_n)
                    scored_trucks.append(
                        (
                            predicted_stay,
                            abs(target_time - pt_n),
                            0.0 if cand_n in current_assigned else 1.0,
                            stay_now,
                            cand_n,
                        )
                    )
                scored_trucks.sort()
                top_candidates = [cand_n for _, _, _, _, cand_n in scored_trucks[: min(3, len(scored_trucks))]]
                candidate_order = []
                if len(current_assigned) > 0 and any(n in bottleneck_trucks for n in current_assigned):
                    candidate_order.append(None)
                candidate_order.extend(top_candidates)
                if None not in candidate_order:
                    candidate_order.append(None)
                seen_candidates = set()
                dedup_candidate_order = []
                for cand in candidate_order:
                    if cand in seen_candidates:
                        continue
                    seen_candidates.add(cand)
                    dedup_candidate_order.append(cand)
                for cand in dedup_candidate_order:
                    cand_aux = copy.deepcopy(best_eval["aux"])
                    cand_aux.p[src, :] = 0
                    if cand is not None:
                        cand_aux.p[src, cand] = 1
                    refresh_transport_state(cand_aux, self.data)
                    cand_eval = self._rollout_given_h(h, cand_aux)
                    if (cand_eval["penalty"], cand_eval["objective"]) < (best_eval["penalty"], best_eval["objective"]):
                        best_eval = cand_eval
                        improved = True
                        break
                if improved:
                    break
            if not improved:
                break
        return best_eval

    def evaluate_action(
        self,
        assign_choice: np.ndarray,
        x_choice: np.ndarray,
        priority_score: np.ndarray,
        train_priority: np.ndarray,
        tra_choice: int,
        p_choice: int,
        base_aux: Optional[AuxState] = None,
    ) -> Dict[str, float]:
        start_aux = self.aux if base_aux is None else base_aux
        aux = apply_transport_action(start_aux, tra_choice, p_choice, self.data)
        aux = apply_x_action(aux, x_choice, self.data)
        aux = apply_train_action(aux, train_priority, self.data)
        h = build_h_from_action(assign_choice, priority_score, self.data, aux)
        h, rollout = self._local_swap_improve(h, aux)
        rollout = self._train_reassign_improve(h, rollout)
        rollout = self._truck_mode_improve(h, rollout)
        return {
            "reward": float(rollout["reward"]),
            "objective": float(rollout["objective"]),
            "penalty": float(rollout["penalty"]),
            "makespan": float(rollout["makespan"]),
            "last_train_departure": float(rollout["last_train_departure"]),
            "proc_time_sum": float(rollout["proc_time_sum"]),
            "start_time_sum_excl_4567": float(rollout["start_time_sum_excl_4567"]),
            "mapped_gap_sum": float(rollout["mapped_gap_sum"]),
            "truck_stay_sum": float(rollout["truck_stay_sum"]),
            "alpha": float(self.data.alpha),
            "beta": float(self.data.beta),
            "obj_w_proc_sum": float(self.data.obj_w_proc_sum),
            "obj_w_start_sum": float(self.data.obj_w_start_sum),
            "obj_w_mapped_gap": float(self.data.obj_w_mapped_gap),
            "obj_w_truck_stay": float(self.data.obj_w_truck_stay),
            "penalty_breakdown": rollout["penalty_breakdown"],
            "h": rollout["h"],
            "x": rollout["x"],
            "f": rollout["f"],
            "aux": rollout["aux"],
        }


class PPOTrainer:
    def __init__(
        self,
        env: PPOCraneEnvironment,
        lr: float = 3e-4,
        clip_eps: float = 0.15,
        epochs: int = 4,
        gae_gamma: float = 0.99,
        gae_lambda: float = 0.95,
        mini_batch_size: int = 64,
        max_grad_norm: float = 0.5,
        target_kl: float = 0.01,
        entropy_coef: float = 0.002,
        value_coef: float = 0.5,
        value_clip_eps: float = 0.2,
        advantage_clip: float = 5.0,
        entropy_coef_final: float = 0.0002,
        lr_min_ratio: float = 0.1,
        ema_decay: float = 0.9,
        rollback_patience: int = 20,
        rollback_tolerance: float = 1.0,
        save_root: str = "./outputs/ppo",
    ):
        self.env = env
        self.data = env.data
        self.model = CraneActorCritic(
            num_nodes=self.env.num_nodes,
            num_relations=self.env.num_relations,
            num_real_jobs=len(self.data.real_jobs),
            real_job_indices=self.env.real_job_node_indices,
            real_train_indices=self.env.real_train_node_indices,
            pickup_job_indices=self.env.pickup_job_node_indices,
            train_task_job_indices=self.env.train_task_job_node_indices,
            pickup_pair_indices=self.env.pickup_pair_node_indices,
            train_pair_indices=self.env.train_pair_node_indices,
            num_cranes=self.data.num_cranes,
            num_l1x=self.data.l1x_size,
            num_train_nodes=max(1, self.data.i_size - 2),
            num_pickup_jobs=max(1, len(self.data.pickup_active_jobs)),
            num_train_task_jobs=max(1, len(self.data.train_task_jobs)),
            tra_action_dim=max(1, len(self.data.real_train_ids) + 1),
            p_action_dim=max(1, len(self.env.p_candidate_truck_ids) + 1),
            obs_dim=self.env.obs_dim,
            node_feat_dim=self.env.node_feat_dim,
        )
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.initial_lr = lr
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.gae_gamma = gae_gamma
        self.gae_lambda = gae_lambda
        self.mini_batch_size = mini_batch_size
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.entropy_coef = entropy_coef
        self.initial_entropy_coef = entropy_coef
        self.entropy_coef_final = entropy_coef_final
        self.value_coef = value_coef
        self.value_clip_eps = value_clip_eps
        self.advantage_clip = advantage_clip
        self.lr_min_ratio = lr_min_ratio
        self.ema_decay = ema_decay
        self.rollback_patience = rollback_patience
        self.rollback_tolerance = rollback_tolerance
        self.priority_logprob_weight = 1.0
        self.train_priority_logprob_weight = 0.75
        self.save_root = save_root
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_save_dir = os.path.join(self.save_root, timestamp)
        os.makedirs(self.run_save_dir, exist_ok=True)
        self.best_model_path = os.path.join(self.run_save_dir, "best_model.pth")

    def _set_learning_rate(self, lr_value: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr_value

    def _get_learning_rate(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def _apply_iteration_schedule(self, iteration_idx: int, total_iterations: int) -> None:
        if total_iterations <= 1:
            progress = 1.0
        else:
            progress = float(iteration_idx) / float(total_iterations - 1)
        target_lr = self.initial_lr * (1.0 - (1.0 - self.lr_min_ratio) * progress)
        target_entropy = self.initial_entropy_coef * (1.0 - progress) + self.entropy_coef_final * progress
        current_lr = self._get_learning_rate()
        self._set_learning_rate(min(current_lr, target_lr))
        self.entropy_coef = min(self.entropy_coef, target_entropy)

    def _build_checkpoint_model_config(self) -> Dict[str, object]:
        hidden_dim = int(self.model.node_encoder[0].out_features)
        return {
            "num_nodes": int(self.env.num_nodes),
            "num_relations": int(self.env.num_relations),
            "num_real_jobs": int(len(self.data.real_jobs)),
            "real_job_indices": list(self.env.real_job_node_indices),
            "real_train_indices": list(self.env.real_train_node_indices),
            "pickup_job_indices": list(self.env.pickup_job_node_indices),
            "train_task_job_indices": list(self.env.train_task_job_node_indices),
            "pickup_pair_indices": list(self.env.pickup_pair_node_indices),
            "train_pair_indices": list(self.env.train_pair_node_indices),
            "num_cranes": int(self.data.num_cranes),
            "num_l1x": int(self.data.l1x_size),
            "num_train_nodes": int(max(1, self.data.i_size - 2)),
            "num_pickup_jobs": int(max(1, len(self.data.pickup_active_jobs))),
            "num_train_task_jobs": int(max(1, len(self.data.train_task_jobs))),
            "tra_action_dim": int(max(1, len(self.data.real_train_ids) + 1)),
            "p_action_dim": int(max(1, len(self.env.p_candidate_truck_ids) + 1)),
            "obs_dim": int(self.env.obs_dim),
            "node_feat_dim": int(self.env.node_feat_dim),
            "hidden_dim": hidden_dim,
        }

    def _build_checkpoint_data_config(self) -> Dict[str, object]:
        cfg: Dict[str, object] = {}
        for f in dataclass_fields(SchedulingData):
            if not f.init or f.name.startswith("_"):
                continue
            cfg[f.name] = getattr(self.data, f.name)
        return cfg

    def _summarize_result_metrics(self, result: Dict[str, float]) -> Dict[str, float]:
        return {
            "reward": float(result.get("reward", 0.0)),
            "objective": float(result.get("objective", 0.0)),
            "penalty": float(result.get("penalty", 0.0)),
            "makespan": float(result.get("makespan", 0.0)),
            "mapped_gap_sum": float(result.get("mapped_gap_sum", 0.0)),
            "truck_stay_sum": float(result.get("truck_stay_sum", 0.0)),
        }

    def _save_best_checkpoint(
        self,
        model_state: Dict[str, torch.Tensor],
        optimizer_state: Dict[str, object],
        iteration: int,
        best_key: Tuple[float, float],
        best_metrics_summary: Dict[str, float],
        total_iterations: int,
        batch_size: int,
    ) -> None:
        data_cfg = self._build_checkpoint_data_config()
        model_cfg = self._build_checkpoint_model_config()
        train_cfg = {
            "clip_eps": float(self.clip_eps),
            "epochs": int(self.epochs),
            "gae_gamma": float(self.gae_gamma),
            "gae_lambda": float(self.gae_lambda),
            "mini_batch_size": int(self.mini_batch_size),
            "target_kl": float(self.target_kl),
            "entropy_coef_initial": float(self.initial_entropy_coef),
            "entropy_coef_final": float(self.entropy_coef_final),
            "value_coef": float(self.value_coef),
            "priority_logprob_weight": float(self.priority_logprob_weight),
            "train_priority_logprob_weight": float(self.train_priority_logprob_weight),
            "iterations": int(total_iterations),
            "batch_size": int(batch_size),
        }
        inference_hint = {
            "selection_key": ["penalty", "objective"],
            "recommended_num_candidates_fast": 16,
            "recommended_num_candidates_quality": 128,
            "recommended_max_evals_fast": 4,
            "recommended_max_evals_quality": 32,
        }
        torch.save(
            {
                "model_state_dict": model_state,
                "optimizer_state_dict": optimizer_state,
                "iteration": int(iteration),
                "best_objective": float(best_key[1]),
                "best_penalty": float(best_key[0]),
                "best_key": [float(best_key[0]), float(best_key[1])],
                "best_metrics_summary": best_metrics_summary,
                "best_sample_iteration": int(iteration),
                "best_sample_key": [float(best_key[0]), float(best_key[1])],
                "best_sample_metrics_summary": best_metrics_summary,
                "data_config": data_cfg,
                "initial_aux_state": serialize_aux_state(self.env.aux),
                "model_config": model_cfg,
                "model_class": "CraneActorCritic",
                "train_config": train_cfg,
                "inference_hint": inference_hint,
            },
            self.best_model_path,
        )

    def collect_batch(self, batch_size: int = 32):
        obs = []
        assign_masks = []
        x_masks = []
        tra_masks = []
        p_masks = []
        assign_actions = []
        x_actions = []
        priority_actions = []
        train_priority_actions = []
        tra_actions = []
        p_actions = []
        assign_log_probs = []
        log_probs = []
        rewards = []
        values = []
        dones = []
        metrics = []
        base_aux = copy.deepcopy(self.env.aux)
        base_obs = self.env.build_observation(base_aux)
        x_mask_np = self.env.build_x_mask(base_aux)
        x_mask_tensor = torch.tensor(x_mask_np, dtype=torch.bool).unsqueeze(0)
        tra_mask_np, p_mask_np = self.env.build_transport_masks(base_aux)
        tra_mask_tensor = torch.tensor(tra_mask_np, dtype=torch.bool).unsqueeze(0)
        p_mask_tensor = torch.tensor(p_mask_np, dtype=torch.bool).unsqueeze(0)
        for _ in range(batch_size):
            obs_tensor = torch.tensor(base_obs, dtype=torch.float32).unsqueeze(0)
            _, _, _, _, _, _, tra_logits, p_logits, value = self.model(
                obs_tensor,
                x_mask=x_mask_tensor,
                tra_mask=tra_mask_tensor,
                p_mask=p_mask_tensor,
            )
            tra_dist = Categorical(logits=tra_logits.squeeze(0))
            p_dist = Categorical(logits=p_logits.squeeze(0))
            tra_choice = tra_dist.sample()
            p_choice = p_dist.sample()
            _, x_logits, _, _, _, _, _, _, _ = self.model(
                obs_tensor,
                tra_choice=tra_choice.unsqueeze(0),
                p_choice=p_choice.unsqueeze(0),
                x_mask=x_mask_tensor,
                tra_mask=tra_mask_tensor,
                p_mask=p_mask_tensor,
            )
            x_dist = Categorical(logits=x_logits.squeeze(0))
            x_choice = x_dist.sample()
            assign_mask_np = self.env.build_assignment_mask_from_choices(
                x_choice.detach().cpu().numpy(),
                tra_choice.detach().cpu().numpy(),
                p_choice.detach().cpu().numpy(),
                base_aux=base_aux,
            )
            assign_mask_tensor = torch.tensor(assign_mask_np, dtype=torch.bool).unsqueeze(0)
            masked_assign_logits, _, _, _, _, _, _, _, _ = self.model(
                obs_tensor,
                tra_choice=tra_choice.unsqueeze(0),
                p_choice=p_choice.unsqueeze(0),
                x_choice=x_choice.unsqueeze(0),
                assign_mask=assign_mask_tensor,
                x_mask=x_mask_tensor,
                tra_mask=tra_mask_tensor,
                p_mask=p_mask_tensor,
            )
            assign_dist = Categorical(logits=masked_assign_logits.squeeze(0))
            assign_choice = assign_dist.sample()
            _, _, priority_mean, priority_std, train_priority_mean, train_priority_std, _, _, _ = self.model(
                obs_tensor,
                tra_choice=tra_choice.unsqueeze(0),
                p_choice=p_choice.unsqueeze(0),
                x_choice=x_choice.unsqueeze(0),
                assign_choice=assign_choice.unsqueeze(0),
                assign_mask=assign_mask_tensor,
                x_mask=x_mask_tensor,
                tra_mask=tra_mask_tensor,
                p_mask=p_mask_tensor,
            )
            priority_dist = Normal(priority_mean.squeeze(0), priority_std.squeeze(0))
            priority_sample = priority_dist.sample()
            train_priority_dist = Normal(train_priority_mean.squeeze(0), train_priority_std.squeeze(0))
            train_priority_sample = train_priority_dist.sample()
            lp_assign = assign_dist.log_prob(assign_choice).mean()
            lp_x = x_dist.log_prob(x_choice).mean()
            lp_priority = priority_dist.log_prob(priority_sample).mean()
            lp_train_priority = train_priority_dist.log_prob(train_priority_sample).mean()
            lp_tra = tra_dist.log_prob(tra_choice).mean()
            lp_p = p_dist.log_prob(p_choice).mean()
            total_log_prob = (
                lp_assign
                + lp_x
                + self.priority_logprob_weight * lp_priority
                + self.train_priority_logprob_weight * lp_train_priority
                + lp_tra
                + lp_p
            )
            result = self.env.evaluate_action(
                assign_choice.detach().cpu().numpy(),
                x_choice.detach().cpu().numpy(),
                priority_sample.detach().cpu().numpy(),
                train_priority_sample.detach().cpu().numpy(),
                tra_choice.detach().cpu().numpy(),
                p_choice.detach().cpu().numpy(),
                base_aux=base_aux,
            )
            obs.append(base_obs.copy())
            assign_masks.append(assign_mask_tensor.squeeze(0).detach())
            x_masks.append(x_mask_tensor.squeeze(0).detach())
            tra_masks.append(tra_mask_tensor.squeeze(0).detach())
            p_masks.append(p_mask_tensor.squeeze(0).detach())
            assign_actions.append(assign_choice.detach())
            x_actions.append(x_choice.detach())
            priority_actions.append(priority_sample.detach())
            train_priority_actions.append(train_priority_sample.detach())
            tra_actions.append(tra_choice.detach())
            p_actions.append(p_choice.detach())
            assign_log_probs.append(lp_assign.detach())
            log_probs.append(total_log_prob.detach())
            rewards.append(result["reward"])
            values.append(value.squeeze(0).detach())
            dones.append(1.0)
            metrics.append(result)
        last_value_scalar = torch.tensor(0.0, dtype=torch.float32)
        return obs, assign_masks, x_masks, tra_masks, p_masks, assign_actions, x_actions, priority_actions, train_priority_actions, tra_actions, p_actions, assign_log_probs, log_probs, rewards, values, dones, metrics, last_value_scalar

    def ppo_update(
        self,
        obs,
        assign_masks,
        x_masks,
        tra_masks,
        p_masks,
        assign_actions,
        x_actions,
        priority_actions,
        train_priority_actions,
        tra_actions,
        p_actions,
        old_assign_log_probs,
        old_log_probs,
        rewards,
        values,
        dones,
        last_value,
    ):
        obs_tensor = torch.tensor(np.array(obs), dtype=torch.float32)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        values_tensor = torch.stack(values).float()
        dones_tensor = torch.tensor(dones, dtype=torch.float32)
        last_value_tensor = torch.as_tensor(last_value, dtype=torch.float32)
        next_values = torch.cat([values_tensor[1:], last_value_tensor.view(1)], dim=0)
        next_non_terminal = 1.0 - dones_tensor
        deltas = rewards_tensor + self.gae_gamma * next_values * next_non_terminal - values_tensor
        advantages = torch.zeros_like(deltas)
        gae_acc = torch.tensor(0.0, dtype=torch.float32)
        for t in reversed(range(len(deltas))):
            gae_acc = deltas[t] + self.gae_gamma * self.gae_lambda * next_non_terminal[t] * gae_acc
            advantages[t] = gae_acc
        returns = advantages + values_tensor
        adv_std = advantages.std(unbiased=False)
        if float(adv_std) > 1e-8:
            advantages = (advantages - advantages.mean()) / (adv_std + 1e-8)
        else:
            advantages = advantages - advantages.mean()
        advantages = torch.clamp(advantages, -self.advantage_clip, self.advantage_clip)
        old_log_probs_tensor = torch.stack(old_log_probs).float()
        old_assign_log_probs_tensor = torch.stack(old_assign_log_probs).float()
        assign_masks_tensor = torch.stack(assign_masks).bool()
        x_masks_tensor = torch.stack(x_masks).bool()
        tra_masks_tensor = torch.stack(tra_masks).bool()
        p_masks_tensor = torch.stack(p_masks).bool()
        assign_actions_tensor = torch.stack(assign_actions)
        x_actions_tensor = torch.stack(x_actions)
        priority_actions_tensor = torch.stack(priority_actions).float()
        train_priority_actions_tensor = torch.stack(train_priority_actions).float()
        tra_actions_tensor = torch.stack(tra_actions)
        p_actions_tensor = torch.stack(p_actions)
        assign_actor_loss_value = 0.0
        approx_kl_value = 0.0
        batch_n = obs_tensor.shape[0]
        mini_batch_size = max(1, min(self.mini_batch_size, batch_n))
        stop_early = False
        for _ in range(self.epochs):
            perm = torch.randperm(batch_n)
            for start in range(0, batch_n, mini_batch_size):
                mb_idx = perm[start : start + mini_batch_size]
                obs_mb = obs_tensor[mb_idx]
                adv_mb = advantages[mb_idx]
                ret_mb = returns[mb_idx]
                old_values_mb = values_tensor[mb_idx]
                old_log_probs_mb = old_log_probs_tensor[mb_idx]
                old_assign_log_probs_mb = old_assign_log_probs_tensor[mb_idx]
                assign_masks_mb = assign_masks_tensor[mb_idx]
                x_masks_mb = x_masks_tensor[mb_idx]
                tra_masks_mb = tra_masks_tensor[mb_idx]
                p_masks_mb = p_masks_tensor[mb_idx]
                assign_actions_mb = assign_actions_tensor[mb_idx]
                x_actions_mb = x_actions_tensor[mb_idx]
                priority_actions_mb = priority_actions_tensor[mb_idx]
                train_priority_actions_mb = train_priority_actions_tensor[mb_idx]
                tra_actions_mb = tra_actions_tensor[mb_idx]
                p_actions_mb = p_actions_tensor[mb_idx]
                assign_logits, x_logits, priority_mean, priority_std, train_priority_mean, train_priority_std, tra_logits, p_logits, new_values = self.model(
                    obs_mb,
                    tra_choice=tra_actions_mb,
                    p_choice=p_actions_mb,
                    x_choice=x_actions_mb,
                    assign_choice=assign_actions_mb,
                    assign_mask=assign_masks_mb,
                    x_mask=x_masks_mb,
                    tra_mask=tra_masks_mb,
                    p_mask=p_masks_mb,
                )
                assign_dist = Categorical(logits=assign_logits)
                x_dist = Categorical(logits=x_logits)
                priority_dist = Normal(priority_mean, priority_std)
                train_priority_dist = Normal(train_priority_mean, train_priority_std)
                tra_dist = Categorical(logits=tra_logits)
                p_dist = Categorical(logits=p_logits)
                def reduce_action_logprob(lp: torch.Tensor) -> torch.Tensor:
                    return lp if lp.dim() == 1 else lp.mean(dim=-1)

                new_lp_assign = reduce_action_logprob(assign_dist.log_prob(assign_actions_mb))
                new_lp_x = reduce_action_logprob(x_dist.log_prob(x_actions_mb))
                new_lp_priority = reduce_action_logprob(priority_dist.log_prob(priority_actions_mb))
                new_lp_train_priority = reduce_action_logprob(train_priority_dist.log_prob(train_priority_actions_mb))
                new_lp_tra = reduce_action_logprob(tra_dist.log_prob(tra_actions_mb))
                new_lp_p = reduce_action_logprob(p_dist.log_prob(p_actions_mb))
                new_log_probs = (
                    new_lp_assign
                    + new_lp_x
                    + self.priority_logprob_weight * new_lp_priority
                    + self.train_priority_logprob_weight * new_lp_train_priority
                    + new_lp_tra
                    + new_lp_p
                )
                ratio = torch.exp(new_log_probs - old_log_probs_mb)
                ratio_assign = torch.exp(new_lp_assign - old_assign_log_probs_mb)
                surr1 = ratio * adv_mb
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean()
                assign_surr1 = ratio_assign * adv_mb
                assign_surr2 = torch.clamp(ratio_assign, 1 - self.clip_eps, 1 + self.clip_eps) * adv_mb
                assign_actor_loss = -torch.min(assign_surr1, assign_surr2).mean()
                assign_actor_loss_value = float(assign_actor_loss.detach().cpu().item())
                value_pred_clipped = old_values_mb + torch.clamp(new_values - old_values_mb, -self.value_clip_eps, self.value_clip_eps)
                value_loss_unclipped = (new_values - ret_mb) ** 2
                value_loss_clipped = (value_pred_clipped - ret_mb) ** 2
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                def reduce_entropy(ent: torch.Tensor) -> torch.Tensor:
                    return ent.mean() if ent.dim() == 1 else ent.mean(dim=-1).mean()

                entropy = (
                    reduce_entropy(assign_dist.entropy())
                    + reduce_entropy(x_dist.entropy())
                    + self.priority_logprob_weight * reduce_entropy(priority_dist.entropy())
                    + self.train_priority_logprob_weight * reduce_entropy(train_priority_dist.entropy())
                    + reduce_entropy(tra_dist.entropy())
                    + reduce_entropy(p_dist.entropy())
                )
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()
                approx_kl = torch.mean(old_log_probs_mb - new_log_probs)
                approx_kl_value = float(approx_kl.detach().cpu().item())
                if approx_kl_value > self.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break
        return {"assign_actor_loss": assign_actor_loss_value, "approx_kl": approx_kl_value}

    def train(self, iterations: int = 200, batch_size: int = 32):
        best = {"objective": float("inf"), "penalty": float("inf"), "makespan": float("inf")}
        best_sample_key = (float("inf"), float("inf"))
        best_sample_iter = 0
        best_sample_metrics_summary = None
        save_best_model_state = None
        save_best_optimizer_state = None
        save_best_metrics_summary = None
        cumulative_obj_sum = 0.0
        ema_avg_obj = None
        best_ema_avg_obj = float("inf")
        stable_model_state = None
        stable_optimizer_state = None
        no_improve_iters = 0
        for it in range(iterations):
            self._apply_iteration_schedule(it, iterations)
            # collect_batch 里的 metrics 来自“本次更新前”的策略，best 保存也应绑定该版本参数。
            model_state_before_update = copy.deepcopy(self.model.state_dict())
            optimizer_state_before_update = copy.deepcopy(self.optimizer.state_dict())
            obs, assign_masks, x_masks, tra_masks, p_masks, assign_actions, x_actions, priority_actions, train_priority_actions, tra_actions, p_actions, old_assign_log_probs, old_log_probs, rewards, values, dones, metrics, last_value = self.collect_batch(batch_size)
            ppo_stats = self.ppo_update(
                obs,
                assign_masks,
                x_masks,
                tra_masks,
                p_masks,
                assign_actions,
                x_actions,
                priority_actions,
                train_priority_actions,
                tra_actions,
                p_actions,
                old_assign_log_probs,
                old_log_probs,
                rewards,
                values,
                dones,
                last_value,
            )
            best_iter = min(metrics, key=lambda m: (m["penalty"], m["objective"]))
            iter_obj = float(best_iter["objective"])
            iter_avg_obj = float(np.mean([m["objective"] for m in metrics])) if len(metrics) > 0 else float("inf")
            cumulative_obj_sum += iter_avg_obj
            cum_avg_obj = cumulative_obj_sum / float(it + 1)
            if ema_avg_obj is None:
                ema_avg_obj = iter_avg_obj
            else:
                ema_avg_obj = self.ema_decay * ema_avg_obj + (1.0 - self.ema_decay) * iter_avg_obj
            if (best_iter["penalty"], best_iter["objective"]) < (best["penalty"], best["objective"]):
                best = copy.deepcopy(best_iter)
            iter_save_best = min(metrics, key=lambda m: (m["penalty"], m["objective"]))
            iter_save_key = (float(iter_save_best["penalty"]), float(iter_save_best["objective"]))
            if iter_save_key < best_sample_key:
                best_sample_key = iter_save_key
                best_sample_iter = int(it + 1)
                best_sample_metrics_summary = self._summarize_result_metrics(iter_save_best)
                save_best_model_state = copy.deepcopy(model_state_before_update)
                save_best_optimizer_state = copy.deepcopy(optimizer_state_before_update)
                save_best_metrics_summary = copy.deepcopy(best_sample_metrics_summary)
                self._save_best_checkpoint(
                    model_state=save_best_model_state,
                    optimizer_state=save_best_optimizer_state,
                    iteration=best_sample_iter,
                    best_key=best_sample_key,
                    best_metrics_summary=save_best_metrics_summary,
                    total_iterations=iterations,
                    batch_size=batch_size,
                )
            if ema_avg_obj + 1e-8 < best_ema_avg_obj:
                best_ema_avg_obj = ema_avg_obj
                stable_model_state = copy.deepcopy(self.model.state_dict())
                stable_optimizer_state = copy.deepcopy(self.optimizer.state_dict())
                no_improve_iters = 0
            else:
                no_improve_iters += 1
            if (
                no_improve_iters >= self.rollback_patience
                and ema_avg_obj > best_ema_avg_obj + self.rollback_tolerance
                and stable_model_state is not None
                and stable_optimizer_state is not None
            ):
                self.model.load_state_dict(stable_model_state)
                self.optimizer.load_state_dict(stable_optimizer_state)
                reduced_lr = max(self.initial_lr * self.lr_min_ratio, self._get_learning_rate() * 0.5)
                self._set_learning_rate(reduced_lr)
                self.entropy_coef = max(self.entropy_coef_final, self.entropy_coef * 0.5)
                ema_avg_obj = best_ema_avg_obj
                no_improve_iters = 0
            if (it + 1) % 1 == 0:
                print(
                    f"iter={it + 1} iter_obj={iter_obj:.3f} iter_avg_obj={iter_avg_obj:.3f} cum_avg_obj={cum_avg_obj:.3f} "
                    f"best_obj={best['objective']:.3f} best_penalty={best['penalty']:.3f} "
                    # f"best_sample_obj={best_sample_key[1]:.3f} best_sample_penalty={best_sample_key[0]:.3f} best_sample_iter={best_sample_iter} "
                    f"best_makespan={best['makespan']:.3f} assign_actor_loss={ppo_stats['assign_actor_loss']:.6f} "
                    f"approx_kl={ppo_stats['approx_kl']:.6f} lr={self._get_learning_rate():.6f} entropy_coef={self.entropy_coef:.6f}"
                )
                # print(f"iter={it + 1} current_best_schedule")
                # print(format_schedule(best, self.data))
                # print(format_train_timetable(best, self.data))
                # print(format_truck_timetable(best, self.data))
        if save_best_model_state is not None:
            self._save_best_checkpoint(
                model_state=save_best_model_state,
                optimizer_state=save_best_optimizer_state,
                iteration=best_sample_iter,
                best_key=best_sample_key,
                best_metrics_summary=save_best_metrics_summary,
                total_iterations=iterations,
                batch_size=batch_size,
            )
        best["best_model_path"] = self.best_model_path
        best["best_sample_objective"] = float(best_sample_key[1])
        best["best_sample_penalty"] = float(best_sample_key[0])
        best["best_sample_iteration"] = int(best_sample_iter)
        return best


def extract_crane_tasks(h: np.ndarray, data: SchedulingData) -> Dict[int, List[int]]:
    tasks = {q: [] for q in range(data.num_cranes)}
    for q in range(data.num_cranes):
        current = data.start_job
        visited = set()
        while True:
            next_jobs = np.where(h[q, current] == 1)[0].tolist()
            if len(next_jobs) != 1:
                break
            nxt = int(next_jobs[0])
            if nxt == data.end_job or nxt in visited:
                break
            tasks[q].append(nxt)
            visited.add(nxt)
            current = nxt
    return tasks


def format_schedule(best: Dict[str, float], data: SchedulingData) -> str:
    h = best["h"]
    x = best["x"]
    f = best["f"]
    aux = best["aux"]
    zones = get_crane_zones(data.num_cranes, total_width=6)
    lines = []
    tasks_by_crane = extract_crane_tasks(h, data)
    for q in range(data.num_cranes):
        lines.append(f"Crane {q} (Zone: {zones.get(q, [])}):")
        q_tasks = tasks_by_crane.get(q, [])
        if not q_tasks:
            lines.append("  No assigned real task")
            continue
        for j in q_tasks:
            x_from = int(aux.pai_x[j] - 1)
            y_from = int(aux.pai_y[j] - 1)
            x_to = int(aux.rou_x[j] - 1)
            y_to = int(aux.rou_y[j] - 1)
            start = float(x.get(j, 0.0))
            end = float(f.get(j, start))
            truck_assigned = [n for n in range(data.n_size) if aux.p[j, n] > 0.5]
            train_assigned = [i for i in data.real_train_ids if aux.tra[j, i] > 0.5]
            truck_str = "-" if len(truck_assigned) == 0 else ",".join(str(n) for n in truck_assigned)
            train_str = "-" if len(train_assigned) == 0 else ",".join(str(i) for i in train_assigned)
            lines.append(
                f"  Task {j}-Op1: Start={start:.1f}, End={end:.1f}, "
                f"Loc: ({x_from},{y_from})->({x_to},{y_to}), Transport: {truck_str}/{train_str}"
            )
    return "\n".join(lines)


def format_gamma(best: Dict[str, float], data: SchedulingData) -> str:
    aux = best["aux"]
    lines = ["Gamma values:"]
    key_pairs = []
    key_pairs.extend(data.pickup_pairs)
    key_pairs.extend(data.train_task_pairs)
    for i, j in key_pairs:
        lines.append(f"  gamma[{i},{j}] = {float(aux.gamma[i, j]):.1f}")
    non_zero = np.argwhere(aux.gamma > 0.5)
    if len(non_zero) == 0:
        lines.append("  Non-zero gamma entries: none")
    else:
        pairs = ", ".join([f"({int(i)},{int(j)})" for i, j in non_zero])
        lines.append(f"  Non-zero gamma entries: {pairs}")
    return "\n".join(lines)


def format_transport_vars(best: Dict[str, float], data: SchedulingData) -> str:
    aux = best["aux"]
    lines = ["Transport mode values:"]
    if len(data.pickup_active_jobs) > 0:
        for j_pickup in data.pickup_active_jobs:
            lines.append(f"  s[{j_pickup}] = {float(aux.s[j_pickup]):.1f}")
    else:
        lines.append("  s[pickup] = N/A")
    if len(data.train_task_jobs) > 0:
        for j_train in data.train_task_jobs:
            lines.append(f"  s[{j_train}] = {float(aux.s[j_train]):.1f}")
    else:
        lines.append("  s[train_task] = N/A")

    tra_non_zero = np.argwhere(aux.tra > 0.5)
    if len(tra_non_zero) == 0:
        lines.append("  Non-zero tra entries: none")
    else:
        tra_pairs = ", ".join([f"({int(j)},{int(i)})" for j, i in tra_non_zero])
        lines.append(f"  Non-zero tra entries: {tra_pairs}")

    p_non_zero = np.argwhere(aux.p > 0.5)
    if len(p_non_zero) == 0:
        lines.append("  Non-zero p entries: none")
    else:
        p_pairs = ", ".join([f"({int(j)},{int(n)})" for j, n in p_non_zero])
        lines.append(f"  Non-zero p entries: {p_pairs}")

    lines.append("  tra rows for key jobs:")
    key_jobs = sorted(
        set(data.j_yard_train)
        | set(data.pickup_active_jobs)
        | set(data.pickup_mapped_jobs)
        | set(data.train_task_jobs)
        | set(data.train_task_mapped_jobs)
    )
    real_trains = data.real_train_ids
    for j in key_jobs:
        if j not in data.jobs:
            continue
        row = [int(aux.tra[j, i]) for i in real_trains]
        lines.append(f"    j={j}, tra[i in {real_trains}]={row}, sum={float(np.sum(aux.tra[j, :])):.1f}")

    return "\n".join(lines)


def format_train_timetable(best: Dict[str, float], data: SchedulingData) -> str:
    aux = best["aux"]
    lines = ["Train timetable:"]
    for i in range(data.i_size):
        nxt = np.where(aux.k[i] > 0.5)[0].tolist()
        nxt_train = "-" if len(nxt) == 0 else str(int(nxt[0]))
        lines.append(
            f"  Train {i}: Arrive={float(aux.a[i]):.1f}, Depart={float(aux.d[i]):.1f}, Next={nxt_train}"
        )
    return "\n".join(lines)


def format_truck_timetable(best: Dict[str, float], data: SchedulingData) -> str:
    aux = best["aux"]
    lines = ["Truck timetable:"]
    for n in range(data.n_size):
        assigned = [j for j in data.jobs if aux.p[j, n] > 0.5]
        lines.append(
            f"  Truck {n}: Arrive={float(aux.pt[n]):.1f}, Depart={float(aux.o[n]):.1f}, "
            f"Stay={float(aux.o[n] - aux.pt[n]):.1f}, Jobs={assigned}"
        )
    return "\n".join(lines)


def format_penalty_breakdown(best: Dict[str, float]) -> str:
    lines = ["Penalty breakdown:"]
    b = best.get("penalty_breakdown", {})
    lines.append(f"  flow(cons3-9): {float(b.get('flow', 0.0)):.3f}")
    lines.append(f"  move(z1-z4): {float(b.get('move', 0.0)):.3f}")
    lines.append(f"  seq(cons17*): {float(b.get('seq', 0.0)):.3f}")
    lines.append(f"  time(cons18*): {float(b.get('time', 0.0)):.3f}")
    lines.append(f"  loc(cons25+...): {float(b.get('loc', 0.0)):.3f}")
    lines.append(f"  train(cons47-56): {float(b.get('train', 0.0)):.3f}")
    lines.append(f"  train_container(cons57-62): {float(b.get('train_container', 0.0)):.3f}")
    lines.append(f"  truck(cons41-44): {float(b.get('truck', 0.0)):.3f}")
    lines.append(f"  area(yard-area): {float(b.get('area', 0.0)):.3f}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-cranes", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--obj-w-proc-sum", type=float, default=1.0)
    parser.add_argument("--obj-w-start-sum", type=float, default=1.0)
    parser.add_argument("--obj-w-mapped-gap", type=float, default=1.0)
    parser.add_argument("--obj-w-truck-stay", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-network-root", type=str, default="./outputs/ppo")
    args = parser.parse_args()
    set_global_seed(args.seed)
    data = SchedulingData(
        num_cranes=args.num_cranes,
        alpha=args.alpha,
        beta=args.beta,
        obj_w_proc_sum=args.obj_w_proc_sum,
        obj_w_start_sum=args.obj_w_start_sum,
        obj_w_mapped_gap=args.obj_w_mapped_gap,
        obj_w_truck_stay=args.obj_w_truck_stay,
    )
    env = PPOCraneEnvironment(data)
    trainer = PPOTrainer(env, save_root=args.save_network_root)
    best = trainer.train(iterations=args.iterations, batch_size=args.batch_size)
    print(
        "training_done",
        {
            "reward": best["reward"],
            "objective": best["objective"],
            "penalty": best["penalty"],
            "makespan": best["makespan"],
            "last_train_departure": best["last_train_departure"],
            "proc_time_sum": best["proc_time_sum"],
            "start_time_sum_excl_4567": best["start_time_sum_excl_4567"],
            "mapped_gap_sum": best["mapped_gap_sum"],
            "truck_stay_sum": best["truck_stay_sum"],
            "alpha": best["alpha"],
            "beta": best["beta"],
            "obj_w_proc_sum": best["obj_w_proc_sum"],
            "obj_w_start_sum": best["obj_w_start_sum"],
            "obj_w_mapped_gap": best["obj_w_mapped_gap"],
            "obj_w_truck_stay": best["obj_w_truck_stay"],
            "best_sample_objective": best.get("best_sample_objective", float("inf")),
            "best_sample_penalty": best.get("best_sample_penalty", float("inf")),
            "best_sample_iteration": best.get("best_sample_iteration", 0),
        },
    )
    print("saved_best_model", {"path": best.get("best_model_path", "")})
    print(format_schedule(best, data))
    print(format_gamma(best, data))
    print(format_transport_vars(best, data))
    print(format_train_timetable(best, data))
    print(format_truck_timetable(best, data))
    print(format_penalty_breakdown(best))


if __name__ == "__main__":
    main()
