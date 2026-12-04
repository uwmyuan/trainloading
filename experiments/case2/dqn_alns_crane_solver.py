"""Standalone Branching-DQN baseline for the crane scheduling problem.

Only the general ALNS problem definitions and evaluation helpers are imported.
The environment, entity-aware branching Q-network, replay training,
checkpointing, and inference logic are all implemented in this module.
"""

from collections import deque
from dataclasses import asdict, dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple
import argparse
import copy
import math
import os
import random
import time

import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
except ImportError as exc:  # pragma: no cover
    torch = None
    nn = None
    optim = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

from alns_crane_solver import (
    DecisionVariables,
    FastState,
    ProblemData,
    _allowed_x_values_for_job,
    _evaluate_routes,
    _normalize_train_order,
    _perturb_train_order,
    _roulette_select,
    build_decision_variables,
    build_static_inputs,
    destroy_random,
    destroy_related,
    destroy_worst_time,
    enforce_route_dependencies,
    front_block_local_search,
    get_crane_zones,
    initial_routes,
    load_inputs,
    objective_value,
    penalty_value,
    polish_routes_for_early_start,
    print_sensitivity_like_schedule,
    repair_greedy_insertion,
    repair_random_insertion,
    repair_regret_insertion,
)


@dataclass
class DQNConfig:
    episodes: int = 150
    steps_per_episode: int = 80
    replay_capacity: int = 50000
    warmup_steps: int = 512
    batch_size: int = 128
    train_frequency: int = 1
    gradient_steps: int = 1
    gamma: float = 0.98
    learning_rate: float = 1e-4
    target_update_interval: int = 500
    epsilon_start: float = 1.0
    epsilon_end: float = 0.08
    epsilon_decay_steps: int = 30000
    max_grad_norm: float = 5.0
    hidden_size: int = 128
    seed: int = 42
    score_scale: float = 100.0
    accept_temperature: float = 20.0
    use_front_local_search: bool = True
    local_search_interval: int = 10
    log_each_iteration: bool = True
    log_each_episode: bool = True
    infer_eval_seeds: Tuple[int, ...] = ()
    infer_every_episodes: int = 1
    infer_steps: Optional[int] = None
    checkpoint_path: str = "dqn_alns_best_model.pt"
    # 推理期配置：共享一次 Q 网络前向，比较多个动作候选，再用 ALNS 打磨。
    infer_num_candidates: int = 4
    infer_sample_temperature: float = 1.0
    infer_local_search_interval: int = 3
    infer_polish_iters: int = 50
    infer_polish_mode: str = "alns"
    # 墙钟训练预算（秒），>0 时在 episode 边界停止并保存可续跑 checkpoint；0 表示不限制。
    time_budget_s: float = 0.0


@dataclass
class SolutionSnapshot:
    routes: Dict[int, List[int]]
    activation_hints: Set[int]
    truck_x_hints: Dict[int, float]
    train_order: List[int]
    train_assignment_hints: Dict[int, int]
    obj: float
    penalty: float
    score: float


def _snapshot_to_payload(snapshot: Optional[SolutionSnapshot]) -> Optional[Dict[str, object]]:
    """Serialize a SolutionSnapshot into plain Python types for torch.save."""
    if snapshot is None:
        return None
    return {
        "routes": {int(k): list(v) for k, v in snapshot.routes.items()},
        "activation_hints": list(snapshot.activation_hints),
        "truck_x_hints": {int(k): float(v) for k, v in snapshot.truck_x_hints.items()},
        "train_order": list(snapshot.train_order),
        "train_assignment_hints": {int(k): int(v) for k, v in snapshot.train_assignment_hints.items()},
        "obj": float(snapshot.obj),
        "penalty": float(snapshot.penalty),
        "score": float(snapshot.score),
    }


def _snapshot_from_payload(payload: Optional[Dict[str, object]]) -> Optional[SolutionSnapshot]:
    """Reconstruct a SolutionSnapshot from a payload produced by _snapshot_to_payload."""
    if not payload:
        return None
    return SolutionSnapshot(
        routes={int(k): list(v) for k, v in payload["routes"].items()},
        activation_hints=set(payload["activation_hints"]),
        truck_x_hints={int(k): float(v) for k, v in payload["truck_x_hints"].items()},
        train_order=list(payload["train_order"]),
        train_assignment_hints={int(k): int(v) for k, v in payload["train_assignment_hints"].items()},
        obj=float(payload["obj"]),
        penalty=float(payload["penalty"]),
        score=float(payload["score"]),
    )


def _is_better(
    candidate_penalty: float,
    candidate_score: float,
    reference_penalty: float,
    reference_score: float,
) -> bool:
    """Compare solutions lexicographically: feasibility first, then score."""
    candidate_feasible = candidate_penalty <= 1e-9
    reference_feasible = reference_penalty <= 1e-9
    if candidate_feasible != reference_feasible:
        return candidate_feasible and not reference_feasible
    return candidate_score + 1e-9 < reference_score


class CraneDQNEnv:
    """Standalone DQN environment for constructing and evaluating schedules."""

    def __init__(self, data: ProblemData, config: DQNConfig, static_inputs: Optional[Dict[str, Dict]] = None):
        self.data = data
        self.config = config
        self.static_inputs = static_inputs if static_inputs is not None else build_static_inputs(data, load_inputs(data))
        self.rng = random.Random(config.seed)

        self.real_jobs = list(data.real_jobs)
        self.job_index = {j: idx for idx, j in enumerate(self.real_jobs)}
        self.max_jobs = max(1, len(self.real_jobs))
        self.max_pos = self.max_jobs + 1
        self.priority_bins = max(1, len(self.real_jobs))

        self.flippable_src = sorted([
            j for j in list(data.pickup_jobs) + list(data.train_task_jobs)
            if j in data.jobs and j in data.mapped_source_by_job.values()
        ])
        self.dynamic_pickup_jobs = sorted([j for j in data.pickup_jobs if j in data.jobs])
        self.train_assignable_jobs = sorted([
            j for j in list(data.yard_train_jobs) + list(data.pickup_jobs)
            if j in data.jobs
        ])
        self.real_train_ids = list(data.real_train_ids)
        self.truck_ids = list(data.truck_ids)

        self.state_global_dim = 8
        self.entity_feat_dim = 19
        self.train_node_offset = self.max_jobs
        self.truck_node_offset = self.train_node_offset + len(self.real_train_ids)
        self.crane_node_offset = self.truck_node_offset + len(self.truck_ids)
        self.entity_count = self.crane_node_offset + len(self.data.cranes)
        self.train_node_index = {i: self.train_node_offset + idx for idx, i in enumerate(self.real_train_ids)}
        self.truck_node_index = {n: self.truck_node_offset + idx for idx, n in enumerate(self.truck_ids)}
        self.crane_node_index = {q: self.crane_node_offset + idx for idx, q in enumerate(self.data.cranes)}
        self.dense_obs_dim = self.state_global_dim + self.entity_count * self.entity_feat_dim

        self.routes: Dict[int, List[int]] = {}
        self.activation_hints: Set[int] = set()
        self.truck_x_hints: Dict[int, float] = {}
        self.train_order: List[int] = []
        self.train_assignment_hints: Dict[int, int] = {}
        self.fast_state: Optional[FastState] = None
        self.obj = 0.0
        self.penalty = 0.0
        self.score = 0.0
        self.best_snapshot: Optional[SolutionSnapshot] = None
        self.step_id = 0
        self._last_local_search_step = 0

    @property
    def obs_dim(self) -> int:
        return self.dense_obs_dim

    @property
    def action_dims(self) -> List[int]:
        return (
            [2 for _ in self.flippable_src]
            + [max(1, len(self.real_train_ids) + 1) for _ in self.train_assignable_jobs]
            + [max(1, len(self.real_train_ids)) for _ in self.real_train_ids]
            + [max(1, self.data.num_cranes) for _ in range(self.max_jobs)]
            + [self.priority_bins for _ in range(self.max_jobs)]
            + [max(1, self.data.l1x_size) for _ in self.dynamic_pickup_jobs]
        )

    @property
    def assignment_head_start(self) -> int:
        return len(self.flippable_src) + len(self.train_assignable_jobs) + len(self.real_train_ids)

    def reset(self) -> List[float]:
        self.routes = initial_routes(self.data)
        self.routes = enforce_route_dependencies(self.routes, self.data)
        self.train_order = _normalize_train_order(self.data)
        self.routes = polish_routes_for_early_start(
            self.routes,
            self.data,
            self.static_inputs,
            train_order=self.train_order,
        )
        self.routes = enforce_route_dependencies(self.routes, self.data)
        self.activation_hints = set()
        self.truck_x_hints = {}
        self.train_assignment_hints = {}
        self.step_id = 0
        self._last_local_search_step = 0

        if self.config.use_front_local_search:
            self.routes = front_block_local_search(
                self.routes,
                self.data,
                self.static_inputs,
                block_size=5,
                activation_hints=self.activation_hints,
                truck_x_hints=self.truck_x_hints,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )

        self._evaluate_current()
        self.best_snapshot = self._snapshot()
        return self._obs()

    def step(self, action: List[int]) -> Tuple[List[float], float, bool, Dict[str, float]]:
        previous = self._snapshot()
        prev_score = self.score
        prev_penalty = self.penalty
        prev_obj = self.obj

        self._apply_action(action)
        # _construct_solution_from_action already enforces dependencies.  Polish can
        # reorder the route prefix, so dependencies are enforced once afterwards.
        self.routes = polish_routes_for_early_start(
            self.routes,
            self.data,
            self.static_inputs,
            train_order=self.train_order,
        )
        self.routes = enforce_route_dependencies(self.routes, self.data)

        if (
            self.config.use_front_local_search
            and self.config.local_search_interval > 0
            and self.step_id > 0
            and self.step_id % self.config.local_search_interval == 0
        ):
            self.routes = front_block_local_search(
                self.routes,
                self.data,
                self.static_inputs,
                block_size=5,
                activation_hints=self.activation_hints,
                truck_x_hints=self.truck_x_hints,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )
            self._last_local_search_step = self.step_id

        self._evaluate_current()
        accepted = self._accept_candidate(prev_score, prev_penalty, prev_obj)
        if accepted:
            reward = self._reward(prev_score, prev_penalty, prev_obj)
        else:
            candidate_penalty = self.penalty
            candidate_score = self.score
            self.restore(previous)
            reward = -0.05
            if candidate_penalty > prev_penalty + 1e-9:
                reward -= 1.0
            if candidate_score > prev_score + 1e-9:
                reward -= min(2.0, (candidate_score - prev_score) / max(self.config.score_scale, abs(prev_score), 1.0))

        if self.best_snapshot is None or _is_better(
            self.penalty,
            self.score,
            self.best_snapshot.penalty,
            self.best_snapshot.score,
        ):
            self.best_snapshot = self._snapshot()
            reward += 5.0

        self.step_id += 1
        done = self.step_id >= self.config.steps_per_episode
        info = {
            "obj": float(self.obj),
            "penalty": float(self.penalty),
            "score": float(self.score),
            "best_score": float(self.best_snapshot.score if self.best_snapshot else self.score),
        }
        return self._obs(), reward, done, info

    def _accept_candidate(self, prev_score: float, prev_penalty: float, prev_obj: float) -> bool:
        if self.penalty + 1e-9 < prev_penalty:
            return True
        if abs(self.penalty - prev_penalty) <= 1e-9:
            if self.obj <= prev_obj + 1e-9:
                return True
            delta_obj = self.obj - prev_obj
            prob = math.exp(-delta_obj / max(self.config.accept_temperature, 1e-9))
            return self.rng.random() < prob
        if self.score + 1e-9 < prev_score:
            return True
        return False

    def restore(self, snapshot: SolutionSnapshot) -> None:
        self.routes = copy.deepcopy(snapshot.routes)
        self.activation_hints = set(snapshot.activation_hints)
        self.truck_x_hints = dict(snapshot.truck_x_hints)
        self.train_order = list(snapshot.train_order)
        self.train_assignment_hints = dict(snapshot.train_assignment_hints)
        self._evaluate_current()

    def _full_snapshot(self) -> Dict[str, object]:
        """Capture all mutable inference state so candidate trials are isolated."""
        return {
            "solution": self._snapshot(),
            "step_id": self.step_id,
            "last_local_search_step": self._last_local_search_step,
            "best_snapshot": copy.deepcopy(self.best_snapshot),
            "rng_state": self.rng.getstate(),
        }

    def restore_full(self, snapshot: Dict[str, object]) -> None:
        solution: SolutionSnapshot = snapshot["solution"]
        self.routes = copy.deepcopy(solution.routes)
        self.activation_hints = set(solution.activation_hints)
        self.truck_x_hints = dict(solution.truck_x_hints)
        self.train_order = list(solution.train_order)
        self.train_assignment_hints = dict(solution.train_assignment_hints)
        self.step_id = int(snapshot["step_id"])
        self._last_local_search_step = int(snapshot["last_local_search_step"])
        self.best_snapshot = copy.deepcopy(snapshot["best_snapshot"])
        self.rng.setstate(snapshot["rng_state"])
        self._evaluate_current()

    def _snapshot(self) -> SolutionSnapshot:
        return SolutionSnapshot(
            routes=copy.deepcopy(self.routes),
            activation_hints=set(self.activation_hints),
            truck_x_hints=dict(self.truck_x_hints),
            train_order=list(self.train_order),
            train_assignment_hints=dict(self.train_assignment_hints),
            obj=float(self.obj),
            penalty=float(self.penalty),
            score=float(self.score),
        )

    def _evaluate_current(self) -> None:
        self.obj, self.penalty, self.score, self.fast_state = _evaluate_routes(
            self.routes,
            self.data,
            self.static_inputs,
            activation_hints=self.activation_hints,
            truck_x_hints=self.truck_x_hints,
            train_order=self.train_order,
            train_assignment_hints=self.train_assignment_hints,
        )

    def _reward(self, prev_score: float, prev_penalty: float, prev_obj: float) -> float:
        scale = max(self.config.score_scale, abs(prev_score), 1.0)
        reward = (prev_score - self.score) / scale
        reward += 0.25 * (prev_obj - self.obj) / max(self.config.score_scale, abs(prev_obj), 1.0)
        if self.penalty + 1e-9 < prev_penalty:
            reward += 1.0
        elif self.penalty > prev_penalty + 1e-9:
            reward -= 2.0
        if self.penalty <= 1e-9:
            reward += 0.1
        return max(-10.0, min(10.0, reward))

    def _apply_action(self, action: List[int]) -> None:
        self._construct_solution_from_action(action)

    def _construct_solution_from_action(self, action: List[int]) -> None:
        cursor = 0
        hints: Set[int] = set()
        for src in self.flippable_src:
            choice = int(action[cursor]) if cursor < len(action) else 0
            cursor += 1
            if choice % 2 == 1:
                hints.add(src)
        self.activation_hints = hints

        train_assignment: Dict[int, int] = {}
        train_choice_dim = len(self.real_train_ids) + 1
        none_choice = len(self.real_train_ids)
        for job in self.train_assignable_jobs:
            choice = int(action[cursor]) if cursor < len(action) else none_choice
            cursor += 1
            choice = choice % max(1, train_choice_dim)
            if choice < len(self.real_train_ids):
                train_assignment[job] = self.real_train_ids[choice]
        self.train_assignment_hints = train_assignment

        train_priorities: List[Tuple[int, int, int]] = []
        for idx, train_id in enumerate(self.real_train_ids):
            priority = int(action[cursor]) if cursor < len(action) else idx
            cursor += 1
            train_priorities.append((priority, idx, train_id))
        if train_priorities:
            self.train_order = [train_id for _priority, _idx, train_id in sorted(train_priorities)]

        assign_choices = action[cursor:cursor + self.max_jobs]
        cursor += self.max_jobs
        priority_choices = action[cursor:cursor + self.max_jobs]
        cursor += self.max_jobs

        routes = {q: [] for q in self.data.cranes}
        ranked_jobs: List[Tuple[int, int, int, int]] = []
        for idx, job in enumerate(self.real_jobs):
            compatible = self._compatible_cranes(job)
            raw_q = int(assign_choices[idx]) if idx < len(assign_choices) else compatible[0]
            q = raw_q if raw_q in compatible else compatible[0]
            priority = int(priority_choices[idx]) if idx < len(priority_choices) else idx
            ranked_jobs.append((priority, idx, q, job))
        for _priority, _idx, q, job in sorted(ranked_jobs):
            routes[q].append(job)
        self.routes = enforce_route_dependencies(routes, self.data)

        truck_x_hints: Dict[int, float] = {}
        for job in self.dynamic_pickup_jobs:
            choice = int(action[cursor]) if cursor < len(action) else 0
            cursor += 1
            allowed = _allowed_x_values_for_job(self.data, self.routes, job)
            if allowed:
                truck_x_hints[job] = float(allowed[choice % len(allowed)])
        self.truck_x_hints = truck_x_hints

    def _job_from_action(self, raw_idx: int) -> Optional[int]:
        if not self.real_jobs:
            return None
        return self.real_jobs[int(raw_idx) % len(self.real_jobs)]

    def _find_job(self, job: int) -> Optional[Tuple[int, int]]:
        for q in self.data.cranes:
            if job in self.routes.get(q, []):
                return q, self.routes[q].index(job)
        return None

    def _compatible_cranes(self, job: int) -> List[int]:
        if self.fast_state is None:
            return list(self.data.cranes)
        zone_map, _crane_zones = get_crane_zones(self.data.num_cranes, self.data.l1x_size)
        candidates: List[int] = []
        for x_value in (self.fast_state.pai_x.get(job), self.fast_state.rou_x.get(job)):
            if x_value is None:
                continue
            l1x = int(round(x_value - 1.0))
            q = zone_map.get(l1x)
            if q is not None and q not in candidates:
                candidates.append(q)
        if not candidates:
            return list(self.data.cranes)
        current = self._find_job(job)
        if current is not None and current[0] not in candidates:
            candidates.append(current[0])
        return candidates

    def _move_job(self, action: List[int]) -> None:
        job = self._job_from_action(action[1])
        if job is None:
            return
        found = self._find_job(job)
        if found is None:
            return
        old_q, old_idx = found
        compatible = self._compatible_cranes(job)
        target_q = compatible[int(action[3]) % len(compatible)]
        route = self.routes[old_q]
        route.pop(old_idx)
        target_route = self.routes[target_q]
        insert_idx = min(int(action[4]) % self.max_pos, len(target_route))
        target_route.insert(insert_idx, job)

    def _swap_jobs(self, action: List[int]) -> None:
        job_a = self._job_from_action(action[1])
        job_b = self._job_from_action(action[2])
        if job_a is None or job_b is None or job_a == job_b:
            return
        found_a = self._find_job(job_a)
        found_b = self._find_job(job_b)
        if found_a is None or found_b is None:
            return
        qa, ia = found_a
        qb, ib = found_b
        if qb not in self._compatible_cranes(job_a):
            return
        if qa not in self._compatible_cranes(job_b):
            return
        self.routes[qa][ia], self.routes[qb][ib] = self.routes[qb][ib], self.routes[qa][ia]

    def _flip_activation(self, action: List[int]) -> None:
        if not self.flippable_src:
            return
        src = self.flippable_src[int(action[5]) % len(self.flippable_src)]
        if src in self.activation_hints:
            self.activation_hints.discard(src)
        else:
            self.activation_hints.add(src)

    def _set_truck_x(self, action: List[int]) -> None:
        if not self.dynamic_pickup_jobs:
            return
        job = self.dynamic_pickup_jobs[int(action[6]) % len(self.dynamic_pickup_jobs)]
        allowed = _allowed_x_values_for_job(self.data, self.routes, job)
        if not allowed:
            return
        self.truck_x_hints[job] = float(allowed[int(action[7]) % len(allowed)])

    def _swap_train_order(self, action: List[int]) -> None:
        if len(self.train_order) <= 1:
            return
        i = int(action[1]) % len(self.train_order)
        j = int(action[2]) % len(self.train_order)
        if i != j:
            self.train_order[i], self.train_order[j] = self.train_order[j], self.train_order[i]

    def _assign_train(self, action: List[int]) -> None:
        if not self.train_assignable_jobs or not self.real_train_ids:
            return
        job = self.train_assignable_jobs[int(action[8]) % len(self.train_assignable_jobs)]
        train = self.real_train_ids[int(action[9]) % len(self.real_train_ids)]
        if job in self.train_assignment_hints and self.train_assignment_hints[job] == train:
            del self.train_assignment_hints[job]
        else:
            self.train_assignment_hints[job] = train

    def _obs(self) -> List[float]:
        st = self.fast_state
        if st is None:
            return [0.0 for _ in range(self.dense_obs_dim)]

        score_scale = max(self.config.score_scale, abs(self.score), 1.0)
        best_score = self.best_snapshot.score if self.best_snapshot is not None else self.score
        global_features: List[float] = [
            self.obj / score_scale,
            self.penalty / max(1.0, self.data.penalty_weight),
            self.score / score_scale,
            best_score / max(self.config.score_scale, abs(best_score), 1.0),
            self.step_id / max(1, self.config.steps_per_episode),
            len(self.activation_hints) / max(1, len(self.flippable_src)),
            len(self.real_jobs) / max(1.0, float(len(self.data.jobs))),
            len(self.real_train_ids) / max(1.0, float(len(self.data.train_ids))),
        ]

        node_features = [[0.0 for _ in range(self.entity_feat_dim)] for _ in range(self.entity_count)]
        max_train_id = max(1.0, float(max(self.data.train_ids)))
        max_truck_id = max(1.0, float(max(self.truck_ids))) if self.truck_ids else 1.0

        for q in self.data.cranes:
            route = self.routes.get(q, [])
            node_idx = self.crane_node_index[q]
            node_features[node_idx][3] = 1.0
            node_features[node_idx][4] = (q + 1.0) / max(1.0, float(self.data.num_cranes))
            node_features[node_idx][5] = len(route) / max(1, len(self.real_jobs))
            node_features[node_idx][6] = max([st.f.get(j, 0.0) for j in route], default=0.0) / score_scale

        for job in self.real_jobs:
            node_idx = self.job_index[job]
            q_norm = 0.0
            pos_norm = 0.0
            found = self._find_job(job)
            if found is not None:
                q, pos = found
                q_norm = (q + 1.0) / max(1.0, float(self.data.num_cranes))
                pos_norm = (pos + 1.0) / max(1.0, float(self.max_jobs))
            mapped_active = 1.0 if job in st.gamma_pair else 0.0
            source_active = 1.0 if st.s.get(job, 0) == 1 else 0.0
            train_id = st.tra_by_job.get(job, -1)
            truck_id = st.p_by_job.get(job, -1)
            node_features[node_idx][:self.entity_feat_dim] = [
                1.0,
                0.0,
                0.0,
                0.0,
                job / max(1.0, float(max(self.data.jobs))),
                q_norm,
                pos_norm,
                st.x.get(job, 0.0) / score_scale,
                st.f.get(job, 0.0) / score_scale,
                st.pai_x.get(job, 0.0) / max(1.0, float(self.data.l1x_size)),
                st.pai_y.get(job, 0.0) / max(1.0, float(self.data.l1y_size)),
                st.rou_x.get(job, 0.0) / max(1.0, float(self.data.l1x_size)),
                st.rou_y.get(job, 0.0) / max(1.0, float(self.data.l1y_size)),
                st.z3.get(job, 0.0) / max(1.0, float(self.data.l1x_size)),
                st.z4.get(job, 0.0) / max(1.0, float(self.data.l1y_size)),
                mapped_active,
                source_active,
                (train_id + 1.0) / max(1.0, float(len(self.data.train_ids))),
                (truck_id + 1.0) / max(1.0, float(len(self.data.truck_ids))),
            ]

        for train in self.real_train_ids:
            node_idx = self.train_node_index[train]
            used = sum(1 for _j, i in st.tra_by_job.items() if i == train)
            cap = st.tc.get(train, max(1.0, float(len(self.real_jobs))))
            node_features[node_idx][1] = 1.0
            node_features[node_idx][4] = train / max_train_id
            node_features[node_idx][5] = used / max(1.0, cap)
            node_features[node_idx][6] = st.a.get(train, 0.0) / score_scale
            node_features[node_idx][7] = st.d.get(train, 0.0) / score_scale
            node_features[node_idx][8] = cap / max(1.0, float(len(self.real_jobs)))

        for truck in self.truck_ids:
            node_idx = self.truck_node_index[truck]
            assigned = [j for j, n in st.p_by_job.items() if n == truck]
            node_features[node_idx][2] = 1.0
            node_features[node_idx][4] = truck / max_truck_id
            node_features[node_idx][5] = len(assigned) / max(1, len(self.real_jobs))
            node_features[node_idx][6] = st.pt.get(truck, 0.0) / score_scale
            node_features[node_idx][7] = st.o.get(truck, 0.0) / score_scale

        flat_nodes = [value for row in node_features for value in row]
        features = global_features + flat_nodes

        return [float(x) for x in features]


class BranchingQNetwork(nn.Module):
    """Entity-aware dueling Q-network with shared heads for equal action types."""

    def __init__(self, obs_dim: int, env: CraneDQNEnv, hidden_size: int):
        super().__init__()
        if obs_dim != env.obs_dim:
            raise ValueError(f"obs_dim={obs_dim} does not match dense obs_dim={env.obs_dim}")
        self.env = env
        self.action_dims = list(env.action_dims)
        self.global_dim = env.state_global_dim
        self.entity_count = env.entity_count
        self.entity_feat_dim = env.entity_feat_dim
        self.node_encoder = nn.Sequential(
            nn.Linear(self.entity_feat_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.global_dim, hidden_size),
            nn.ReLU(),
        )
        self.global_fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
        )
        self.value = nn.Linear(hidden_size, 1)
        self.activation_advantage = nn.Linear(hidden_size, 2)
        self.train_assignment_advantage = nn.Linear(
            hidden_size, max(1, len(env.real_train_ids) + 1)
        )
        self.train_order_advantage = nn.Linear(
            hidden_size, max(1, len(env.real_train_ids))
        )
        self.job_assignment_advantage = nn.Linear(
            hidden_size, max(1, env.data.num_cranes)
        )
        self.job_priority_advantage = nn.Linear(hidden_size, env.priority_bins)
        self.truck_x_advantage = nn.Linear(hidden_size, max(1, env.data.l1x_size))

        self.register_buffer(
            "flippable_nodes",
            torch.tensor([env.job_index[j] for j in env.flippable_src], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "train_assignable_nodes",
            torch.tensor(
                [env.job_index[j] for j in env.train_assignable_jobs], dtype=torch.long
            ),
            persistent=False,
        )
        self.register_buffer(
            "train_nodes",
            torch.tensor(
                [env.train_node_index[train_id] for train_id in env.real_train_ids],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "job_nodes",
            torch.tensor([env.job_index[j] for j in env.real_jobs], dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "dynamic_pickup_nodes",
            torch.tensor(
                [env.job_index[j] for j in env.dynamic_pickup_jobs], dtype=torch.long
            ),
            persistent=False,
        )

        zone_map, _ = get_crane_zones(env.data.num_cranes, env.data.l1x_size)
        x_to_crane = [int(zone_map.get(x_idx, 0)) for x_idx in range(env.data.l1x_size)]
        self.register_buffer(
            "x_to_crane_tensor", torch.tensor(x_to_crane, dtype=torch.long), persistent=False
        )

    def _split_obs(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = obs.shape[0]
        global_features = obs[:, :self.global_dim]
        node_features = obs[:, self.global_dim:].reshape(
            batch_size, self.entity_count, self.entity_feat_dim
        )
        return global_features, node_features

    def _encode(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        global_features, node_features = self._split_obs(obs)
        node_hidden = self.node_encoder(node_features)
        pooled = node_hidden.mean(dim=1)
        encoded_global = self.global_encoder(global_features)
        global_hidden = self.global_fusion(torch.cat([pooled, encoded_global], dim=-1))
        return global_hidden, node_hidden + global_hidden.unsqueeze(1)

    @staticmethod
    def _dueling_q(value: torch.Tensor, advantage: torch.Tensor) -> torch.Tensor:
        return value + advantage - advantage.mean(dim=-1, keepdim=True)

    def _assignment_masks(self, obs: torch.Tensor) -> torch.Tensor:
        _global_features, nodes = self._split_obs(obs)
        batch_size = obs.shape[0]
        jobs = nodes[:, :self.env.max_jobs, :]
        num_cranes = max(1, self.env.data.num_cranes)
        mask = torch.zeros(
            (batch_size, self.env.max_jobs, num_cranes), dtype=torch.bool, device=obs.device
        )
        for feat_idx in (9, 11):
            x_norm = jobs[:, :, feat_idx]
            valid = x_norm > 1e-8
            x_idx = torch.round(x_norm * float(self.env.data.l1x_size) - 1.0).long()
            x_idx = x_idx.clamp(0, max(0, self.env.data.l1x_size - 1))
            crane_idx = self.x_to_crane_tensor[x_idx].clamp(0, num_cranes - 1)
            one_hot = torch.zeros_like(mask)
            one_hot.scatter_(2, crane_idx.unsqueeze(-1), True)
            mask = mask | (one_hot & valid.unsqueeze(-1))
        return torch.where(mask.any(dim=-1, keepdim=True), mask, torch.ones_like(mask))

    def forward(self, obs: torch.Tensor, mask_invalid: bool = True) -> List[torch.Tensor]:
        global_hidden, node_hidden = self._encode(obs)
        value = self.value(global_hidden)
        outputs: List[torch.Tensor] = []

        if self.flippable_nodes.numel() > 0:
            hidden = node_hidden.index_select(1, self.flippable_nodes)
            outputs.extend(
                self._dueling_q(value, self.activation_advantage(hidden[:, idx, :]))
                for idx in range(hidden.shape[1])
            )
        if self.train_assignable_nodes.numel() > 0:
            hidden = node_hidden.index_select(1, self.train_assignable_nodes)
            outputs.extend(
                self._dueling_q(
                    value, self.train_assignment_advantage(hidden[:, idx, :])
                )
                for idx in range(hidden.shape[1])
            )
        if self.train_nodes.numel() > 0:
            hidden = node_hidden.index_select(1, self.train_nodes)
            outputs.extend(
                self._dueling_q(value, self.train_order_advantage(hidden[:, idx, :]))
                for idx in range(hidden.shape[1])
            )

        job_hidden = node_hidden.index_select(1, self.job_nodes)
        outputs.extend(
            self._dueling_q(
                value, self.job_assignment_advantage(job_hidden[:, idx, :])
            )
            for idx in range(job_hidden.shape[1])
        )
        outputs.extend(
            self._dueling_q(value, self.job_priority_advantage(job_hidden[:, idx, :]))
            for idx in range(job_hidden.shape[1])
        )

        if self.dynamic_pickup_nodes.numel() > 0:
            hidden = node_hidden.index_select(1, self.dynamic_pickup_nodes)
            outputs.extend(
                self._dueling_q(value, self.truck_x_advantage(hidden[:, idx, :]))
                for idx in range(hidden.shape[1])
            )

        if mask_invalid and self.env.max_jobs > 0:
            masks = self._assignment_masks(obs)
            offset = self.env.assignment_head_start
            for job_idx in range(self.env.max_jobs):
                outputs[offset + job_idx] = outputs[offset + job_idx].masked_fill(
                    ~masks[:, job_idx, :], -1e9
                )
        return outputs

    def greedy_actions(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.stack([q.argmax(dim=-1) for q in self(obs)], dim=-1)


Transition = Tuple[List[float], List[int], float, List[float], bool]


def _finalize_result(data: ProblemData, env: CraneDQNEnv, snapshot: SolutionSnapshot, iteration_log: List[Dict[str, float]]) -> Dict[str, object]:
    best_vars: DecisionVariables = build_decision_variables(
        data,
        snapshot.routes,
        env.static_inputs,
        activation_hints=snapshot.activation_hints,
        truck_x_hints=snapshot.truck_x_hints,
        train_order=snapshot.train_order,
        train_assignment_hints=snapshot.train_assignment_hints,
    )
    best_obj = objective_value(data, best_vars)
    best_penalty = penalty_value(data, best_vars)
    best_score = best_obj + data.penalty_weight * best_penalty
    return {
        "best_obj": best_obj,
        "best_penalty": best_penalty,
        "best_score": best_score,
        "iteration_log": iteration_log,
        "best_routes": snapshot.routes,
        "best_vars": best_vars,
        "best_hints": snapshot.activation_hints,
        "best_truck_x_hints": snapshot.truck_x_hints,
        "best_train_order": snapshot.train_order,
        "best_train_assignment_hints": snapshot.train_assignment_hints,
    }



def _epsilon(cfg: DQNConfig, step: int) -> float:
    fraction = min(1.0, step / max(1, cfg.epsilon_decay_steps))
    return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)


def _select_action(
    model: BranchingQNetwork,
    obs: List[float],
    epsilon: float,
    rng: random.Random,
    device: torch.device,
) -> List[int]:
    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        q_values = model(obs_tensor)
    action: List[int] = []
    for q in q_values:
        if rng.random() < epsilon:
            valid = torch.nonzero(q[0] > -1e8, as_tuple=False).flatten().cpu().tolist()
            action.append(int(rng.choice(valid)))
        else:
            action.append(int(q.argmax(dim=-1).item()))
    return action


def _optimize_dqn(
    online: BranchingQNetwork,
    target: BranchingQNetwork,
    optimizer: optim.Optimizer,
    replay: Deque[Transition],
    cfg: DQNConfig,
    rng: random.Random,
    device: torch.device,
) -> float:
    batch = rng.sample(list(replay), cfg.batch_size)
    obs = torch.tensor([x[0] for x in batch], dtype=torch.float32, device=device)
    actions = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
    rewards = torch.tensor([x[2] for x in batch], dtype=torch.float32, device=device)
    next_obs = torch.tensor([x[3] for x in batch], dtype=torch.float32, device=device)
    dones = torch.tensor([x[4] for x in batch], dtype=torch.float32, device=device)

    current_heads = online(obs)
    selected = torch.stack(
        [q.gather(1, actions[:, idx:idx + 1]).squeeze(1) for idx, q in enumerate(current_heads)],
        dim=1,
    ).mean(dim=1)

    with torch.no_grad():
        # Double-DQN selection/evaluation reduces the usual max-Q overestimation.
        next_actions = [q.argmax(dim=1, keepdim=True) for q in online(next_obs)]
        target_heads = target(next_obs)
        next_q = torch.stack(
            [q.gather(1, a).squeeze(1) for q, a in zip(target_heads, next_actions)], dim=1
        ).mean(dim=1)
        td_target = rewards + cfg.gamma * (1.0 - dones) * next_q

    loss = nn.functional.smooth_l1_loss(selected, td_target)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
    optimizer.step()
    return float(loss.item())


def run_deterministic_inference(
    data: ProblemData,
    config: DQNConfig,
    model: BranchingQNetwork,
    static_inputs: Dict[str, Dict],
    seed: int,
    device: torch.device,
) -> SolutionSnapshot:
    infer_cfg = copy.deepcopy(config)
    infer_cfg.seed = int(seed)
    infer_cfg.log_each_iteration = False
    infer_cfg.log_each_episode = False
    if infer_cfg.infer_local_search_interval > 0:
        infer_cfg.local_search_interval = infer_cfg.infer_local_search_interval
    if infer_cfg.infer_steps is not None:
        infer_cfg.steps_per_episode = int(infer_cfg.infer_steps)

    env = CraneDQNEnv(data, infer_cfg, static_inputs=static_inputs)
    random.seed(int(seed))
    torch.manual_seed(int(seed))
    obs = env.reset()
    best = copy.deepcopy(env.best_snapshot) if env.best_snapshot is not None else env._snapshot()
    num_candidates = max(1, int(infer_cfg.infer_num_candidates))
    temperature = max(1e-3, float(infer_cfg.infer_sample_temperature))
    was_training = model.training
    model.eval()
    try:
        for _ in range(max(1, infer_cfg.steps_per_episode)):
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                q_values = model(obs_tensor)
                greedy = torch.stack([q.argmax(dim=-1) for q in q_values], dim=-1)
                candidates: List[List[int]] = [greedy.squeeze(0).cpu().tolist()]
                for _candidate_id in range(num_candidates - 1):
                    sampled = []
                    for q in q_values:
                        sampled.append(
                            torch.distributions.Categorical(logits=q / temperature).sample()
                        )
                    candidates.append(torch.stack(sampled, dim=-1).squeeze(0).cpu().tolist())

            # Try every action from exactly the same environment and RNG state.
            base_snapshot = env._full_snapshot()
            chosen_action: Optional[List[int]] = None
            chosen_penalty = float("inf")
            chosen_score = float("inf")
            for candidate_action in candidates:
                env.restore_full(base_snapshot)
                _candidate_obs, _reward, _done, info = env.step(candidate_action)
                candidate_penalty = float(info["penalty"])
                candidate_score = float(info["score"])
                if chosen_action is None or _is_better(
                    candidate_penalty,
                    candidate_score,
                    chosen_penalty,
                    chosen_score,
                ):
                    chosen_action = candidate_action
                    chosen_penalty = candidate_penalty
                    chosen_score = candidate_score

            env.restore_full(base_snapshot)
            action = chosen_action if chosen_action is not None else candidates[0]
            obs, _reward, done, _info = env.step(action)
            if env.best_snapshot is not None and _is_better(
                env.best_snapshot.penalty,
                env.best_snapshot.score,
                best.penalty,
                best.score,
            ):
                best = copy.deepcopy(env.best_snapshot)
            if done:
                break
    finally:
        model.train(was_training)

    return _alns_polish(
        env,
        data,
        static_inputs,
        best,
        int(infer_cfg.infer_polish_iters),
    )


def _alns_polish(
    env: CraneDQNEnv,
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    start_snapshot: SolutionSnapshot,
    iterations: int,
) -> SolutionSnapshot:
    """Improve a DQN solution without ever returning a solution worse than the start."""
    if iterations <= 0 or not env.config.use_front_local_search:
        return start_snapshot
    if getattr(env.config, "infer_polish_mode", "alns") == "local":
        return _local_polish(env, data, static_inputs, start_snapshot, iterations)
    return _alns_polish_full(env, data, static_inputs, start_snapshot, iterations)


def _local_polish(
    env: CraneDQNEnv,
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    start_snapshot: SolutionSnapshot,
    iterations: int,
) -> SolutionSnapshot:
    best = copy.deepcopy(start_snapshot)
    env.restore(best)
    for _ in range(iterations):
        candidate_routes = front_block_local_search(
            env.routes,
            data,
            static_inputs,
            block_size=5,
            activation_hints=env.activation_hints,
            truck_x_hints=env.truck_x_hints,
            train_order=env.train_order,
            train_assignment_hints=env.train_assignment_hints,
        )
        candidate_obj, candidate_penalty, candidate_score, _state = _evaluate_routes(
            candidate_routes,
            data,
            static_inputs,
            activation_hints=env.activation_hints,
            truck_x_hints=env.truck_x_hints,
            train_order=env.train_order,
            train_assignment_hints=env.train_assignment_hints,
        )
        if not _is_better(
            candidate_penalty,
            candidate_score,
            best.penalty,
            best.score,
        ):
            break
        env.routes = candidate_routes
        env._evaluate_current()
        best = env._snapshot()
    return best


def _alns_polish_full(
    env: CraneDQNEnv,
    data: ProblemData,
    static_inputs: Dict[str, Dict],
    start_snapshot: SolutionSnapshot,
    iterations: int,
) -> SolutionSnapshot:
    """Run adaptive destroy/repair search from the best DQN inference solution."""
    routes = copy.deepcopy(start_snapshot.routes)
    hints_now = set(start_snapshot.activation_hints)
    truck_x_now = dict(start_snapshot.truck_x_hints)
    train_order_now = list(start_snapshot.train_order)
    train_assignment_now = dict(start_snapshot.train_assignment_hints)

    best_routes = copy.deepcopy(routes)
    best_hints = set(hints_now)
    best_truck_x = dict(truck_x_now)
    best_train_order = list(train_order_now)
    best_train_assignment = dict(train_assignment_now)
    obj_now, penalty_now, score_now, _state = _evaluate_routes(
        routes,
        data,
        static_inputs,
        activation_hints=hints_now,
        truck_x_hints=truck_x_now,
        train_order=train_order_now,
        train_assignment_hints=train_assignment_now,
    )
    best_obj, best_penalty, best_score = obj_now, penalty_now, score_now

    flippable_src = sorted(
        j
        for j in list(data.pickup_jobs) + list(data.train_task_jobs)
        if j in data.jobs and j in data.mapped_source_by_job.values()
    )
    dynamic_pickup_jobs = sorted(j for j in data.pickup_jobs if j in data.jobs)
    train_assignable_jobs = sorted(
        j
        for j in list(data.yard_train_jobs) + list(data.pickup_jobs)
        if j in data.jobs
    )

    temperature_base = max(100.0, float(data.penalty_weight))
    temperature = temperature_base
    cooling = 0.995
    remove_count_min = 1
    remove_count_max = max(1, len(data.real_jobs) // 8)
    remove_count = remove_count_max
    stagnation_limit = 200
    no_improve_count = 0
    destroy_ops = {
        "random": lambda r, order, assignment: destroy_random(r, data, remove_count),
        "worst_time": lambda r, order, assignment: destroy_worst_time(
            r,
            data,
            static_inputs,
            remove_count,
            train_order=order,
            train_assignment_hints=assignment,
        ),
        "related": lambda r, order, assignment: destroy_related(
            r,
            data,
            static_inputs,
            remove_count,
            train_order=order,
            train_assignment_hints=assignment,
        ),
    }
    repair_ops = {
        "random_insert": lambda r, removed, order, assignment: repair_random_insertion(
            r, removed, data
        ),
        "greedy_insert": lambda r, removed, order, assignment: repair_greedy_insertion(
            r,
            removed,
            data,
            static_inputs,
            train_order=order,
            train_assignment_hints=assignment,
        ),
        "regret_insert": lambda r, removed, order, assignment: repair_regret_insertion(
            r,
            removed,
            data,
            static_inputs,
            train_order=order,
            train_assignment_hints=assignment,
        ),
    }
    destroy_weights = {name: 1.0 for name in destroy_ops}
    repair_weights = {name: 1.0 for name in repair_ops}
    destroy_scores = {name: 0.0 for name in destroy_ops}
    repair_scores = {name: 0.0 for name in repair_ops}
    destroy_counts = {name: 0 for name in destroy_ops}
    repair_counts = {name: 0 for name in repair_ops}
    rho = 0.2
    segment_length = 50

    for iteration in range(1, iterations + 1):
        temperature_ratio = min(
            1.0, max(0.0, temperature / max(temperature_base, 1e-9))
        )
        remove_count = max(
            remove_count_min,
            int(
                round(
                    remove_count_min
                    + (remove_count_max - remove_count_min) * temperature_ratio
                )
            ),
        )
        destroy_name = _roulette_select(destroy_weights)
        repair_name = _roulette_select(repair_weights)

        candidate_train_order = list(train_order_now)
        if len(candidate_train_order) > 1 and random.random() < 0.35:
            candidate_train_order = _perturb_train_order(candidate_train_order)

        candidate_train_assignment = dict(train_assignment_now)
        if train_assignable_jobs and data.real_train_ids and random.random() < 0.45:
            job = random.choice(train_assignable_jobs)
            if job in candidate_train_assignment and random.random() < 0.25:
                del candidate_train_assignment[job]
            else:
                trains = [
                    train_id
                    for train_id in candidate_train_order
                    if train_id in data.real_train_ids
                ]
                if trains:
                    current = candidate_train_assignment.get(job)
                    alternatives = [train_id for train_id in trains if train_id != current]
                    candidate_train_assignment[job] = random.choice(
                        alternatives if alternatives else trains
                    )

        partial_routes, removed_jobs = destroy_ops[destroy_name](
            routes, candidate_train_order, candidate_train_assignment
        )
        candidate_routes = repair_ops[repair_name](
            partial_routes,
            removed_jobs,
            candidate_train_order,
            candidate_train_assignment,
        )
        candidate_routes = enforce_route_dependencies(candidate_routes, data)
        candidate_routes = polish_routes_for_early_start(
            candidate_routes,
            data,
            static_inputs,
            train_order=candidate_train_order,
        )
        candidate_routes = enforce_route_dependencies(candidate_routes, data)

        candidate_hints = set(hints_now)
        if flippable_src and random.random() < 0.3:
            job = random.choice(flippable_src)
            if job in candidate_hints:
                candidate_hints.discard(job)
            else:
                candidate_hints.add(job)

        candidate_truck_x = dict(truck_x_now)
        if dynamic_pickup_jobs and random.random() < 0.5:
            job = random.choice(dynamic_pickup_jobs)
            allowed_x = _allowed_x_values_for_job(data, candidate_routes, job)
            if allowed_x:
                candidate_truck_x[job] = random.choice(allowed_x)

        candidate_routes = front_block_local_search(
            candidate_routes,
            data,
            static_inputs,
            block_size=5,
            activation_hints=candidate_hints,
            truck_x_hints=candidate_truck_x,
            train_order=candidate_train_order,
            train_assignment_hints=candidate_train_assignment,
        )
        candidate_obj, candidate_penalty, candidate_score, _state = _evaluate_routes(
            candidate_routes,
            data,
            static_inputs,
            activation_hints=candidate_hints,
            truck_x_hints=candidate_truck_x,
            train_order=candidate_train_order,
            train_assignment_hints=candidate_train_assignment,
        )

        if candidate_penalty + 1e-9 < penalty_now:
            accept = True
        elif abs(candidate_penalty - penalty_now) <= 1e-9:
            delta = candidate_obj - obj_now
            accept = delta < 0.0 or random.random() < math.exp(
                -delta / max(temperature, 1e-9)
            )
        else:
            delta = candidate_score - score_now
            accept = random.random() < math.exp(-delta / max(temperature, 1e-9))

        if _is_better(candidate_penalty, candidate_score, best_penalty, best_score):
            operator_reward = 8.0
        elif _is_better(candidate_penalty, candidate_score, penalty_now, score_now):
            operator_reward = 4.0
        elif accept:
            operator_reward = 1.0
        else:
            operator_reward = 0.0
        destroy_scores[destroy_name] += operator_reward
        repair_scores[repair_name] += operator_reward
        destroy_counts[destroy_name] += 1
        repair_counts[repair_name] += 1

        if accept:
            routes = candidate_routes
            hints_now = candidate_hints
            truck_x_now = candidate_truck_x
            train_order_now = candidate_train_order
            train_assignment_now = candidate_train_assignment
            obj_now, penalty_now, score_now = (
                candidate_obj,
                candidate_penalty,
                candidate_score,
            )
            if _is_better(candidate_penalty, candidate_score, best_penalty, best_score):
                best_obj, best_penalty, best_score = (
                    candidate_obj,
                    candidate_penalty,
                    candidate_score,
                )
                best_routes = copy.deepcopy(candidate_routes)
                best_hints = set(candidate_hints)
                best_truck_x = dict(candidate_truck_x)
                best_train_order = list(candidate_train_order)
                best_train_assignment = dict(candidate_train_assignment)
                no_improve_count = 0
            else:
                no_improve_count += 1
        else:
            no_improve_count += 1

        if iteration % segment_length == 0:
            for name in destroy_weights:
                if destroy_counts[name] > 0:
                    average = destroy_scores[name] / float(destroy_counts[name])
                    destroy_weights[name] = max(
                        0.1, (1.0 - rho) * destroy_weights[name] + rho * average
                    )
                destroy_scores[name] = 0.0
                destroy_counts[name] = 0
            for name in repair_weights:
                if repair_counts[name] > 0:
                    average = repair_scores[name] / float(repair_counts[name])
                    repair_weights[name] = max(
                        0.1, (1.0 - rho) * repair_weights[name] + rho * average
                    )
                repair_scores[name] = 0.0
                repair_counts[name] = 0

        temperature *= cooling
        if no_improve_count >= stagnation_limit:
            routes = copy.deepcopy(best_routes)
            hints_now = set(best_hints)
            truck_x_now = dict(best_truck_x)
            train_order_now = list(best_train_order)
            train_assignment_now = dict(best_train_assignment)
            obj_now, penalty_now, score_now = best_obj, best_penalty, best_score
            temperature = max(temperature * 2.0, temperature_base * 0.5)
            no_improve_count = 0

    return SolutionSnapshot(
        routes=best_routes,
        activation_hints=best_hints,
        truck_x_hints=best_truck_x,
        train_order=best_train_order,
        train_assignment_hints=best_train_assignment,
        obj=best_obj,
        penalty=best_penalty,
        score=best_score,
    )


def evaluate_policy_on_seeds(
    data: ProblemData,
    config: DQNConfig,
    model: BranchingQNetwork,
    static_inputs: Dict[str, Dict],
    device: torch.device,
) -> Tuple[SolutionSnapshot, Dict[str, float], List[Dict[str, float]]]:
    seeds = list(config.infer_eval_seeds) if config.infer_eval_seeds else [config.seed]
    snapshots = [
        run_deterministic_inference(data, config, model, static_inputs, int(seed), device)
        for seed in seeds
    ]
    best = min(snapshots, key=lambda item: (item.penalty > 1e-9, item.score))
    rows = [
        {"seed": float(seed), "obj": s.obj, "penalty": s.penalty, "score": s.score}
        for seed, s in zip(seeds, snapshots)
    ]
    summary = {
        "eval_best_obj": best.obj,
        "eval_best_penalty": best.penalty,
        "eval_best_score": best.score,
        "eval_avg_score": sum(s.score for s in snapshots) / len(snapshots),
        "eval_feasible_rate": sum(s.penalty <= 1e-9 for s in snapshots) / len(snapshots),
    }
    return best, summary, rows


def save_dqn_checkpoint(
    path: str,
    model: BranchingQNetwork,
    optimizer: optim.Optimizer,
    config: DQNConfig,
    step: int,
    eval_summary: Dict[str, float],
    eval_rows: List[Dict[str, float]],
    episode_id: int = 0,
    global_best: Optional[SolutionSnapshot] = None,
    iteration_log: Optional[List[Dict[str, float]]] = None,
    best_infer_penalty: float = float("inf"),
    best_infer_score: float = float("inf"),
    best_infer_snapshot: Optional[SolutionSnapshot] = None,
) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    torch.save({
        "algorithm": "entity_branching_double_dqn_v2",
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": asdict(config),
        "step": int(step),
        "eval_summary": dict(eval_summary),
        "eval_rows": list(eval_rows),
        "episode_id": int(episode_id),
        "global_best": _snapshot_to_payload(global_best),
        "iteration_log": list(iteration_log or []),
        "best_infer_penalty": float(best_infer_penalty),
        "best_infer_score": float(best_infer_score),
        "best_infer_snapshot": _snapshot_to_payload(best_infer_snapshot),
    }, path)


def dqn_solve(
    data: ProblemData,
    config: Optional[DQNConfig] = None,
    resume_checkpoint: Optional[str] = None,
    auto_save_every_episodes: int = 10,
) -> Dict[str, object]:
    if torch is None:
        raise RuntimeError("运行 DQN 求解器需要安装 PyTorch。") from _TORCH_IMPORT_ERROR
    cfg = config if config is not None else DQNConfig()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint: Optional[Dict[str, object]] = None
    if resume_checkpoint and not os.path.exists(resume_checkpoint):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
    if resume_checkpoint:
        checkpoint = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        if checkpoint.get("algorithm") != "entity_branching_double_dqn_v2":
            raise ValueError(f"Unsupported checkpoint algorithm: {checkpoint.get('algorithm')!r}")
        saved_config = DQNConfig(**dict(checkpoint.get("config", {})))
        # Hidden size defines the network head layout; restore it to match the checkpoint.
        cfg.hidden_size = saved_config.hidden_size
        print(f"[Resume] loading {resume_checkpoint}")

    static_inputs = build_static_inputs(data, load_inputs(data))
    env = CraneDQNEnv(data, cfg, static_inputs=static_inputs)
    obs = env.reset()
    cfg.score_scale = max(cfg.score_scale, abs(env.score), 1.0)
    online = BranchingQNetwork(len(obs), env, cfg.hidden_size).to(device)
    target = BranchingQNetwork(len(obs), env, cfg.hidden_size).to(device)
    if checkpoint is not None:
        online.load_state_dict(checkpoint["model_state_dict"])
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = optim.Adam(online.parameters(), lr=cfg.learning_rate)
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    replay: Deque[Transition] = deque(maxlen=cfg.replay_capacity)

    restored_global_best = (
        _snapshot_from_payload(checkpoint.get("global_best")) if checkpoint else None
    )
    global_best = restored_global_best or (
        env.best_snapshot if env.best_snapshot is not None else env._snapshot()
    )
    best_infer_score = float(checkpoint.get("best_infer_score", float("inf"))) if checkpoint else float("inf")
    best_infer_penalty = float(checkpoint.get("best_infer_penalty", float("inf"))) if checkpoint else float("inf")
    best_infer_snapshot = (
        _snapshot_from_payload(checkpoint.get("best_infer_snapshot")) if checkpoint else None
    )
    iteration_log: List[Dict[str, float]] = list(checkpoint.get("iteration_log", [])) if checkpoint else []
    total_steps = int(checkpoint.get("step", 0)) if checkpoint else 0
    start_episode = int(checkpoint.get("episode_id", 0)) if checkpoint else 0
    last_loss = float("nan")
    start_time = time.time()
    budget_exhausted = False
    last_completed_episode = start_episode

    for episode in range(start_episode, cfg.episodes):
        if episode > start_episode or checkpoint is not None:
            obs = env.reset()
        episode_score = 0.0
        for _ in range(cfg.steps_per_episode):
            eps = _epsilon(cfg, total_steps)
            action = _select_action(online, obs, eps, rng, device)
            next_obs, reward, done, info = env.step(action)
            replay.append((obs, action, float(reward), next_obs, bool(done)))
            obs = next_obs
            total_steps += 1
            episode_score += info["score"]

            if env.best_snapshot is not None and _is_better(
                env.best_snapshot.penalty,
                env.best_snapshot.score,
                global_best.penalty,
                global_best.score,
            ):
                global_best = copy.deepcopy(env.best_snapshot)

            if (
                total_steps >= cfg.warmup_steps
                and len(replay) >= cfg.batch_size
                and total_steps % max(1, cfg.train_frequency) == 0
            ):
                for _gradient_step in range(max(1, cfg.gradient_steps)):
                    last_loss = _optimize_dqn(online, target, optimizer, replay, cfg, rng, device)

            if total_steps % max(1, cfg.target_update_interval) == 0:
                target.load_state_dict(online.state_dict())

            iteration_log.append({
                "iter": float(total_steps), "episode": float(episode),
                "obj": float(info["obj"]), "penalty": float(info["penalty"]),
                "score": float(info["score"]), "best_score": float(global_best.score),
                "global_best_score": float(global_best.score),
                "infer_best_score": best_infer_score if math.isfinite(best_infer_score) else float("nan"),
                "epsilon": float(eps), "loss": float(last_loss),
            })
            if cfg.log_each_iteration:
                print(
                    f"Iter {total_steps}: score={info['score']:.3f}, best={global_best.score:.3f}, "
                    f"epsilon={eps:.3f}, loss={last_loss:.5f}"
                )
            if done:
                break
            if cfg.time_budget_s > 0.0 and time.time() - start_time >= cfg.time_budget_s:
                budget_exhausted = True
                break

        if cfg.log_each_episode:
            print(
                f"Episode {episode + 1}: avg_score={episode_score / max(1, cfg.steps_per_episode):.3f}, "
                f"global_best={global_best.score:.3f}, epsilon={_epsilon(cfg, total_steps):.3f}"
            )

        last_completed_episode = episode + 1

        if (not budget_exhausted) and cfg.infer_every_episodes > 0 and (episode + 1) % cfg.infer_every_episodes == 0:
            infer_best, summary, rows = evaluate_policy_on_seeds(
                data, cfg, online, static_inputs, device
            )
            saved = False
            candidate_penalty = summary["eval_best_penalty"]
            candidate_score = summary["eval_best_score"]
            if _is_better(
                candidate_penalty,
                candidate_score,
                best_infer_penalty,
                best_infer_score,
            ):
                best_infer_penalty = candidate_penalty
                best_infer_score = candidate_score
                best_infer_snapshot = copy.deepcopy(infer_best)
                save_dqn_checkpoint(
                    cfg.checkpoint_path, online, optimizer, cfg, total_steps, summary, rows,
                    episode_id=episode + 1, global_best=global_best,
                    iteration_log=iteration_log,
                    best_infer_penalty=best_infer_penalty,
                    best_infer_score=best_infer_score,
                    best_infer_snapshot=best_infer_snapshot,
                )
                saved = True
            print(
                f"Inference episode {episode + 1}: current={summary['eval_best_score']:.3f}, "
                f"best={best_infer_score:.3f}, feasible_rate={summary['eval_feasible_rate']:.3f}, "
                f"saved={cfg.checkpoint_path if saved else '-'}"
            )

        if (
            auto_save_every_episodes > 0
            and (episode + 1) % auto_save_every_episodes == 0
        ):
            summary = {
                "eval_best_obj": float(global_best.obj),
                "eval_best_penalty": float(global_best.penalty),
                "eval_best_score": float(global_best.score),
                "eval_avg_score": float(global_best.score),
                "eval_feasible_rate": 1.0 if global_best.penalty <= 1e-9 else 0.0,
            }
            save_dqn_checkpoint(
                cfg.checkpoint_path, online, optimizer, cfg, total_steps, summary, [],
                episode_id=episode + 1, global_best=global_best,
                iteration_log=iteration_log,
                best_infer_penalty=best_infer_penalty,
                best_infer_score=best_infer_score,
                best_infer_snapshot=best_infer_snapshot,
            )
            print(f"[AutoSave] episode={episode + 1}, saved checkpoint to {cfg.checkpoint_path}")

        if budget_exhausted:
            break

    # Always emit a resumable checkpoint from this run so training can continue (断点续跑).
    final_summary = {
        "eval_best_obj": float(global_best.obj),
        "eval_best_penalty": float(global_best.penalty),
        "eval_best_score": float(global_best.score),
        "eval_avg_score": float(global_best.score),
        "eval_feasible_rate": 1.0 if global_best.penalty <= 1e-9 else 0.0,
    }
    save_dqn_checkpoint(
        cfg.checkpoint_path, online, optimizer, cfg, total_steps, final_summary, [],
        episode_id=last_completed_episode,
        global_best=global_best, iteration_log=iteration_log,
        best_infer_penalty=best_infer_penalty,
        best_infer_score=best_infer_score,
        best_infer_snapshot=best_infer_snapshot,
    )

    final_best = global_best
    if best_infer_snapshot is not None and _is_better(
        best_infer_snapshot.penalty,
        best_infer_snapshot.score,
        global_best.penalty,
        global_best.score,
    ):
        final_best = best_infer_snapshot
    env.restore(final_best)
    return _finalize_result(data, env, final_best, iteration_log)


def export_dqn_convergence_curve(
    result: Dict[str, object],
    csv_path: str = "dqn_convergence.csv",
    png_path: str = "dqn_convergence.png",
) -> None:
    logs = result.get("iteration_log", [])
    if not logs:
        return
    df = pd.DataFrame(logs)
    df.to_csv(csv_path, index=False)
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(df["iter"], df["score"], label="Current Score", linewidth=1.0)
        ax.plot(df["iter"], df["best_score"], label="Best Score", linewidth=1.5)
        ax.set(xlabel="Training Step", ylabel="Score", title="DQN Convergence Curve")
        ax.legend()
        fig.tight_layout()
        fig.savefig(png_path, dpi=300)
        plt.close(fig)
        print(f"DQN convergence CSV saved to: {csv_path}")
        print(f"DQN convergence PNG saved to: {png_path}")
    except Exception:
        print(f"DQN convergence CSV saved to: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Branching-DQN crane solver with checkpoint resume support (断点续跑)."
    )
    parser.add_argument("--checkpoint-path", default="dqn_alns_best_model.pt",
                        help="Checkpoint output / resume location.")
    parser.add_argument("--resume", default=None,
                        help="Explicit checkpoint to resume from. If omitted and --checkpoint-path "
                             "already exists, training resumes from it automatically (断点续跑).")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore any existing checkpoint and train from scratch.")
    parser.add_argument("--auto-save-every", type=int, default=10,
                        help="Auto-save the checkpoint every N episodes (0 disables periodic save).")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="Wall-clock training budget in seconds (0 = unlimited). Training stops "
                             "at the next episode boundary and saves a resumable checkpoint.")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--steps-per-episode", type=int, default=256)
    parser.add_argument("--infer-every-episodes", type=int, default=10)
    parser.add_argument("--infer-steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-export-curve", action="store_true",
                        help="Skip writing dqn_convergence.csv / .png.")
    args = parser.parse_args()

    cfg = DQNConfig(
        episodes=args.episodes,
        steps_per_episode=args.steps_per_episode,
        infer_eval_seeds=tuple(range(1)),
        infer_every_episodes=args.infer_every_episodes,
        infer_steps=args.infer_steps,
        log_each_iteration=False,
        log_each_episode=True,
        use_front_local_search=True,
        infer_num_candidates=4,
        infer_sample_temperature=1.0,
        infer_local_search_interval=3,
        infer_polish_iters=50,
        seed=args.seed,
        checkpoint_path=args.checkpoint_path,
        time_budget_s=args.time_budget,
    )

    # 断点续跑：未显式指定 --resume 且已有 checkpoint 存在时，自动续跑；
    # 加 --fresh 可强制从零开始。
    resume = args.resume
    if resume is None and not args.fresh and os.path.exists(cfg.checkpoint_path):
        resume = cfg.checkpoint_path
        print(f"[AutoResume] found existing checkpoint {cfg.checkpoint_path}, resuming.")

    data = ProblemData()
    start_t = time.time()
    result = dqn_solve(data, cfg, resume_checkpoint=resume, auto_save_every_episodes=args.auto_save_every)
    solver_time_s = time.time() - start_t
    if not args.no_export_curve:
        export_dqn_convergence_curve(result)
    print_sensitivity_like_schedule(data, result, solver_time_s)


if __name__ == "__main__":
    main()
