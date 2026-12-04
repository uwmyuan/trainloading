"""Standalone Branching-DQN baseline for the crane scheduling problem.

Only the general ALNS problem definitions and evaluation helpers are imported.
The environment, entity-aware branching Q-network, replay training,
checkpointing, and inference logic are all implemented in this module.
"""

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Deque, Dict, List, Optional, Set, Tuple
import copy
import math
import multiprocessing as mp
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor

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
    reorder_routes_by_train_order,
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
    local_search_interval: int = 20
    log_each_iteration: bool = True
    log_each_episode: bool = True
    infer_eval_seeds: Tuple[int, ...] = ()
    infer_every_episodes: int = 10
    infer_steps: Optional[int] = None
    checkpoint_path: str = "dqn_alns_best_model.pt"
    # 推理期配置：共享一次 Q 网络前向，比较多个动作候选，再用 ALNS 打磨。
    infer_num_candidates: int = 2
    infer_sample_temperature: float = 1.0
    infer_local_search_interval: int = 6
    infer_polish_iters: int = 20
    infer_polish_mode: str = "alns"
    front_local_search_block_size: int = 3
    parallel_seeds: bool = True
    # Case4 保留全量重建与 13 头增量算子两种动作口径；实测方案默认全量重建。
    action_mode: str = "reconstruct"
    # 固定 episode 起点尺度，避免大规模 case 的连续改进奖励被常数项淹没。
    reward_scale_mode: str = "fixed"
    reward_progress_coef: float = 60.0
    reward_best_bonus_coef: float = 10.0
    reward_best_bonus_const: float = 0.5
    reward_reject_coef: float = 0.25
    reward_penalty_bonus: float = 0.3
    # 自适应模拟退火接受机制。
    accept_temperature_mode: str = "anneal"
    accept_temperature_ratio: float = 0.02
    accept_cooling: float = 0.995
    accept_reheat_factor: float = 2.0
    accept_stagnation_limit: int = 50
    # 0 表示按 episode 数运行；大规模对照使用严格墙钟预算。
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
    """Serialize snapshots without a __main__ class dependency in terminal checkpoints."""
    if snapshot is None:
        return None
    return {
        "routes": copy.deepcopy(snapshot.routes),
        "activation_hints": sorted(snapshot.activation_hints),
        "truck_x_hints": dict(snapshot.truck_x_hints),
        "train_order": list(snapshot.train_order),
        "train_assignment_hints": dict(snapshot.train_assignment_hints),
        "obj": float(snapshot.obj),
        "penalty": float(snapshot.penalty),
        "score": float(snapshot.score),
    }


def _snapshot_from_payload(payload: object) -> Optional[SolutionSnapshot]:
    if payload is None:
        return None
    if isinstance(payload, SolutionSnapshot):
        return copy.deepcopy(payload)
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported snapshot payload: {type(payload).__name__}")
    return SolutionSnapshot(
        routes=copy.deepcopy(payload["routes"]),
        activation_hints=set(payload.get("activation_hints", ())),
        truck_x_hints=dict(payload.get("truck_x_hints", {})),
        train_order=list(payload.get("train_order", ())),
        train_assignment_hints=dict(payload.get("train_assignment_hints", {})),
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
        self._ref_score = 1.0
        self._ref_obj = 1.0
        self._accept_temp = float(config.accept_temperature)
        self._no_improve = 0

        self.op_names: List[str] = [
            "noop", "move_job", "swap_jobs", "reverse_segment",
            "flip_activation", "set_truck_x", "swap_train_order",
            "assign_train", "reorder_train_order", "destroy_repair",
        ]
        self.destroy_op_names = ["random", "worst_time", "related"]
        self.repair_op_names = ["random_insert", "greedy_insert", "regret_insert"]
        max_remove = max(1, len(self.real_jobs) // 8)
        self.remove_count_choices = sorted(set(
            [1, 2, 3, 5, max(1, max_remove // 2), max_remove]
        ))
        self.incremental_dims: List[int] = [
            len(self.op_names), self.max_jobs, self.max_jobs,
            max(1, self.data.num_cranes), self.max_pos,
            max(1, len(self.flippable_src)),
            max(1, len(self.dynamic_pickup_jobs)),
            max(1, self.data.l1x_size),
            max(1, len(self.train_assignable_jobs)),
            max(1, len(self.real_train_ids)),
            len(self.destroy_op_names), len(self.repair_op_names),
            len(self.remove_count_choices),
        ]

    @property
    def incremental_mode(self) -> bool:
        return str(getattr(self.config, "action_mode", "reconstruct")) == "incremental"

    @property
    def obs_dim(self) -> int:
        return self.dense_obs_dim

    @property
    def action_dims(self) -> List[int]:
        if self.incremental_mode:
            return list(self.incremental_dims)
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
                block_size=self.config.front_local_search_block_size,
                activation_hints=self.activation_hints,
                truck_x_hints=self.truck_x_hints,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )

        self._evaluate_current()
        self.best_snapshot = self._snapshot()
        self._ref_score = max(1.0, abs(self.score))
        self._ref_obj = max(1.0, abs(self.obj))
        self._accept_temp = self._initial_accept_temp()
        self._no_improve = 0
        return self._obs()

    def step(self, action: List[int]) -> Tuple[List[float], float, bool, Dict[str, float]]:
        previous = self._snapshot()
        prev_score = self.score
        prev_penalty = self.penalty
        prev_obj = self.obj

        self._apply_action(action)
        # _construct_solution_from_action already enforces dependencies.  Polish can
        # reorder the route prefix, so dependencies are enforced once afterwards.
        if not self.incremental_mode:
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
                block_size=self.config.front_local_search_block_size,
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
            reject_coef = float(self.config.reward_reject_coef) if self._fixed_reward_scale else 1.0
            reward = -0.05 * reject_coef
            if candidate_penalty > prev_penalty + 1e-9:
                reward -= reject_coef
            if candidate_score > prev_score + 1e-9:
                scale = (max(self.config.score_scale, self._ref_score)
                         if self._fixed_reward_scale
                         else max(self.config.score_scale, abs(prev_score), 1.0))
                reward -= reject_coef * min(2.0, (candidate_score - prev_score) / scale)

        if self.best_snapshot is None or _is_better(
            self.penalty,
            self.score,
            self.best_snapshot.penalty,
            self.best_snapshot.score,
        ):
            improvement = (self.best_snapshot.score - self.score) if self.best_snapshot else 0.0
            self.best_snapshot = self._snapshot()
            if self._fixed_reward_scale:
                reward += float(self.config.reward_best_bonus_const)
                reward += (float(self.config.reward_best_bonus_coef) * improvement
                           / max(self.config.score_scale, self._ref_score))
            else:
                reward += 5.0
            self._no_improve = 0
        else:
            self._no_improve += 1

        self._anneal_accept_temp()
        self.step_id += 1
        done = self.step_id >= self.config.steps_per_episode
        info = {
            "obj": float(self.obj),
            "penalty": float(self.penalty),
            "score": float(self.score),
            "best_score": float(self.best_snapshot.score if self.best_snapshot else self.score),
            "accepted": 1.0 if accepted else 0.0,
            "accept_temp": float(self._accept_temp),
        }
        return self._obs(), reward, done, info

    def _accept_candidate(self, prev_score: float, prev_penalty: float, prev_obj: float) -> bool:
        temp = self._accept_temp if self._anneal_accept else float(self.config.accept_temperature)
        if self.penalty + 1e-9 < prev_penalty:
            return True
        if abs(self.penalty - prev_penalty) <= 1e-9:
            if self.obj <= prev_obj + 1e-9:
                return True
            delta_obj = self.obj - prev_obj
            prob = math.exp(min(0.0, -delta_obj / max(temp, 1e-9)))
            return self.rng.random() < prob
        if self.score + 1e-9 < prev_score:
            return True
        if self._anneal_accept:
            delta_score = self.score - prev_score
            temp_score = max(temp * max(1.0, float(self.data.penalty_weight)), 1e-9)
            return self.rng.random() < math.exp(min(0.0, -delta_score / temp_score))
        return False

    @property
    def _fixed_reward_scale(self) -> bool:
        return str(getattr(self.config, "reward_scale_mode", "fixed")) == "fixed"

    @property
    def _anneal_accept(self) -> bool:
        return str(getattr(self.config, "accept_temperature_mode", "anneal")) == "anneal"

    def _initial_accept_temp(self) -> float:
        if not self._anneal_accept:
            return float(self.config.accept_temperature)
        return max(
            float(self.config.accept_temperature),
            float(self.config.accept_temperature_ratio) * self._ref_obj,
        )

    def _anneal_accept_temp(self) -> None:
        if not self._anneal_accept:
            return
        self._accept_temp = max(1e-6, self._accept_temp * float(self.config.accept_cooling))
        limit = int(self.config.accept_stagnation_limit)
        if limit > 0 and self._no_improve >= limit:
            base = self._initial_accept_temp()
            self._accept_temp = max(
                self._accept_temp * float(self.config.accept_reheat_factor), 0.5 * base
            )
            self._no_improve = 0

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
            "global_rng_state": random.getstate(),
            "ref_score": self._ref_score,
            "ref_obj": self._ref_obj,
            "accept_temp": self._accept_temp,
            "no_improve": self._no_improve,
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
        random.setstate(snapshot["global_rng_state"])
        self._ref_score = float(snapshot["ref_score"])
        self._ref_obj = float(snapshot["ref_obj"])
        self._accept_temp = float(snapshot["accept_temp"])
        self._no_improve = int(snapshot["no_improve"])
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
        if self._fixed_reward_scale:
            coef = float(self.config.reward_progress_coef)
            reward = coef * (prev_score - self.score) / max(self.config.score_scale, self._ref_score)
            reward += 0.25 * coef * (prev_obj - self.obj) / max(self.config.score_scale, self._ref_obj)
            penalty_bonus = float(self.config.reward_penalty_bonus)
        else:
            scale = max(self.config.score_scale, abs(prev_score), 1.0)
            reward = (prev_score - self.score) / scale
            reward += 0.25 * (prev_obj - self.obj) / max(self.config.score_scale, abs(prev_obj), 1.0)
            penalty_bonus = 1.0
        if self.penalty + 1e-9 < prev_penalty:
            reward += penalty_bonus
        elif self.penalty > prev_penalty + 1e-9:
            reward -= 2.0 * penalty_bonus
        if self.penalty <= 1e-9:
            reward += 0.1
        return max(-10.0, min(10.0, reward))

    def _apply_action(self, action: List[int]) -> None:
        if self.incremental_mode:
            self._apply_incremental_action(action)
        else:
            self._construct_solution_from_action(action)

    def _apply_incremental_action(self, action: List[int]) -> None:
        """Apply one state-dependent Case4 neighborhood operator."""
        if not action:
            return
        padded = list(action) + [0] * max(0, len(self.incremental_dims) - len(action))
        op = self.op_names[int(padded[0]) % len(self.op_names)]
        if op == "noop":
            return
        if op == "move_job":
            self._move_job(padded)
        elif op == "swap_jobs":
            self._swap_jobs(padded)
        elif op == "reverse_segment":
            self._reverse_segment(padded)
        elif op == "flip_activation":
            self._flip_activation(padded)
        elif op == "set_truck_x":
            self._set_truck_x(padded)
        elif op == "swap_train_order":
            self._swap_train_order(padded)
        elif op == "assign_train":
            self._assign_train(padded)
        elif op == "reorder_train_order":
            self._reorder_by_train_order()
        elif op == "destroy_repair":
            self._destroy_repair(padded)

    def _destroy_repair(self, action: List[int]) -> None:
        """Expose ALNS destroy/repair choices as a learnable DQN action."""
        destroy_name = self.destroy_op_names[int(action[10]) % len(self.destroy_op_names)]
        repair_name = self.repair_op_names[int(action[11]) % len(self.repair_op_names)]
        remove_count = self.remove_count_choices[
            int(action[12]) % len(self.remove_count_choices)
        ]
        if destroy_name == "random":
            partial, removed = destroy_random(self.routes, self.data, remove_count)
        elif destroy_name == "worst_time":
            partial, removed = destroy_worst_time(
                self.routes, self.data, self.static_inputs, remove_count,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )
        else:
            partial, removed = destroy_related(
                self.routes, self.data, self.static_inputs, remove_count,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )
        if not removed:
            return
        if repair_name == "random_insert":
            self.routes = repair_random_insertion(partial, removed, self.data)
        elif repair_name == "greedy_insert":
            self.routes = repair_greedy_insertion(
                partial, removed, self.data, self.static_inputs,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )
        else:
            self.routes = repair_regret_insertion(
                partial, removed, self.data, self.static_inputs,
                train_order=self.train_order,
                train_assignment_hints=self.train_assignment_hints,
            )

    def _reverse_segment(self, action: List[int]) -> None:
        cranes = list(self.data.cranes)
        if not cranes:
            return
        crane = cranes[int(action[3]) % len(cranes)]
        route = self.routes.get(crane, [])
        if len(route) < 2:
            return
        segment_length = 2 + int(action[2]) % 5
        start = int(action[4]) % len(route)
        end = min(len(route), start + segment_length)
        if end - start >= 2:
            route[start:end] = list(reversed(route[start:end]))

    def _reorder_by_train_order(self) -> None:
        if self.fast_state is None:
            return
        self.routes = reorder_routes_by_train_order(
            self.routes,
            self.data,
            self.fast_state.tra_by_job,
            _normalize_train_order(self.data, self.train_order),
        )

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

        incremental_dims = env.incremental_dims
        self.op_advantage = nn.Linear(hidden_size, incremental_dims[0])
        self.job_pointer_a = nn.Linear(hidden_size, 1)
        self.job_pointer_b = nn.Linear(hidden_size, 1)
        self.crane_advantage = nn.Linear(hidden_size, incremental_dims[3])
        self.position_advantage = nn.Linear(hidden_size, incremental_dims[4])
        self.activation_source_advantage = nn.Linear(hidden_size, incremental_dims[5])
        self.truck_job_advantage = nn.Linear(hidden_size, incremental_dims[6])
        self.truck_value_advantage = nn.Linear(hidden_size, incremental_dims[7])
        self.train_job_advantage = nn.Linear(hidden_size, incremental_dims[8])
        self.train_id_advantage = nn.Linear(hidden_size, incremental_dims[9])
        self.destroy_op_advantage = nn.Linear(hidden_size, incremental_dims[10])
        self.repair_op_advantage = nn.Linear(hidden_size, incremental_dims[11])
        self.remove_count_advantage = nn.Linear(hidden_size, incremental_dims[12])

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
        if self.env.incremental_mode:
            job_hidden = node_hidden.index_select(1, self.job_nodes)
            return [
                self._dueling_q(value, self.op_advantage(global_hidden)),
                self._dueling_q(value, self.job_pointer_a(job_hidden).squeeze(-1)),
                self._dueling_q(value, self.job_pointer_b(job_hidden).squeeze(-1)),
                self._dueling_q(value, self.crane_advantage(global_hidden)),
                self._dueling_q(value, self.position_advantage(global_hidden)),
                self._dueling_q(value, self.activation_source_advantage(global_hidden)),
                self._dueling_q(value, self.truck_job_advantage(global_hidden)),
                self._dueling_q(value, self.truck_value_advantage(global_hidden)),
                self._dueling_q(value, self.train_job_advantage(global_hidden)),
                self._dueling_q(value, self.train_id_advantage(global_hidden)),
                self._dueling_q(value, self.destroy_op_advantage(global_hidden)),
                self._dueling_q(value, self.repair_op_advantage(global_hidden)),
                self._dueling_q(value, self.remove_count_advantage(global_hidden)),
            ]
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

# Lightweight diagnostics consumed by the Case4 comparison scripts.
UPDATE_STATS: Dict[str, Any] = {}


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
    if not bool(torch.isfinite(loss)):
        UPDATE_STATS["nonfinite_skips"] = UPDATE_STATS.get("nonfinite_skips", 0.0) + 1.0
        UPDATE_STATS["nonfinite_reason"] = "loss"
        return float("nan")
    optimizer.zero_grad()
    loss.backward()
    grad_norm = nn.utils.clip_grad_norm_(online.parameters(), cfg.max_grad_norm)
    if not bool(torch.isfinite(grad_norm)):
        optimizer.zero_grad()
        UPDATE_STATS["nonfinite_skips"] = UPDATE_STATS.get("nonfinite_skips", 0.0) + 1.0
        UPDATE_STATS["nonfinite_reason"] = "gradient"
        return float("nan")
    optimizer.step()
    with torch.no_grad():
        td_error = (td_target - selected).abs().mean()
        UPDATE_STATS.update({
            "update_id": UPDATE_STATS.get("update_id", 0.0) + 1.0,
            "loss": float(loss),
            "td_error": float(td_error),
            "q_mean": float(selected.mean()),
            "target_mean": float(td_target.mean()),
            "grad_norm": float(grad_norm),
        })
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
            block_size=env.config.front_local_search_block_size,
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
        if _state.deadlock:
            reordered = reorder_routes_by_train_order(
                candidate_routes, data, _state.tra_by_job,
                _normalize_train_order(data, env.train_order),
            )
            reordered = enforce_route_dependencies(reordered, data)
            r_obj, r_penalty, r_score, _r_state = _evaluate_routes(
                reordered, data, static_inputs,
                activation_hints=env.activation_hints,
                truck_x_hints=env.truck_x_hints,
                train_order=env.train_order,
                train_assignment_hints=env.train_assignment_hints,
            )
            if _is_better(r_penalty, r_score, candidate_penalty, candidate_score):
                candidate_routes = reordered
                candidate_obj, candidate_penalty, candidate_score = r_obj, r_penalty, r_score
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
            block_size=env.config.front_local_search_block_size,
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
        if _state.deadlock:
            reordered = reorder_routes_by_train_order(
                candidate_routes, data, _state.tra_by_job,
                _normalize_train_order(data, candidate_train_order),
            )
            reordered = enforce_route_dependencies(reordered, data)
            r_obj, r_penalty, r_score, _r_state = _evaluate_routes(
                reordered, data, static_inputs,
                activation_hints=candidate_hints,
                truck_x_hints=candidate_truck_x,
                train_order=candidate_train_order,
                train_assignment_hints=candidate_train_assignment,
            )
            if _is_better(r_penalty, r_score, candidate_penalty, candidate_score):
                candidate_routes = reordered
                candidate_obj, candidate_penalty, candidate_score = r_obj, r_penalty, r_score

        if candidate_penalty + 1e-9 < penalty_now:
            accept = True
        elif abs(candidate_penalty - penalty_now) <= 1e-9:
            delta = candidate_obj - obj_now
            accept = delta < 0.0 or random.random() < math.exp(
                -delta / max(temperature, 1e-9)
            )
        else:
            delta = candidate_score - score_now
            accept = random.random() < math.exp(min(0.0, -delta / max(temperature, 1e-9)))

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


def _infer_seed_worker(task: Tuple[int, Dict[str, torch.Tensor], int, DQNConfig, ProblemData, Dict[str, Dict]]) -> SolutionSnapshot:
    seed, state_dict, hidden_size, config, data, static_inputs = task
    device = torch.device("cpu")
    env = CraneDQNEnv(data, config, static_inputs=static_inputs)
    obs = env.reset()
    model = BranchingQNetwork(len(obs), env, hidden_size).to(device)
    model.load_state_dict(state_dict)
    return run_deterministic_inference(
        data, config, model, static_inputs, int(seed), device
    )


def evaluate_policy_on_seeds(
    data: ProblemData,
    config: DQNConfig,
    model: BranchingQNetwork,
    static_inputs: Dict[str, Dict],
    device: torch.device,
) -> Tuple[SolutionSnapshot, Dict[str, float], List[Dict[str, float]]]:
    seeds = list(config.infer_eval_seeds) if config.infer_eval_seeds else [config.seed]
    if config.parallel_seeds and len(seeds) > 1:
        try:
            state_dict = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            tasks = [
                (int(seed), state_dict, config.hidden_size, config, data, static_inputs)
                for seed in seeds
            ]
            context = mp.get_context("spawn")
            with ProcessPoolExecutor(
                max_workers=min(len(seeds), os.cpu_count() or 1), mp_context=context
            ) as executor:
                snapshots = list(executor.map(_infer_seed_worker, tasks))
        except Exception as exc:
            print(f"[warn] parallel inference failed ({exc}); falling back to serial", flush=True)
            snapshots = [
                run_deterministic_inference(data, config, model, static_inputs, int(seed), device)
                for seed in seeds
            ]
    else:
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
        "algorithm": "entity_branching_double_dqn_case4_v3",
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

    UPDATE_STATS.clear()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint: Optional[Dict[str, Any]] = None
    if resume_checkpoint and not os.path.exists(resume_checkpoint):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
    if resume_checkpoint:
        checkpoint = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        if checkpoint.get("algorithm") != "entity_branching_double_dqn_case4_v3":
            raise ValueError(f"Unsupported checkpoint algorithm: {checkpoint.get('algorithm')!r}")
        saved_config = DQNConfig(**dict(checkpoint.get("config", {})))
        # These fields define the network head layout and must match the checkpoint.
        cfg.hidden_size = saved_config.hidden_size
        cfg.action_mode = saved_config.action_mode
        # 注意：priority_bins 是 CraneDQNEnv 依据数据（real_jobs 数量）在 env 初始化时
        # 重新计算的值，不属于 DQNConfig，因此不能也不需要从 checkpoint 恢复。
        print(f"[Resume] loading {resume_checkpoint}")

    static_inputs = build_static_inputs(data, load_inputs(data))
    env = CraneDQNEnv(data, cfg, static_inputs=static_inputs)
    obs = env.reset()
    cfg.score_scale = max(cfg.score_scale, abs(env.score), 1.0)

    online = BranchingQNetwork(len(obs), env, cfg.hidden_size).to(device)
    target = BranchingQNetwork(len(obs), env, cfg.hidden_size).to(device)
    optimizer = optim.Adam(online.parameters(), lr=cfg.learning_rate)
    if checkpoint is not None:
        online.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    target.load_state_dict(online.state_dict())
    target.eval()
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
                "accepted": float(info.get("accepted", 0.0)),
                "accept_temp": float(info.get("accept_temp", 0.0)),
                "t": float(time.time() - start_time),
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

        if (
            not budget_exhausted
            and cfg.infer_every_episodes > 0
            and (episode + 1) % cfg.infer_every_episodes == 0
        ):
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

    # Always save a resumable Case4 checkpoint without forcing an expensive final inference.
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


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Case4 entity-aware Double DQN + ALNS")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--checkpoint-path", default="dqn_alns_best_model.pt")
    parser.add_argument("--auto-save-every", type=int, default=10)
    parser.add_argument("--time-budget", type=float, default=0.0)
    parser.add_argument("--action-mode", choices=("reconstruct", "incremental"), default="reconstruct")
    parser.add_argument("--infer-every-episodes", type=int, default=10)
    parser.add_argument("--infer-eval-seeds", type=int, nargs="*", default=None)
    parser.add_argument("--infer-num-candidates", type=int, default=2)
    parser.add_argument("--infer-polish-iters", type=int, default=20)
    parser.add_argument("--infer-local-search-interval", type=int, default=6)
    parser.add_argument("--local-search-interval", type=int, default=20)
    parser.add_argument("--epsilon-decay-steps", type=int, default=30000,
                        help="Epsilon anneal horizon (steps). Must be <= reachable steps or the agent never exploits.")
    parser.add_argument("--block-size", type=int, default=3)
    parser.add_argument("--no-parallel-seeds", action="store_true")
    args = parser.parse_args()

    data = ProblemData()
    cfg = DQNConfig(
        episodes=1500,
        steps_per_episode=128,
        infer_eval_seeds=tuple(range(2)),
        infer_every_episodes=args.infer_every_episodes,
        log_each_iteration=False,
        log_each_episode=True,
        use_front_local_search=True,
        checkpoint_path=args.checkpoint_path,
        infer_num_candidates=args.infer_num_candidates,
        infer_sample_temperature=1.0,
        infer_local_search_interval=args.infer_local_search_interval,
        infer_polish_iters=args.infer_polish_iters,
        local_search_interval=args.local_search_interval,
        epsilon_decay_steps=args.epsilon_decay_steps,
        front_local_search_block_size=args.block_size,
        parallel_seeds=not args.no_parallel_seeds,
        action_mode=args.action_mode,
        time_budget_s=max(0.0, args.time_budget),
    )
    if args.infer_eval_seeds is not None:
        cfg.infer_eval_seeds = tuple(args.infer_eval_seeds)
    start_t = time.time()
    result = dqn_solve(
        data, cfg, resume_checkpoint=args.resume,
        auto_save_every_episodes=args.auto_save_every,
    )
    solver_time_s = time.time() - start_t
    export_dqn_convergence_curve(result)
    print_sensitivity_like_schedule(data, result, solver_time_s)
