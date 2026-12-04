"""Load a trained DQN checkpoint and run deterministic crane inference."""

import argparse
import time
from typing import Dict, Optional

import torch

from alns_crane_solver import (
    ProblemData,
    build_static_inputs,
    load_inputs,
    print_sensitivity_like_schedule,
)
from dqn_alns_crane_solver import (
    BranchingQNetwork,
    CraneDQNEnv,
    DQNConfig,
    _finalize_result,
    run_deterministic_inference,
)


def infer_from_checkpoint(
    data: ProblemData,
    checkpoint_path: str = "dqn_alns_best_model.pt",
    infer_seed: Optional[int] = None,
    num_candidates: Optional[int] = None,
    sample_temperature: Optional[float] = None,
    polish_iters: Optional[int] = None,
    polish_mode: Optional[str] = None,
) -> Dict[str, object]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    algorithm = checkpoint.get("algorithm")
    if algorithm != "entity_branching_double_dqn_case4_v3":
        raise ValueError(f"Unsupported checkpoint algorithm: {algorithm!r}")

    cfg_dict = dict(checkpoint.get("config", {}))
    cfg = DQNConfig(**cfg_dict) if cfg_dict else DQNConfig(checkpoint_path=checkpoint_path)
    cfg.checkpoint_path = checkpoint_path
    cfg.log_each_iteration = False
    cfg.log_each_episode = False
    if num_candidates is not None:
        cfg.infer_num_candidates = max(1, int(num_candidates))
    if sample_temperature is not None:
        cfg.infer_sample_temperature = max(1e-3, float(sample_temperature))
    if polish_iters is not None:
        cfg.infer_polish_iters = max(0, int(polish_iters))
    if polish_mode is not None:
        cfg.infer_polish_mode = polish_mode

    static_inputs = build_static_inputs(data, load_inputs(data))
    env = CraneDQNEnv(data, cfg, static_inputs=static_inputs)
    obs = env.reset()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BranchingQNetwork(len(obs), env, cfg.hidden_size).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if infer_seed is not None:
        seed = int(infer_seed)
    elif cfg.infer_eval_seeds:
        seed = int(cfg.infer_eval_seeds[0])
    else:
        seed = int(cfg.seed)
    snapshot = run_deterministic_inference(data, cfg, model, static_inputs, seed, device)
    env.restore(snapshot)
    return _finalize_result(data, env, snapshot, [])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run deterministic DQN crane inference from a saved checkpoint."
    )
    parser.add_argument(
        "--checkpoint", default="dqn_alns_best_model.pt", help="Path to the saved DQN checkpoint."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Inference seed; defaults to the checkpoint setting."
    )
    parser.add_argument(
        "--candidates", type=int, default=None,
        help="Override the number of DQN action candidates evaluated at each step.",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Override the softmax temperature used to sample additional candidates.",
    )
    parser.add_argument(
        "--polish-iters", type=int, default=None,
        help="Override the number of ALNS iterations after the DQN rollout.",
    )
    parser.add_argument(
        "--polish-mode", choices=("alns", "local"), default=None,
        help="Use full ALNS or deterministic front-block local search for post-processing.",
    )
    args = parser.parse_args()

    data = ProblemData()
    start_t = time.time()
    result = infer_from_checkpoint(
        data,
        checkpoint_path=args.checkpoint,
        infer_seed=args.seed,
        num_candidates=args.candidates,
        sample_temperature=args.temperature,
        polish_iters=args.polish_iters,
        polish_mode=args.polish_mode,
    )
    print_sensitivity_like_schedule(data, result, time.time() - start_t)


if __name__ == "__main__":
    main()

