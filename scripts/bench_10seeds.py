"""10-seed pure-NN inference benchmark for one case.

Runs `run_deterministic_inference` (DQN rollout only: infer_polish_iters=0, NO ALNS)
for 10 different seeds, records per-seed objective/penalty/time into
`seed_infer_results.csv` in the CURRENT case folder, and prints mean/std of obj.

Run from inside a case folder (so this case's own modules are imported):
  python ../bench_10seeds.py --seeds 0,1,2,3,4,5,6,7,8,9
"""
import argparse
import csv
import os
import random
import statistics
import sys
import time

sys.path.insert(0, os.getcwd())

import torch

from alns_crane_solver import ProblemData, build_static_inputs, load_inputs
from dqn_alns_crane_solver import (
    BranchingQNetwork,
    CraneDQNEnv,
    DQNConfig,
    run_deterministic_inference,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="dqn_alns_best_model.pt")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    ap.add_argument("--alns", action="store_true",
                    help="full dqn+alns pipeline (checkpoint's infer_polish_iters); "
                         "default is pure-NN rollout (infer_polish_iters=0)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.out is None:
        args.out = "seed_infer_alns_results.csv" if args.alns else "seed_infer_results.csv"

    seeds = [int(x) for x in args.seeds.split(",") if x != ""]
    device = torch.device("cpu")  # consistent with earlier timing benchmarks

    data = ProblemData()
    static_inputs = build_static_inputs(data, load_inputs(data))

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = DQNConfig(**dict(ckpt.get("config", {})))
    cfg.checkpoint_path = args.checkpoint
    cfg.log_each_iteration = False
    cfg.log_each_episode = False
    if args.alns:
        # full dqn+alns pipeline: keep the checkpoint's own infer_polish_iters/mode
        cfg.use_front_local_search = True
        if not getattr(cfg, "infer_polish_mode", None):
            cfg.infer_polish_mode = "alns"
    else:
        cfg.infer_polish_iters = 0  # PURE NN rollout: disable ALNS polish entirely

    probe_env = CraneDQNEnv(data, cfg, static_inputs=static_inputs)
    obs = probe_env.reset()
    model = BranchingQNetwork(len(obs), probe_env, cfg.hidden_size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"[setup] mode={'dqn+alns' if args.alns else 'pure-nn'} "
          f"polish_iters={cfg.infer_polish_iters} obs_dim={len(obs)} seeds={seeds}", flush=True)

    rows = []
    for seed in seeds:
        t0 = time.perf_counter()
        try:
            snap = run_deterministic_inference(data, cfg, model, static_inputs, seed, device)
            dt = time.perf_counter() - t0
            feasible = bool(snap.penalty <= 1e-9)
            rows.append({
                "seed": seed,
                "obj": float(snap.obj),
                "penalty": float(snap.penalty),
                "score": float(snap.score),
                "feasible": feasible,
                "infer_time_s": round(dt, 2),
            })
            print(f"[seed {seed:>2}] obj={snap.obj:>10.2f} penalty={snap.penalty:>8.2f} "
                  f"feasible={feasible} t={dt:.2f}s", flush=True)
        except Exception as exc:  # keep going, record the failure
            dt = time.perf_counter() - t0
            rows.append({
                "seed": seed, "obj": "", "penalty": "", "score": "",
                "feasible": False, "infer_time_s": round(dt, 2), "error": str(exc),
            })
            print(f"[seed {seed:>2}] FAILED: {exc}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    objs = [r["obj"] for r in rows if r["obj"] != ""]
    if objs:
        mean = statistics.mean(objs)
        std_pop = statistics.pstdev(objs)   # ddof=0, consistent with earlier np.std
        std_smp = statistics.stdev(objs)    # ddof=1
        print(f"=== obj mean={mean:.2f} std(pop)={std_pop:.2f} std(sample)={std_smp:.2f} "
              f"n={len(objs)} ===", flush=True)
        with open(args.out.replace(".csv", "_summary.txt"), "w", encoding="utf-8") as fh:
            fh.write(f"seeds={seeds}\n")
            fh.write(f"n={len(objs)}\n")
            fh.write(f"obj_mean={mean:.4f}\n")
            fh.write(f"obj_std_population={std_pop:.4f}\n")
            fh.write(f"obj_std_sample={std_smp:.4f}\n")
            fh.write(f"obj_variance_population={std_pop ** 2:.4f}\n")
            fh.write("per_seed:\n")
            for r in rows:
                fh.write(f"  seed={r['seed']} obj={r['obj']} penalty={r['penalty']} "
                         f"feasible={r['feasible']} infer_time_s={r['infer_time_s']}\n")
        print("[written] seed_infer_results.csv + seed_infer_summary.txt", flush=True)


if __name__ == "__main__":
    main()
