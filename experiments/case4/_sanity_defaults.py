"""最终默认值 sanity check：确认 action_mode 改回 reconstruct 后两条分支都能跑。

上一次用 python -c 内联跑这段脚本，PowerShell 转义把 f-string 里的引号吃掉了，
所以固化成脚本文件。
"""
import os
import sys
import random

root = os.path.dirname(os.path.abspath(__file__))
os.chdir(root)
sys.path.insert(0, root)

import torch  # noqa: E402
from dqn_alns_crane_solver import DQNConfig, CraneDQNEnv, BranchingQNetwork  # noqa: E402
from alns_crane_solver import ProblemData  # noqa: E402

cfg0 = DQNConfig()
print(f"defaults: action_mode={cfg0.action_mode} "
      f"reward_scale_mode={cfg0.reward_scale_mode} "
      f"accept_temperature_mode={cfg0.accept_temperature_mode} "
      f"time_budget_s={cfg0.time_budget_s}")

data = ProblemData()

for mode in ("reconstruct", "incremental"):
    random.seed(1)
    torch.manual_seed(1)
    cfg = DQNConfig(action_mode=mode, hidden_size=32, steps_per_episode=200)
    env = CraneDQNEnv(data, cfg)
    obs = env.reset()
    model = BranchingQNetwork(len(obs), env, cfg.hidden_size)
    ot = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        a = model.greedy_actions(ot)
    action = [int(x) for x in a.squeeze(0).tolist()]
    _obs, r, done, info = env.step(action)
    acc = info["accepted"]
    at = info["accept_temp"]
    print(f"{mode:>12}: width={len(action)} ref_score={env._ref_score:.1f} "
          f"reward={r:.4f} accepted={acc:.0f} accept_temp={at:.2f} "
          f"score={info['score']:.1f}")

print("SANITY OK")



