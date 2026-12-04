"""串行运行 case1 -> case2 -> case3 -> case4 的 DQN-ALNS 训练与推理。

每个 case 依次执行：
  1) 训练 dqn_alns_crane_solver.py（产出/更新 dqn_alns_best_model.pt）
  2) 推理 dqn_alns_infer.py（读取 checkpoint 输出调度结果）

断点续跑：
  - 训练脚本本身已支持周期自动保存（--auto-save-every）与从 checkpoint 续跑（--resume）。
  - 本运行器在启动某个 case 的训练前，若该 case 已存在 checkpoint，则自动追加 --resume，
    因此「训练被中断后重新运行本脚本」会从最近的 checkpoint 继续，而不是从零开始。
  - 若只想从零开始，对单个 case 先删除其 dqn_alns_best_model.pt 即可。

用法：
  python run_all_cases.py                # 按各脚本内置默认配置串行跑完 4 个 case
  python run_all_cases.py --smoke        # 极小配置冒烟测试（验证 pipeline 与续跑）
  python run_all_cases.py --cases case1,case4
  python run_all_cases.py --budget-per-case 3600   # 每个 case 训练墙钟上限 1 小时
  python run_all_cases.py --episodes 50 --steps-per-episode 64   # 仅对支持该参数的 case 生效
"""

import argparse
import os
import subprocess
import sys
import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TORCH_PY = os.environ.get(
    "TORCH_PY",
    sys.executable,
)

# case4 的 argparse 不接受 --episodes/--steps-per-episode/--seed，单独标注。
CASES = [
    {"name": "case1", "supports_episodes": True},
    {"name": "case2", "supports_episodes": True},
    {"name": "case3", "supports_episodes": True},
    {"name": "case4", "supports_episodes": False},
]

CKPT_NAME = "dqn_alns_best_model.pt"
LOG_NAME = "run_all_cases.log"


def log(msg: str, fh) -> None:
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


def build_train_cmd(case_dir: str, ckpt: str, args, supports_episodes: bool, resume: bool) -> list:
    cmd = [
        TORCH_PY, "dqn_alns_crane_solver.py",
        "--checkpoint-path", ckpt,
        "--auto-save-every", str(args.auto_save_every),
        "--infer-every-episodes", str(args.infer_every_episodes),
    ]
    if resume:
        cmd += ["--resume", ckpt]
    if args.budget_per_case and args.budget_per_case > 0:
        cmd += ["--time-budget", str(args.budget_per_case)]
    if supports_episodes:
        cmd += [
            "--episodes", str(args.episodes),
            "--steps-per-episode", str(args.steps_per_episode),
            "--seed", str(args.seed),
        ]
    else:
        # case4 通过 --action-mode 选择分支，并支持时间预算续跑。
        cmd += ["--action-mode", "reconstruct"]
    return cmd


def build_infer_cmd(ckpt: str, args) -> list:
    cmd = [TORCH_PY, "dqn_alns_infer.py", "--checkpoint", ckpt]
    if args.smoke:
        cmd += ["--candidates", "1", "--polish-iters", "2"]
    return cmd


def run_case(case: dict, args, fh) -> bool:
    name = case["name"]
    case_dir = os.path.join(BASE_DIR, name)
    ckpt = os.path.join(case_dir, CKPT_NAME)
    resume = os.path.exists(ckpt)

    log(f"=== START {name} ===  cwd={case_dir}", fh)
    if resume:
        log(f"[断点续跑] 发现已有 checkpoint：{ckpt}，将从此处继续训练。", fh)

    # ---- 训练 ----
    train_cmd = build_train_cmd(case_dir, ckpt, args, case["supports_episodes"], resume)
    log("TRAIN: " + " ".join(train_cmd), fh)
    rc = subprocess.call(train_cmd, cwd=case_dir)
    if rc != 0:
        log(f"[ERROR] {name} 训练失败（returncode={rc}）。修复后重新运行本脚本即可从 checkpoint 续跑。", fh)
        return False
    if not os.path.exists(ckpt):
        log(f"[WARN] {name} 训练结束但未生成 checkpoint：{ckpt}", fh)
        return False
    log(f"[OK] {name} 训练完成，checkpoint={ckpt}", fh)

    # ---- 推理 ----
    infer_cmd = build_infer_cmd(ckpt, args)
    log("INFER: " + " ".join(infer_cmd), fh)
    rc = subprocess.call(infer_cmd, cwd=case_dir)
    if rc != 0:
        log(f"[WARN] {name} 推理失败（returncode={rc}），继续下一个 case。", fh)
    else:
        log(f"[OK] {name} 推理完成。", fh)

    log(f"=== END {name} ===", fh)
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="串行运行 case1..case4 的 DQN-ALNS 训练与推理。")
    p.add_argument("--cases", default=None,
                   help="只运行指定 case，逗号分隔，如 case1,case4。默认全部。")
    p.add_argument("--smoke", action="store_true",
                   help="极小配置冒烟测试，用于验证 pipeline 与断点续跑。")
    p.add_argument("--budget-per-case", type=float, default=0.0,
                   help="每个 case 的训练墙钟预算（秒），0=不限制。到点会在 episode 边界停止并保存 checkpoint。")
    p.add_argument("--auto-save-every", type=int, default=10,
                   help="每 N 个 episode 自动保存 checkpoint（0=关闭周期保存）。")
    p.add_argument("--infer-every-episodes", type=int, default=10,
                   help="每 N 个 episode 做一次推理评估（0=关闭）。")
    p.add_argument("--episodes", type=int, default=1000,
                   help="训练 episode 数（仅对支持该参数的 case1/2/3 生效）。")
    p.add_argument("--steps-per-episode", type=int, default=256,
                   help="每个 episode 的步数（仅对 case1/2/3 生效）。")
    p.add_argument("--seed", type=int, default=42,
                   help="随机种子（仅对 case1/2/3 生效）。")
    a = p.parse_args()
    if a.smoke:
        a.episodes = 2
        a.steps_per_episode = 3
        # 关闭训练期内的多重子推理评估（该评估在 CPU 上极慢），以加快冒烟；
        # 推理路径由本运行器独立的 dqn_alns_infer.py 步骤单独验证。
        a.infer_every_episodes = 0
        a.auto_save_every = 1
        # case1/2/3 用极小 episode 很快结束；case4 不接受 --episodes，
        # 用 25s 墙钟预算让其停止并落盘可续跑 checkpoint。
        a.budget_per_case = 25.0
    return a


def main() -> int:
    args = parse_args()
    selected = args.cases.split(",") if args.cases else [c["name"] for c in CASES]
    cases = [c for c in CASES if c["name"] in selected]
    if not cases:
        print(f"没有匹配的 case：{args.cases}")
        return 2

    log_path = os.path.join(BASE_DIR, LOG_NAME)
    with open(log_path, "a", encoding="utf-8") as fh:
        log(f"######## 串行运行开始 ########  cases={selected}  smoke={args.smoke}", fh)
        ok = True
        for case in cases:
            if not run_case(case, args, fh):
                ok = False
                break
        log(f"######## 串行运行结束 ########  overall_ok={ok}", fh)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
