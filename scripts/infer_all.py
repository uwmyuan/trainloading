"""依次对 4 个 case 跑确定性推理，并把推理输出（调度/惩罚/得分）写入各目录的 infer_result.txt。"""
import os
import subprocess
import datetime
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
TORCH_PY = sys.executable
CASES = ["case1", "case2", "case3", "case4"]


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


for case in CASES:
    case_dir = os.path.join(BASE, case)
    ckpt = os.path.join(case_dir, "dqn_alns_best_model.pt")
    out = os.path.join(case_dir, "infer_result.txt")
    if not os.path.exists(ckpt):
        log(f"[{case}] 跳过：无 checkpoint")
        continue
    log(f"[{case}] 开始推理 -> {out}")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(f"# inference for {case} at {datetime.datetime.now()}\n")
        rc = subprocess.call(
            [TORCH_PY, "dqn_alns_infer.py", "--checkpoint", "dqn_alns_best_model.pt"],
            cwd=case_dir, stdout=fh, stderr=subprocess.STDOUT,
        )
        fh.write(f"\n# returncode={rc}\n")
    log(f"[{case}] 推理结束 returncode={rc}")
log("全部推理完成。")
