"""校验 4 个 case 的最终 checkpoint 是否可正常加载，并打印关键元信息。"""
import os
import torch

BASE = os.path.dirname(os.path.abspath(__file__))
TORCH_OK = torch.cuda.is_available()
print(f"[INFO] torch.cuda.is_available()={TORCH_OK}")

for case in ["case1", "case2", "case3", "case4"]:
    ckpt = os.path.join(BASE, case, "dqn_alns_best_model.pt")
    if not os.path.exists(ckpt):
        print(f"[{case}] MISSING checkpoint: {ckpt}")
        continue
    try:
        obj = torch.load(ckpt, map_location="cpu")
        algo = obj.get("algorithm")
        ep = obj.get("episode_id")
        gbest = obj.get("global_best")
        best_infer = obj.get("best_infer")
        keys = sorted(obj.keys())
        print(f"[{case}] OK  algorithm={algo!r} episode_id={ep} "
              f"global_best={'yes' if gbest else 'no'} best_infer={'yes' if best_infer else 'no'}")
        print(f"[{case}]   keys={keys}")
        # 若含 global_best snapshot，打印惩罚/得分
        if gbest and isinstance(gbest, dict):
            print(f"[{case}]   global_best.penalty={gbest.get('penalty')} "
                  f"score={gbest.get('score')} makespan={gbest.get('makespan')}")
        if best_infer and isinstance(best_infer, dict):
            print(f"[{case}]   best_infer.penalty={best_infer.get('penalty')} "
                  f"score={best_infer.get('score')}")
    except Exception as e:
        print(f"[{case}] LOAD ERROR: {type(e).__name__}: {e}")
print("[DONE] checkpoint verification finished.")
