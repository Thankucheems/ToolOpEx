"""D5 基座 B0 的训练与评测（服务器入口；一张卡，显存空闲 ≥ 30 GB）。

用法（项目父目录）：
  python -u -m TokMem_OP8_composable_20261110.operation_expert.worker_b0 <seed> [--max-steps N] [--train-limit N]
         [--dev-limit N] [--tag _SMOKE]
产物 runs/OP17_MINIMAL/S{seed}_B0{tag}/：HANDLE / EXIT、UPDATES.jsonl、VALIDATION.json、TRAIN.json、checkpoint_*.pt、
FINAL_DEV.jsonl、EVALUATION.json。评测用最终 checkpoint；VALIDATION 的四个点只记录（与 I1 / D4 的做法相同）。
"""
import argparse
import json
import os
import sys
import time
import traceback

import torch

RUN_NAME = "OP17_MINIMAL"


def main():
    from ..op_direct.common import ROOT
    from ..op_direct.wait_exit import start_ticks
    from ..operation_pyramid import items as ITEMS, scoring_v2 as S2, worker as W
    from . import b0

    ap = argparse.ArgumentParser()
    ap.add_argument("seed", type=int)
    ap.add_argument("--max-steps", type=int, default=0, help="冒烟：训练只跑前 N 步")
    ap.add_argument("--train-limit", type=int, default=0, help="冒烟：训练集与验证集各只取前 N 题")
    ap.add_argument("--dev-limit", type=int, default=0, help="冒烟：DEV 只取前 N 题")
    ap.add_argument("--tag", default="", help="run 目录名后缀（冒烟用，如 _SMOKE）")
    args = ap.parse_args()

    name = f"S{args.seed}_B0{args.tag}"
    out = ROOT / "runs" / RUN_NAME / name
    out.mkdir(parents=True, exist_ok=True)
    handle = dict(run_id=f"{RUN_NAME}/{name}", pid=os.getpid(), start_ticks=start_ticks(os.getpid()),
                  gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), seed=args.seed, argv=sys.argv[1:])
    (out / "HANDLE.json").write_text(json.dumps(handle, ensure_ascii=False), encoding="utf-8")
    started = time.monotonic()
    error = None
    try:
        W.MODEL = os.environ.get("D5_MODEL", W.MODEL)   # 共享盘慢时可把权重拷到本地盘，用 D5_MODEL 指过去
        model, tok, _ = W.load_model("plain")            # q/v 挂上 LoRA；随模型建出来的旁路冻结，从不使用
        params = b0.freeze_everything_else(model)
        if args.train_limit:                            # 冒烟：只分词前 N 题（正式 run 用冻结 worker 的完整缓存）
            rows = [json.loads(line) for line in open(W.DATA / "OPERATIONS_TRAIN.jsonl", encoding="utf-8")][:args.train_limit]
            items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows]
            train, val = items[:int(args.train_limit * 0.8)], items[int(args.train_limit * 0.8):]
        else:
            train, val = W.build_cache(tok)
        torch.cuda.reset_peak_memory_stats()
        optimizer = torch.optim.AdamW(params, lr=W.LR, weight_decay=0.01)
        info = b0.train_loop(W, model, tok, optimizer, train, val, out, args.seed, started + 172800,
                             max_steps=args.max_steps)
        info["peak_reserved_GiB_after_train"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
        info["parameters"] = dict(lora=sum(p.numel() for p in params))
        (out / "TRAIN.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        print("TRAIN", json.dumps(dict(steps=info["steps"], validation=info["validation"],
                                      peak_reserved_GiB=info["peak_reserved_GiB_after_train"])), flush=True)
        rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
        if args.dev_limit:
            rows = rows[:args.dev_limit]
        dev = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows]
        model.eval()
        summary = b0.evaluate(S2, model, tok, dev, out / "FINAL_DEV.jsonl", started + 172800, W.MAX_TOKENS)
        (out / "EVALUATION.json").write_text(json.dumps(dict(FINAL=summary), ensure_ascii=False), encoding="utf-8")
        print("EVALUATION", json.dumps(summary), flush=True)
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
    (out / "EXIT.json").write_text(json.dumps(dict(handle, exit_code=int(error is not None), error=error,
                                                   seconds=time.monotonic() - started), ensure_ascii=False),
                                   encoding="utf-8")
    raise SystemExit(int(error is not None))


if __name__ == "__main__":
    main()
