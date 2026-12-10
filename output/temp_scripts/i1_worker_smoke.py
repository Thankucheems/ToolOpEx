"""D3 worker 冒烟测试（CPU）：用小型随机模型把 I1 的训练循环、检查点、验证、五个评测格、预检各跑一遍。

只验证代码路径与产物格式（随机模型的数值无意义）。用法：python output/temp_scripts/i1_worker_smoke.py
"""
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
sys.path.insert(0, ROOT + "/output/temp_scripts")
import torch
from transformers import AutoTokenizer

from operation_local import local, worker_local as WL
from operation_pyramid import items as ITEMS, runtime, scoring_v2 as S2
import i1_local_tests as T


class W:                                   # 冻结 worker 的最小替身（调度/学习率/检查点）
    MAX_TOKENS = 64
    LR = 3e-5

    @staticmethod
    def schedule(train, seed, batch=8):
        order = list(range(len(train)))
        random.Random(seed).shuffle(order)
        return [[train[i] for i in order[lo:lo + batch]] for lo in range(0, len(order), batch)]

    @staticmethod
    def phase_of(step, total):
        return 1 if step <= total // 4 else 2 if step <= 3 * total // 4 else 3

    @staticmethod
    def lr_at(step, total):
        return W.LR * min(1.0, step / max(1, 0.05 * total))

    @staticmethod
    def save_ckpt(path, model, optimizer, step, seed):
        lora = {f"{li}.{name}.{ab}": getattr(getattr(layer.self_attn, name), ab).detach().cpu().clone()
                for li, layer in enumerate(model.model.layers) for name in ("q_proj", "v_proj")
                for ab in ("a", "b")}
        torch.save(dict(lora=lora, pyramid=model.pyramid.state_dict(), optimizer=optimizer.state_dict(),
                        step=step, seed=seed), path)


def main():
    tok = AutoTokenizer.from_pretrained(T.TOK)
    torch.manual_seed(0)
    model = T.tiny(tok)
    object.__setattr__(model, "_arm", "experts")
    params = runtime.trainable_parameters(model)
    rows = T.rows("TRAIN", 40)
    items = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
    train, val = items[:36], items[36:]
    out = pathlib.Path(tempfile.mkdtemp(prefix="i1_smoke_"))
    optimizer = torch.optim.AdamW(params, lr=W.LR, weight_decay=0.01)
    model.eval()
    tb = local.layout.token_bytes(tok)
    pre = WL.preflight(S2, model, tok, train[:4], tb)
    print("preflight", pre)
    assert pre["passed"], pre
    t0 = time.time()
    info = WL.train_loop(W, S2, model, tok, optimizer, train, val, out, 20270211, time.monotonic() + 3600,
                         max_steps=3)
    print("train_loop", json.dumps(dict(steps=info["steps"], selected=info["selected"],
                                        val=info["validation"])), f"({time.time() - t0:.0f}s)")
    updates = [json.loads(l) for l in open(out / "UPDATES.jsonl", encoding="utf-8")]
    assert len(updates) == 3 and all(math.isfinite(u["loss"]) for u in updates)
    assert (out / "checkpoint_final.pt").exists() and (out / "VALIDATION.json").exists()
    dev_rows = T.rows("DEV", 6)
    dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in dev_rows], tok)
    import plan_decode as PD
    t0 = time.time()
    summary = WL.eval_cells(S2, model, tok, dev, out, ["L", "Z", "P", "N", "O"], time.monotonic() + 3600,
                            PD=PD, limit=len(dev))
    print("eval_cells", json.dumps(summary), f"({time.time() - t0:.0f}s)")
    for cell in "LZPNO":
        path = out / f"{cell}_DEV.jsonl"
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        assert len(recs) == len(dev) and all("text" in r and "result" in r for r in recs), cell
    o = [json.loads(l) for l in open(out / "O_DEV.jsonl", encoding="utf-8")]
    keys_ok = sum(1 for r, row in zip(o, dev_rows) if (S2.parse_output(r["text"]) or {}) and
                  list(S2.parse_output(r["text"])) == list(row["arguments"]))
    print("O 格：键与顺序等于金标的题数", keys_ok, "/", len(o), "| 示例：", o[0]["text"][:90])
    print("L 格示例：", json.loads(open(out / "L_DEV.jsonl", encoding="utf-8").readline())["text"][:60])
    print("I1_WORKER_SMOKE", "PASS", out)


if __name__ == "__main__":
    main()
