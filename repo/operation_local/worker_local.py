"""I1 worker：字段局部条件前缀的训练与评测（服务器端入口）。

与冻结 worker.train_loop 的差别只有三处：前向/损失换为 local.step；训练前预计算冒号槽位；
验证与评测换为 local.decode。调度、学习率、检查点、VAL 选择规则、stage-A LoRA 加载全部复用冻结 worker。

评测格（均写在 run 目录下的 {格}_DEV.jsonl）：
  L  正常注入（I1 推理）        O  金标计划约束 + 正常注入（完美包含下的值质量上限）
  Z  注入零向量                 P  注入其他字段的状态（错位）        N  不注入
Z / P / N 是干预格：若模型确实读取状态，它们应低于 L。

用法（服务器，项目父目录下）：
  python -m TokMem_OP8_composable_20261110.operation_local.worker_local shared 20270211 --cells L,O
"""
import argparse
import collections
import json
import os
import sys
import time
import traceback

import torch

from . import local

RUN_NAME = "OP15_I1_LOCAL"
CELLS = ("L", "Z", "P", "N", "O")
MODE_OF = {"L": "local", "Z": "zero", "P": "perm", "N": "none"}


class NullWriter:
    def add(self, step, scalars, when):
        pass


def validate(W, S, model, tok, val):
    """VAL 语义正确数与类宏平均（冻结选择规则所需），使用 I1 解码。"""
    scores = 0
    per_class = collections.defaultdict(list)
    for it in val:
        stream = local.generate(model, tok, it, W.MAX_TOKENS, stops=[tok.eos_token_id])
        ok = int(S.evaluate(stream["text"], json.loads(it["answer"]), it["schema_params"])["semantic"])
        scores += ok
        for cls in {lab["action"] for lab in it["labels"].values()}:
            per_class[cls].append(ok)
    macro = sum(sum(v) / len(v) for v in per_class.values()) / len(per_class) if per_class else 0.0
    return scores, len(val), macro


def train_loop(W, S, model, tok, optimizer, train, val, out, seed, deadline, writer=None, max_steps=0):
    batches = W.schedule(train, seed)
    if max_steps:
        batches = batches[:max_steps]
    total = len(batches)
    checkpoints = {total * i // 4 for i in range(1, 5)}
    specialize = getattr(model, "_arm", "") == "experts"
    validation_log = []
    started = time.monotonic()
    model.train()
    with open(out / "UPDATES.jsonl", "w", encoding="utf-8") as log:
        for i, batch in enumerate(batches, 1):
            phase = W.phase_of(i, total)
            lr = W.lr_at(i, total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            row = local.step(model, optimizer, batch, phase, specialize, deadline)
            row.update(step=i, phase=phase, lr=lr, seconds=time.monotonic() - started)
            log.write(json.dumps(row, default=str) + "\n")
            log.flush()
            if writer:
                writer.add(i, {k: v for k, v in row.items() if isinstance(v, (int, float))
                               and k not in ("step", "phase", "seconds")}, time.time())
            if i in checkpoints:
                path = out / (f"checkpoint_{i:05d}.pt" if i != total else "checkpoint_final.pt")
                W.save_ckpt(path, model, optimizer, i, seed)
                model.eval()
                score, n, macro = validate(W, S, model, tok, val)
                validation_log.append(dict(step=i, semantic=score, class_macro=macro, n=n))
                json.dump(validation_log, open(out / "VALIDATION.json", "w", encoding="utf-8"))
                model.train()
    chosen = max(validation_log, key=lambda x: (x["semantic"], x["class_macro"], -x["step"])) \
        if validation_log else dict(step=0, semantic=0, class_macro=0.0, n=0)
    return dict(steps=total, selected=chosen["step"], validation=validation_log)


@torch.inference_mode()
def eval_cells(S, model, tok, items, out, cells, deadline, PD=None, limit=0, rows=None):
    """逐格生成并按 v2 口径评分。O 格需要 plan_decode 模块（PD）。"""
    if limit:
        items, rows = items[:limit], (rows or [None] * len(items))[:limit]
    tbytes = local.layout.token_bytes(tok)
    V = masker = None
    if "O" in cells and PD is not None:
        V = PD.Vocab(tok)
        masker = PD.Masker(V, next(model.parameters()).device,
                           model.get_output_embeddings().weight.shape[0])
    summary = {}
    for cell in cells:
        totals = collections.Counter()
        started = time.monotonic()
        with open(out / f"{cell}_DEV.jsonl", "w", encoding="utf-8") as fo:
            for it in items:
                if time.monotonic() > deadline:
                    raise TimeoutError("evaluation_deadline")
                plan = dict(V=V, masker=masker, state=PD.PlanState(it["fields"], "O")) if cell == "O" else None
                try:
                    stream = local.decode(model, tok, it, 512, stops=[tok.eos_token_id],
                                          mode=MODE_OF.get(cell, "local"), plan=plan, tbytes=tbytes)
                    text = stream["text"]
                except RuntimeError as exc:                 # 计划约束被违反：记为无效输出
                    text, stream = "", dict(text="", terminated=False, error=str(exc)[:200])
                res = S.evaluate(text, json.loads(it["answer"]), it["schema_params"])
                totals.update(n=1, valid=res["valid"], semantic=res["semantic"], strict=res["strict"],
                              conv=res["semantic_conv_l4"])
                fo.write(json.dumps(dict(query_id=it["query_id"], family_id=it["family_id"], text=text[:600],
                                         terminated=stream.get("terminated"), tokens=stream.get("output_tokens"),
                                         error=stream.get("error"), result=res), ensure_ascii=False) + "\n")
        summary[cell] = dict(totals, seconds=round(time.monotonic() - started, 1))
    return summary


@torch.inference_mode()
def preflight(S, model, tok, items, tbytes):
    """GPU 预检：I1 训练前向与逐步解码在金标路径上是否一致（teacher forcing 奇偶）。"""
    agree, total, worst = 0, 0, 0.0
    for it in items:
        gold = it["answer_ids"]
        logits, _ = local.build_inputs(model, it, getattr(model, "_arm", "") == "experts")
        out = local.decode(model, tok, it, len(gold), stops=[gold[-1]], mode="local",
                           choose=lambda i, lg: gold[min(i, len(gold) - 1)], trace=True, tbytes=tbytes)
        if out["logits"].shape[0] != logits.shape[0]:
            return dict(passed=False, reason="length mismatch", items=total)
        worst = max(worst, float((out["logits"] - logits).abs().max()))
        agree += int((out["logits"].argmax(-1) == logits.argmax(-1)).sum())
        total += logits.shape[0]
    finite = bool(torch.isfinite(logits).all())
    return dict(passed=bool(finite and agree / max(total, 1) >= 0.95), argmax_agreement=agree / max(total, 1),
                positions=total, max_abs_diff=worst, finite=finite)


def main():
    from ..op_direct.common import E, ROOT
    from ..op_direct.wait_exit import start_ticks
    from ..operation_pyramid import items as ITEMS, scoring_v2 as S2, worker as W

    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("shared", "experts"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--cells", default="L,O", help="逗号分隔，取值 L Z P N O")
    parser.add_argument("--max-steps", type=int, default=0, help="冒烟测试：只跑前 N 步")
    parser.add_argument("--limit", type=int, default=0, help="冒烟测试：只评前 N 题")
    parser.add_argument("--skip-train", action="store_true", help="用已有 checkpoint 只做评测")
    parser.add_argument("--tag", default="", help="run 目录名后缀（冒烟用，如 _SMOKE）")
    parser.add_argument("--val-cap", type=int, default=0, help="冒烟测试：验证只取前 N 题")
    args = parser.parse_args()
    cells = [c.strip().upper() for c in args.cells.split(",") if c.strip()]
    assert all(c in CELLS for c in cells), cells

    name = f"S{args.seed}_{args.arm}{args.tag}"
    out = ROOT / "runs" / RUN_NAME / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "EXIT.json").exists() and not args.skip_train:
        previous = out.with_name(f"{name}_old_{int(time.time())}")    # 上次尝试的产物整体挪开，避免新旧混淆
        out.rename(previous)
        out.mkdir()
    handle = dict(run_id=f"{RUN_NAME}/{name}", pid=os.getpid(),
                  start_ticks=start_ticks(os.getpid()), uid=os.getuid(),
                  gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), cells=cells, argv=sys.argv[1:])
    E.write(out / "HANDLE.json", handle)
    started = time.monotonic()
    error = None
    try:
        model, tok, params = W.load_model(args.arm)
        if not args.skip_train:
            stage_a = W.RUN / f"S{args.seed}_plain" / "checkpoint_final.pt"
            assert stage_a.exists(), "stage A checkpoint missing"
            W.load_lora(model, torch.load(stage_a, map_location="cpu", weights_only=True)["lora"])
            train, val = W.build_cache(tok)
            local.prepare(train + val, tok)
            if args.val_cap:
                val = val[:args.val_cap]
            optimizer = torch.optim.AdamW(params, lr=W.LR, weight_decay=0.01)
            model.eval()
            pre = preflight(S2, model, tok, train[:6], local.layout.token_bytes(tok))
            E.write(out / "PREFLIGHT.json", dict(pre, peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)))
            assert pre["passed"], pre
            torch.cuda.reset_peak_memory_stats()
            info = train_loop(W, S2, model, tok, optimizer, train, val, out, args.seed,
                              started + 259200, writer=_writer(out), max_steps=args.max_steps)
            info["peak_reserved_GiB_after_train"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
            E.write(out / "TRAIN.json", info)
        else:
            ckpt = torch.load(out / "checkpoint_final.pt", map_location="cpu", weights_only=True)
            model.pyramid.load_state_dict(ckpt["pyramid"])
            W.load_lora(model, ckpt["lora"])
        model.eval()
        rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
        dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
        PD = None
        if "O" in cells:
            sys.path.insert(0, str(ROOT))
            import plan_decode as PD
            ok, _ = PD.selftest(dict(ITEMS=ITEMS, DATA=str(W.DATA)), tok, PD.Vocab(tok))
            assert ok, "plan decoder selftest failed"
        summary = eval_cells(S2, model, tok, dev, out, cells, started + 259200, PD=PD, limit=args.limit)
        E.write(out / "EVALUATION.json", summary)
        print("CELLS", json.dumps(summary, default=str), flush=True)
        E.write(out / "DONE.json", dict(seconds=time.monotonic() - started))
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
    E.write(out / "EXIT.json", dict(handle, exit_code=int(error is not None), error=error,
                                    seconds=time.monotonic() - started))
    raise SystemExit(int(error is not None))


def _writer(out):
    try:
        from ..observability import Scalars
        return Scalars(out / "TENSORBOARD")
    except Exception:
        return NullWriter()


if __name__ == "__main__":
    main()
