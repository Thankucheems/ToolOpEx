"""D5 对照组 P1：同预算的纯 LoRA（秩 24），一次写完整个调用，不分派。

用法（项目父目录；一张卡，显存空闲 ≥ 30 GB）：
  python -u -m TokMem_OP8_composable_20261110.operation_expert.worker_p1 [--seed 20270211] [--lrs 3e-5,1e-4]
         [--probe-steps 300] [--steps N] [--tag _SMOKE] [--limit N]
产物 runs/OP17_MINIMAL/P1<tag>/：HANDLE / EXIT、UPDATES.jsonl、SELECT.json、BUDGET.json、checkpoint_final.pt、
P1_DEV.jsonl、P1_TEST.jsonl、EVALUATION.json。需要先有 S1 的 BUDGET.json。

预算与 S1 对齐：起点 = B0 扩到秩 24（新增的秩零贡献，可训练参数的增量 = 秩 16，与 S1、两个专家之和相同）；
数据 = 自然训练集 + 构造训练集的完整调用；更新步数 = S1 的步数，批大小 16（与写值模块相同），
所以见到的样本条数与 S1 相同，监督的 token 只多不少。
学习率：先用 probe-steps 步的短程训练，在 VAL（自然 VAL + 构造验证集）上按整题语义正确数从候选里选，
再用选中的学习率训练全部步数。
评测：DEV 上含靶子操作字段的那部分题，以及构造测试集；整题生成与 v2.1 评分，格式与 B0 的 FINAL_DEV 相同。
"""
import argparse
import json
import time


def train(model, params, items, seed, lr, steps, out, deadline):
    """批序同写值模块（批 16），只跑前 steps 步；学习率日程与基座同一形状。答案交叉熵，梯度只到 LoRA。"""
    import torch
    from . import b0, writer
    batches = writer.schedule(items, seed, 3)[:steps]
    assert len(batches) == steps, (len(batches), steps)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    started, last = time.monotonic(), None
    out.mkdir(parents=True, exist_ok=True)
    model.train()
    with open(out / "UPDATES.jsonl", "w", encoding="utf-8") as log:
        for i, batch in enumerate(batches, 1):
            rate = writer.lr_at(i, len(batches), lr)
            for group in optimizer.param_groups:
                group["lr"] = rate
            last = dict(b0.step(model, optimizer, batch, deadline), step=i, lr=rate,
                        seconds=round(time.monotonic() - started, 1))
            log.write(json.dumps(last) + "\n")
            log.flush()
    model.eval()
    return dict(steps=len(batches), lr=lr, seconds=last["seconds"], ce_last=last["ce"],
                parameters=int(sum(p.numel() for p in params)))


def has_target(item, ops, PF):
    """这道题的金标里有没有靶子操作的字段。"""
    return any(PF.op_of(item, f) in ops for f in PF.scalar_fields(item))


def run(args, out, started):
    import torch
    from ..operation_pyramid import scoring_v2 as S2, worker as W
    from . import b0, common, profile as PF
    ops = common.targets()["ops"]
    budget = json.loads((common.root() / f"S1{args.tag}" / "BUDGET.json").read_text(encoding="utf-8"))
    model, tok = common.load_b0(args.seed)
    base = b0.expand_state(b0.lora_state(model), 24)
    b0.set_lora(model, base)
    params = b0.freeze_everything_else(model)
    train_natural, val_natural = common.natural_split(tok)
    train_items = common.cut(train_natural, args.limit) + common.cut(common.constructed("train", tok), args.limit)
    val_items = common.cut(val_natural, args.limit) + common.cut(common.constructed("val", tok), args.limit)
    steps = args.steps or budget["steps"]
    print("DATA", json.dumps(dict(train_items=len(train_items), val_items=len(val_items), steps=steps,
                                  s1_steps=budget["steps"])), flush=True)

    results = []
    for lr in args.lrs:                            # 短程探一下，按 VAL 整题正确数选学习率
        b0.load_lora(model, base)
        info = train(model, params, train_items, args.seed, lr, min(args.probe_steps, steps),
                     out / f"probe{lr:g}", started + common.DEADLINE)
        val = b0.evaluate(S2, model, tok, val_items, out / f"probe{lr:g}" / "VAL.jsonl",
                          started + common.DEADLINE, W.MAX_TOKENS)
        results.append(dict(lr=lr, probe=info, val_semantic=val["semantic"], val_n=val["n"]))
        print("PROBE", json.dumps(results[-1]), flush=True)
    best = max(results, key=lambda r: (r["val_semantic"], -r["lr"]))["lr"]
    b0.load_lora(model, base)
    info = train(model, params, train_items, args.seed, best, steps, out, started + common.DEADLINE)
    torch.save(dict(lora=b0.lora_state(model), lr=best, group="P1", seed=args.seed, rank=24), out / "checkpoint_final.pt")
    (out / "SELECT.json").write_text(json.dumps(dict(ops=ops, probes=results, chosen=best, full=info),
                                                ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "BUDGET.json").write_text(json.dumps(dict(steps=info["steps"], size=16, rank=24,
                                                     parameters=info["parameters"]), ensure_ascii=False), encoding="utf-8")

    dev = common.cut([it for it in common.natural_dev(tok) if has_target(it, ops, PF)], args.limit)
    evaluation = {}
    for name, items in (("DEV", dev), ("TEST", common.cut(common.constructed("test", tok), args.limit))):
        evaluation[name] = b0.evaluate(S2, model, tok, items, out / f"P1_{name}.jsonl",
                                       started + common.DEADLINE, W.MAX_TOKENS)
        print(name, json.dumps(evaluation[name]), flush=True)
    (out / "EVALUATION.json").write_text(json.dumps(evaluation, ensure_ascii=False), encoding="utf-8")


def main():
    from . import common
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=common.SEED)
    ap.add_argument("--lrs", default="3e-5,1e-4")
    ap.add_argument("--probe-steps", type=int, default=300)
    ap.add_argument("--steps", type=int, default=0, help="冒烟：覆盖 S1 的步数")
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    out = common.root() / f"P1{args.tag}"
    common.guarded(out, lambda started: run(args, out, started), group="P1")


if __name__ == "__main__":
    main()
