"""D5 第 3 步：训练写值模块（专家 E1 / E2、同预算共享模块 S1），并在留出的写值样本上单独验收。

用法（项目父目录；一张卡，显存空闲 ≥ 30 GB）：
  python -u -m TokMem_OP8_composable_20261110.operation_expert.worker_expert E1|E2|S1 [--seed 20270211]
         [--lrs 3e-5,1e-4] [--epochs 4] [--tag _SMOKE] [--limit N]
产物 runs/OP17_MINIMAL/<组名><tag>/：HANDLE / EXIT、lr<学习率>/UPDATES.jsonl、SELECT.json、BUDGET.json、
checkpoint_final.pt、<组名>_WRITER_DEV.jsonl、<组名>_WRITER_TEST.jsonl、EVALUATION.json。

训练数据 = 自然训练集（冻结栈 build_cache 的 train 部分，家族隔离）+ 构造训练集（zztrain_ 工具）里的写值样本：
  E1 / E2  只取自己那个靶子操作的字段；
  S1       从全部类别的写值样本里抽 N1 + N2 条（Nk 是 Ek 的条数）。三组的轮数与批大小相同，所以 S1 的更新步数
           = E1 与 E2 之和；S1 的可训练参数（秩 16）= 两个专家（各秩 8）之和。
  S1B      （补充对照）训练样本 = E1 与 E2 的样本合在一起，一份秩 16 的共享 LoRA，同样的轮数与批大小——
           与两个专家的数据、参数、步数都相同，只差"按操作分开"这一件事。
学习率：候选逐个从 B0 出发训练，按"靶子操作的留出写值样本"（自然 VAL + 构造验证集）上的正确率选，三组同一套准则。
单独验收：在单独的上下文里只写这一格，两份留出的写值样本——自然开发集上靶子操作的全部字段（规则标注）与
构造测试集上靶子操作的全部字段（标签按构造即知）。本组的写值模块各写一遍；B0 自己作为写值模块（= D0 的写值）
各量一次（B0_WRITER_DEV.jsonl / B0_WRITER_TEST.jsonl，谁的作业先到谁写）。
"""
import argparse
import collections
import json
import os
import random


def write_jsonl(path, rows):
    """先写带进程号的临时文件再改名：并行作业同时写同一个文件时，读到的总是完整的一份。"""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fo:
        for row in rows:
            fo.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def by_op(records):
    table = collections.OrderedDict()
    for r in records:
        t = table.setdefault(r["op"], [0, 0])
        t[0] += int(bool(r["correct"]))
        t[1] += 1
    return {op: dict(correct=c, n=n) for op, (c, n) in table.items()}


def run(args, out, started):
    from ..operation_pyramid import scoring_v2 as S2
    from . import b0, common, writer
    ops = common.targets()["ops"]
    model, tok = common.load_b0(args.seed)
    base = b0.lora_state(model)
    if args.group in ("S1", "S1B"):                # 秩 16：从 B0 出发，新增的秩零贡献
        base = b0.expand_state(base, 16)
        b0.set_lora(model, base)
        b0.freeze_everything_else(model)
    train_natural, val_natural = common.natural_split(tok)
    train_items = common.cut(train_natural, args.limit) + common.cut(common.constructed("train", tok), args.limit)
    val_items = common.cut(val_natural, args.limit) + common.cut(common.constructed("val", tok), args.limit)
    per_op = {op: writer.pairs_of(train_items, {op}, tok)[0] for op in ops}
    if args.group == "S1":                         # 全部类别里抽 N1 + N2 条
        pool, _ = writer.pairs_of(train_items, None, tok)
        n = sum(len(v) for v in per_op.values())
        mine = random.Random(args.seed).sample(pool, min(n, len(pool)))
    elif args.group == "S1B":                      # 两个专家的训练样本合在一起，一份秩 16 的共享 LoRA
        mine = [p for op in ops for p in per_op[op]]
    else:
        mine = per_op[ops[int(args.group[1]) - 1]]
    val_pairs = [p for op in ops for p in writer.pairs_of(val_items, {op}, tok)[0]]
    assert mine and val_pairs, (len(mine), len(val_pairs))
    print("DATA", json.dumps(dict(group=args.group, pairs={op: len(v) for op, v in per_op.items()}, mine=len(mine),
                                  val_pairs=len(val_pairs))), flush=True)

    results = []
    for lr in args.lrs:
        b0.load_lora(model, base)
        info = writer.train(model, mine, args.seed, lr, args.epochs, out=out / f"lr{lr:g}",
                            deadline=started + common.DEADLINE)
        total, _ = writer.accuracy(model, tok, S2, val_pairs, deadline=started + common.DEADLINE)
        results.append(dict(lr=lr, train=info, val=total, state=b0.lora_state(model)))
        print("LR", json.dumps(dict(lr=lr, steps=info["steps"], seconds=info["seconds"], val=total)), flush=True)
    best = max(results, key=lambda r: (r["val"]["correct"], -r["lr"]))      # 并列时取较小的学习率
    import torch
    torch.save(dict(lora=best["state"], lr=best["lr"], group=args.group, seed=args.seed, rank=best["train"]["rank"]),
               out / "checkpoint_final.pt")
    (out / "SELECT.json").write_text(json.dumps(dict(
        group=args.group, ops=ops, pairs={op: len(v) for op, v in per_op.items()}, mine=len(mine),
        val_pairs=len(val_pairs), epochs=args.epochs,
        candidates=[dict(lr=r["lr"], steps=r["train"]["steps"], seconds=r["train"]["seconds"], val=r["val"])
                    for r in results], chosen=best["lr"]), ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "BUDGET.json").write_text(json.dumps(dict(
        steps=best["train"]["steps"], pairs=len(mine), size=writer.SIZE, epochs=args.epochs,
        rank=best["train"]["rank"], parameters=best["train"]["parameters"]), ensure_ascii=False), encoding="utf-8")

    # 单独验收：在单独的上下文里只写这一格。两份留出的写值样本：自然开发集上靶子操作的全部字段（规则标注），
    # 构造测试集上靶子操作的全部字段（标签按构造即知）。B0 自己作为写值模块（= D0 的写值）各量一次。
    evaluation = dict(group=args.group)
    deadline = started + common.DEADLINE
    for name, items in (("DEV", common.cut(common.natural_dev(tok), args.limit)),
                        ("TEST", common.cut(common.constructed("test", tok), args.limit))):
        pairs, _ = writer.pairs_of(items, set(ops), tok)
        evaluation[f"{name.lower()}_pairs"] = len(pairs)
        b0.load_lora(model, best["state"])
        total, records = writer.accuracy(model, tok, S2, pairs, deadline=deadline)
        write_jsonl(out / f"{args.group}_WRITER_{name}.jsonl", records)
        evaluation[f"writer_{name.lower()}"] = dict(total=total, by_op=by_op(records))
        shared = common.root() / f"B0_WRITER_{name}.jsonl"
        own = None
        if not shared.exists():
            b0.load_lora(model, base)                  # 秩 16 的扩展基座与 B0 等价
            _, own = writer.accuracy(model, tok, S2, pairs, deadline=deadline)
            write_jsonl(shared, own)
        records = own if own is not None else [json.loads(line) for line in open(shared, encoding="utf-8")]
        total = collections.Counter(n=len(records), correct=sum(int(bool(r["correct"])) for r in records))
        evaluation[f"b0_writer_{name.lower()}"] = dict(total=total, by_op=by_op(records))
        (out / "EVALUATION.json").write_text(json.dumps(evaluation, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, json.dumps({k: v for k, v in evaluation.items() if k.endswith(name.lower())}, ensure_ascii=False),
              flush=True)


def main():
    from . import common
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=["E1", "E2", "S1", "S1B"])
    ap.add_argument("--seed", type=int, default=common.SEED)
    ap.add_argument("--lrs", default="3e-5,1e-4")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    args.lrs = [float(x) for x in args.lrs.split(",") if x.strip()]
    common.guarded(common.root() / f"{args.group}{args.tag}", lambda started: run(args, common.root() / f"{args.group}{args.tag}", started),
                   group=args.group)


if __name__ == "__main__":
    main()
