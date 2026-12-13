"""D5 第 4 步（上）：训练路由器。

用法（项目父目录；一张卡，显存空闲 ≥ 30 GB）：
  python -u -m TokMem_OP8_composable_20261110.operation_expert.worker_router [--seed 20270211] [--tag _SMOKE] [--limit N]
产物 runs/OP17_MINIMAL/ROUTER<tag>/：HANDLE / EXIT、router.pt、ROUTER.json。

特征：B0 在金标答案里每个顶层 schema 字段的"冒号 token 位置"上的最后一层隐状态（teacher forcing；推理时
delegate.decode 把冒号 token 喂进去后交给路由器的就是这个位置，CPU 测试 T9 逐条比对过）。
标签：自然数据按规则标注器给出的操作类别——两个靶子操作记 1 / 2，其余记 0（不交）；构造数据按 _op / _targets。
训练：线性头（特征标准化），类别权重取频率平方根分之一；训练数据 = 自然训练集的 train 部分 + 构造训练集。
  金标里没有靶子字段的题只抽一部分（至多 3 倍于含靶子字段的题数），省前向时间。
验证（不进训练）：自然 VAL + 构造验证集。阈值 tau 在验证字段上选：使两个靶子操作的宏平均 F1 最大，
  并列时取较大的 tau（少误派）。候选 0（纯 argmax）/ 0.3 / 0.5 / 0.7 / 0.9。
"""
import argparse
import collections
import json
import random


def label_of(item, field, ops, PF):
    op = PF.op_of(item, field)
    return ops.index(op) + 1 if op in ops else 0


def prf(y, p, k):
    tp = sum(1 for a, b in zip(y, p) if a == k and b == k)
    fp = sum(1 for a, b in zip(y, p) if a != k and b == k)
    fn = sum(1 for a, b in zip(y, p) if a == k and b != k)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(precision, 4), recall=round(recall, 4), f1=round(f1, 4))


def run(args, out, started):
    import torch
    from . import common, profile as PF, router
    ops = common.targets()["ops"]
    model, tok = common.load_b0(args.seed)
    train_natural, val_natural = common.natural_split(tok)
    train_all = common.cut(train_natural, args.limit) + common.cut(common.constructed("train", tok), args.limit)
    val_items = common.cut(val_natural, args.limit) + common.cut(common.constructed("val", tok), args.limit)
    with_target = [it for it in train_all if any(PF.op_of(it, f) in ops for f in PF.scalar_fields(it))]
    without = [it for it in train_all if id(it) not in {id(x) for x in with_target}]
    keep = random.Random(args.seed).sample(without, min(len(without), 3 * len(with_target)))
    items = with_target + keep
    print("DATA", json.dumps(dict(with_target=len(with_target), sampled_other=len(keep), val_items=len(val_items))),
          flush=True)

    def collect(rows):
        states = router.colon_states(model, rows, tok)
        return states, [label_of(rows[ii], rows[ii]["schema_fields"][s], ops, PF) for _, s, ii in states]

    train_states, y = collect(items)
    counts = collections.Counter(y)
    net, log = router.fit([(h[0], c) for h, c in zip(train_states, y)], len(ops) + 1, seed=args.seed)
    val_states, yv = collect(val_items)
    probs = router.probabilities(net, val_states)
    argmax = [int(p.argmax()) for p in probs]
    table = {}
    for tau in args.taus:
        pred = [k if k and float(p[k]) >= tau else 0 for p, k in zip(probs, argmax)]
        per_class = {k: prf(yv, pred, k) for k in range(len(ops) + 1)}
        table[tau] = dict(per_class=per_class, macro_f1=round(sum(per_class[k]["f1"] for k in range(1, len(ops) + 1)) / len(ops), 4),
                          delegated=sum(1 for k in pred if k), n=len(pred))
    tau = max(table, key=lambda t: (table[t]["macro_f1"], t))
    torch.save(dict(state=net.state_dict(), tau=tau, ops=ops, hidden=int(net.head.in_features), n=len(ops) + 1),
               out / "router.pt")
    dev_states, yd = collect(common.cut(common.natural_dev(tok), args.limit))        # DEV 上的路由诊断（金标前缀下）
    dev_probs = router.probabilities(net, dev_states)
    dev_pred = [k if k and float(p[k]) >= tau else 0 for p, k in zip(dev_probs, [int(p.argmax()) for p in dev_probs])]
    dev = dict(states=len(yd), label_counts=dict(collections.Counter(yd)),
               at_tau={k: prf(yd, dev_pred, k) for k in range(len(ops) + 1)},
               argmax={k: prf(yd, [int(p.argmax()) for p in dev_probs], k) for k in range(len(ops) + 1)},
               delegated=sum(1 for k in dev_pred if k))
    info = dict(ops=ops, train_items=len(items), train_states=len(y), train_label_counts=dict(counts), loss=log,
                val_items=len(val_items), val_states=len(yv), val_label_counts=dict(collections.Counter(yv)),
                val_argmax={k: prf(yv, argmax, k) for k in range(len(ops) + 1)}, by_tau=table, tau=tau, dev=dev)
    (out / "ROUTER.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("ROUTER", json.dumps(dict(tau=tau, macro_f1=table[tau]["macro_f1"], val_label_counts=info["val_label_counts"],
                                    val_argmax=info["val_argmax"], dev=dev), ensure_ascii=False), flush=True)


def main():
    from . import common
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=common.SEED)
    ap.add_argument("--taus", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = common.root() / f"ROUTER{args.tag}"
    common.guarded(out, lambda started: run(args, out, started), group="ROUTER")


if __name__ == "__main__":
    main()
