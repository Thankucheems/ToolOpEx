"""D5 第 4 步（下）：端到端评测。给定一组，在 DEV（未见工具）与构造测试集上整题生成并按 v2.1 评分。

用法（项目父目录；一张卡，显存空闲 ≥ 30 GB）：
  python -u -m TokMem_OP8_composable_20261110.operation_expert.worker_eval <组> [--seed 20270211] [--tag _SMOKE]
         [--router-tag _SMOKE] [--full] [--limit N]
组（见设计稿 §三）：
  P0     基座 B0 一次写完（正式结果就是 worker_b0 的 FINAL_DEV；这里只为冒烟或补跑）
  P1     同预算纯 LoRA（秩 24），一次写完
  D0     分派写值，写值的 LoRA = B0 自己，金标类别路由
  S1     分派写值，秩 16 的共享写值 LoRA，金标类别路由
  EGOLD  分派写值，E1 / E2，金标类别路由（诊断）
  EPRED  分派写值，E1 / E2，路由器预测
  OFF    路由同 EGOLD，但写值一律用 B0 的 LoRA（与 D0 是同一回事，检验切换机构本身不带来差别）
  SWAP   路由同 EGOLD，但该给 E1 的交给 E2、反之亦然
"金标类别路由"是诊断：用标准答案的操作类别决定交给谁，只给 D0 / S1 / EGOLD / OFF / SWAP 用；
EPRED 只看请求、工具说明和已经生成的内容。
评测题目：DEV 里金标含靶子操作字段的那部分（--full 则是全部 DEV）+ 构造测试集。
产物 runs/OP17_MINIMAL/EVAL/<组><tag>/：HANDLE / EXIT、OUTPUT.jsonl（逐题：文本、评分、每次冒号事件的判断）、OUTPUT.json。
"""
import argparse
import collections
import json
import time

GROUPS = ("P0", "P1", "D0", "S1", "EGOLD", "EPRED", "OFF", "SWAP")


def gold_route(item, ops, PF, key):
    """按标准答案的操作类别造 decide（诊断用）。key = normal（交给对应的专家）/ swap（交给另一个专家）/
    base / w（一律交给这个 key 的写值模块）。"""
    table = {}
    for slot, field in enumerate(item["schema_fields"]):
        op = PF.op_of(item, field)
        if op in ops:
            table[slot] = ops.index(op) + 1 if key == "normal" else 2 - ops.index(op) if key == "swap" else key
    return lambda slot, hidden, table=table: table.get(slot)


def build(group, model, tok, common, b0, ops, PF, router, tag, router_tag):
    """返回 (states, base, decide_of)。states 是 Writers 用的 {key: LoRA 状态}；decide_of(item) 给出这道题的 decide。
    P0 / P1 不分派，返回 (None, None, None)。"""
    base = b0.lora_state(model)
    if group in ("P0", "P1"):
        if group == "P1":
            b0.set_lora(model, common.state_of("P1", tag)["lora"])
        return None, None, None
    if group == "S1":                               # 秩 16：基座换成等价的秩 16 版本，才能与 S1 互换
        base = b0.expand_state(base, 16)
        b0.set_lora(model, base)
        return {"w": common.state_of("S1", tag)["lora"]}, base, lambda item: gold_route(item, ops, PF, "w")
    experts = {k: common.state_of(f"E{k}", tag)["lora"] for k in (1, 2)}
    simple = {"D0": ({"base": None}, "base"), "EGOLD": (experts, "normal"),
              "OFF": ({1: None, 2: None}, "normal"), "SWAP": ({1: experts[2], 2: experts[1]}, "swap")}
    if group in simple:
        states, key = simple[group]
        return states, base, lambda item, key=key: gold_route(item, ops, PF, key)
    import torch
    saved = torch.load(common.root() / f"ROUTER{router_tag}" / "router.pt", map_location="cpu", weights_only=True)
    assert saved["ops"] == ops, (saved["ops"], ops)
    net = router.Router(saved["hidden"], saved["n"])
    net.load_state_dict(saved["state"])
    net.to(model.get_input_embeddings().weight.device)
    fixed = router.decide_with(net, saved["tau"])
    return experts, base, lambda item: fixed


def run(args, out, started):
    from ..operation_pyramid import scoring_v2 as S2, worker as W
    from ..operation_local import layout
    from . import b0, common, delegate, profile as PF, router
    ops = common.targets()["ops"]
    model, tok = common.load_b0(args.seed)
    states, base, decide_of = build(args.group, model, tok, common, b0, ops, PF, router, args.tag, args.router_tag)
    dev = common.cut(common.natural_dev(tok), args.limit)
    if not args.full:
        dev = [it for it in dev if any(PF.op_of(it, f) in ops for f in PF.scalar_fields(it))]
    items = [("DEV", it) for it in dev] + [("TEST", it) for it in common.constructed("test", tok)]
    if args.limit:
        items = items[:args.limit]
    print("DATA", json.dumps(dict(group=args.group, dev=len(dev), test=len(items) - len(dev))), flush=True)
    tbytes = layout.token_bytes(tok)
    totals = collections.defaultdict(collections.Counter)
    clock = time.monotonic()
    with open(out / "OUTPUT.jsonl", "w", encoding="utf-8") as fo:
        for split, it in items:
            if time.monotonic() > started + common.DEADLINE:
                raise TimeoutError("evaluation_deadline")
            if states is None:
                outp = b0.greedy(model, tok, it, W.MAX_TOKENS)          # 一次写完
                events = []
            else:
                writers = delegate.Writers(model, tok, states, delegate.prompts_of(it, tok), base=base)
                outp = delegate.decode(model, tok, it, W.MAX_TOKENS, decide=decide_of(it), write=writers, tbytes=tbytes)
                events = outp["events"]
            res = S2.evaluate(outp["text"], json.loads(it["answer"]), it["schema_params"])
            delegated = [e for e in events if e["key"]]
            totals[split].update(n=1, valid=bool(res["valid"]), semantic=bool(res["semantic"]),
                                 colon_events=len(events), delegated=len(delegated),
                                 delegated_tokens=sum(e.get("tokens", 0) for e in delegated),
                                 terminated=bool(outp["terminated"]))
            fo.write(json.dumps(dict(split=split, query_id=it["query_id"], family_id=it["family_id"],
                                     _op=it.get("_op"), _variant=it.get("_variant"), text=outp["text"],
                                     terminated=outp["terminated"], tokens=outp["output_tokens"], result=res,
                                     events=events, answer=it["answer"]), ensure_ascii=False) + "\n")
            fo.flush()
    summary = dict(group=args.group, seconds=round(time.monotonic() - clock, 1),
                   splits={k: dict(v) for k, v in totals.items()})
    (out / "OUTPUT.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("EVAL", json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    from . import common
    ap = argparse.ArgumentParser()
    ap.add_argument("group", choices=GROUPS)
    ap.add_argument("--seed", type=int, default=common.SEED)
    ap.add_argument("--tag", default="")
    ap.add_argument("--router-tag", default="", help="路由器目录名后缀（冒烟时与训练路由器的 tag 一致）")
    ap.add_argument("--full", action="store_true", help="评测全部 DEV（缺省只评含靶子操作字段的题）")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = common.root() / "EVAL" / f"{args.group}{args.tag}"
    common.guarded(out, lambda started: run(args, out, started), group=args.group)


if __name__ == "__main__":
    main()
