"""D5 第 4 步（下）：端到端评测。给定一组，在 DEV（未见工具）与构造测试集上整题生成并按 v2.1 评分。

用法（项目父目录；一张卡，显存空闲 ≥ 30 GB）：
  python -u -m TokMem_OP8_composable_20261110.operation_expert.worker_eval <组> [--seed 20270211] [--tag _SMOKE]
         [--router-tag _SMOKE] [--full] [--limit N]
组（见设计稿 §三）：
  P0     基座 B0 一次写完（正式结果就是 worker_b0 的 FINAL_DEV；这里只为冒烟或补跑）
  P1     同预算纯 LoRA（秩 24），一次写完
  D0     分派写值，写值的 LoRA = B0 自己，金标类别路由
  S1     分派写值，秩 16 的共享写值 LoRA（全部类别的样本里抽同样多条），金标类别路由
  S1B    分派写值，秩 16 的共享写值 LoRA（两个专家的样本合在一起训练），金标类别路由——补充对照
  EGOLD  分派写值，E1 / E2，金标类别路由（诊断）
  EPRED  分派写值，E1 / E2，路由器预测
  OFF    路由同 EGOLD，但写值一律用 B0 的 LoRA（与 D0 是同一回事，检验切换机构本身不带来差别）
  SWAP   路由同 EGOLD，但该给 E1 的交给 E2、反之亦然
"金标类别路由"是诊断：用标准答案的操作类别决定交给谁，只给 D0 / S1 / S1B / EGOLD / OFF / SWAP 用；
EPRED 只看请求、工具说明和已经生成的内容。
评测题目：DEV 里金标含靶子操作字段的那部分（--full 则是全部 DEV）+ 构造测试集。
  金标路由的组（D0 / S1 / S1B / EGOLD / OFF / SWAP）只评构造测试集里靶子操作那部分题——其余题上它们不会分派任何字段，
  输出与 P0 逐 token 相同；P0 / P1 / EPRED 评全部构造测试题（EPRED 在非靶子的题上可能误派）。
每组"靶子字段最后由谁执笔"由 writer_names 与 gold_route 两处共同决定（换错只在 gold_route 里对调一次）；
本地测试 T17 逐组核对，读数脚本另有一道交叉核对（端到端不应超过执笔模块单独验收的上限）。
产物 runs/OP17_MINIMAL/EVAL/<组><tag>/：HANDLE / EXIT、OUTPUT.jsonl（逐题：文本、评分、每次冒号事件的判断）、OUTPUT.json。
"""
import argparse
import collections
import json
import time

from . import writer

GROUPS = ("P0", "P1", "D0", "S1", "S1B", "EGOLD", "EPRED", "OFF", "SWAP")

ROUTE_KEYS = {"D0": "base", "OFF": "normal", "EGOLD": "normal", "SWAP": "swap",     # 金标路由的组用哪条规则
              "S1": "w", "S1B": "w"}


def writer_names(group):
    """各键对应的写值模块：E1 / E2 / 共享写值（S1 / S1B）/ None（基座自己的 LoRA）。
    换错（SWAP）只在 gold_route 的 "swap" 规则里对调一次——路由表把该给 E1 的字段指到键 2（E2）；
    这里的对照不能再对调，否则两次对调相互抵消。（服务器上第一次跑 SWAP 就是这样错的，结果与 EGOLD 逐字相同。）"""
    if group == "D0":
        return {"base": None}
    if group == "OFF":
        return {1: None, 2: None}
    if group in ("S1", "S1B"):
        return {"w": group}
    return {1: "E1", 2: "E2"}                      # EGOLD / SWAP / EPRED


def gold_route(item, ops, PF, key):
    """按标准答案的操作类别造 decide（诊断用）。key = normal（交给对应的专家）/ swap（交给另一个专家）/
    base / w（一律交给这个 key 的写值模块）。只看金标里写了的标量字段——金标里省略的字段不会出现冒号事件。"""
    values = json.loads(item["answer"])
    table = {}
    for slot, field in enumerate(item["schema_fields"]):
        if field not in values or not writer.scalar(values[field]):
            continue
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
    names = writer_names(group)
    if "w" in names:                                # 秩 16：基座换成等价的秩 16 版本，才能与共享写值 LoRA 互换
        base = b0.expand_state(base, 16)
        b0.set_lora(model, base)
    states = {k: (None if name is None else common.state_of(name, tag)["lora"]) for k, name in names.items()}
    if group in ROUTE_KEYS:
        return states, base, lambda item, key=ROUTE_KEYS[group]: gold_route(item, ops, PF, key)
    import torch
    saved = torch.load(common.root() / f"ROUTER{router_tag}" / "router.pt", map_location="cpu", weights_only=True)
    assert saved["ops"] == ops, (saved["ops"], ops)
    net = router.Router(saved["hidden"], saved["n"])
    net.load_state_dict(saved["state"])
    net.to(model.get_input_embeddings().weight.device)
    fixed = router.decide_with(net, saved["tau"])
    return states, base, lambda item: fixed


def run(args, out, started):
    from ..operation_pyramid import scoring_v2 as S2, worker as W
    from ..operation_local import layout
    from . import b0, common, delegate, profile as PF, router
    ops = common.targets()["ops"]
    model, tok = common.load_b0(args.seed)
    states, base, decide_of = build(args.group, model, tok, common, b0, ops, PF, router, args.tag, args.router_tag)
    dev = [it for it in common.natural_dev(tok) if args.full
           or any(PF.op_of(it, f) in ops for f in PF.scalar_fields(it))]
    dev = common.cut(dev, args.limit)                  # 冒烟：筛完之后每个划分各取前 N 题
    tests = common.cut(common.constructed("test", tok), args.limit)
    if args.group in ("D0", "S1", "S1B", "EGOLD", "OFF", "SWAP"):
        # 金标路由的组在非靶子操作的题上不会分派任何字段，输出与 P0 逐 token 相同（CPU 测试 T7），不必重跑
        tests = [it for it in tests if it.get("_op") in ops]
    items = [("DEV", it) for it in dev] + [("TEST", it) for it in tests]
    print("DATA", json.dumps(dict(group=args.group, dev=len(dev), test=len(items) - len(dev))), flush=True)
    tbytes = layout.token_bytes(tok)
    splice_checked = delegate.oracle_check(model, tok, [it for _, it in items[:60]], tbytes)     # 拼接自检：不过就抛错，不产出读数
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
    summary = dict(group=args.group, seconds=round(time.monotonic() - clock, 1), splice_checked_fields=splice_checked,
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
