"""底座操作体检（服务器端，只读，纯推理；一张卡，显存空闲 ≥ 20 GB 即可）。

用现成的 checkpoint 在合成的操作体检集（minimal_battery.py 生成的 BATTERY.jsonl）上只做生成与评分：
不训练、不改任何 checkpoint。要回答的是：现有底座在各类受控操作上到底错在哪——用来选"最小专家"的靶子。

配置（--configs，逗号分隔）：
  base_chat  纯基模（LoRA 增量为 0），对话模板提示词，model.generate 贪心
  base_text  纯基模，栈内原始提示词，runtime.generate
  b0         D5 的基座 B0：干净的 q/v LoRA（runs/OP17_MINIMAL/S{seed}_B0），栈内提示词，只有答案损失训出来的；
             解码走 D5 自己的 b0.greedy（与 D5 的端到端评测同一条路径）
不用旧的阶段 A / 阶段 B checkpoint：它们是带着旁路训练的，不代表新设计里的基座（用户 2026-12-13）。
每题记录：操作、变体、目标字段是否正确、对照字段是否正确、整题语义分（v2.1）、是否多填 note、输出文本。
汇总：按操作 × 配置。产物 runs/OP17_MINIMAL/<配置>_BATTERY.jsonl 与 SUMMARY.json。

用法（服务器，项目父目录）：
  CUDA_VISIBLE_DEVICES=<卡> PYTHONPATH=<deps> /opt/anaconda3/bin/python3 -u \
      TokMem_OP8_composable_20261110/minimal_probe.py --configs base_chat,base_text
不占 GPU 的自检（服务器或本地都行）：python minimal_probe.py --selftest --battery <BATTERY.jsonl>
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

SERVER_PKG = "TokMem_OP8_composable_20261110"
LOCAL_REPO = Path(__file__).resolve().parents[2] / "repo"      # 本地布局：<仓库>/output/temp_scripts/本文件


def pkg_parent():
    """以脚本方式运行时，包的父目录不在 sys.path 上（sys.path[0] 是脚本自己的目录）。"""
    parent = str(Path(__file__).resolve().parent.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)


def scoring():
    """评分器：服务器上从部署包导入，本地从 repo/ 导入。"""
    pkg_parent()
    try:
        from TokMem_OP8_composable_20261110.operation_pyramid import scoring_v2 as S2
    except ImportError:
        sys.path.insert(0, str(LOCAL_REPO))
        from operation_pyramid import scoring_v2 as S2
    return S2


def stack():
    pkg_parent()
    from TokMem_OP8_composable_20261110.op_direct.common import E, ROOT
    from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS, runtime, worker as W
    return E, ROOT, ITEMS, runtime, W


def judge(row, text, S2):
    """一条输出错在哪。target 在没有操作字段的题（抄写对照）上记 None。"""
    res = S2.evaluate(text, row["arguments"], row["tool"]["parameters"])
    gen = S2.parse_output(text)
    gen = gen if isinstance(gen, dict) else {}
    hit = lambda f: f in gen and S2.value_eq(gen[f], row["arguments"][f])
    targets, controls = row["_targets"], row["_controls"]
    return dict(valid=bool(res["valid"]), semantic=bool(res["semantic"]),
                target=all(hit(f) for f in targets) if targets else None,
                controls=sum(hit(f) for f in controls), n_controls=len(controls),
                extra=sorted(f for f in gen if f not in row["arguments"]), note_filled="note" in gen,
                target_gen={f: gen.get(f) for f in targets})


def solved(r):
    """这一题的"被考察的字段"做对了没有：有操作字段看操作字段，抄写对照看全部对照字段。"""
    return r["controls"] == r["n_controls"] if r["target"] is None else r["target"]


def summarize(records):
    """按操作汇总：被考察字段的正确数、整题正确数、多填 note 的数，以及按工具变体的 [正确数, 题数]。"""
    by = collections.defaultdict(list)
    for r in records:
        by[r["_op"]].append(r)
    out = collections.OrderedDict()
    for op, rs in by.items():
        variants = sorted({r["_variant"] for r in rs})
        out[op] = dict(
            n=len(rs), solved=sum(solved(r) for r in rs), semantic=sum(r["semantic"] for r in rs),
            valid=sum(r["valid"] for r in rs), note_filled=sum(r["note_filled"] for r in rs),
            by_variant={v: [sum(solved(r) for r in rs if r["_variant"] == v), sum(1 for r in rs if r["_variant"] == v)]
                        for v in variants})
    return out


def generate(cfg, model, tok, it, W, runtime):
    if cfg == "b0":                 # 与 D5 的评测走同一条解码路径（b0.greedy；不分派时的 delegate.decode 与它逐 token 相同）
        import importlib
        b0 = importlib.import_module(f"{SERVER_PKG}.operation_expert.b0")
        return b0.greedy(model, tok, it, W.MAX_TOKENS)["text"]
    if cfg == "base_chat":
        enc = tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        out = model.generate(**enc, max_new_tokens=W.MAX_TOKENS, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return runtime.generate(model, tok, it, W.MAX_TOKENS, stops=[tok.eos_token_id])["text"]


def load(cfg, seed, W, ROOT):
    """纯基模：刚加载的模型里 LoRA 的 b 为 0、copy_mix 为 0，输出即纯基模。"""
    import os
    import torch
    W.MODEL = os.environ.get("D5_MODEL", W.MODEL)   # 共享盘慢时可把权重拷到本地盘，用 D5_MODEL 指过去
    model, tok, _ = W.load_model("plain")
    if cfg == "b0":
        ck = torch.load(ROOT / "runs" / "OP17_MINIMAL" / f"S{seed}_B0" / "checkpoint_final.pt",
                        map_location="cpu", weights_only=True)
        W.load_lora(model, ck["lora"])
    elif cfg not in ("base_chat", "base_text"):
        raise SystemExit(f"未知配置 {cfg}")
    model.eval()
    return model, tok


def selftest(battery):
    """不占 GPU：用"金标文本"和"故意写错一个被考察字段"两种输出各评一遍，核对统计口径。"""
    S2 = scoring()
    rows = [json.loads(line) for line in open(battery, encoding="utf-8")]
    for name, want in (("gold", True), ("broken", False)):
        records = []
        for row in rows:
            args = dict(row["arguments"])
            if not want:
                f = row["_targets"][0] if row["_targets"] else row["_controls"][0]
                args[f] = args[f] + "!" if isinstance(args[f], str) else "WRONG"
            records.append(dict(judge(row, json.dumps(args, ensure_ascii=False), S2), _op=row["_op"], _variant=row["_variant"]))
        s = summarize(records)
        solved_n, sem_n = sum(v["solved"] for v in s.values()), sum(v["semantic"] for v in s.values())
        print(f"{name:7s} 被考察字段正确 {solved_n}/{len(rows)}  整题正确 {sem_n}/{len(rows)}")
        assert (solved_n == len(rows)) is want and (sem_n == len(rows)) is want, name
    print("SELFTEST_OK", len(rows), "题")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="base_chat,base_text")
    ap.add_argument("--seed", type=int, default=20270211)
    ap.add_argument("--battery", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest(args.battery or "data/OP17_MINIMAL/BATTERY.jsonl")
    E, ROOT, ITEMS, runtime, W = stack()
    S2 = scoring()
    battery = args.battery or str(ROOT / "runs" / "OP17_MINIMAL" / "BATTERY.jsonl")
    out = Path(args.out or ROOT / "runs" / "OP17_MINIMAL")
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(battery, encoding="utf-8")]
    if args.limit:
        rows = rows[:args.limit]
    summary_path = out / "SUMMARY.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    import torch
    for cfg in [c.strip() for c in args.configs.split(",") if c.strip()]:
        model, tok = load(cfg, args.seed, W, ROOT)
        items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows]
        records, started = [], time.monotonic()
        with open(out / f"{cfg}_BATTERY.jsonl", "w", encoding="utf-8") as fo:
            for row, it in zip(rows, items):
                text = generate(cfg, model, tok, it, W, runtime)
                rec = dict(judge(row, text, S2), _op=row["_op"], _variant=row["_variant"], query_id=row["query_id"],
                           target_gold={f: row["arguments"][f] for f in row["_targets"]}, text=text)
                records.append(rec)
                fo.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                fo.flush()
        ops = summarize(records)
        summary[cfg] = dict(seed=args.seed, n=len(records), seconds=round(time.monotonic() - started, 1),
                            solved=sum(v["solved"] for v in ops.values()), semantic=sum(v["semantic"] for v in ops.values()),
                            note_filled=sum(v["note_filled"] for v in ops.values()), ops=ops)
        E.write(summary_path, summary)
        c = summary[cfg]
        print(f"== {cfg}：被考察字段正确 {c['solved']}/{c['n']}  整题正确 {c['semantic']}/{c['n']}  "
              f"多填 note {c['note_filled']}  用时 {c['seconds']} 秒", flush=True)
        for op, v in ops.items():
            print(f"   {op:15s} 被考察字段 {v['solved']:3d}/{v['n']:<3d} 整题 {v['semantic']:3d}/{v['n']:<3d} 多填 {v['note_filled']:2d}  {v['by_variant']}",
                  flush=True)
        del model
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
