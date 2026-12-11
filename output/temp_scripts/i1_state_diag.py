"""I1 状态诊断（服务器端；只读各 run 的最终 checkpoint，不触碰训练与评测产物）。

回答两个问题：
  A. 各字段的 composer 状态是否可区分——否则 perm 干预本身就是弱的：
     同一题内不同字段状态的两两余弦与相对距离；同名字段跨题余弦（证据依赖）；各分量范数。
  B. 生成对状态内容是否敏感（teacher forcing，金标路径）：
     把状态换成 P（同题相邻字段）/ X（同家族另一题的同名字段）/ M（同类别均值）/ G（全局均值），
     比较状态位（预测首个值 token）与其余答案位置上的 argmax 一致率、KL 与金标命中数。

用法（服务器，项目父目录；一次进程只载一个 run）：
  CUDA_VISIBLE_DEVICES=<卡> PYTHONPATH=<deps> /opt/anaconda3/bin/python3 -u \
      TokMem_OP8_composable_20261110/i1_state_diag.py <run 名> [--limit N]
产物：runs/OP15_I1_LOCAL/STATE_DIAG/<run>.json
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
PKG = "TokMem_OP8_composable_20261110"
from TokMem_OP8_composable_20261110.op_direct.common import ROOT
from TokMem_OP8_composable_20261110.operation_local import layout, local
from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS, runtime, worker as W

RUN = ROOT / "runs" / "OP15_I1_LOCAL"
OUT = RUN / "STATE_DIAG"
MODES = ("P", "X", "M", "G")
STRIDE = 3
FOCUS = "euclidean_distance"          # 状态位影响最大的家族，全量纳入敏感度样本
COMPONENTS = ("field_encode", "evidence_read", "expert_out", "composer_state")


def classes_of(item):
    return [(item["labels"].get(f) or {"action": "base_copy"})["action"] for f in item["schema_fields"]]


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def rel(a, b):
    """相对距离：差的范数 / 两向量的平均范数（纯量）。等范数时 rel = sqrt(2·(1 − cos))。"""
    return float((a - b).norm() / (0.5 * (a.norm() + b.norm())))


def summarize(xs):
    if not xs:
        return dict(n=0)
    xs = sorted(xs)
    return dict(n=len(xs), p10=round(xs[int(0.10 * len(xs))], 4), p50=round(xs[len(xs) // 2], 4),
                p90=round(xs[min(len(xs) - 1, int(0.90 * len(xs)))], 4), mean=round(sum(xs) / len(xs), 4))


def schema_pairs(dev):
    """同家族、schema 字段序列相同的相邻题（供 X 模式与跨题余弦）。"""
    by_fam = collections.defaultdict(list)
    for it in dev:
        by_fam[it["family_id"]].append(it)
    pair = {}
    for its in by_fam.values():
        for k, it in enumerate(its):
            other = its[(k + 1) % len(its)]
            if other is not it and other["schema_fields"] == it["schema_fields"]:
                pair[it["query_id"]] = other["query_id"]
    return pair


@torch.inference_mode()
def state_table(model, dev, hard):
    """逐题 composer 状态与证据读取向量（CPU）；分量范数按题累计。"""
    table, reads, norms = {}, {}, {}
    for it in dev:
        spec, request = runtime.embeddings_for(model, it)
        states = model.pyramid.field_states(spec.float())
        read, _ = model.pyramid.evidence(states, request.float())
        cls = [runtime.CLASSES.index("inclusion_negative" if c == "default_omit" else c) for c in classes_of(it)]
        cs, _ = model.pyramid.composer_states(states + read, spec.float(), cls, hard_routing=hard)
        table[it["query_id"]], reads[it["query_id"]] = cs.double().cpu(), read.double().cpu()
        norms[it["query_id"]] = torch.stack([states.norm(dim=-1), read.norm(dim=-1),
                                             (cs - states - read).norm(dim=-1), cs.norm(dim=-1)]).sum(-1).double().cpu()
    return table, reads, norms


def state_stats(dev, table, reads, norms, emb_norm, pair):
    S = collections.defaultdict(list)
    for it in dev:
        cs, rd = table[it["query_id"]], reads[it["query_id"]]
        cls = classes_of(it)
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                S["within_cos_" + ("sameclass" if cls[a] == cls[b] else "diffclass")].append(cos(cs[a], cs[b]))
                S["within_rel_dist"].append(rel(cs[a], cs[b]))
                S["within_read_cos"].append(cos(rd[a], rd[b]))
    for q, o in pair.items():
        for a in range(len(table[q])):
            S["cross_state_cos"].append(cos(table[q][a], table[o][a]))
            S["cross_state_rel_dist"].append(rel(table[q][a], table[o][a]))
            S["cross_read_cos"].append(cos(reads[q][a], reads[o][a]))
    tot = torch.zeros(4, dtype=torch.float64)
    for v in norms.values():
        tot += v
    n_fields = sum(len(v) for v in table.values())
    return dict({k: summarize(v) for k, v in sorted(S.items())},
                norms_per_field={n: round(float(tot[i]) / n_fields, 4) for i, n in enumerate(COMPONENTS)},
                token_embedding_norm=round(emb_norm, 4), fields=n_fields, items_with_schema_pair=len(pair))


def sensitivity(model, tok, dev, sample, table, pair, hard):
    """金标路径上，各替换模式相对 L 的逐位置比较。"""
    with torch.inference_mode():
        csum, cn = {}, collections.Counter()
        for it in dev:
            for c, v in zip(classes_of(it), table[it["query_id"]]):
                cn[c] += 1
                csum[c] = v.clone() if c not in csum else csum[c] + v
        cur = dict(mode="L", pair=pair, gmean=torch.cat(list(table.values())).mean(0),
                   cmean={c: csum[c] / cn[c] for c in cn})
    ORIG = local.composer

    def patched(model_, item, specialize):
        cs, aux = ORIG(model_, item, specialize)
        m = cur["mode"]
        if m == "P":
            return torch.roll(cs, 1, 0), aux
        if m == "X":
            return table[cur["pair"][item["query_id"]]].to(cs), aux
        if m == "G":
            return cur["gmean"].to(cs).expand(len(cs), -1).clone(), aux
        if m == "M":
            return torch.stack([cur["cmean"][c].to(cs) for c in classes_of(item)]), aux
        return cs, aux

    out = []
    local.composer = patched
    try:
        with torch.inference_mode():
            for k, it in enumerate(sample):
                rec = dict(query_id=it["query_id"], family=it["family_id"], n_schema=len(it["schema_fields"]), modes={})
                base = base_arg = None
                for mode in ("L",) + MODES:
                    if mode == "X" and it["query_id"] not in pair:
                        continue
                    cur["mode"] = mode
                    logits, _ = local.build_inputs(model, it, hard)
                    seq, pred = layout.layout(len(it["answer_ids"]), it["slots"])
                    fs = [seq[p][0] == "s" for p in pred]
                    arg = logits.argmax(-1).tolist()
                    gold = it["answer_ids"]
                    if mode == "L":
                        base, base_arg = logits, arg
                        rec["n_state"], rec["n_other"] = sum(fs), len(fs) - sum(fs)
                        rec["gold_hit_L"] = sum(1 for a, g, f in zip(arg, gold, fs) if f and a == g)
                        rec["slots"] = [[tok.decode([g])] for a, g, f in zip(arg, gold, fs) if f]
                        continue
                    p = base.softmax(-1)
                    kl = (p * (F.log_softmax(base, -1) - F.log_softmax(logits, -1))).sum(-1).tolist()
                    conf = p.max(-1).values.tolist()
                    r = dict(kl=[], conf_at_disagree=[], hit=0, other_disagree=0)
                    si = 0
                    for j, f in enumerate(fs):
                        if f:
                            r["kl"].append(kl[j])
                            r["hit"] += int(arg[j] == gold[j])
                            rec["slots"][si].append(tok.decode([arg[j]]))
                            if arg[j] != base_arg[j]:
                                r["conf_at_disagree"].append(conf[j])
                            si += 1
                        else:
                            r["other_disagree"] += int(arg[j] != base_arg[j])
                    rec["modes"][mode] = r
                out.append(rec)
                if (k + 1) % 200 == 0:
                    print(f"  敏感度 {k + 1}/{len(sample)}", flush=True)
    finally:
        local.composer = ORIG
    return out


def aggregate(rows):
    agg = {}
    for fam, name in ((None, "all"), (FOCUS, "focus")):
        sub = [r for r in rows if fam is None or r["family"] == fam]
        agg[f"{name}_L"] = dict(items=len(sub), state=sum(r["n_state"] for r in sub),
                                gold_hit=sum(r["gold_hit_L"] for r in sub))
        for mode in MODES:
            a = collections.Counter()
            for r in sub:
                if mode in r["modes"]:
                    m = r["modes"][mode]
                    a["state"] += len(m["kl"]); a["hit"] += m["hit"]; a["kl"] += sum(m["kl"])
                    a["dis"] += len(m["conf_at_disagree"]); a["conf"] += sum(m["conf_at_disagree"])
                    a["other"] += r["n_other"]; a["other_dis"] += m["other_disagree"]
                    a["items"] += 1; a["items_hit_change"] += int(m["hit"] != r["gold_hit_L"])
            if a["state"]:
                agg[f"{name}_{mode}"] = dict(
                    items=a["items"], state_positions=a["state"], argmax_disagree=a["dis"],
                    disagree_rate=round(a["dis"] / a["state"], 4), mean_kl=round(a["kl"] / a["state"], 6),
                    gold_hit=a["hit"], conf_at_disagree=round(a["conf"] / a["dis"], 4) if a["dis"] else None,
                    other_positions=a["other"], other_disagree=a["other_dis"],
                    items_gold_hit_changed=a["items_hit_change"])
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--limit", type=int, default=0, help="冒烟：只取前 N 题")
    ap.add_argument("--tag", default="")
    ap.add_argument("--stats-only", action="store_true", help="只做 A 状态区分度，跳过敏感度")
    a = ap.parse_args()
    started = time.monotonic()
    arm = a.run.split("_")[1]
    hard = arm == "experts"
    model, tok, _ = W.load_model(arm)
    ckpt = torch.load(RUN / a.run / "checkpoint_final.pt", map_location="cpu", weights_only=True)
    model.pyramid.load_state_dict(ckpt["pyramid"])
    W.load_lora(model, ckpt["lora"])
    model.eval()
    rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
    emb_norm = float(model.get_input_embeddings().weight.float().norm(dim=-1).mean())
    pair = schema_pairs(dev)
    table, reads, norms = state_table(model, dev, hard)
    res = dict(run=a.run, stats=state_stats(dev, table, reads, norms, emb_norm, pair), peak_GiB=None)
    print("A 状态区分度：", json.dumps(res["stats"], ensure_ascii=False), flush=True)
    if not a.stats_only and (a.limit or a.run.startswith("S20270211")):
        ids = {it["query_id"] for it in dev[::STRIDE]} | {it["query_id"] for it in dev if it["family_id"] == FOCUS}
        sample = [it for it in dev if it["query_id"] in ids]
        res["sensitivity"] = sensitivity(model, tok, dev, sample, table, pair, hard)
        res["sample"] = len(sample)
        res["agg"] = aggregate(res["sensitivity"])
        print("B 敏感度：", json.dumps(res["agg"], ensure_ascii=False), flush=True)
    res["peak_GiB"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    res["seconds"] = round(time.monotonic() - started, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT / f"{a.run}{a.tag}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("DONE", a.run, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
