"""I1 状态诊断 II（服务器端；只读各 run 的最终 checkpoint）：证据绑定注意力的质量与塌缩位置。

composer 状态 = field_encode(spec) + evidence read + 门控·专家(spec)，其中 read = attention(bind_q(state), request) · v。
本脚本沿这条链逐级度量"字段间可区分度"，并直接检查绑定注意力：
  1) 同一题内不同字段的 spec 嵌入 / field_encode 输出 / bind_q 查询向量的两两余弦与相对距离
  2) 每个带金标证据跨度的字段：注意力落在自己证据跨度上的质量（均值头与逐头）、最大权重、归一化熵、
     argmax 是否落在自己跨度内、"自己 vs 其他字段跨度"的份额
  3) 多字段题里各字段注意力是否指向同一处（逐头 argmax 相同的比例）

用法（服务器，项目父目录；一次进程只载一个 run）：
  CUDA_VISIBLE_DEVICES=<卡> PYTHONPATH=<deps> /opt/anaconda3/bin/python3 -u \
      TokMem_OP8_composable_20261110/i1_state_diag2.py <run 名> [--limit N]
产物：runs/OP15_I1_LOCAL/STATE_DIAG/BIND_<run>.json
"""
import argparse
import collections
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
PKG = "TokMem_OP8_composable_20261110"
from TokMem_OP8_composable_20261110.op_direct.common import ROOT
from TokMem_OP8_composable_20261110.operation_local import local
from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS, runtime, worker as W

RUN = ROOT / "runs" / "OP15_I1_LOCAL"
OUT = RUN / "STATE_DIAG"


def classes_of(item):
    return [(item["labels"].get(f) or {"action": "base_copy"})["action"] for f in item["schema_fields"]]


def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def summarize(xs):
    if not xs:
        return dict(n=0)
    xs = sorted(xs)
    return dict(n=len(xs), p10=round(xs[int(0.10 * len(xs))], 4), p50=round(xs[len(xs) // 2], 4),
                p90=round(xs[min(len(xs) - 1, int(0.90 * len(xs)))], 4), mean=round(sum(xs) / len(xs), 4))


def rel(a, b):
    """相对距离：差的范数 / 两向量的平均范数（纯量）。等范数时 rel = sqrt(2·(1 − cos))。"""
    return float((a - b).norm() / (0.5 * (a.norm() + b.norm())))


def pair_stats(S, name, vecs):
    """同一题内不同字段向量的两两余弦与相对距离。"""
    for a in range(len(vecs)):
        for b in range(a + 1, len(vecs)):
            S[name + "_cos"].append(cos(vecs[a], vecs[b]))
            S[name + "_rel_dist"].append(rel(vecs[a], vecs[b]))


@torch.inference_mode()
def measure(model, dev, hard, tok):
    P = model.pyramid
    S = collections.defaultdict(list)
    heads, kv_heads, head_dim = P.heads, P.kv_heads, P.head_dim
    worst = 0.0
    meta = dict(offsets_zero_width_fraction=None, offsets_sample=None, request_tokens=0)
    for n_it, it in enumerate(dev):
        offsets = tok(it["request"], add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        meta["request_tokens"] += len(offsets)
        meta["offsets_zero_width_fraction"] = (meta["offsets_zero_width_fraction"] or 0) + sum(
            int(x == y) for x, y in offsets)
        if n_it == 0:
            meta["offsets_sample"] = offsets[:6]
        spec, request = runtime.embeddings_for(model, it)
        spec32, req32 = spec.float(), request.float()
        states = P.field_states(spec32)
        read, att_mean = P.evidence(states, req32)                  # att_mean: (字段, 请求 token) 头平均
        kv_dtype = P.k_proj.weight.dtype
        k = P.k_proj(request.to(kv_dtype)).float()
        v = P.v_proj(request.to(kv_dtype)).float()
        q = P.bind_q(states.float()).view(len(states), heads, head_dim).transpose(0, 1)
        k = k.view(len(request), kv_heads, head_dim).transpose(0, 1).repeat_interleave(heads // kv_heads, 0)
        att = (q @ k.transpose(-2, -1) / math.sqrt(head_dim)).softmax(-1)       # (头, 字段, 请求 token)
        worst = max(worst, float((att.mean(0) - att_mean).abs().max()))      # 逐头算式须复现 evidence 的头平均注意力
        spec64, st64, q64 = spec32.double().cpu(), states.double().cpu(), q.double().cpu()
        pair_stats(S, "spec", spec64)
        pair_stats(S, "field_encode", st64)
        for h in range(heads):                                       # 每个头内比较不同字段的查询向量
            for a in range(q.shape[1]):
                for b in range(a + 1, q.shape[1]):
                    S["bind_q_cos"].append(cos(q64[h, a], q64[h, b]))
        n_req = len(request)
        spans = {i: it["span_positions"].get(f) for i, f in enumerate(it["schema_fields"])}
        labeled = [i for i, pos in spans.items() if pos]
        for i, pos in spans.items():
            if not pos:
                continue
            own = att_mean[i, torch.tensor(pos, device=att_mean.device)].sum()
            others = [p for j, p in spans.items() if j != i and p and not set(p) & set(pos)]
            other = att_mean[i, torch.tensor([x for p in others for x in p], device=att_mean.device,
                                             dtype=torch.long)].sum() if others else att_mean.new_zeros(())
            kind = "copy" if it["labels"].get(it["schema_fields"][i], {}).get("action", "base_copy") == "base_copy" else "other"
            S[f"mass_{kind}"].append(float(own))
            S["mass"].append(float(own))
            S["uniform_baseline"].append(len(pos) / n_req)
            S[f"uniform_baseline_{kind}"].append(len(pos) / n_req)
            S["max_weight"].append(float(att_mean[i].max()))
            p = att_mean[i].clamp_min(1e-12)
            S["norm_entropy"].append(float(-(p * p.log()).sum() / math.log(n_req)))
            S["argmax_in_span"].append(float(int(att_mean[i].argmax()) in set(pos)))
            if others:
                S["own_share_among_spans"].append(float(own / (own + other + 1e-9)))
            per_head = att[:, i, torch.tensor(pos, device=att.device)].sum(-1)         # (头,)
            S["head_mass_mean"].append(float(per_head.mean()))
            S["head_mass_max"].append(float(per_head.max()))
            S["heads_mass_gt_half"].append(float((per_head > 0.5).float().mean()))
        if len(labeled) >= 2:
            for h in range(heads):
                tops = [int(att[h, i].argmax()) for i in labeled]
                S["heads_all_fields_same_argmax"].append(float(len(set(tops)) == 1))
                for a in range(len(labeled)):
                    for b in range(a + 1, len(labeled)):
                        S["att_cos_across_fields"].append(cos(att[h, labeled[a]].double().cpu(), att[h, labeled[b]].double().cpu()))
    assert worst < 2e-5, f"per-head attention does not reproduce evidence(): {worst}"
    meta["offsets_zero_width_fraction"] = round(meta["offsets_zero_width_fraction"] / meta["request_tokens"], 4)
    meta["request_tokens"] = round(meta["request_tokens"] / max(1, len(dev)), 2)
    return dict({k: summarize(v) for k, v in sorted(S.items())}, tokenizer=meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--limit", type=int, default=0, help="冒烟：只取前 N 题")
    ap.add_argument("--ckpt", default="", help="显式 checkpoint 路径（缺省为 I1 run 目录下的 checkpoint_final.pt）")
    a = ap.parse_args()
    started = time.monotonic()
    arm = a.run.split("_")[1]
    model, tok, _ = W.load_model(arm)
    ckpt = torch.load(a.ckpt or RUN / a.run / "checkpoint_final.pt", map_location="cpu", weights_only=True)
    model.pyramid.load_state_dict(ckpt["pyramid"])
    W.load_lora(model, ckpt["lora"])
    model.eval()
    rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
    res = dict(run=a.run, items=len(dev), stats=measure(model, dev, arm == "experts", tok))
    res["seconds"] = round(time.monotonic() - started, 1)
    res["peak_GiB"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    res["ckpt"] = a.ckpt or f"OP15_I1_LOCAL/{a.run}/checkpoint_final.pt"
    json.dump(res, open(OUT / f"BIND_{a.run}.json", "w", encoding="utf-8"), ensure_ascii=False)
    print("绑定注意力：", json.dumps(res, ensure_ascii=False), flush=True)
    print("DONE", a.run, res["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
