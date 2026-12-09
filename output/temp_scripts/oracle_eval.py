"""P1 Oracle 因子实验（Phase 3 诊断，2026-12-06）。

对 stage-B 8 个 checkpoint（4 种子 × 2 臂，FINAL）执行：
1) ROUTING：推理态路由混淆矩阵（无生成，纯 Composer 前向）——检验金标/预测路由失配假说
   输出 ROUTING_DEV.jsonl（逐字段）+ ROUTING.json（汇总：Macro-F1、混淆矩阵、
   P(pred∈infer | gold=inclusion_negative)、按置信度分组）
2) CELL B：金标硬路由生成（两臂同干预）——四格中的 B 格（A 格=已有 FINAL_DEV.jsonl）
   输出 B_DEV.jsonl（含 result.semantic / semantic_raw）
C'/D' 格（Oracle 字段过滤）在本地对 FINAL_DEV/B_DEV 后置计算，无需 GPU。

用法：python oracle_eval.py S20270211_experts [--routing-only]
"""
import collections
import json
import sys
import time

import torch

sys.path.insert(0, "/user_home/<SERVER_USER>/Project/PaperMaker")
from TokMem_OP8_composable_20261110.operation_pyramid import runtime, scoring
from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS
from TokMem_OP8_composable_20261110.op_direct.common import MODEL
from transformers import AutoModelForCausalLM, AutoTokenizer
from torch.nn import functional as F

RUN = "/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/OP13_PYRAMID_V1"
DATA = "/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/CYCLE3_DATA_V1"
CLASSES = runtime.CLASSES
INFER_IDX = {CLASSES.index(c) for c in ("infer_symbol", "infer_number")}
MAX_TOKENS = 512


def gold_classes(item):
    """Mirror runtime.build_inputs gold-class construction (default_omit→inclusion_negative,
    unlabeled absent fields → base_copy)."""
    def _ra(name):
        return "inclusion_negative" if name == "default_omit" else name
    return [CLASSES.index(_ra((item["labels"].get(f) or {"action": "base_copy"})["action"]))
            for f in item["schema_fields"]]


def router_targets(item):
    """Mirror objective.schema_field_labels (router CE convention: absent→inclusion_negative)."""
    filled = set(item["fields"])
    out = []
    for f in item["schema_fields"]:
        if f in filled:
            action = item["labels"][f]["action"]
            action = "inclusion_negative" if action == "default_omit" else action
            out.append(CLASSES.index(action))
        else:
            out.append(CLASSES.index("inclusion_negative"))
    return out


@torch.inference_mode()
def routing_pass(model, tok, items, path):
    """Router predictions vs gold classes over all DEV schema fields."""
    per_item = []
    conf = collections.Counter()
    with open(path, "w", encoding="utf-8") as out:
        for it in items:
            spec, request = runtime.embeddings_for(model, it)
            spec32 = spec.float()
            states = model.pyramid.field_states(spec32)
            read, _ = model.pyramid.evidence(states, request.float())
            _, router_logits = model.pyramid.composer_states(states + read, spec32, None,
                                                             hard_routing=False)
            probs = router_logits.softmax(-1)
            preds = probs.argmax(-1).tolist()
            confs = probs.max(-1).values.tolist()
            golds = router_targets(it)
            for f, p, g, c in zip(it["schema_fields"], preds, golds, confs):
                conf[(g, p)] += 1
                per_item.append(dict(query_id=it["query_id"], field=f, gold=g, pred=p,
                                     conf=round(c, 4)))
            out.write(json.dumps(dict(query_id=it["query_id"],
                                      preds=preds, golds=golds,
                                      confs=[round(c, 4) for c in confs])) + "\n")
    per_class = {}
    for gi, gname in enumerate(CLASSES):
        tp = conf[(gi, gi)]
        fp = sum(conf[(oi, gi)] for oi in range(len(CLASSES)) if oi != gi)
        fn = sum(conf[(gi, oi)] for oi in range(len(CLASSES)) if oi != gi)
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        per_class[gname] = dict(precision=round(prec, 4) if prec is not None else None,
                                recall=round(rec, 4) if rec is not None else None,
                                support=tp + fn)
    f1s = [2 * v["precision"] * v["recall"] / (v["precision"] + v["recall"])
           if v["precision"] and v["recall"] else 0.0
           for v in per_class.values()]
    nz = [f for f in f1s if f > 0]
    incl_gi = CLASSES.index("inclusion_negative")
    incl_total = sum(conf[(incl_gi, p)] for p in range(len(CLASSES)))
    incl_to_infer = sum(conf[(incl_gi, p)] for p in INFER_IDX)
    matrix = {CLASSES[g]: {CLASSES[p]: conf[(g, p)] for p in range(len(CLASSES))}
              for g in range(len(CLASSES))}
    summary = dict(n_fields=len(per_item),
                   accuracy=round(sum(conf[(g, g)] for g in range(len(CLASSES))) / len(per_item), 4),
                   macro_f1=round(sum(f1s) / len(f1s), 4) if f1s else None,
                   macro_f1_nonzero=round(sum(nz) / len(nz), 4) if nz else None,
                   per_class=per_class, confusion=matrix,
                   p_incl_to_infer=round(incl_to_infer / incl_total, 4) if incl_total else None)
    return summary, per_item


FORCE_CLASS = {"infer": CLASSES.index("infer_symbol"),
               "transform": CLASSES.index("transform"),
               "inclusion": CLASSES.index("inclusion_negative")}


def composer_prefix(model, item, gold_routing, intervention=None):
    """带干预的前缀构造（P1 专家功能矩阵）。

    intervention ∈ None | off | infer/transform/inclusion | zero | shuffle | scale_α
    off      = 仅共享字段状态（专家关闭，P2）
    全路由单专家 = 每个字段都过指定专家（功能矩阵列）
    zero     = 等长零值前缀（P1 位置对照）
    shuffle  = 正常金标前缀后反转字段行（P5 对应关系破坏）
    scale_α  = 金标路由，专家残差 × α（P7 尺度扫描；α=1 即 F 格）
    """
    spec_embeddings, request_embeddings = runtime.embeddings_for(model, item)
    spec32 = spec_embeddings.float()
    states = model.pyramid.field_states(spec32)
    read, _ = model.pyramid.evidence(states, request_embeddings.float())
    base = states + read
    if intervention == "zero":
        return torch.zeros_like(base)
    if intervention == "shuffle":
        cs, _ = model.pyramid.composer_states(base, spec32, gold_classes(item), hard_routing=True)
        return cs.flip(0) if cs.shape[0] > 1 else cs
    if intervention == "off":
        return base
    if intervention in FORCE_CLASS:
        cs, _ = model.pyramid.composer_states(base, spec32,
                                              [FORCE_CLASS[intervention]] * base.shape[0],
                                              hard_routing=True)
        return cs
    if intervention and intervention.startswith("scale"):
        alpha = float(intervention.split("_")[1])
        cs, _ = model.pyramid.composer_states(base, spec32, gold_classes(item), hard_routing=True)
        return base + alpha * (cs - base)
    if gold_routing:
        return model.pyramid.composer_states(base, spec32, gold_classes(item), hard_routing=True)[0]
    return model.pyramid.composer_states(base, spec32, None,
                                         hard_routing=getattr(model, '_arm', '') == 'experts')[0]


@torch.inference_mode()
def generate_prefix(model, tok, item, max_tokens, stops, gold_routing, intervention=None):
    """runtime.generate + 修复：composer 态作为虚拟前缀注入（与训练 build_inputs 一致）。

    gold_routing=True  -> 金标类别硬路由（F 格，真 Oracle Route）
    gold_routing=False -> 预测路由（experts 臂 argmax 硬路由 / shared 臂软门控，E 格）
    intervention       -> P1 专家功能矩阵干预（见 composer_prefix）
    """
    emb = model.get_input_embeddings()
    device = emb.weight.device
    spec_embeddings, request_embeddings = runtime.embeddings_for(model, item)
    keys = model.pyramid.copy_key(request_embeddings.float())
    request_ids = torch.tensor(item["request_ids"], device=device)
    field_prefix = composer_prefix(model, item, gold_routing, intervention).to(emb.weight.dtype)
    prompt_emb = emb(torch.tensor(item["prompt_ids"], device=device))[None]
    inputs = torch.cat([field_prefix[None], prompt_emb], 1)  # 训练同序：前缀在提示前
    width = inputs.shape[1]
    mask = torch.ones((1, width), device=device, dtype=torch.long)
    past = None
    generated = []
    for _ in range(max_tokens):
        result = model.model(inputs_embeds=inputs, attention_mask=mask,
                             past_key_values=past, use_cache=True, return_dict=True)
        hidden_t = result.last_hidden_state[:, -1]
        token_logits = model.lm_head(hidden_t).float()
        gate = torch.sigmoid(model.pyramid.copy_gate(hidden_t.float())).squeeze()
        token = int(token_logits.argmax(-1))
        if float(model.pyramid.copy_mix) != 0.0:
            scores = keys @ model.pyramid.copy_query(hidden_t[0].float())
            probs = token_logits.softmax(-1)[0]
            copy_vocab = torch.zeros_like(probs)
            copy_vocab.index_add_(0, request_ids, scores.softmax(-1))
            weight = gate * model.pyramid.copy_mix
            token = int(((1 - weight) * probs + weight * copy_vocab).argmax(-1))
        generated.append(token)
        if token in stops:
            break
        past = result.past_key_values
        inputs = emb(torch.tensor([[token]], device=device))
        mask = F.pad(mask, (0, 1), value=1)
    ended = generated[-1] in stops
    text = tok.decode(generated[:-1] if ended else generated, skip_special_tokens=False)
    return dict(text=text, terminated=ended)


def cell_b(model, tok, items, path, deadline, gold_routing, intervention=None):
    totals = collections.Counter()
    with open(path, "w", encoding="utf-8") as out:
        for it in items:
            if time.monotonic() > deadline:
                raise TimeoutError("cell_deadline")
            stream = generate_prefix(model, tok, it, MAX_TOKENS, stops=[tok.eos_token_id],
                                     gold_routing=gold_routing, intervention=intervention)
            result = scoring.evaluate(stream["text"], json.loads(it["answer"]), it["schema_params"])
            totals.update(n=1, valid=result["valid"], semantic=result["semantic"],
                          strict=result["strict"], semantic_raw=result["semantic_raw"])
            out.write(json.dumps(dict(query_id=it["query_id"], family_id=it["family_id"],
                                      stream=dict(text=stream["text"][:400], terminated=stream["terminated"]),
                                      result=result), ensure_ascii=False, default=str) + "\n")
    return dict(totals)


def _cell_from_argv(argv):
    if "--cell" in argv and argv.index("--cell") + 1 < len(argv):
        return argv[argv.index("--cell") + 1]
    for t in argv:
        if t.startswith("--cell="):
            return t.split("=", 1)[1]
    return "B"


def main():
    run_name = sys.argv[1]
    cell = _cell_from_argv(sys.argv)
    ok = cell in ("B", "E", "F") or (cell.startswith("M:") and len(cell) > 2)
    assert ok, f"bad cell {cell}"
    out_dir = f"{RUN}/{run_name}"
    arm = run_name.rsplit("_", 1)[1]
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    model.eval()
    runtime.load(model, tok)
    object.__setattr__(model, "_arm", arm)
    ckpt = torch.load(f"{out_dir}/checkpoint_final.pt", map_location="cpu", weights_only=True)
    model.pyramid.load_state_dict(ckpt["pyramid"])
    for li, layer in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj"):
            proj = getattr(layer.self_attn, name)
            proj.a.data = ckpt["lora"][f"{li}.{name}.a"].to(proj.a.device, proj.a.dtype)
            proj.b.data = ckpt["lora"][f"{li}.{name}.b"].to(proj.b.device, proj.b.dtype)
    dev_rows = [json.loads(l) for l in open(f"{DATA}/DEV.jsonl", encoding="utf-8")]
    items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in dev_rows]
    intervention = cell[2:] if cell.startswith("M:") else None
    if cell.startswith("M:"):
        out_name = f"MATRIX_{intervention}_DEV.jsonl"
    else:
        out_name = f"{cell}_DEV.jsonl"
    scores = cell_b(model, tok, items, f"{out_dir}/{out_name}",
                    deadline=time.monotonic() + 3600 * 6,
                    gold_routing=(cell == "F"), intervention=intervention)
    print(f"CELL_{cell}", json.dumps(scores))


if __name__ == "__main__":
    main()
