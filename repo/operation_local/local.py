"""I1 字段局部条件前缀：训练前向、目标函数与注入式推理。

不改动冻结的 operation_pyramid：复用其 Composer、各项辅助损失与训练循环常量，只替换
(1) 序列布局——composer 状态不再作为全局前缀放在 prompt 之前，而是插在各字段自己的冒号 token 之后；
(2) 答案 CE 的对齐——冒号 token 位置的 logits 不计损失，首个值 token 由状态位置预测；
(3) 解码——生成中每完成一个 schema 键的冒号，就向 KV 缓存注入该字段的状态向量。

推理干预（mode）：local 正常注入 / zero 注入零向量 / perm 注入其他字段的状态 / none 不注入。
"""
import collections
import math
import time

import torch
from torch.nn import functional as F

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_pyramid import objective, runtime
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_pyramid import objective, runtime
from . import layout


def composer(model, item, specialize):
    """逐 schema 字段的 composer 状态（与冻结 runtime.build_inputs 的前半段逐行相同）。"""
    spec_embeddings, request_embeddings = runtime.embeddings_for(model, item)
    spec32, request32 = spec_embeddings.float(), request_embeddings.float()
    states = model.pyramid.field_states(spec32)
    read, attention = model.pyramid.evidence(states, request32)
    classes = [runtime.CLASSES.index("inclusion_negative" if name == "default_omit" else name)
               for name in ((item["labels"].get(f) or {"action": "base_copy"})["action"]
                            for f in item["schema_fields"])]
    composer_states, router_logits = model.pyramid.composer_states(
        states + read, spec32, classes, hard_routing=specialize)
    inclusion_logits = model.pyramid.presence_logits(spec_embeddings, request_embeddings)
    return composer_states, dict(attention=attention, router=router_logits, inclusion=inclusion_logits,
                                 request=request_embeddings)


def build_inputs(model, item, specialize=False):
    """I1 训练前向：返回与 answer_ids 逐位对齐的 logits（每行预测一个答案 token）及辅助量。"""
    cs, aux = composer(model, item, specialize)
    emb = model.get_input_embeddings()
    device = emb.weight.device
    n = len(item["answer_ids"])
    seq, pred = layout.layout(n, item["slots"])
    tok_idx = torch.tensor([item["answer_ids"][v] for k, v in seq if k == "t"], device=device)
    st_idx = torch.tensor([v for k, v in seq if k == "s"], device=device, dtype=torch.long)
    tok_emb = emb(tok_idx)
    st_emb = cs[st_idx].to(emb.weight.dtype)
    rows, ai, si = [], 0, 0
    for k, _ in seq:
        if k == "t":
            rows.append(tok_emb[ai])
            ai += 1
        else:
            rows.append(st_emb[si])
            si += 1
    parts = [emb(torch.tensor(item["prompt_ids"], device=device))[None]]
    if rows:
        parts.append(torch.stack(rows)[None])
    inputs = torch.cat(parts, 1)
    hidden = model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    h = hidden[0, len(item["prompt_ids"]) + torch.tensor(pred, device=device)]
    logits = model.lm_head(h).float()
    return logits, dict(aux, answer_hidden=h)


def item_loss(model, item, phase, specialize=False):
    """与冻结 objective.item_loss 同一组损失项；仅答案 CE 与专家 CE 的位置对齐改为 I1 布局。"""
    logits, aux = build_inputs(model, item, specialize)
    targets = torch.tensor(item["answer_ids"], device=logits.device)
    answer_ce = F.cross_entropy(logits, targets)
    router, router_acc = objective.router_loss(model, item, aux["router"])
    inclusion, inclusion_acc = objective.inclusion_loss(model, item, aux["inclusion"])
    copy_target, copy_act, copy_n = objective.copy_align_loss(model, item, aux)
    binding = objective.bind_loss(item, aux["attention"])
    copy_loss = copy_target + copy_act
    slots = objective.expert_loss(item, logits, targets)
    expert_ce = slots["infer"] + slots["nested"] + slots["transform"]
    base_total = objective.W_BIND * binding + objective.W_COPY * copy_loss
    expert_total = (objective.W_INCLUSION * inclusion + objective.W_INFER * slots["infer"]
                    + objective.W_NESTED * slots["nested"] + objective.W_TRANSFORM * slots["transform"])
    loss = (answer_ce
            + objective.W_BASE_BY_PHASE[phase] * base_total
            + objective.W_ROUTE_BY_PHASE[phase] * objective.W_ROUTER * router
            + objective.W_EXP_BY_PHASE[phase] * expert_total)
    return loss, dict(ce=float(answer_ce.detach()), expert_ce=float(expert_ce.detach()),
                      copy_mix=float(model.pyramid.copy_mix.detach()),
                      router=float(router.detach()), inclusion=float(inclusion.detach()),
                      copy=float(copy_loss.detach()), bind=float(binding.detach()),
                      loss=float(loss.detach()), router_acc=float(router_acc),
                      inclusion_acc=float(inclusion_acc), copy_positions=copy_n)


def step(model, optimizer, batch, phase, specialize, deadline):
    optimizer.zero_grad(set_to_none=True)
    metrics = collections.Counter(items=len(batch))
    for item in batch:
        if time.monotonic() > deadline:
            raise TimeoutError("training_deadline")
        loss, row = item_loss(model, item, phase, specialize)
        (loss / len(batch)).backward()
        for k, v in row.items():
            metrics[k] += v / len(batch)
    params = [p for p in runtime.trainable_parameters(model) if p.requires_grad]
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(norm) or not math.isfinite(metrics["loss"]) or norm <= 0:
        raise RuntimeError("invalid_training_gradient")
    optimizer.step()
    return dict(metrics, grad_norm=norm)


def prepare(items, tok):
    """给每个 item 计算 I1 冒号槽位（训练与评测前调用一次）。"""
    for it in items:
        it["slots"] = layout.colon_slots(it, tok)
    return items


@torch.inference_mode()
def decode(model, tok, item, max_tokens, stops, mode="local", choose=None, plan=None, trace=False,
           tbytes=None):
    """逐步解码。每完成一个 schema 键的冒号，就把该字段的状态作为下一步的输入注入 KV 缓存。

    choose(step, logits) -> token_id：缺省贪心（含 copy 混合）；测试可用它做 teacher forcing。
    plan=dict(masker, V, state)：键名/分隔符由计划约束（沿用 plan_decode 的掩码器）。
    trace=True 时返回每步用于选 token 的 logits（测试用）。
    """
    emb = model.get_input_embeddings()
    device = emb.weight.device
    hard = getattr(model, "_arm", "") == "experts"
    cs, aux = composer(model, item, hard)
    cs = cs.to(emb.weight.dtype)
    if mode == "zero":
        cs = torch.zeros_like(cs)
    elif mode == "perm":
        cs = torch.roll(cs, 1, 0)
    keys = model.pyramid.copy_key(aux["request"].float())
    request_ids = torch.tensor(item["request_ids"], device=device)
    tbytes = tbytes or layout.token_bytes(tok)
    schema = item["schema_fields"]
    state, masker, V = (plan["state"], plan["masker"], plan["V"]) if plan else (None, None, None)
    x = emb(torch.tensor(item["prompt_ids"], device=device))[None]
    mask = torch.ones((1, x.shape[1]), device=device, dtype=torch.long)
    past = None

    def forward(x_in):
        nonlocal past, mask
        result = model.model(inputs_embeds=x_in, attention_mask=mask,
                             past_key_values=past, use_cache=True, return_dict=True)
        past, mask = result.past_key_values, F.pad(mask, (0, 1), value=1)
        return result.last_hidden_state[:, -1]

    gen, logits_trace = [], []
    buf, prev_len, pending_state = bytearray(), 0, None
    ended = False
    while len(gen) < max_tokens:
        hidden_t = forward(x)
        if pending_state is not None:            # 上一步喂的是冒号 token：其 logits 弃用，改由状态位预测
            hidden_t = forward(cs[pending_state][None, None])
            pending_state = None
        token_logits = model.lm_head(hidden_t).float()
        if plan:
            allowed = masker.mask(state, V)
            token_logits = token_logits.masked_fill(~allowed, float("-inf"))
        if trace:
            logits_trace.append(token_logits[0].detach().clone())
        if choose is not None:
            token = int(choose(len(gen), token_logits))
        else:
            token = int(token_logits.argmax(-1))
            if float(model.pyramid.copy_mix) != 0.0:
                probs = token_logits.softmax(-1)[0]
                scores = (keys @ model.pyramid.copy_query(hidden_t[0].float())).softmax(-1)
                copy_vocab = torch.zeros_like(probs)
                if plan:
                    keep = allowed[request_ids]
                    if bool(keep.any()):
                        copy_vocab.index_add_(0, request_ids[keep], scores[keep] / scores[keep].sum())
                else:
                    copy_vocab.index_add_(0, request_ids, scores)
                weight = torch.sigmoid(model.pyramid.copy_gate(hidden_t.float())).squeeze()                     * model.pyramid.copy_mix
                token = int(((1 - weight) * probs + weight * copy_vocab).argmax(-1))
        if plan:
            for ch in V.strs[token]:
                if not state.feed(ch):
                    raise RuntimeError(f"admitted token violated constraint: {V.strs[token]!r}")
        gen.append(token)
        if token in stops or (plan and state.done):
            ended = True
            break
        x = emb(torch.tensor([[token]], device=device))
        slot = None
        if mode != "none":
            buf += tbytes[token]
            slot = layout.next_slot(prev_len, bytes(buf), schema)
            prev_len = len(buf)
        if slot is not None and slot >= 0:
            pending_state = slot
    text = tok.decode(gen, skip_special_tokens=False)
    out = dict(text=text, terminated=ended, output_tokens=len(gen),
               input_tokens=len(item["prompt_ids"]))
    if trace:
        out["logits"] = torch.stack(logits_trace)
    return out


def generate(model, tok, item, max_tokens, stops, mode="local"):
    """与冻结 runtime.generate 同签名的 I1 版本（不含 PVE-Mask）。"""
    return decode(model, tok, item, max_tokens, stops, mode=mode)
