"""D4 证据绑定修复：字段 → 证据的绑定注意力、目标函数、预阶段与诊断。

D3 的测量：冻结 composer 的绑定注意力近乎均匀且与字段无关（归一化熵 0.994、字段间余弦 0.9997、
抄写类字段的跨度质量 0.126 对均匀 0.104），bind 损失全程只从 1.79 降到 1.70。
推断的原因（由探针检验）：`bind_q` 以 std 0.02 随机初始化、直接复用基座第 13 层的 K/V，初始 logit ≈ 0，
梯度又与小范数成积，联合训练里基本停在初值附近。

本模块不改冻结的 operation_pyramid 与 I1 的 operation_local：
  - Binder：独立的 Q/K，余弦相似度 × 可学习温度（对输入尺度不敏感）；键看 token 及左右邻居的原始嵌入，
    键带 token 相对位置特征，查询带字段序特征（可置零做消融）；
  - composer：与 I1 的 local.composer 同样的返回（状态 + aux）。读出三种：头平均注意力 × 请求 token 嵌入
    （read="embedding"）、× 基座第 13 层的 v 投影（read="value"）、金标证据跨度首 token 的嵌入
    （read="oracle"，上限诊断，不是可用的方法）；
  - item_loss：与 I1 同一组损失项，只把 bind 损失换成"跨度质量 + 跨度首 token"的头平均与逐头交叉熵；
  - b1_train：预阶段，只训绑定；
  - install：把 composer 装进 operation_local.local（其 build_inputs / decode 经模块全局名调用它）。
"""
import collections
import json
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_pyramid import objective, runtime
    from ..operation_local import layout, local
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_pyramid import objective, runtime
    from operation_local import layout, local

FREQS = (1.0, 2.0, 4.0, 8.0)
FEAT = 2 * len(FREQS)
COMPONENTS = ("field_encode", "evidence_read", "expert_out", "composer_state")
MODES = ("P", "X", "M", "G")


def sincos(x):
    """一维取值（0..1）→ 正弦余弦位置特征 (len, 2·len(FREQS))。"""
    ang = x[:, None] * torch.tensor(FREQS, device=x.device, dtype=x.dtype) * (2 * math.pi)
    return torch.cat([ang.sin(), ang.cos()], 1)


def _ramp(n, device, dtype, fill):
    if n > 1:
        return torch.linspace(0, 1, n, device=device, dtype=dtype)
    return torch.full((1,), fill, device=device, dtype=dtype)


class Binder(nn.Module):
    """字段 → 请求 token 的绑定注意力：softmax(τ · cos(q_field, k_token))，返回 (头, 字段, 请求 token)。

    键取 token 及其左右各 context 个邻居的原始嵌入（context=0 只看单个 token），并带位置特征；
    pos=False 时位置特征置零（诊断用：看绑定靠的是内容还是位置先验）。"""

    def __init__(self, hidden, heads=8, tau=10.0, context=1):
        super().__init__()
        self.heads, self.dim, self.context = heads, 64, context
        self.q = nn.Linear(hidden + FEAT, heads * self.dim, bias=False)
        self.k = nn.Linear(hidden * (2 * context + 1) + FEAT, heads * self.dim, bias=False)
        nn.init.normal_(self.q.weight, std=0.02)
        nn.init.normal_(self.k.weight, std=0.02)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))

    def _features(self, n, device, dtype, fill, pos):
        if not pos:
            return torch.zeros(n, FEAT, device=device, dtype=dtype)
        return sincos(_ramp(n, device, dtype, fill))

    def forward(self, states, request, pos=True):
        B, D = self.heads, self.dim
        q_in = torch.cat([states, self._features(len(states), states.device, states.dtype, 0.5, pos)], 1)
        idx = torch.arange(len(request), device=request.device)
        neighbors = [request[(idx + off).clamp(0, len(request) - 1)]   # 越界处取首/末 token；由远及近：左 2, 左 1, 本 token, 右 1, 右 2
                     for off in range(-self.context, self.context + 1)]
        k_in = torch.cat(neighbors + [self._features(len(request), request.device, request.dtype, 0.0, pos)], 1)
        q = F.normalize(self.q(q_in).view(len(states), B, D), dim=-1).transpose(0, 1)     # (B, F, D)
        k = F.normalize(self.k(k_in).view(len(request), B, D), dim=-1).transpose(0, 1)    # (B, R, D)
        return (self.log_tau.exp() * q @ k.transpose(-2, -1)).softmax(-1)                 # (B, F, R)


def classes_of(item):
    return [(item["labels"].get(f) or {"action": "base_copy"})["action"] for f in item["schema_fields"]]


def action_of(item, f):
    return (item["labels"].get(f) or {"action": "base_copy"})["action"]


def read_value(pyramid, att_mean, request):
    """原设计的读出空间：基座第 13 层的 v 投影，逐头拼接（这里各头共用同一注意力）。
    v_proj 是 LoRA 包装、没有 weight 属性，dtype 取自同层的 k_proj（与冻结 evidence 相同）。"""
    kv_dtype = pyramid.k_proj.weight.dtype
    v = pyramid.v_proj(request.to(kv_dtype)).float()
    v = v.view(len(request), pyramid.kv_heads, pyramid.head_dim).transpose(0, 1) \
        .repeat_interleave(pyramid.heads // pyramid.kv_heads, 0)                         # (heads, R, hd)
    return (att_mean[None].expand(pyramid.heads, -1, -1) @ v).transpose(0, 1).reshape(len(att_mean), -1)


def _compose(model, item, spec, request, states, read, specialize):
    """几种 composer 共用的后半段（与 I1 的 local.composer 逐行相同）：专家 / 路由与包含头。"""
    classes = [runtime.CLASSES.index("inclusion_negative" if c == "default_omit" else c) for c in classes_of(item)]
    composer_states, router_logits = model.pyramid.composer_states(states + read, spec.float(), classes,
                                                                    hard_routing=specialize)
    return composer_states, router_logits, model.pyramid.presence_logits(spec, request)


def composer(model, item, specialize):
    """与 I1 的 local.composer 同样的返回；证据读取由 Binder 决定。aux 另带 attention_heads 与 parts 供诊断。"""
    binder, cfg = model.binder, model.bind_cfg
    spec, request = runtime.embeddings_for(model, item)
    spec32, request32 = spec.float(), request.float()
    states = model.pyramid.field_states(spec32)
    att = binder(states, request32)
    att_mean = att.mean(0)
    read = read_value(model.pyramid, att_mean, request32) if cfg["read"] == "value" else att_mean @ request32
    composer_states, router_logits, inclusion_logits = _compose(model, item, spec, request, states, read, specialize)
    return composer_states, dict(attention=att_mean, attention_heads=att, router=router_logits,
                                 inclusion=inclusion_logits, request=request,
                                 parts=dict(spec=spec32, states=states, read=read))


def oracle_attention(item, request):
    """VD（上限诊断）：带证据跨度的字段把全部注意力放在跨度首 token 上，其余字段在请求上均匀。"""
    att = torch.full((len(item["schema_fields"]), len(request)), 1.0 / len(request), device=request.device, dtype=request.dtype)
    for i, positions in spanned(item, len(att)):
        att[i] = 0.0
        att[i, positions[0]] = 1.0
    return att


def composer_oracle(model, item, specialize):
    """VD（上限诊断）：读出 = 证据跨度首 token 的嵌入。跨度位置来自金标标注，只能用来量上限，不是可用的方法。"""
    spec, request = runtime.embeddings_for(model, item)
    spec32, request32 = spec.float(), request.float()
    states = model.pyramid.field_states(spec32)
    att = oracle_attention(item, request32)
    read = att @ request32
    composer_states, router_logits, inclusion_logits = _compose(model, item, spec, request, states, read, specialize)
    return composer_states, dict(attention=att, router=router_logits, inclusion=inclusion_logits, request=request,
                                 parts=dict(spec=spec32, states=states, read=read))


def install(model, read="embedding", heads=8, tau=10.0, context=1):
    """把 Binder 挂到 model 上（不注册为子模块：runtime.trainable_parameters 不会冻结它的参数），
    并把 operation_local.local 的 composer 换成 D4 版本。read="oracle" 时不建 Binder，装 VD 的诊断 composer。"""
    if read == "oracle":
        if getattr(model, "binder", None) is not None:        # 同一个模型上先装过 Binder 的情况（测试里会这样用）
            delattr(model, "binder")
        object.__setattr__(model, "bind_cfg", dict(read="oracle"))
        local.composer = composer_oracle
        return None
    binder = Binder(model.config.hidden_size, heads=heads, tau=tau, context=context).to(next(model.parameters()).device)
    object.__setattr__(model, "binder", binder)
    object.__setattr__(model, "bind_cfg", dict(read=read, context=context))
    local.composer = composer
    return binder


def trainable(model):
    return ([p for p in runtime.trainable_parameters(model) if p.requires_grad]
            + (list(model.binder.parameters()) if getattr(model, "binder", None) is not None else []))


def spanned(item, n_states):
    """带证据跨度的 schema 字段 → (字段序号, 跨度位置)。标注附带的非 schema 字段没有 composer 状态，跳过。"""
    for f, positions in item["span_positions"].items():
        i = item["schema_fields"].index(f) if f in item["schema_fields"] else -1
        if 0 <= i < n_states:
            yield i, positions


def has_bind_target(item):
    return any(True for _ in spanned(item, len(item["schema_fields"])))


def bind_loss(item, att_mean, att_heads=None):
    """跨度质量与跨度首 token 的 −log 概率：头平均与逐头各一项，字段内取均值后相加（没有逐头注意力时只有头平均两项）。
    没有带跨度的字段时返回不带梯度的 0（联合训练里只是这一项为 0）。"""
    masses, firsts, head_mass, head_first = [], [], [], []
    for i, positions in spanned(item, len(att_mean)):
        idx = torch.tensor(positions, device=att_mean.device)
        masses.append(att_mean[i, idx].sum())
        firsts.append(att_mean[i, idx[0]])
        if att_heads is not None:
            head_mass.append(att_heads[:, i, idx].sum(-1))
            head_first.append(att_heads[:, i, idx[0]])
    if not masses:
        return att_mean.new_zeros(())
    nll = lambda xs: -torch.stack(xs).clamp_min(1e-8).log().mean()
    total = nll(masses) + nll(firsts)
    return total + nll(head_mass) + nll(head_first) if att_heads is not None else total


def item_loss(model, item, phase, specialize=False):
    """与 I1 的 local.item_loss 同一组损失项；仅 bind 损失换成 D4 版本。"""
    logits, aux = local.build_inputs(model, item, specialize)
    targets = torch.tensor(item["answer_ids"], device=logits.device)
    answer_ce = F.cross_entropy(logits, targets)
    router, router_acc = objective.router_loss(model, item, aux["router"])
    inclusion, inclusion_acc = objective.inclusion_loss(model, item, aux["inclusion"])
    copy_target, copy_act, copy_n = objective.copy_align_loss(model, item, aux)
    binding = bind_loss(item, aux["attention"], aux.get("attention_heads"))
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
    norm = float(torch.nn.utils.clip_grad_norm_(trainable(model), 1.0))
    if not math.isfinite(norm) or not math.isfinite(metrics["loss"]) or norm <= 0:
        raise RuntimeError("invalid_training_gradient")
    optimizer.step()
    return dict(metrics, grad_norm=norm)


def bind_attention(model, item, pos=True):
    """Binder 的注意力（不跑 composer_states）；可带梯度。"""
    spec, request = runtime.embeddings_for(model, item)
    return model.binder(model.pyramid.field_states(spec.float()), request.float(), pos=pos)


def b1_train(model, batches, eval_sets, lr=1e-3, eval_every=250, log=print, attention=None, loss=bind_loss,
             params=None, train_field_encode=False, ablate_pos=False):
    """预阶段：只训绑定，数据顺序与联合训练相同，余弦退火。
    缺省训 Binder（train_field_encode=True 时加 field_encode）；探针把 attention / loss / params 换成别的参数化。
    ablate_pos=True 时每次评测另报一份位置特征置零的统计。"""
    attention = attention or bind_attention
    params = params if params is not None else (
        list(model.binder.parameters()) + ([model.pyramid.field_encode.weight] if train_field_encode else []))
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = len(batches)
    history = []

    def evaluate(tag, step_no, loss=None):
        row = dict(step=step_no, tag=tag, train_loss=loss)
        for name, items in eval_sets.items():
            row[name] = mass_stats(model, items, attention)
            if ablate_pos:
                row[name + "_nopos"] = mass_stats(model, items, attention, pos=False)
        history.append(row)
        log("B1 " + json.dumps(row, ensure_ascii=False))

    evaluate("init", 0)
    skipped = 0
    for i, batch in enumerate(batches, 1):
        lr_i = lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (1 - i / total))))
        for group in optimizer.param_groups:
            group["lr"] = lr_i
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for item in batch:
            if not has_bind_target(item):          # 没有带跨度的字段：本题对绑定损失没有贡献
                skipped += 1
                continue
            att = attention(model, item)
            item_loss_value = loss(item, att.mean(0), att)
            (item_loss_value / len(batch)).backward()
            loss_sum += float(item_loss_value.detach()) / len(batch)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if i % eval_every == 0 or i == total:
            evaluate("train", i, round(loss_sum, 4))
    for row in history:
        row["items_without_target"] = skipped
    return history


# ---------------------------------------------------------------- 诊断
def cos(a, b):
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def rel(a, b):
    """相对距离：差的范数 / 两向量平均范数。等范数时 = sqrt(2·(1 − cos))。"""
    return float((a - b).norm() / (0.5 * (a.norm() + b.norm())))


def summarize(xs):
    if not xs:
        return dict(n=0)
    xs = sorted(xs)
    return dict(n=len(xs), p10=round(xs[int(0.10 * len(xs))], 4), p50=round(xs[len(xs) // 2], 4),
                p90=round(xs[min(len(xs) - 1, int(0.90 * len(xs)))], 4), mean=round(sum(xs) / len(xs), 4))


@torch.inference_mode()
def mass_stats(model, items, attention=None, pos=True):
    """绑定是否形成的速览（抄写类字段，均值）：跨度质量、首 token 质量、归一化熵、均匀基线、
    argmax 落在跨度内的比例、"自己的跨度 vs 其他字段的跨度"份额。"""
    attention = attention or bind_attention
    mass, first, ent, base, hit, share = [], [], [], [], [], []
    for it in items:
        att = attention(model, it, pos).mean(0)
        spans = list(spanned(it, len(att)))
        for i, positions in spans:
            if action_of(it, it["schema_fields"][i]) != "base_copy":
                continue
            p = att[i]
            idx = torch.tensor(positions, device=p.device)
            own = float(p[idx].sum())
            others = [x for j, pos_ in spans if j != i for x in pos_ if x not in set(positions)]
            mass.append(own)
            first.append(float(p[idx[0]]))
            ent.append(float(-(p.clamp_min(1e-12) * p.clamp_min(1e-12).log()).sum() / math.log(len(p))))
            base.append(len(positions) / len(p))
            hit.append(float(int(p.argmax()) in set(positions)))
            if others:
                share.append(own / (own + float(p[others].sum()) + 1e-9))
    if not mass:
        return dict(n=0)
    mean = lambda xs: round(sum(xs) / len(xs), 4)
    return dict(n=len(mass), mass=mean(mass), first=mean(first), entropy=mean(ent), uniform=mean(base),
                argmax_in_span=mean(hit), own_share_among_spans=mean(share) if share else None)


@torch.inference_mode()
def states_table(model, items):
    """逐题 composer 状态（CPU float64），用当前装在 local 上的 composer。"""
    hard = getattr(model, "_arm", "") == "experts"
    return {it["query_id"]: local.composer(model, it, hard)[0].double().cpu() for it in items}


def schema_pairs(items):
    """同家族、schema 字段序列相同的相邻题（X 模式与跨题余弦用）。"""
    by_fam = collections.defaultdict(list)
    for it in items:
        by_fam[it["family_id"]].append(it)
    pair = {}
    for its in by_fam.values():
        for k, it in enumerate(its):
            other = its[(k + 1) % len(its)]
            if other is not it and other["schema_fields"] == it["schema_fields"]:
                pair[it["query_id"]] = other["query_id"]
    return pair


@torch.inference_mode()
def binding_stats(model, items):
    """与 i1_state_diag.py / i1_state_diag2.py 同一组指标。原 composer（I1 基线）没有逐头注意力与 parts，
    相应指标为空。"""
    S = collections.defaultdict(list)
    norms = torch.zeros(4, dtype=torch.float64)
    table = {}
    hard = getattr(model, "_arm", "") == "experts"
    n_fields = 0
    for it in items:
        cs, aux = local.composer(model, it, hard)
        cs64 = cs.double().cpu()
        table[it["query_id"]] = cs64
        n_fields += len(cs)
        att, heads, parts = aux["attention"], aux.get("attention_heads"), aux.get("parts")
        cls = classes_of(it)
        if parts:
            sp, st = parts["spec"].double().cpu(), parts["states"].double().cpu()
            for a in range(len(sp)):
                for b in range(a + 1, len(sp)):
                    S["spec_cos"].append(cos(sp[a], sp[b]))
                    S["spec_rel_dist"].append(rel(sp[a], sp[b]))
                    S["field_encode_cos"].append(cos(st[a], st[b]))
                    S["field_encode_rel_dist"].append(rel(st[a], st[b]))
            norms += torch.stack([parts["states"].norm(dim=-1), parts["read"].norm(dim=-1),
                                  (cs - parts["states"] - parts["read"]).norm(dim=-1), cs.norm(dim=-1)]
                                 ).double().cpu().sum(1)                        # (4, 字段数) → 四个分量的范数和
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                S["within_cos_" + ("sameclass" if cls[a] == cls[b] else "diffclass")].append(cos(cs64[a], cs64[b]))
                S["within_rel_dist"].append(rel(cs64[a], cs64[b]))
        spans = {i: it["span_positions"].get(f) for i, f in enumerate(it["schema_fields"])}
        labeled = [i for i, pos in spans.items() if pos]
        n_req = att.shape[1]
        att64 = att.double().cpu()
        for i, pos in spans.items():
            if not pos:
                continue
            idx = torch.tensor(pos, device=att.device)
            own = att[i, idx].sum()
            kind = "copy" if action_of(it, it["schema_fields"][i]) == "base_copy" else "other"
            others = [x for j, p in spans.items() if j != i and p for x in p if x not in set(pos)]
            other = att[i, torch.tensor(others, device=att.device, dtype=torch.long)].sum() if others \
                else att.new_zeros(())
            p = att[i].clamp_min(1e-12)
            S["mass"].append(float(own))
            S["first_mass"].append(float(att[i, idx[0]]))
            S[f"mass_{kind}"].append(float(own))
            S["uniform_baseline"].append(len(pos) / n_req)
            S[f"uniform_baseline_{kind}"].append(len(pos) / n_req)
            S["max_weight"].append(float(att[i].max()))
            S["norm_entropy"].append(float(-(p * p.log()).sum() / math.log(n_req)))
            S["argmax_in_span"].append(float(int(att[i].argmax()) in set(pos)))
            if others:
                S["own_share_among_spans"].append(float(own / (own + other + 1e-9)))
            if heads is not None:
                per_head = heads[:, i, idx].sum(-1)
                S["head_mass_mean"].append(float(per_head.mean()))
                S["head_mass_max"].append(float(per_head.max()))
                S["heads_mass_gt_half"].append(float((per_head > 0.5).float().mean()))
        if len(labeled) >= 2:
            if heads is not None:
                for h in range(heads.shape[0]):
                    tops = [int(heads[h, i].argmax()) for i in labeled]
                    S["heads_all_fields_same_argmax"].append(float(len(set(tops)) == 1))
            for a in range(len(labeled)):
                for b in range(a + 1, len(labeled)):
                    S["att_cos_across_fields"].append(cos(att64[labeled[a]], att64[labeled[b]]))
                    if heads is not None:
                        for h in range(heads.shape[0]):
                            S["att_cos_across_fields_per_head"].append(
                                cos(heads[h, labeled[a]].double().cpu(), heads[h, labeled[b]].double().cpu()))
    pair = schema_pairs(items)
    for q, o in pair.items():
        for a in range(len(table[q])):
            S["cross_state_cos"].append(cos(table[q][a], table[o][a]))
            S["cross_state_rel_dist"].append(rel(table[q][a], table[o][a]))
    out = {k: summarize(v) for k, v in sorted(S.items())}
    out["norms_per_field"] = ({n: round(float(norms[i]) / n_fields, 4) for i, n in enumerate(COMPONENTS)}
                              if float(norms.sum()) > 0 else {})
    res = dict(items=len(items), fields=n_fields, items_with_schema_pair=len(pair), stats=out)
    if local.composer is composer and getattr(model, "binder", None) is not None:
        res["copy_fields"] = dict(                    # 装着 D4 composer：位置特征消融（绑定靠内容还是位置先验）
            with_pos=mass_stats(model, items), without_pos=mass_stats(model, items, pos=False),
            tau=round(float(model.binder.log_tau.exp()), 4))
    return res


def sensitivity(model, tok, dev, sample, table, pair):
    """金标路径上把状态换成 P/X/M/G 后的逐位比较（与 i1_state_diag.py 相同的口径；只用当前 composer 的输出）。
    M / G 的均值状态取自 dev 全部字段，比较在 sample 上进行。"""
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
    hard = getattr(model, "_arm", "") == "experts"
    local.composer = patched
    try:
        with torch.inference_mode():
            for it in sample:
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
                    gold_ids = it["answer_ids"]
                    if mode == "L":
                        base, base_arg = logits, arg
                        rec["n_state"], rec["n_other"] = sum(fs), len(fs) - sum(fs)
                        rec["gold_hit_L"] = sum(1 for a, g, f in zip(arg, gold_ids, fs) if f and a == g)
                        rec["slots"] = [[tok.decode([g])] for a, g, f in zip(arg, gold_ids, fs) if f]
                        continue
                    p = base.softmax(-1)
                    kl = (p * (F.log_softmax(base, -1) - F.log_softmax(logits, -1))).sum(-1).tolist()
                    conf = p.max(-1).values.tolist()
                    r = dict(kl=[], conf_at_disagree=[], hit=0, other_disagree=0)
                    si = 0
                    for j, f in enumerate(fs):
                        if f:
                            r["kl"].append(kl[j])
                            r["hit"] += int(arg[j] == gold_ids[j])
                            rec["slots"][si].append(tok.decode([arg[j]]))
                            if arg[j] != base_arg[j]:
                                r["conf_at_disagree"].append(conf[j])
                            si += 1
                        else:
                            r["other_disagree"] += int(arg[j] != base_arg[j])
                    rec["modes"][mode] = r
                out.append(rec)
    finally:
        local.composer = ORIG
    return out


def aggregate_sensitivity(rows, focus="euclidean_distance"):
    """各替换模式的状态位 argmax 改变率与金标命中变化；Δhit 以同一子集上的 L 为准。"""
    agg = {}
    for fam, name in ((None, "all"), (focus, "focus")):
        sub = [r for r in rows if fam is None or r["family"] == fam]
        agg[f"{name}_L"] = dict(items=len(sub), state=sum(r["n_state"] for r in sub),
                                gold_hit=sum(r["gold_hit_L"] for r in sub))
        for mode in MODES:
            a = collections.Counter()
            for r in sub:
                if mode in r["modes"]:
                    m = r["modes"][mode]
                    a["state"] += len(m["kl"]); a["hit"] += m["hit"]; a["kl"] += sum(m["kl"]); a["hit_L"] += r["gold_hit_L"]
                    a["dis"] += len(m["conf_at_disagree"]); a["conf"] += sum(m["conf_at_disagree"])
                    a["other"] += r["n_other"]; a["other_dis"] += m["other_disagree"]
                    a["items"] += 1; a["items_hit_change"] += int(m["hit"] != r["gold_hit_L"])
            if a["state"]:
                agg[f"{name}_{mode}"] = dict(
                    items=a["items"], state_positions=a["state"], argmax_disagree=a["dis"],
                    disagree_rate=round(a["dis"] / a["state"], 4), mean_kl=round(a["kl"] / a["state"], 6),
                    gold_hit=a["hit"], gold_hit_L=a["hit_L"], delta_hit=a["hit"] - a["hit_L"],
                    conf_at_disagree=round(a["conf"] / a["dis"], 4) if a["dis"] else None,
                    other_positions=a["other"], other_disagree=a["other_dis"],
                    items_gold_hit_changed=a["items_hit_change"])
    return agg
