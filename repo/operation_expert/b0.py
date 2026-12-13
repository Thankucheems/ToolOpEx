"""D5 基座 B0：干净的 q/v LoRA。

与冻结栈共用数据、批序、学习率日程和分词（由调用方传入 worker 模块 W），但不挂任何旁路：
输入只有 [提示词; 答案]，损失只有答案的交叉熵，可训练参数只有 q/v LoRA（rank 8）。
推理是没有前缀、没有复制混合的贪心解码。本模块不导入服务器专用的东西，本地可在小模型上测。
"""
import collections
import json
import math
import time

import torch
from torch.nn import functional as F


def lora_params(model):
    return [p for layer in model.model.layers for n in ("q_proj", "v_proj")
            for p in getattr(layer.self_attn, n).parameters()]


def freeze_everything_else(model):
    """只有 q/v LoRA 可训练；其余（含模型上挂着的任何旁路）全部冻结。"""
    for p in model.parameters():
        p.requires_grad_(False)
    for p in lora_params(model):
        p.requires_grad_(True)
    return [p for p in lora_params(model) if p.requires_grad]


def lora_state(model):
    return {f"{li}.{name}.{ab}": getattr(getattr(layer.self_attn, name), ab).detach().cpu().clone()
            for li, layer in enumerate(model.model.layers) for name in ("q_proj", "v_proj") for ab in ("a", "b")}


def _proj(model, key):
    """key = "层号.q_proj|v_proj.a|b" → 模型上的那个参数。"""
    li, name, ab = key.split(".")
    return getattr(getattr(model.model.layers[int(li)].self_attn, name), ab)


def load_lora(model, state):
    """原地拷贝（与冻结 worker 的 load_lora 同格式），分派写值时也用它切换 LoRA。"""
    with torch.no_grad():
        for key, value in state.items():
            target = _proj(model, key)
            target.copy_(value.to(target.device, target.dtype))


def set_lora(model, state):
    """把模型的 LoRA 换成 state。形状相同就原地拷贝；秩不同就替换参数对象（只在推理前换秩时用，
    且要在 inference_mode 之外调用：推理模式里建出来的张量之后不能再训练）。"""
    if all(tuple(_proj(model, key).shape) == tuple(value.shape) for key, value in state.items()):
        return load_lora(model, state)
    for key, value in state.items():
        target = _proj(model, key)
        owner = getattr(model.model.layers[int(key.split(".")[0])].self_attn, key.split(".")[1])
        setattr(owner, key.split(".")[2], torch.nn.Parameter(value.to(target.device, target.dtype)))


def expand_state(state, rank, seed=20261121):
    """秩 r 的 LoRA 状态 → 秩 rank（rank ≥ r）：a 补随机行（尺度同初始的均匀界），b 补零列。
    新增的秩乘的是零，所以扩秩后的模型与原来等价（S1 扩到 16、P1 扩到 24 都从这里出发）。"""
    out = {}
    g = torch.Generator().manual_seed(seed)
    for key, value in state.items():
        ab = key.split(".")[2]
        r = value.shape[0] if ab == "a" else value.shape[1]
        if r == rank:
            out[key] = value.clone()
        elif ab == "a":
            extra = torch.rand(rank - r, value.shape[1], generator=g) * 2 - 1
            out[key] = torch.cat([value, (extra / math.sqrt(value.shape[1])).to(value.dtype)], 0)
        else:
            out[key] = torch.cat([value, value.new_zeros(value.shape[0], rank - r)], 1)
    return out


def answer_logits(model, item):
    """teacher forcing：一次前向 [提示词; 答案（去掉末位）]，返回预测各答案 token 的 logits。
    切法与冻结栈的 build_inputs 相同：start 是第一个答案 token 的位置，从 start - 1 取到末尾。"""
    emb = model.get_input_embeddings()
    device = emb.weight.device
    prompt = torch.tensor(item["prompt_ids"], device=device)
    answer = torch.tensor(item["answer_ids"][:-1], device=device)
    inputs = torch.cat([emb(prompt)[None], emb(answer)[None]], 1)
    hidden = model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    start = inputs.shape[1] - answer.shape[0]
    return model.lm_head(hidden[0, start - 1:]).float()


def step(model, optimizer, batch, deadline):
    optimizer.zero_grad(set_to_none=True)
    ce, n = 0.0, 0
    for item in batch:
        if time.monotonic() > deadline:
            raise TimeoutError("training_deadline")
        device = next(model.parameters()).device
        loss = F.cross_entropy(answer_logits(model, item), torch.tensor(item["answer_ids"], device=device))
        (loss / len(batch)).backward()
        ce += float(loss.detach())
        n += 1
    params = [p for p in lora_params(model) if p.requires_grad]
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
    if not math.isfinite(norm) or not math.isfinite(ce) or norm <= 0:
        raise RuntimeError("invalid_training_gradient")
    optimizer.step()
    return dict(items=len(batch), ce=ce / n, grad_norm=norm)


def train_loop(W, model, tok, optimizer, train, val, out, seed, deadline, max_steps=0):
    """批序、学习率日程、四分之一处的检查点与验证，都与冻结栈的 worker.train_loop 相同。"""
    batches = W.schedule(train, seed)
    if max_steps:
        batches = batches[:max_steps]
    total = len(batches)
    checkpoints = {total * i // 4 for i in range(1, 5)}
    validation_log = []
    started = time.monotonic()
    model.train()
    with open(out / "UPDATES.jsonl", "w", encoding="utf-8") as log:
        for i, batch in enumerate(batches, 1):
            lr = W.lr_at(i, total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            row = step(model, optimizer, batch, deadline)
            row.update(step=i, lr=lr, seconds=time.monotonic() - started)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if i in checkpoints:
                path = out / (f"checkpoint_{i:05d}.pt" if i != total else "checkpoint_final.pt")
                torch.save(dict(lora=lora_state(model), step=i, seed=seed), path)
                model.eval()
                score, n, macro = W.validate(model, tok, val)
                validation_log.append(dict(step=i, semantic=score, class_macro=macro, n=n))
                json.dump(validation_log, open(out / "VALIDATION.json", "w", encoding="utf-8"))
                model.train()
    return dict(steps=total, seed=seed, validation=validation_log, seconds=time.monotonic() - started)


@torch.inference_mode()
def greedy(model, tok, item, max_tokens, choose=None):
    """没有前缀、没有复制混合的贪心解码（KV 缓存）。choose(step, logits) -> token_id 供测试强制金标路径。"""
    emb = model.get_input_embeddings()
    device = emb.weight.device
    x = emb(torch.tensor(item["prompt_ids"], device=device))[None]
    mask = torch.ones((1, x.shape[1]), device=device, dtype=torch.long)
    past = None
    gen = []
    for _ in range(max_tokens):
        result = model.model(inputs_embeds=x, attention_mask=mask, past_key_values=past, use_cache=True,
                             return_dict=True)
        past = result.past_key_values
        logits = model.lm_head(result.last_hidden_state[:, -1]).float()
        token = int(choose(len(gen), logits[0])) if choose is not None else int(logits.argmax(-1))
        gen.append(token)
        if token == tok.eos_token_id:
            break
        x = emb(torch.tensor([[token]], device=device))
        mask = F.pad(mask, (0, 1), value=1)
    ended = bool(gen) and gen[-1] == tok.eos_token_id
    return dict(text=tok.decode(gen[:-1] if ended else gen, skip_special_tokens=False), terminated=ended,
                output_tokens=len(gen), ids=list(gen))


@torch.inference_mode()
def evaluate(S2, model, tok, items, path, deadline, max_tokens):
    """逐题生成并按 v2.1 评分；输出格式与 I1 / D4 的 *_DEV.jsonl 相同（text 不截断）。"""
    totals = collections.Counter()
    with open(path, "w", encoding="utf-8") as fo:
        for it in items:
            if time.monotonic() > deadline:
                raise TimeoutError("evaluation_deadline")
            out = greedy(model, tok, it, max_tokens)
            res = S2.evaluate(out["text"], json.loads(it["answer"]), it["schema_params"])
            totals.update(n=1, valid=bool(res["valid"]), semantic=bool(res["semantic"]), strict=bool(res["strict"]))
            fo.write(json.dumps(dict(query_id=it["query_id"], family_id=it["family_id"], text=out["text"],
                                     terminated=out["terminated"], tokens=out["output_tokens"], result=res),
                                ensure_ascii=False) + "\n")
            fo.flush()
    return dict(totals)
