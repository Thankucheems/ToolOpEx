"""D5 的路由器：读基座在冒号 token 位置（写完冒号、还没写值的那一步）的最后一层隐状态，线性头三选一。

训练特征来自 teacher forcing 的前向（与 b0.answer_logits 同一切法），每条对应金标答案里一个顶层 schema 字段；
推理时 delegate.decode 在冒号事件处把冒号 token 喂进模型，交给 decide() 的是同一个位置的隐状态（测试逐条比对）。
标签：自然数据用规则标注器给出的操作类别（非靶子类别一律记 0 = 不交），构造数据按构造即知。
"""
import random

import torch
from torch import nn
from torch.nn import functional as F

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_local import layout
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_local import layout


@torch.inference_mode()
def colon_states(model, items, tok):
    """[(冒号位置的隐状态, 字段下标, 题下标)]，float32，在 CPU 上。"""
    emb = model.get_input_embeddings()
    device = emb.weight.device
    out = []
    for ii, item in enumerate(items):
        slots = layout.colon_slots(item, tok)
        if not slots:
            continue
        prompt = torch.tensor(item["prompt_ids"], device=device)
        answer = torch.tensor(item["answer_ids"][:-1], device=device)
        hidden = model.model(inputs_embeds=torch.cat([emb(prompt)[None], emb(answer)[None]], 1),
                             use_cache=False).last_hidden_state[0]
        start = len(item["prompt_ids"])
        out += [(hidden[start + t].float().cpu(), s, ii) for t, s in slots]
    return out


class Router(nn.Module):
    """标准化后的线性头。mu / sd 取自训练特征。"""
    def __init__(self, hidden, n):
        super().__init__()
        self.head = nn.Linear(hidden, n)
        self.register_buffer("mu", torch.zeros(hidden))
        self.register_buffer("sd", torch.ones(hidden))

    def forward(self, h):
        return self.head((h - self.mu) / self.sd)


def fit(states, n, seed=20270212, epochs=5, lr=1e-3, size=512):
    """states = [(隐状态, 类别)]。类别加权取频率的平方根分之一（介于不加权与完全平衡之间），
    再由阈值在验证集上定取舍。返回 (路由器, 逐轮损失)。"""
    X = torch.stack([h for h, _ in states])
    y = torch.tensor([c for _, c in states])
    router = Router(X.shape[1], n)
    router.mu.copy_(X.mean(0))
    router.sd.copy_(X.std(0) + 1e-6)
    counts = torch.bincount(y, minlength=n).float().clamp(min=1)
    root = counts.sqrt()                                  # 每个类别的总权重与 sqrt(该类条数) 成正比
    weight = len(y) / (root.sum() * root)
    optimizer = torch.optim.Adam(router.parameters(), lr=lr)
    rng = random.Random(seed)
    order = list(range(len(y)))
    log = []
    for epoch in range(epochs):
        rng.shuffle(order)
        total = 0.0
        for lo in range(0, len(order), size):
            idx = torch.tensor(order[lo:lo + size])
            loss = F.cross_entropy(router(X[idx]), y[idx], weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        log.append(dict(epoch=epoch + 1, loss=total / len(order)))
    return router, log


def decide_with(router, tau=0.0):
    """返回 decide(slot, hidden) → key（k = 第 k 个专家；None = 不交，与 delegate.decode 的约定一致）。
    最大类是"不交"、或它的概率不足 tau 时不交。"""
    router.eval()

    @torch.inference_mode()
    def decide(slot, hidden):
        prob = router(hidden.to(router.head.weight.device)[None]).softmax(-1)[0]
        k = int(prob.argmax(-1))
        return k if k and float(prob[k]) >= tau else None
    return decide


@torch.inference_mode()
def probabilities(router, states):
    """[(隐状态, ...)] → 每条的类别概率（CPU）。"""
    return [router(h.to(router.head.weight.device)[None]).softmax(-1)[0].cpu() for h, *_ in states]
