"""D5 的分派解码：基座逐步写调用，写完某个顶层字段的冒号时问一次路由器，要交就换 LoRA 让写值模块把这一格写完。

与 I1 的 decode 同一套逐步前向（KV 缓存、注意力掩码、layout.next_slot 的冒号检测），区别只有三处：
  * decide=None 时就是 b0.greedy（测试里逐 token 比对）；
  * decide 返回 key 时：先把冒号 token 喂进去（训练侧 router.colon_states 取的正是这个位置的隐状态，
    交给 decide），再调 write(key, slot) 得到值 token——写值模块在一个新的上下文里生成，不碰主序列的
    缓存——把它们一起喂给基座，由基座接着写后面的内容（字符串值的收尾引号也由基座写，见 writer.value_text）；
  * decide 返回 None 时冒号 token 同样已被喂进去，由基座照常写。
路由器只看请求、工具说明和已经生成的内容；金标路由（D0 / S1 / E-gold）是调用方用标准答案类别构造的 decide，属于诊断。
"""
import json

import torch

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_local import layout
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_local import layout
from . import b0, writer


@torch.inference_mode()
def decode(model, tok, item, max_tokens, decide=None, write=None, tbytes=None, choose=None):
    """decide(slot, hidden) → key 或 None；write(key, slot) → 值 token 列表（不含结束符）。
    choose(step, logits) → token_id 供测试强制金标路径（缺省贪心）。events 记录每次冒号事件的判断。"""
    emb = model.get_input_embeddings()
    device = emb.weight.device
    tbytes = tbytes or layout.token_bytes(tok)
    schema = item["schema_fields"]
    eos = tok.eos_token_id
    x = emb(torch.tensor(item["prompt_ids"], device=device))[None]
    past, length = None, 0                  # length = 主序列到目前为止的长度（缓存里已有的 + 这次喂进去的）

    def forward(x_in):
        """一次可以喂一个 token，也可以一次喂一串（专家写出的值 token）。掩码全 1，长度与缓存 + 新输入对齐。"""
        nonlocal past, length
        length += x_in.shape[1]
        result = model.model(inputs_embeds=x_in, attention_mask=torch.ones((1, length), device=device, dtype=torch.long),
                             past_key_values=past, use_cache=True, return_dict=True)
        past = result.past_key_values
        return result.last_hidden_state[:, -1]

    gen, events = [], []
    buf, prev_len, fresh = bytearray(), 0, True
    ended = False
    while len(gen) < max_tokens:
        if fresh:
            hidden_t = forward(x)
            fresh = False
        logits = model.lm_head(hidden_t).float()
        token = int(choose(len(gen), logits[0])) if choose is not None else int(logits.argmax(-1))
        gen.append(token)
        if token == eos:
            ended = True
            break
        x = emb(torch.tensor([[token]], device=device))
        fresh = True
        if decide is None:
            continue
        buf += tbytes[token]
        slot = layout.next_slot(prev_len, bytes(buf), schema)
        prev_len = len(buf)
        if slot is None or slot < 0:
            continue
        hidden_t = forward(x)                                # 冒号 token 自己的位置
        fresh = False
        key = decide(slot, hidden_t[0])
        events.append(dict(slot=slot, field=schema[slot], key=key))
        if key is None or write is None:
            continue
        ids = list(write(key, slot))
        events[-1]["tokens"] = len(ids)
        if ids:
            gen.extend(ids)                                   # 值 token 也是输出的一部分（文本与 token 数都算）
            x = emb(torch.tensor([ids], device=device))
            fresh = True
            buf += b"".join(tbytes[t] for t in ids)
            prev_len = len(buf)
    return dict(text=tok.decode(gen[:-1] if ended else gen, skip_special_tokens=False), terminated=ended,
                output_tokens=len(gen), events=events, ids=list(gen))


@torch.inference_mode()
def oracle_check(model, tok, items, tbytes):
    """拼接自检（评测前跑一次）：金标路径上把每个标量字段都交给"金标写值模块"（返回完整调用里落在值范围内的 token），
    拼出来的 token 序列必须与金标答案逐 token 相同。依赖服务器端的分词，所以放在服务器上跑。返回检查的字段数。"""
    checked = 0
    for it in items:
        values = json.loads(it["answer"])
        if len(it["answer_ids"]) < 2 or it["answer_ids"][-1] != tok.eos_token_id:
            continue

        def want(slot, hidden, values=values, it=it):
            field = it["schema_fields"][slot]
            return "gold" if field in values and writer.scalar(values[field]) else None

        def write(key, slot, it=it):
            return writer.inline_ids(it, it["schema_fields"][slot], tok) or []

        res = decode(model, tok, it, len(it["answer_ids"]), decide=want, write=write, tbytes=tbytes,
                     choose=lambda step, logits, it=it: it["answer_ids"][step])
        checked += sum(1 for e in res["events"] if e["key"])
        if res["ids"] != it["answer_ids"]:
            raise AssertionError(f"拼接自检失败 {it['query_id']}: {res['text']!r} != {it['answer']!r}")
    return checked


def prompts_of(item, tok):
    """{字段下标: 写值提示词的 token}，分派解码时按 slot 取用。"""
    return {s: tok(writer.prompt_of(item, field), add_special_tokens=False)["input_ids"]
            for s, field in enumerate(item["schema_fields"])}


class Writers:
    """分派写值时切换 LoRA。states = {key: LoRA 状态}，None 表示用基座自己的 LoRA（D0 / 关掉）。
    每次写值：换成 key 的 LoRA → 在新的上下文里生成到结束符 → 换回基座的 LoRA。
    要在模型装着基座 LoRA 时、inference_mode 之外构造（基座状态取自当时的模型）。"""
    def __init__(self, model, tok, states, prompts, max_tokens=writer.MAX_TOKENS, base=None):
        """base：基座的 LoRA 状态（逐题新建本对象时传入，免得每题都从模型上克隆一次）；缺省取自当时的模型。"""
        device = model.get_input_embeddings().weight.device
        self.model, self.tok, self.prompts, self.max_tokens = model, tok, prompts, max_tokens
        self.states = {k: (None if s is None else {a: v.to(device) for a, v in s.items()}) for k, s in states.items()}
        self.base = None
        if any(s is not None for s in states.values()):
            self.base = {a: v.to(device) for a, v in (base if base is not None else b0.lora_state(model)).items()}

    def __call__(self, key, slot):
        state = self.states[key]
        if state is not None:
            b0.load_lora(self.model, state)
        out = b0.greedy(self.model, self.tok, dict(prompt_ids=self.prompts[slot]), self.max_tokens)
        if state is not None:
            b0.load_lora(self.model, self.base)
        return out["ids"][:-1] if out["terminated"] else list(out["ids"])
