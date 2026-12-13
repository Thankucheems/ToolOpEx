"""D5 的"写值"任务：专家 E_1 / E_2、同预算共享模块 S1、只拆任务的 D0 都走这里。

写值提示词 = 现有提示词模板的四个部分（工具名、工具说明、全部参数、请求）+ 一行指令，指明要写哪个参数；
答案 = " " + 该字段值的 JSON 文本 + 结束符（字符串值不含收尾引号，见 value_text）。前导空格与完整调用一致
（完整调用的答案是 json.dumps，冒号后面紧跟一个空格），专家写出的 token 可以原样喂回基座（delegate.py）。
少数字符串值的最后一段标点在完整调用里与收尾引号合并成一个 token（如 `."}`），那时专家写出的末 token 与
完整调用里的不同，由基座接着写收尾；inline_ok 统计这种情况的比例（服务器端自检）。
本模块不导入服务器专用的东西，本地可在小模型上测。
"""
import collections
import json
import math
import random
import time

import torch

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_pyramid import items as ITEMS
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_pyramid import items as ITEMS
from . import b0

TAIL = "\nJSON:"
INSTRUCTION = 'Write only the value of the parameter "{field}" as JSON.'
SIZE, EPOCHS, MAX_TOKENS = 16, 4, 48


def scalar(value):
    return value is None or isinstance(value, (int, float, str))


def value_text(value):
    """值范围的文本写法（前导空格 + 值的 JSON 文本；字符串不含收尾引号）。"""
    text = json.dumps(value, ensure_ascii=False)
    return " " + (text[:-1] if isinstance(value, str) else text)


def prompt_of(item, field):
    assert item["prompt"].endswith(TAIL)
    return item["prompt"][:-len(TAIL)] + "\n" + INSTRUCTION.format(field=field) + TAIL


def value_end(segment):
    """值在 segment（冒号之后到下一个键之前）里的结束字符位置：不含其后的逗号 / 右括号，字符串不含收尾引号。"""
    i = 0
    while i < len(segment) and segment[i] == " ":
        i += 1
    if i >= len(segment):
        return i
    if segment[i] == '"':
        j = i + 1
        while j < len(segment) and segment[j] != '"':
            j += 2 if segment[j] == "\\" else 1
        return j
    j = i
    while j < len(segment) and segment[j] not in ",}]\n":
        j += 1
    return j


def inline_ids(item, field, tok):
    """完整调用里完全落在该字段值范围内的 token（不跨出值范围的那些）。依赖分词偏移，结果以服务器为准。
    None 表示答案里没有这个字段的键。训练与测试的金标拼接用它；写值样本的目标用的是文本规则 value_text。"""
    regions = ITEMS.answer_field_regions(item)
    if field not in regions:
        return None
    text = item["answer"]
    a, b = regions[field]
    i = a
    while i < b and text[i] == " ":
        i += 1
    j = value_end(text[i:b]) + i
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if enc["input_ids"] != item["answer_ids"][:len(enc["input_ids"])]:
        raise ValueError("answer tokenisation mismatch")
    starts = [len(text[:x].encode("utf-8")) for x, _ in enc["offset_mapping"]] + [len(text.encode("utf-8"))]
    start_byte, end_byte = len(text[:a].encode("utf-8")), len(text[:j].encode("utf-8"))
    return [t for k, t in enumerate(enc["input_ids"]) if start_byte <= starts[k] and starts[k + 1] <= end_byte]


def pair(row, field, tok, op=None):
    """一条写值样本（row 可以是原始数据行，也可以是冻结栈分词后的 item）。
    字段名与冻结栈的 item 相同（prompt_ids / answer_ids，末位 EOS），b0.step、b0.greedy 可直接用。"""
    item = row if "answer_ids" in row else ITEMS.tokenize_item(ITEMS.build_item(row, tok), tok)
    value = json.loads(item["answer"])[field]
    prompt_ids = tok(prompt_of(item, field), add_special_tokens=False)["input_ids"]
    return dict(query_id=item["query_id"], family_id=item["family_id"], field=field, value=value, op=op,
                prompt_ids=prompt_ids,
                answer_ids=tok(value_text(value), add_special_tokens=False)["input_ids"] + [tok.eos_token_id])


def inline_ok(item, field, tok):
    """文本规则的目标 token 是否恰是完整调用里冒号之后开头的那一段（拼接时逐 token 相同）。"""
    ids = inline_ids(item, field, tok)
    if ids is None:
        return None
    target = pair(item, field, tok)["answer_ids"][:-1]
    return ids[:len(target)] == target


def pairs_of(items, ops, tok):
    """写值样本：items 里金标中取值为标量、操作类别属于 ops 的字段（ops=None 表示全部类别）。op 记在样本上。
    返回 (样本列表, 因为取不到值 token 而跳过的字段数)。"""
    from . import profile as PF
    out, skipped = [], 0
    for item in items:
        for field in PF.scalar_fields(item):
            op = PF.op_of(item, field)
            if ops is not None and op not in ops:
                continue
            try:
                out.append(pair(item, field, tok, op=op))
            except ValueError:
                skipped += 1
    return out, skipped


def schedule(pairs, seed, epochs):
    order = list(range(len(pairs)))
    rng = random.Random(seed)
    flat = []
    for _ in range(epochs):
        rng.shuffle(order)
        flat += order
    return [[pairs[i] for i in flat[lo:lo + SIZE]] for lo in range(0, len(flat), SIZE)]


def lr_at(step, total, peak):
    warm = min(1.0, step / (0.05 * total)) if total else 1.0
    return peak * warm * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * step / total)))


def train(model, pairs, seed, peak, epochs, out=None, deadline=math.inf):
    """只用 b0.step（值的交叉熵，梯度裁剪只作用于 LoRA）；固定步数的余弦日程、5% 预热，与基座同一形状。"""
    params = [p for p in b0.lora_params(model) if p.requires_grad]
    assert params, "没有可训练的 LoRA"
    optimizer = torch.optim.AdamW(params, lr=peak, weight_decay=0.01)
    batches = schedule(pairs, seed, epochs)
    started = time.monotonic()
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    log = open(out / "UPDATES.jsonl", "w", encoding="utf-8") if out else None
    try:
        model.train()
        for i, batch in enumerate(batches, 1):
            lr = lr_at(i, len(batches), peak)
            for group in optimizer.param_groups:
                group["lr"] = lr
            row = b0.step(model, optimizer, batch, deadline)
            if log:
                log.write(json.dumps(dict(row, step=i, lr=lr, seconds=round(time.monotonic() - started, 1))) + "\n")
                log.flush()
    finally:
        if log:
            log.close()
        model.eval()
    return dict(steps=len(batches), peak=peak, epochs=epochs, size=SIZE, pairs=len(pairs), seed=seed,
                rank=int(params[0].shape[0]), parameters=int(sum(p.numel() for p in params)),
                seconds=round(time.monotonic() - started, 1))


def parse_value(text, gold=None):
    """写值输出 → Python 值：去掉首尾空白后取第一个完整的 JSON 值。
    字符串值专家不写收尾引号：金标是字符串而输出没有收尾引号时补上再解析。
    值后面不许再有别的内容（写值的全部 token 都会拼进调用里，多一个字都会把调用弄坏），有则记为解析失败。"""
    s = text.strip()
    if gold is not None and isinstance(gold, str) and not s.endswith('"'):
        s += '"'
    try:
        value, end = json.JSONDecoder().raw_decode(s)
    except ValueError:
        return None
    return value if not s[end:].strip() else None


def correct(value, gold, S2):
    return value is not None and scalar(value) and S2.value_eq(value, gold)


@torch.inference_mode()
def accuracy(model, tok, S2, pairs, max_tokens=MAX_TOKENS, deadline=math.inf):
    """逐条写值并按 v2.1 的 value_eq 判对。返回 (汇总, 逐条记录)。"""
    total = collections.Counter()
    records = []
    for p in pairs:
        if time.monotonic() > deadline:
            raise TimeoutError("evaluation_deadline")
        out = b0.greedy(model, tok, p, max_tokens)
        value = parse_value(out["text"], p["value"])
        ok = correct(value, p["value"], S2)
        total.update(n=1, parsed=value is not None, correct=bool(ok), terminated=bool(out["terminated"]))
        records.append(dict(query_id=p["query_id"], family_id=p["family_id"], field=p["field"], op=p.get("op"),
                            gold=p["value"], text=out["text"], value=value, correct=bool(ok)))
    return dict(total), records
