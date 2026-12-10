"""I1 字段局部条件前缀：序列布局的纯 Python 规则（不依赖 torch）。

答案文本 answer = json.dumps(金标)，token 化为 a_0..a_{n-1}（末位 EOS）。
对每个属于 schema 的顶层金标字段 f：找到其 `"f":` 的冒号字符所在的 token（"冒号 token"），
把 f 的 composer 状态向量作为输入序列里的一个额外位置，紧插在该 token 之后。

训练（teacher forcing）与推理（逐步注入）共用这里的同一条规则，保证布局奇偶：
  * 位置   pos(a_0)=P（prompt 长度）；若 a_t 后插状态，pos(state)=pos(a_t)+1，pos(a_{t+1})=pos(a_t)+2。
  * 预测   hidden[pos(a_t)] 预测 a_{t+1}；若 a_t 是冒号 token，则该位置的 logits 弃用（不计损失、
    推理时也不用），改由 hidden[pos(state)] 预测 a_{t+1}——首个值 token 只能从"读过状态"的位置预测，
    模型若要用到状态里的信息，就必须学会从该位置读。

字节与偏移：Llama-3 tokenizer 的 offset_mapping 是零宽的 (start, start)；顶层键的识别在 UTF-8 字节
缓冲上进行（结构字符均为单字节，不会落在多字节序列内部），因此对生成中的残缺多字节字符稳健。
"""
import json


def byte_inverse():
    """GPT-2/Llama-3 byte-level BPE 的 bytes→unicode 映射的逆映射。"""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(tok):
    """token id → 原始 UTF-8 字节串（词表长度）。"""
    inv = byte_inverse()
    vocab = tok.get_vocab()
    added = {int(i): t for i, t in (getattr(tok, "added_tokens_decoder", {}) or {}).items()}
    out = [b""] * (max(vocab.values()) + 1)
    for s, i in vocab.items():
        if i in added:
            out[i] = added[i].content.encode("utf-8")
            continue
        try:
            out[i] = bytes(inv[ch] for ch in s)
        except KeyError:
            out[i] = tok.decode([i]).encode("utf-8")
    return out


def top_level_keys(buf):
    """扫描 JSON 对象文本（可为生成中的前缀字节串），仅返回顶层键：[(key, colon)]。

    colon 为冒号的字节下标；None 表示键名已闭合但冒号尚未出现。
    """
    out = []
    depth, i, n = 0, 0, len(buf)
    while i < n:
        c = buf[i:i + 1]
        if c in (b"{", b"["):
            depth += 1
        elif c in (b"}", b"]"):
            depth -= 1
        elif c == b'"':
            j = i + 1
            while j < n:
                if buf[j:j + 1] == b"\\":
                    j += 2
                    continue
                if buf[j:j + 1] == b'"':
                    break
                j += 1
            if j >= n:
                break                                   # 字符串未闭合
            if depth == 1:
                k = j + 1
                while k < n and buf[k:k + 1] in (b" ", b"\t", b"\r", b"\n"):
                    k += 1
                if k < n and buf[k:k + 1] == b":":
                    out.append((_key(buf[i:j + 1]), k))
                elif k >= n:
                    out.append((_key(buf[i:j + 1]), None))
            i = j + 1
            continue
        i += 1
    return out


def _key(quoted):
    try:
        return json.loads(quoted.decode("utf-8"))
    except Exception:
        return quoted[1:-1].decode("utf-8", "replace")


def colon_slots(item, tok):
    """训练侧：[(t, s)]——答案 token 下标 t（其字节跨度含该字段冒号）、字段在 schema_fields 中的下标 s。"""
    text = item["answer"]
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if ids != item["answer_ids"][:len(ids)]:
        raise ValueError("answer tokenisation mismatch")
    bstarts = [len(text[:a].encode("utf-8")) for a, _ in enc["offset_mapping"]] + [len(text.encode("utf-8"))]
    buf = text.encode("utf-8")
    schema = item["schema_fields"]
    slots = []
    for key, colon in top_level_keys(buf):
        if colon is None or key not in schema:
            continue
        slots.append((max(i for i in range(len(ids)) if bstarts[i] <= colon), schema.index(key)))
    return slots


def next_slot(prev_len, buf, schema_fields):
    """推理侧：最新 token 是否完成了某个顶层键的冒号。

    返回 None（无事件）/ -1（键不在 schema 中，不注入）/ s（注入 schema_fields[s] 的状态）。
    prev_len 为追加最新 token 之前的缓冲长度（字节）。
    """
    keys = top_level_keys(buf)
    if not keys:
        return None
    key, colon = keys[-1]
    if colon is None or colon < prev_len:
        return None
    return schema_fields.index(key) if key in schema_fields else -1


def layout(n, slots):
    """n 个答案 token（含 EOS）、slots=[(t, s)] → (seq, pred)。

    seq ：prompt 之后的输入序列，元素为 ("t", 答案 token 下标) 或 ("s", schema 字段下标)，不含 a_{n-1}；
    pred：长度 n，pred[j] 为预测 a_j 的输入位置（相对 prompt 之后的计数；-1 表示 prompt 的最后一个位置）。
    """
    after = dict(slots)
    seq, pred = [], [-1]
    for t in range(n - 1):
        pos = len(seq)
        seq.append(("t", t))
        if t in after:
            pred.append(pos + 1)
            seq.append(("s", after[t]))
        else:
            pred.append(pos)
    return seq, pred
