"""Round8-P2 计划约束解码（FPVE 最小原型，现有 checkpoint，无训练）。

tokenizer-aware 字符级约束：键名/分隔符由计划强制（程序组装），值由 LM 自由生成。
掩码作用于 LM+copy 混合后的最终分布（LM logits 先置 -inf，copy 分布同掩码后重归一）。

计划模式：
  O  Oracle 计划：金标键、金标顺序，全部强制生成（补齐缺失字段）
  G  Oracle 许可集：金标键集合为允许键，模型自选顺序与子集（解码期版后置过滤）
接口：训练一致（experts 臂金标硬路由前缀 / shared 臂软门控前缀）。

启动自检（必须通过才生成）：金标路径放行断言 + 全词表掩码≡逐 token 引用检查的等价性断言。
用法：
  python plan_decode.py --selftest
  python plan_decode.py --smoke RUN --plan O --limit 40
  python plan_decode.py --run RUN --plan O|G
"""
import argparse
import collections
import hashlib
import json
import os
import random
import sys
import time

SERVER = "/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110"
MAX_TOKENS = 512


def bootstrap():
    if not os.path.exists(SERVER):
        root = "D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
        sys.path.insert(0, root + "/repo")
        from operation_pyramid import items as ITEMS, scoring as S
        return dict(ITEMS=ITEMS, S=S, runtime=None,
                    TOK="C:/Users/<USER>/.codex/tmp/zcode_takeover/llamatk",
                    DATA=root + "/data/CYCLE3_DATA", RUN=None)
    sys.path.insert(0, "/user_home/<SERVER_USER>/Project/PaperMaker")
    from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS, scoring as S, runtime
    from TokMem_OP8_composable_20261110.op_direct.common import MODEL
    return dict(ITEMS=ITEMS, S=S, runtime=runtime, TOK=MODEL,
                DATA=SERVER + "/runs/CYCLE3_DATA_V1", RUN=SERVER + "/runs/OP13_PYRAMID_V1")


# ---------------------------------------------------------------- vocabulary
def _inv():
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


def _pa(t):
    """值未开始（顶层）：返回 None(安全) / (终止符下标, 终止符属于值) / (-1, False)(必违例)。"""
    started = ins = False
    depth = 0
    esc = False
    for i, c in enumerate(t):
        if not started:
            if c.isspace():
                continue
            if c == '"':
                ins = started = True
                continue
            if c in "[{":
                depth = started = 1
                continue
            if c in ",}]":
                return (-1, False)
            started = True
            continue
        if ins:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                ins = False
                if depth == 0:
                    return (i, True)
            continue
        if depth == 0:
            if c in ",}":
                return (i, False)
            if c == "]" or c.isspace() or c == "\\" or c in '"[{':
                return (-1, False)
            continue
        if c == '"':
            ins = True
        elif c in "[{":
            depth += 1
        elif c in "]}":
            depth -= 1
            if depth == 0:
                return (i, True)
    return None


def _pb(t):
    """顶层裸标量已开始：遇到 , } 终止；其余结构字符/空白为违例。"""
    for i, c in enumerate(t):
        if c in ",}":
            return (i, False)
        if c in ']"[{\\' or c.isspace():
            return (-1, False)
    return None


def _pc(t):
    """顶层字符串内（转义态假）：首个未转义引号终止。"""
    esc = False
    for i, c in enumerate(t):
        if esc:
            esc = False
        elif c == "\\":
            esc = True
        elif c == '"':
            return (i, True)
    return None


class Vocab:
    """Token 字符串表、前缀索引，及三类标量上下文的终止符预计算。"""

    def __init__(self, tok):
        inv = _inv()
        vocab = tok.get_vocab()
        added = {int(i): t for i, t in (getattr(tok, "added_tokens_decoder", {}) or {}).items()}
        strs = [""] * (max(vocab.values()) + 1)
        self.special = set()
        for s, i in vocab.items():
            if i in added:
                strs[i] = added[i].content
                if added[i].special:
                    self.special.add(i)
                continue
            try:
                strs[i] = bytes(inv[ch] for ch in s).decode("utf-8", "replace")
            except KeyError:
                strs[i] = tok.decode([i])
        self.strs = strs
        self.g1 = collections.defaultdict(list)    # 长度 1
        self.gA = collections.defaultdict(list)    # 长度 >= 2，按首字符
        self.g2 = collections.defaultdict(list)    # 长度 >= 2，按前两字符
        self.g3 = collections.defaultdict(list)    # 长度 >= 3，前三字符
        self.cand = {"A": [], "B": [], "C": []}    # (id, 终止符下标, 终止符属于值)
        self.safe = {"A": [], "B": [], "C": []}
        self.riskyX = []                           # 含 " [ { } ] 的 token
        for i, t in enumerate(strs):
            if i in self.special:
                continue
            if len(t) == 1:
                self.g1[t].append(i)
            elif len(t) >= 2:
                self.gA[t[0]].append(i)
                self.g2[t[:2]].append(i)
                if len(t) >= 3:
                    self.g3[t[:3]].append(i)
            if any(ch in '"[{}]' for ch in t):
                self.riskyX.append(i)
            for cls, fn in (("A", _pa), ("B", _pb), ("C", _pc)):
                r = fn(t)
                if r is None:
                    self.safe[cls].append(i)
                elif r[0] >= 0:
                    self.cand[cls].append((i, r[0], r[1]))


# ---------------------------------------------------------------- plan state
def _key_first(k):
    return json.dumps({k: 0}, ensure_ascii=False)[:-3]        # '{"k":'


def _key_next(k):
    return ", " + json.dumps({k: 0}, ensure_ascii=False)[1:-3]  # ', "k":'


class PlanState:
    """字符级 JSON 结构变送器：struct 段强制、value 段自由、终止后回到 struct。"""

    def __init__(self, keys, mode):
        self.mode = mode
        self.order = list(keys)
        self.pos = 0
        self.R = set(self.order)
        self.st = "struct"
        self.m = ""
        self.after = None
        self.depth = 0
        self.ins = self.esc = self.started = self.done = False
        self.S = ({_key_first(k): k for k in (self.order[:1] if mode == "O" else self.order)}
                  if self.order else {"{}": None})

    def clone(self):
        s = PlanState.__new__(PlanState)
        s.__dict__.update(self.__dict__)
        s.R = set(self.R)
        s.S = dict(self.S)
        return s

    def feed(self, c):
        if self.done:
            return True
        if self.st == "struct":
            m2 = self.m + c
            if m2 in self.S:
                self.m = m2
                self._complete(m2)
                return True
            if any(s.startswith(m2) for s in self.S):
                self.m = m2
                return True
            return False
        if self.ins:
            if self.esc:
                self.esc = False
            elif c == "\\":
                self.esc = True
            elif c == '"':
                self.ins = False
                if self.depth == 0:
                    return self._terminate(c, True)
            return True
        if self.depth == 0 and self.started:       # 顶层裸标量
            if c in ",}":
                return self._terminate(c, False)
            if c in ']"[{\\' or c.isspace():
                return False
            return True
        if c == '"':
            self.ins = self.started = True
            return True
        if c in "[{":
            self.depth += 1
            self.started = True
            return True
        if self.depth:                              # 括号内（非字符串）
            if c in "]}":
                self.depth -= 1
                if self.depth == 0:
                    return self._terminate(c, True)
            return True
        if c.isspace():                             # 顶层值未开始：容忍前导空白
            return True
        if c in ",}]":                              # 空值
            return False
        self.started = True
        return True

    def _terminate(self, c, internal):
        if self.after is None:
            return False
        if internal:                                # 终止符属于值（闭引号/闭括号）
            self.st, self.m, self.S = "struct", "", self.after
            return True
        if not any(s.startswith(c) for s in self.after):
            return False
        self.st, self.m, self.S = "struct", c, self.after
        if c in self.S:
            self._complete(c)
        return True

    def _complete(self, s):
        k = self.S[s]
        if k is None:                               # '}' 或 '{}'
            self.done = True
            return
        if self.mode == "O":
            self.pos += 1
        else:
            self.R.discard(k)
        self.st, self.m = "value", ""
        self.depth = 0
        self.ins = self.esc = self.started = False
        if self.mode == "O":
            self.after = ({_key_next(self.order[self.pos]): self.order[self.pos]}
                          if self.pos < len(self.order) else {"}": None})
        else:
            self.after = {_key_next(k2): k2 for k2 in self.R}
            self.after["}"] = None


def check(st, ts):
    """引用实现：token 能否被逐字符无违例地喂入。"""
    s = st.clone()
    for c in ts:
        if not s.feed(c):
            return False
    return True


def allowed_spec(st, V):
    """('struct', ids) | (cls, extra_ids) | ('X', bad_ids)；CPU 自检与 GPU 掩码共用。"""
    if st.st == "struct":
        ids = []
        for s in st.S:
            if not s.startswith(st.m):       # G 模式下只取与当前前缀匹配的候选键
                continue
            r = s[len(st.m):]
            if not r:
                continue
            cand = list(V.g1.get(r[0], ())) + list(V.gA.get(r[0], ()))
            if len(r) >= 2:
                cand += V.g2.get(r[:2], ())
            if len(r) >= 3:
                cand += V.g3.get(r[:3], ())
            for i in cand:
                t = V.strs[i]
                if r.startswith(t):
                    ids.append(i)
                elif t.startswith(r) and check(st, t):   # token 越过强制串：逐字符精确核验
                    ids.append(i)
        return "struct", ids
    if st.depth == 0 and not st.ins and not st.esc:
        cls = "B" if st.started else "A"
    elif st.depth == 0 and st.ins and not st.esc:
        cls = "C"
    else:
        return "X", [i for i in V.riskyX if not check(st, V.strs[i])]
    extra = []
    for i, p, internal in V.cand[cls]:
        t = V.strs[i]
        rest = t[p + 1:] if internal else t[p:]
        for s in st.after:
            if s.startswith(rest):
                extra.append(i)
                break
            if rest.startswith(s):                        # token 越过强制串
                s2 = st.clone()
                if not s2._terminate(t[p], internal):
                    continue
                if all(s2.feed(ch) for ch in rest):
                    extra.append(i)
                break
    return cls, extra


class Masker:
    def __init__(self, V, device, n_out):
        import torch
        self.torch = torch
        n = len(V.strs)
        self.safe = {}
        for c in "ABC":
            self.safe[c] = torch.zeros(n, dtype=torch.bool, device=device)
            if V.safe[c]:
                self.safe[c][V.safe[c]] = True
        self.full = torch.ones(n, dtype=torch.bool, device=device)
        if V.special:
            self.full[sorted(V.special)] = False
        self.work = torch.empty(n, dtype=torch.bool, device=device)
        self.n_out = n_out

    def mask(self, st, V):
        kind, ids = allowed_spec(st, V)
        w = self.work
        if kind == "struct":
            w.fill_(False)
            if ids:
                w[ids] = True
        elif kind == "X":
            w.copy_(self.full)
            if ids:
                w[ids] = False
        else:
            w.copy_(self.safe[kind])
            if ids:
                w[ids] = True
        return w[:self.n_out]


# ---------------------------------------------------------------- self-test
def selftest(ctx, tok, V, n_items=400, eq_budget=40):
    """金标路径放行 + 全词表掩码≡引用检查。返回是否通过，并打印分词指纹。"""
    rows = [json.loads(l) for l in open(ctx["DATA"] + "/DEV.jsonl", encoding="utf-8")]
    fp = hashlib.sha256()
    rng = random.Random(7)
    eq_done = eq_bad = states = 0
    for r in rows[:n_items]:
        it = ctx["ITEMS"].tokenize_item(ctx["ITEMS"].build_item(r, tok), tok)
        fp.update(json.dumps(it["answer_ids"]).encode())
        for mode in ("O", "G"):
            st = PlanState(it["fields"], mode)
            for j, tid in enumerate(it["answer_ids"][:-1]):
                ts = V.strs[tid]
                if not check(st, ts):
                    print(f"SELFTEST FAIL: gold path blocked mode={mode} qid={it['query_id']} "
                          f"pos={j} tok={ts!r} st={st.st} m={st.m!r} S={list(st.S)}")
                    return None
                states += 1
                if eq_done < eq_budget and rng.random() < 0.012:
                    eq_done += 1
                    kind, ids = allowed_spec(st, V)
                    if kind == "struct":
                        allowed = set(ids)
                    elif kind == "X":
                        allowed = set(range(len(V.strs))) - set(V.special) - set(ids)
                    else:
                        allowed = set(V.safe[kind]) | set(ids)
                    for i in range(len(V.strs)):
                        if i in V.special:
                            continue
                        if (i in allowed) != check(st, V.strs[i]):
                            eq_bad += 1
                            if eq_bad <= 8:
                                print(f"  MISMATCH kind={kind} tok={V.strs[i]!r} mode={mode} "
                                      f"qid={it['query_id']} st={st.st} m={st.m!r} depth={st.depth} "
                                      f"ins={st.ins} started={st.started} after={list(st.after or [])}")
                for c in ts:
                    if not st.feed(c):
                        print(f"SELFTEST FAIL: feed rejected gold char mode={mode} qid={it['query_id']}")
                        return None
            if not st.done:
                print(f"SELFTEST FAIL: gold path not done mode={mode} qid={it['query_id']}")
                return None
    info = dict(states=states, eq_states=eq_done, eq_mismatch=eq_bad,
                token_fp=fp.hexdigest()[:16], vocab=len(V.strs), special=len(V.special),
                cand={k: len(v) for k, v in V.cand.items()}, riskyX=len(V.riskyX),
                safe={k: len(v) for k, v in V.safe.items()})
    print("SELFTEST", json.dumps(info))
    return eq_bad == 0 and eq_done >= eq_budget * 0.8, info


def gold_classes(item):
    def _ra(name):
        return "inclusion_negative" if name == "default_omit" else name
    CLASSES = ("base_copy", "infer_symbol", "infer_number", "inclusion_negative",
               "nested_structure", "transform")
    return [CLASSES.index(_ra((item["labels"].get(f) or {"action": "base_copy"})["action"]))
            for f in item["schema_fields"]]


# ---------------------------------------------------------------- generation
def generate_plan(model, tok, item, V, masker, plan_mode, runtime, max_tokens=MAX_TOKENS):
    import torch
    F = __import__("torch.nn.functional", fromlist=["pad"])
    emb = model.get_input_embeddings()
    device = emb.weight.device
    spec_embeddings, request_embeddings = runtime.embeddings_for(model, item)
    spec32 = spec_embeddings.float()
    states = model.pyramid.field_states(spec32)
    read, _ = model.pyramid.evidence(states, request_embeddings.float())
    hard = getattr(model, "_arm", "") == "experts"     # 训练一致接口
    cs, _ = model.pyramid.composer_states(states + read, spec32,
                                          gold_classes(item) if hard else None, hard_routing=hard)
    keys = model.pyramid.copy_key(request_embeddings.float())
    request_ids = torch.tensor(item["request_ids"], device=device)
    inputs = torch.cat([cs[None].to(emb.weight.dtype),
                        emb(torch.tensor(item["prompt_ids"], device=device))[None]], 1)
    attn = torch.ones((1, inputs.shape[1]), device=device, dtype=torch.long)
    past = None
    st = PlanState(item["fields"], plan_mode)
    gen_ids = []
    for _ in range(max_tokens):
        result = model.model(inputs_embeds=inputs, attention_mask=attn,
                             past_key_values=past, use_cache=True, return_dict=True)
        hidden_t = result.last_hidden_state[:, -1]
        token_logits = model.lm_head(hidden_t).float()
        allowed = masker.mask(st, V)
        token_logits = token_logits.masked_fill(~allowed, float("-inf"))
        token = int(token_logits.argmax(-1))
        if float(model.pyramid.copy_mix) != 0.0:
            probs = token_logits.softmax(-1)[0]
            sc = (keys @ model.pyramid.copy_query(hidden_t[0].float())).softmax(-1)
            keep = allowed[request_ids]
            copy_vocab = torch.zeros_like(probs)
            if bool(keep.any()):
                copy_vocab.index_add_(0, request_ids[keep], sc[keep] / sc[keep].sum())
            gate = torch.sigmoid(model.pyramid.copy_gate(hidden_t.float())).squeeze()
            weight = gate * model.pyramid.copy_mix
            token = int(((1 - weight) * probs + weight * copy_vocab).argmax(-1))
        gen_ids.append(token)
        for ch in V.strs[token]:
            if not st.feed(ch):
                raise RuntimeError(f"admitted token violated constraint: {V.strs[token]!r} m={st.m!r}")
        if st.done:
            break
        past = result.past_key_values
        inputs = emb(torch.tensor([[token]], device=device))
        attn = F.pad(attn, (0, 1), value=1)
    return dict(text=tok.decode(gen_ids, skip_special_tokens=False), done=st.done, steps=len(gen_ids))


def run_cell(ctx, run, plan, limit=0, smoke=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    runtime, S, ITEMS = ctx["runtime"], ctx["S"], ctx["ITEMS"]
    tok = AutoTokenizer.from_pretrained(ctx["TOK"])
    V = Vocab(tok)
    ok, info = selftest(ctx, tok, V)
    if not ok:
        raise SystemExit("selftest failed; refusing to generate")
    rows = [json.loads(l) for l in open(ctx["DATA"] + "/DEV.jsonl", encoding="utf-8")]
    if limit:
        rows = rows[:limit]
    out_dir = f"{ctx['RUN']}/{run}"
    model = AutoModelForCausalLM.from_pretrained(ctx["TOK"], dtype=torch.bfloat16).cuda()
    model.eval()
    runtime.load(model, tok)
    object.__setattr__(model, "_arm", run.rsplit("_", 1)[1])
    ckpt = torch.load(f"{out_dir}/checkpoint_final.pt", map_location="cpu", weights_only=True)
    model.pyramid.load_state_dict(ckpt["pyramid"])
    for li, layer in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj"):
            proj = getattr(layer.self_attn, name)
            proj.a.data = ckpt["lora"][f"{li}.{name}.a"].to(proj.a.device, proj.a.dtype)
            proj.b.data = ckpt["lora"][f"{li}.{name}.b"].to(proj.b.device, proj.b.dtype)
    items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows]
    masker = Masker(V, next(model.parameters()).device, model.get_output_embeddings().weight.shape[0])
    # 回归参照：同接口的 F 格输出（仅 experts 臂接口一致）
    f_text = {}
    is_experts = run.endswith("_experts")
    try:
        if is_experts:
            for l in open(f"{out_dir}/F_DEV.jsonl", encoding="utf-8"):
                r = json.loads(l)
                f_text[r["query_id"]] = r
    except FileNotFoundError:
        pass
    totals = collections.Counter()
    regress_same = regress_total = 0
    started = time.monotonic()
    path = f"{out_dir}/PLAN_{plan}_DEV.jsonl"
    with open(path, "w", encoding="utf-8") as out, torch.inference_mode():
        for it, row in zip(items, rows):
            stream = generate_plan(model, tok, it, V, masker, plan, runtime)
            res = S.evaluate(stream["text"], json.loads(it["answer"]), it["schema_params"])
            totals.update(n=1, valid=res["valid"], semantic=res["semantic"], strict=res["strict"],
                          semantic_raw=res["semantic_raw"], done=stream["done"], steps=stream["steps"])
            f = f_text.get(it["query_id"])
            if f and f["result"]["semantic"] and S.parse_output(f["stream"]["text"]) == row["arguments"] \
                    and list(S.parse_output(f["stream"]["text"])) == it["fields"]:
                regress_total += 1
                regress_same += int(f["stream"]["text"].rstrip() == stream["text"].rstrip())
            if smoke and totals["n"] <= 12:
                print(f"--- {it['query_id']} gold={it['answer']}\n    {plan} ={stream['text']}"
                      f"\n    F  ={f['stream']['text'] if f else '-'}")
            out.write(json.dumps(dict(query_id=it["query_id"], family_id=it["family_id"],
                                      text=stream["text"], done=stream["done"], steps=stream["steps"],
                                      result=res), ensure_ascii=False) + "\n")
    summary = dict(run=run, plan=plan, seconds=round(time.monotonic() - started, 1),
                   regress_same=regress_same, regress_total=regress_total, **dict(totals))
    print("CELL", json.dumps(summary))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke")
    ap.add_argument("--run")
    ap.add_argument("--plan", choices=("O", "G"), default="O")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    ctx = bootstrap()
    if a.selftest:
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained(ctx["TOK"])
        ok, _ = selftest(ctx, tk, Vocab(tk))
        print("SELFTEST_RESULT", "PASS" if ok else "FAIL")
        raise SystemExit(0 if ok else 1)
    if a.smoke:
        run_cell(ctx, a.smoke, a.plan, limit=a.limit or 40, smoke=True)
    elif a.run:
        run_cell(ctx, a.run, a.plan)
    else:
        ap.print_help()
