"""D5 的 CPU 测试（真实 tokenizer + 小型随机 Llama）。每个测试返回一个字典并带断言，最后打印"全部通过"。

T1–T6 是基座 B0：切法与形状、teacher forcing 与逐步解码的奇偶、梯度只到 LoRA、损失下降、LoRA 存取、训练循环与评测全链路。
T7–T13 是分派部分：不分派时与 b0.greedy 逐 token 相同、金标值拼接位置、路由器读的位置与推理时一致、
写值时切换与恢复 LoRA、扩秩不改函数、写值样本与训练、路由器拟合、全链路。T14 是类别判定。
T15–T17 是评测作业的接线：拼接自检、金标路由（金标里省略的字段不报错、只给靶子字段派专家）、
每个组每个靶子操作"最后由谁的 LoRA 执笔"（T17——服务器上换错组第一次运行时对调了两次相互抵消，就是它要防的）。
用法：python output/temp_scripts/d5_tests.py
"""
import collections
import json
import math
import pathlib
import sys
import tempfile

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
sys.path.insert(0, ROOT + "/output/temp_scripts")
import torch
from transformers import AutoTokenizer

from operation_expert import b0, delegate, router, writer
from operation_local import layout
from operation_pyramid import items as ITEMS, runtime, scoring_v2 as S2
import i1_local_tests as T


class WStub:
    """冻结 worker 里 B0 用到的四样东西：批序、学习率、最大生成长度、验证。公式照抄 worker.py。"""
    LR, BATCH, EPOCHS, MAX_TOKENS = 3e-5, 8, 2, 48

    @staticmethod
    def schedule(train, seed):
        import random
        order = list(range(len(train)))
        rng = random.Random(seed)
        flat = []
        for _ in range(WStub.EPOCHS):
            rng.shuffle(order)
            flat += list(order)
        return [[train[i] for i in flat[lo:lo + WStub.BATCH]] for lo in range(0, len(flat), WStub.BATCH)]

    @staticmethod
    def lr_at(step, total):
        warm = min(1.0, step / (0.05 * total)) if step <= total else 1.0
        return WStub.LR * warm * (0.2 + 0.8 * 0.5 * (1 + math.cos(math.pi * step / total)))

    @staticmethod
    def validate(model, tok, val):
        ok = [int(S2.evaluate(b0.greedy(model, tok, it, WStub.MAX_TOKENS)["text"], json.loads(it["answer"]),
                             it["schema_params"])["semantic"]) for it in val]
        return sum(ok), len(val), sum(ok) / max(1, len(val))


def fresh(tok):
    torch.manual_seed(0)
    model = T.tiny(tok)
    b0.freeze_everything_else(model)
    return model


def items_of(tok, n=40):
    return [ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in T.rows("TRAIN", n)]


def t1_logits_shape(model, its):
    it = its[0]
    logits = b0.answer_logits(model, it)
    assert logits.shape == (len(it["answer_ids"]), model.config.vocab_size), logits.shape
    emb = model.get_input_embeddings()
    inputs = torch.cat([emb(torch.tensor([it["prompt_ids"]]))[0], emb(torch.tensor([it["answer_ids"][:-1]]))[0]])
    hidden = model.model(inputs_embeds=inputs[None], use_cache=False).last_hidden_state[0]
    ref = model.lm_head(hidden[len(it["prompt_ids"]) - 1:]).float()
    assert torch.equal(ref, logits)                                     # 第一个答案 token 由提示词最后一个位置预测
    return dict(n_answer_tokens=len(it["answer_ids"]), hidden=tuple(hidden.shape))


def t2_parity(model, its):
    diffs = {}
    for k, it in enumerate(its[:4]):
        seen = []
        choose = lambda step, logits, it=it, seen=seen: (seen.append(logits.clone()), it["answer_ids"][step])[1]
        b0.greedy(model, tok_global, it, len(it["answer_ids"]), choose=choose)
        diffs[k] = float((torch.stack(seen) - b0.answer_logits(model, it)).abs().max())
    assert max(diffs.values()) < 1e-4, diffs
    return diffs


def backward_mean_ce(model, items):
    loss = torch.stack([torch.nn.functional.cross_entropy(b0.answer_logits(model, it),
                                                          torch.tensor(it["answer_ids"])) for it in items]).mean()
    loss.backward()
    return float(loss)


def t3_gradients(model, its):
    """第一次反传：b 的梯度非零，a 的梯度为零是正常的（b 初始化为 0，a 的梯度要乘 b）；走一步之后 a 也有了梯度。"""
    backward_mean_ce(model, its[:2])
    lora = b0.lora_params(model)
    b_grad = [p for p in lora if p.grad is not None and p.grad.abs().sum() > 0]
    assert len(b_grad) == len(lora) // 2, (len(b_grad), len(lora))
    others = [p for n, p in model.named_parameters() if not n.endswith((".a", ".b"))]
    assert others and all(p.grad is None for p in others)                 # 底座与旁路都没有梯度
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in lora if p.requires_grad], lr=1e-3)
    opt.step()
    changed = sorted(n for n, p in model.named_parameters() if not torch.equal(before[n], p))
    assert changed and all(n.endswith((".a", ".b")) for n in changed), changed[:4]  # 只有 LoRA 动
    assert all(n in changed for n in before if n.endswith(".b"))                    # 每个 b 都动了（a 此时只有权重衰减在动）
    backward_mean_ce(model, its[:2])
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in lora)
    assert not any(p.requires_grad for p in others)
    return dict(lora_params=len(lora), other_params=len(others), changed_first_step=len(changed))


def t4_loss_drops(tok, its):
    """训练循环确实在压低答案损失。小型随机模型上秩 8 的 q/v LoRA 只能经注意力间接影响输出，
    在 12.8 万词表上降得很慢（均匀分布的交叉熵是 11.76），所以这里只断言"稳定下降"，真正的可学性由真实模型验证。"""
    model = fresh(tok)
    opt = torch.optim.AdamW([p for p in b0.lora_params(model) if p.requires_grad], lr=3e-2)
    batch = its[:4]
    ces = [b0.step(model, opt, batch, math.inf)["ce"] for _ in range(120)]
    assert ces[-1] < ces[0] - 0.3 and all(math.isfinite(c) for c in ces), (ces[0], ces[-1])
    assert sum(ces[i + 1] < ces[i] for i in range(len(ces) - 1)) > len(ces) // 2     # 多数步在下降，不是噪声
    return dict(ce_first=round(ces[0], 4), ce_last=round(ces[-1], 4))


def t5_roundtrip(tok, its):
    model = fresh(tok)
    state = b0.lora_state(model)
    opt = torch.optim.AdamW([p for p in b0.lora_params(model) if p.requires_grad], lr=1e-3)
    b0.step(model, opt, its[:2], math.inf)
    moved = b0.lora_state(model)
    assert any(not torch.equal(state[k], moved[k]) for k in state)
    out_before = b0.answer_logits(model, its[0])
    b0.load_lora(model, state)
    assert all(torch.equal(b0.lora_state(model)[k], state[k]) for k in state)
    assert not torch.equal(b0.answer_logits(model, its[0]), out_before)      # 换回原 LoRA 后输出跟着变回去
    b0.load_lora(model, moved)
    assert torch.equal(b0.answer_logits(model, its[0]), out_before)
    return dict(keys=len(state))


def t6_loop_and_eval(tok, its):
    model = fresh(tok)
    opt = torch.optim.AdamW([p for p in b0.lora_params(model) if p.requires_grad], lr=WStub.LR, weight_decay=0.01)
    out = pathlib.Path(tempfile.mkdtemp(prefix="d5_b0_"))
    info = b0.train_loop(WStub, model, tok, opt, its[:32], its[32:], out, 20270211, math.inf)
    assert info["steps"] == 8 and len(info["validation"]) == 4 and [v["step"] for v in info["validation"]] == [2, 4, 6, 8]
    assert (out / "checkpoint_final.pt").exists() and (out / "VALIDATION.json").exists()
    assert len((out / "UPDATES.jsonl").read_text().strip().splitlines()) == 8
    model.eval()
    summary = b0.evaluate(S2, model, tok, its[32:38], out / "FINAL_DEV.jsonl", math.inf, 16)
    assert summary["n"] == 6 and summary["valid"] <= 6
    recs = [json.loads(l) for l in open(out / "FINAL_DEV.jsonl", encoding="utf-8")]
    assert all("text" in r and "result" in r for r in recs)
    ck = torch.load(out / "checkpoint_final.pt", map_location="cpu", weights_only=True)
    assert ck["step"] == 8 and set(ck["lora"]) == set(b0.lora_state(model))
    return dict(steps=info["steps"], validation=[v["semantic"] for v in info["validation"]], eval=dict(summary))


def scalar_fields(it):
    """金标答案里取值为标量、且在 schema 顶层的字段：[(字段下标, 字段名)]。"""
    values = json.loads(it["answer"])
    return [(s, f) for s, f in enumerate(it["schema_fields"]) if f in values and writer.scalar(values[f])]


def t7_no_delegate(model, its):
    """decide=None 的分派解码就是 b0.greedy：文本、token、是否结束逐项相同。"""
    out = {}
    for k, it in enumerate(its[:6]):
        a = delegate.decode(model, tok_global, it, 96, decide=None, tbytes=tbytes_global)
        b = b0.greedy(model, tok_global, it, 96)
        assert a["ids"] == b["ids"] and a["text"] == b["text"] and a["terminated"] == b["terminated"], k
        assert a["events"] == []
        out[k] = len(a["ids"])
    return out


def forced(it, decide=None, write=None):
    """把基座自己写的 token 全部强制成金标（choose 的步数把拼进来的值 token 也算在内，
    而拼进来的正是金标的值 token，所以下标自然对齐）。"""
    return delegate.decode(model_global, tok_global, it, len(it["answer_ids"]), decide=decide, write=write,
                           tbytes=tbytes_global, choose=lambda step, logits: it["answer_ids"][step])


def oracle(it, seen=None):
    """金标写值模块：返回该字段在完整调用里冒号之后、落在值范围内的 token；顺便记下调用时模型上的 LoRA 状态指纹。"""
    def write(key, slot):
        if seen is not None:
            seen.append(float(sum(v.float().sum() for v in b0.lora_state(model_global).values())))
        return writer.inline_ids(it, it["schema_fields"][slot], tok_global)
    return write


def t8_splice(model, its):
    """金标路径上，每个标量字段都交给"金标写值模块"：拼出来的 token 序列必须与金标答案逐 token 相同。"""
    global model_global
    model_global = model
    out = {}
    for k, it in enumerate(its[:8]):
        fields = set(s for s, _ in scalar_fields(it))
        decide = lambda slot, hidden, fields=fields: "gold" if slot in fields else None
        seen = []
        res = forced(it, decide=decide, write=oracle(it, seen))
        assert res["ids"] == it["answer_ids"] and res["terminated"] and res["text"] == it["answer"], k
        assert [e["slot"] for e in res["events"] if e["key"]] == sorted(fields), k
        assert len(seen) == len(fields) and len(set(seen)) == 1, seen                 # 每次写值时 LoRA 都没被动过
        out[k] = dict(fields=len(fields), tokens=len(res["ids"]))
    return out


def t9_colon_state(model, its):
    """推理时交给 decide 的隐状态 = 训练侧 colon_states 里同一字段的那一条（带缓存的前向对整条前向）。"""
    global model_global
    model_global = model
    train = {(ii, s): h for h, s, ii in router.colon_states(model, its[:8], tok_global)}
    diffs = []
    for k, it in enumerate(its[:8]):
        got = {}

        def record(slot, hidden, got=got):
            got.setdefault(slot, hidden.float().cpu())
            return None
        forced(it, decide=record)
        for slot, h in got.items():
            diffs.append(float((h - train[(k, slot)]).abs().max()))
    assert diffs and max(diffs) < 2e-4, max(diffs)
    return dict(n=len(diffs), max_abs_diff=max(diffs))


def perturbed(model, scale=1.0):
    """"专家"状态：把每个 v 投影 LoRA 的 b 加上较大的随机量，使它的输出明显不同于基座。"""
    g = torch.Generator().manual_seed(7)
    state = b0.lora_state(model)
    return {k: (v + scale * torch.randn(v.shape, generator=g) * (0.1 if k.endswith(".b") else 0.0)).to(v.dtype)
            for k, v in state.items()}


def t10_writers(model, its):
    """写值时切到专家的 LoRA、写完换回：调用之后基座的输出与调用前逐位相同；专家的函数确实不同于基座；
    用"基座"这个 key 写值时 LoRA 始终没被换过。"""
    it = next(x for x in its if scalar_fields(x))
    slot, field = scalar_fields(it)[0]
    before = b0.answer_logits(model, it)
    base_state = b0.lora_state(model)
    expert = perturbed(model)
    base_print, expert_print = fingerprint(base_state), fingerprint(expert)
    assert abs(base_print - expert_print) > 1.0
    w = delegate.Writers(model, tok_global, {"E": expert, "base": None}, delegate.prompts_of(it, tok_global),
                         max_tokens=24)
    real, inside = delegate.b0.greedy, []

    def spy(m, tk, item, max_tokens, choose=None):
        inside.append(fingerprint(b0.lora_state(m)))
        return real(m, tk, item, max_tokens, choose=choose)

    delegate.b0.greedy = spy
    try:
        expert_ids = w("E", slot)
        assert inside == [expert_print], inside                              # 生成的那一刻模型上是专家的 LoRA
        inside.clear()
        base_ids = w("base", slot)
        assert inside == [base_print], inside
    finally:
        delegate.b0.greedy = real
    assert all(torch.equal(v, base_state[k]) for k, v in b0.lora_state(model).items())
    assert torch.equal(b0.answer_logits(model, it), before)                  # 换回基座后逐位复原
    assert isinstance(expert_ids, list) and all(isinstance(t, int) for t in expert_ids)
    b0.set_lora(model, expert)
    assert not torch.equal(b0.answer_logits(model, it), before)             # 专家状态下基座的输出确实不同
    b0.set_lora(model, base_state)
    return dict(field=field, expert=tok_global.decode(expert_ids, skip_special_tokens=False)[:40],
                base=tok_global.decode(base_ids, skip_special_tokens=False)[:40])


def fingerprint(state):
    """LoRA 状态的指纹（元素平方和）：用来判断某一时刻模型上装的是哪一份。"""
    return float(sum(v.double().square().sum() for v in state.values()))


def t11_expand(model, its):
    """扩秩不改函数：秩 8 → 16 后 logits 不变；换回秩 8 后逐位相同。"""
    base = b0.lora_state(model)
    ref = b0.answer_logits(model, its[0])
    wide = b0.expand_state(base, 16)
    b0.set_lora(model, wide)
    a = b0.lora_params(model)
    assert a[0].shape[0] == 16 and a[1].shape[1] == 16 and all(p.requires_grad for p in a[:4])
    assert float((b0.answer_logits(model, its[0]) - ref).abs().max()) < 2e-4
    b0.set_lora(model, base)
    assert b0.lora_params(model)[0].shape[0] == 8 and torch.equal(b0.answer_logits(model, its[0]), ref)
    same = b0.expand_state(base, 8)
    assert all(torch.equal(same[k], base[k]) for k in base)
    fresh_cols = {k: v for k, v in wide.items() if k.endswith(".b")}
    assert all(float(v[:, 8:].abs().sum()) == 0 for v in fresh_cols.values())       # b 新增的列全零
    return dict(wide_params=int(sum(v.numel() for v in wide.values())), base_params=int(sum(v.numel() for v in base.values())))


def t12_writer(model, its):
    """写值样本：目标是"前导空格 + 值的 JSON 文本"（字符串不含收尾引号），绝大多数字段与完整调用里冒号之后
    开头的那一段逐 token 相同（inline_ok）；训练与逐条评测能跑通。"""
    kinds, match = set(), [0, 0]
    for it in its[:12]:
        for _, f in scalar_fields(it):
            value = json.loads(it["answer"])[f]
            p = writer.pair(it, f, tok_global)
            text = tok_global.decode(p["answer_ids"][:-1], skip_special_tokens=False)
            if isinstance(value, str):
                assert text.startswith(' "') and json.loads(text.strip() + '"') == value, (text, value)
            else:
                assert json.loads(text) == value, (text, value)
            kinds.add("str" if isinstance(value, str) else type(value).__name__)
            match[int(bool(writer.inline_ok(it, f, tok_global)))] += 1
    assert "str" in kinds and len(kinds) >= 2, kinds
    assert match[1] > match[0], match                                        # 不一致只应是少数
    pairs = [writer.pair(it, f, tok_global, op="x") for it in its[:40] for _, f in scalar_fields(it)]
    assert pairs and all(p["answer_ids"][-1] == tok_global.eos_token_id for p in pairs)
    text = tok_global.decode(pairs[0]["prompt_ids"])
    assert text.endswith('Write only the value of the parameter "%s" as JSON.\nJSON:' % pairs[0]["field"])
    out = pathlib.Path(tempfile.mkdtemp(prefix="d5_writer_"))
    m = fresh(tok_global)
    info = writer.train(m, pairs[:16], 20270211, 3e-2, 6, out=out)
    assert info["steps"] == 6 and info["rank"] == 8 and len((out / "UPDATES.jsonl").read_text().strip().splitlines()) == 6
    ces = [json.loads(l)["ce"] for l in (out / "UPDATES.jsonl").read_text().strip().splitlines()]
    assert ces[-1] < ces[0], ces
    total, records = writer.accuracy(m, tok_global, S2, pairs[:6])
    assert total["n"] == 6 and len(records) == 6 and all("value" in r and "correct" in r for r in records)
    assert writer.parse_value(" 0.02") == 0.02 and writer.parse_value(" true") is True
    assert writer.parse_value(' "a b', "a b") == "a b" and writer.parse_value(' "a b"') == "a b"
    assert writer.parse_value("x y z") is None and writer.parse_value("x y z", "x") is None
    assert writer.parse_value(" 0.75,") is None and writer.parse_value(" 0.75 and more") is None    # 值后面有别的内容 = 失败
    assert writer.parse_value(' "a b", ') is None and writer.parse_value(" 0.75 \n") == 0.75
    assert writer.correct(0.02, 0.02, S2) and not writer.correct(0.02, 0.03, S2) and not writer.correct([1], [1], S2)
    return dict(pairs=len(pairs), kinds=sorted(kinds), text_vs_token_rule=match, ce=ces, accuracy=dict(total))


def t13_router_and_chain(model, its):
    """路由器能拟合一个人造的、与冒号位置有关的标签；全链路（路由器 + 专家写值）跑通且不破坏基座。"""
    global model_global
    model_global = model
    states = router.colon_states(model, its[:12], tok_global)
    assert states and all(h.shape == (model.config.hidden_size,) and h.dtype == torch.float32 for h, _, _ in states)
    labels = [(h, s % 3) for h, s, _ in states]
    net, log = router.fit(labels, 3, epochs=40, lr=1e-2)
    assert log[-1]["loss"] < log[0]["loss"], log
    probs = router.probabilities(net, states)
    assert len(probs) == len(states) and all(abs(float(p.sum()) - 1) < 1e-5 for p in probs)
    decide = router.decide_with(net)
    got = [decide(s, h) for h, s, _ in states]
    assert all(k in (None, 1, 2) for k in got) and set(got) != {None}, set(got)     # 不交 = None（decode 的约定）
    for tau in (0.3, 0.5, 0.7, 0.9):                       # 阈值只可能让更多字段变成"不交"
        gated = [router.decide_with(net, tau)(s, h) for h, s, _ in states]
        assert all(g is None or g == k for g, k in zip(gated, got))
    assert all(k is None for k in [router.decide_with(net, 1.5)(s, h) for h, s, _ in states])
    before = b0.lora_state(model)
    pairs = [writer.pair(it, f, tok_global) for it in its[:40] for _, f in scalar_fields(it)]
    m = fresh(tok_global)
    writer.train(m, pairs[:32], 20270211, 1e-2, 2)
    expert = b0.lora_state(m)

    def fixed(slot, hidden):                          # 固定规则：偶数号字段交给专家 1，奇数号交给专家 2
        return 1 + slot % 2

    delegated = 0
    for it in its[:6]:
        w = delegate.Writers(model, tok_global, {1: expert, 2: perturbed(model, 0.5)}, delegate.prompts_of(it, tok_global))
        first = layout.colon_slots(it, tok_global)[0][0]                 # 随机小模型写不出 JSON：把开头强制到第一个冒号为止

        def choose(step, logits, it=it, first=first):
            return it["answer_ids"][step] if step <= first else int(logits.argmax(-1))
        res = delegate.decode(model, tok_global, it, 80, decide=fixed, write=w, tbytes=tbytes_global, choose=choose)
        delegated += sum(1 for e in res["events"] if e["key"])
        assert [e["key"] for e in res["events"]] == [1 + e["slot"] % 2 for e in res["events"]]
        assert all(e.get("tokens", 0) >= 0 and "tokens" in e for e in res["events"])    # 每次都真的调用了写值模块
        assert all(torch.equal(b0.lora_state(model)[k], before[k]) for k in before)     # 解码结束后是基座的 LoRA
    assert delegated > 0
    routed = 0                                            # 路由器自己的 decide 直接接进 decode（不交时不能报错）：
    for it in its[:6]:                                    # 服务器冒烟抓到过约定不一致——路由器用 0 表示不交，decode 只认 None
        w = delegate.Writers(model, tok_global, {1: expert, 2: perturbed(model, 0.5)}, delegate.prompts_of(it, tok_global))
        res = delegate.decode(model, tok_global, it, 80, decide=router.decide_with(net), write=w, tbytes=tbytes_global,
                              choose=choose)
        assert all(e["key"] in (None, 1, 2) for e in res["events"])
        routed += sum(1 for e in res["events"] if e["key"])
    return dict(states=len(states), loss=[round(l["loss"], 3) for l in log], delegated=delegated, routed=routed,
                predicted=sorted(str(k) for k in set(got)))


def t14_profile():
    """类别判定：自然数据按规则（原始行与分词后的 item 两种视角结果相同），构造数据按 _op / _targets。
    这个测试是补的：一次改动把"值 / 说明 / 请求"的顺序弄反，所有类别都变成 type_other，差一点带进正式流程。"""
    from operation_expert import profile as PF
    rows = T.rows("TRAIN", 80)
    for r in rows[:30]:
        it = ITEMS.tokenize_item(ITEMS.build_item(r, tok_global), tok_global)
        assert PF.scalar_fields(it) == PF.scalar_fields(r), r["query_id"]
        for f in PF.scalar_fields(r):
            assert PF.op_of(it, f) == PF.op_of(r, f) and PF.natural(it, f) == PF.natural(r, f), (f, PF.natural(it, f))
    row = dict(query_id="t", family_id="t", query="Book a 2000 dollar loan over 3 years at 2% for ref RF-1.",
               tool=dict(name="t", description="d", parameters={"rate": {"type": "float", "description": "as a decimal"},
                                                                "principal": {"type": "int"}, "years": {"type": "int"}}),
               arguments=dict(rate=0.02, principal=2000, years=3))
    assert PF.op_of(row, "rate") == "pct_convert" and PF.op_of(row, "principal") is None
    assert PF.op_of(dict(row, _op="pct_convert", _targets=["rate"]), "rate") == "pct_convert"
    assert PF.op_of(dict(row, _op="pct_convert", _targets=["principal"]), "rate") is None
    geo = dict(row, query="Geocode Berlin in Germany for user 2043.", arguments={"city": "berlin", "country": "Germany"},
               tool=dict(name="g", description="d", parameters={"city": {"type": "str", "description": "lowercase"},
                                                                "country": {"type": "str", "description": "as written"}}))
    assert PF.op_of(geo, "city") == "case_norm" and PF.op_of(geo, "country") is None     # 改了大小写的才算规范化
    assert set(PF.SELECTABLE) <= set(PF.CANDIDATES)
    counts = collections.Counter(PF.natural(r, f) for r in rows for f in PF.scalar_fields(r))
    assert counts["case_variant_copy"] > 20 and counts["verbatim_copy"] == 0     # 规则标注器把原样抄的字符串也算进 case_variant_copy
    return dict(fields=sum(counts.values()), copy_strings=counts["case_variant_copy"])


def t15_oracle_check(model, its):
    """评测前的拼接自检在本地也能过：金标路径 + 金标写值模块 → 与金标答案逐 token 相同。"""
    n = delegate.oracle_check(model, tok_global, its[:10], tbytes_global)
    assert n == sum(len(scalar_fields(it)) for it in its[:10]), n
    return dict(checked_fields=n, items=len(its[:10]))


def t16_gold_route(its):
    """金标路由（评测作业用标准答案的操作类别造判断函数）：金标里省略的字段不能报错——服务器冒烟第二轮
    所有金标路由的组都栽在这上面（KeyError）；只给靶子操作的字段派专家；换错时给另一个专家；
    构造数据按 _op / _targets 判。最后把判断函数直接接进分派解码走一遍。"""
    from operation_expert import profile as PF, worker_eval as WE
    rows = T.rows("TRAIN", 120)
    items = [ITEMS.tokenize_item(ITEMS.build_item(r, tok_global), tok_global) for r in rows]
    omitted = sum(1 for it in items for f in it["schema_fields"] if f not in json.loads(it["answer"]))
    assert omitted > 0, "这批题里要有金标省略的字段，才测得到这种情况"
    common = collections.Counter(PF.op_of(it, f) for it in items for f in PF.scalar_fields(it))
    ops = [op for op, _ in common.most_common() if op in PF.SELECTABLE][:2]
    assert len(ops) == 2, common
    routed = 0
    for it in items:
        values = json.loads(it["answer"])
        decide = {k: WE.gold_route(it, ops, PF, k) for k in ("normal", "swap", "base")}
        for slot, field in enumerate(it["schema_fields"]):
            op = PF.op_of(it, field) if field in values and writer.scalar(values[field]) else None
            want = ops.index(op) + 1 if op in ops else None
            assert decide["normal"](slot, None) == want, (it["query_id"], field, op)
            assert decide["swap"](slot, None) == (3 - want if want else None)
            assert decide["base"](slot, None) == ("base" if want else None)
            routed += int(bool(want))
    assert routed > 0
    rows = [json.loads(line) for line in open(ROOT + "/data/OP17_MINIMAL/CONSTRUCT_val.jsonl", encoding="utf-8")]
    it = ITEMS.tokenize_item(ITEMS.build_item(rows[0], tok_global), tok_global)
    it.update({k: rows[0][k] for k in ("_op", "_variant", "_targets", "_controls")})
    ops = [it["_op"], "case_norm"]
    decide = WE.gold_route(it, ops, PF, "normal")
    for slot, field in enumerate(it["schema_fields"]):
        assert decide(slot, None) == (1 if field in it["_targets"] else None), field
    model = fresh(tok_global)
    seen = []
    res = delegate.decode(model, tok_global, items[0], 80, decide=lambda slot, hidden: seen.append(slot) or None,
                          tbytes=tbytes_global)
    assert seen == [e["slot"] for e in res["events"]] and all(e["key"] is None for e in res["events"])
    return dict(items=len(items), omitted_fields=omitted, ops=ops, routed=routed, events=len(seen))


tok_global, tbytes_global, model_global = None, None, None


def t17_effective_writer():
    """每个组、每个靶子操作，最后由谁的 LoRA 写值：把 gold_route 给出的路由键经 writer_names 翻译成模块名。
    服务器上第一次跑换错组（SWAP），结果与给定专家组（EGOLD）逐字相同——路由表对调了一次、写值模块的对照
    又对调了一次，相互抵消。T16 只查路由键，没查"最后是谁写"，所以没抓到。"""
    from operation_expert import profile as PF, worker_eval as WE
    ops = json.load(open(ROOT + "/data/OP17_MINIMAL/TARGETS.json", encoding="utf-8"))["ops"]
    rows = [json.loads(line) for line in open(ROOT + "/data/OP17_MINIMAL/CONSTRUCT_val.jsonl", encoding="utf-8")]
    checked = 0
    for group in ("EGOLD", "SWAP"):
        names, key = WE.writer_names(group), WE.ROUTE_KEYS[group]
        for row in (r for r in rows if r["_op"] in ops):
            it = ITEMS.tokenize_item(ITEMS.build_item(row, tok_global), tok_global)
            it.update({k: row[k] for k in ("_op", "_variant", "_targets", "_controls")})
            decide = WE.gold_route(it, ops, PF, key)
            slot = it["schema_fields"].index(it["_targets"][0])
            expect = f"E{ops.index(it['_op']) + 1}"                     # 该操作自己的专家
            if group == "SWAP":
                expect = next(n for n in ("E1", "E2") if n != expect)     # 换错：另一个专家
            assert names[decide(slot, None)] == expect, (group, it["_op"], decide(slot, None), names, expect)
            assert all(decide(s, None) is None for s in range(len(it["schema_fields"])) if s != slot)
            checked += 1
    assert WE.writer_names("D0") == {"base": None} and WE.writer_names("OFF") == {1: None, 2: None}
    assert WE.writer_names("S1") == {"w": "S1"} and WE.writer_names("S1B") == {"w": "S1B"}
    assert WE.writer_names("EPRED") == {1: "E1", 2: "E2"} and "EPRED" not in WE.ROUTE_KEYS
    # 共享写值的组：靶子字段一律交给该组的共享模块（键 "w"）
    for group in ("S1", "S1B"):
        names, key = WE.writer_names(group), WE.ROUTE_KEYS[group]
        row = next(r for r in rows if r["_op"] == ops[0])
        it = ITEMS.tokenize_item(ITEMS.build_item(row, tok_global), tok_global)
        it.update({k: row[k] for k in ("_op", "_variant", "_targets", "_controls")})
        decide = WE.gold_route(it, ops, PF, key)
        slot = it["schema_fields"].index(it["_targets"][0])
        assert names[decide(slot, None)] == group and names == {"w": group}, (group, names)
    return dict(fields=checked, ops=ops, swapped={op: WE.writer_names("SWAP")[WE.gold_route(
        dict(_op=op, _targets=[op], schema_fields=[op], answer=json.dumps({op: 1})), ops, PF, "swap")(0, None)] for op in ops})


def main():
    global tok_global, tbytes_global
    tok_global = AutoTokenizer.from_pretrained(T.TOK)
    tbytes_global = layout.token_bytes(tok_global)
    its = items_of(tok_global)
    model = fresh(tok_global)
    r = {}
    r["T1"] = t1_logits_shape(model, its); print("T1 切法与形状", r["T1"])
    r["T2"] = t2_parity(model, its); print("T2 奇偶 最大绝对差", r["T2"])
    r["T3"] = t3_gradients(fresh(tok_global), its); print("T3 梯度只到 LoRA", r["T3"])
    r["T4"] = t4_loss_drops(tok_global, its); print("T4 损失下降", r["T4"])
    r["T5"] = t5_roundtrip(tok_global, its); print("T5 LoRA 存取", r["T5"])
    r["T6"] = t6_loop_and_eval(tok_global, its); print("T6 训练循环与评测", r["T6"])
    model = fresh(tok_global)
    r["T7"] = t7_no_delegate(model, its); print("T7 不分派 = b0.greedy", r["T7"])
    r["T8"] = t8_splice(model, its); print("T8 金标值拼接", r["T8"])
    r["T9"] = t9_colon_state(model, its); print("T9 路由器读的位置一致", r["T9"])
    r["T10"] = t10_writers(model, its); print("T10 写值时切换与恢复 LoRA", r["T10"])
    r["T11"] = t11_expand(model, its); print("T11 扩秩不改函数", r["T11"])
    r["T12"] = t12_writer(model, its); print("T12 写值样本与训练", r["T12"])
    r["T13"] = t13_router_and_chain(model, its); print("T13 路由器与全链路", r["T13"])
    r["T14"] = t14_profile(); print("T14 类别判定", r["T14"])
    r["T15"] = t15_oracle_check(fresh(tok_global), its); print("T15 拼接自检", r["T15"])
    r["T16"] = t16_gold_route(its); print("T16 金标路由", r["T16"])
    r["T17"] = t17_effective_writer(); print("T17 最后由谁写值", r["T17"])
    print("全部通过")


if __name__ == "__main__":
    main()
