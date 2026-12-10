"""D3（I1 字段局部条件前缀）的 CPU 测试：真实 tokenizer + 小型随机 Llama，不需要 GPU。

T1 布局覆盖    DEV 全量 + TRAIN 抽样：每个 schema 内的金标字段恰有一个冒号槽位；槽位 token 以冒号结尾的比例
T2 训练/推理奇偶 用推理侧的键跟踪器在金标 token 序列上逐步重放，注入序列必须与训练槽位逐项相同
T3 位置算术    layout() 的预测位映射在无槽位时退化为基线对齐；有槽位时每个答案 token 恰有一个预测位
T4 前向奇偶    teacher forcing 的 build_inputs logits ≡ 逐步解码（KV 缓存 + 注入）在金标路径上的 logits
T5 损失与梯度  item_loss 有限；梯度经状态流向零初始化的专家与 composer
T6 干预模式    local / zero / perm / none 四种模式可运行且文本结构合法

用法：python output/temp_scripts/i1_local_tests.py
"""
import collections
import json
import os
import sys
import time

ROOT = os.environ.get("I1_ROOT", r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx")
sys.path.insert(0, ROOT + "/repo")
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from operation_local import layout, local
from operation_pyramid import items as ITEMS, runtime

TOK = os.environ.get("I1_TOK", "C:/Users/<USER>/.codex/tmp/zcode_takeover/llamatk")
DATA = os.environ.get("I1_DATA", ROOT + "/data/CYCLE3_DATA")
TRAIN = os.environ.get("I1_TRAIN", "TRAIN")          # 服务器上训练集文件名为 OPERATIONS_TRAIN


def rows(name, limit=0):
    out = [json.loads(l) for l in open(f"{DATA}/{name}.jsonl", encoding="utf-8")]
    return out[:limit] if limit else out


def tiny(tok):
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    model = LlamaForCausalLM(cfg)
    cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads      # 旧版 transformers 无此属性
    model.eval()
    for layer in model.model.layers:
        layer.self_attn.q_proj = runtime.LoRA(layer.self_attn.q_proj)
        layer.self_attn.v_proj = runtime.LoRA(layer.self_attn.v_proj)
    torch.manual_seed(20261120)
    model.pyramid = runtime.PyramidComposer(model.model.layers[-1], model.config)
    return model


def t1(tok):
    stats = collections.Counter()
    for name, limit in (("DEV", 0), (TRAIN, 4000)):
        for r in rows(name, limit):
            it = ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok)
            it["slots"] = layout.colon_slots(it, tok)
            want = [f for f in it["fields"] if f in it["schema_fields"]]
            stats["items"] += 1
            if len(it["slots"]) != len(want) or [it["schema_fields"][s] for _, s in it["slots"]] != want:
                stats["slot_mismatch"] += 1
                if stats["slot_mismatch"] <= 3:
                    print("   MISMATCH", r["query_id"], it["answer"][:100], it["slots"], want)
            ids = it["answer_ids"]
            for t, s in it["slots"]:
                piece = tok.decode([ids[t]])
                stats["slots"] += 1
                stats["colon_last"] += int(piece.endswith(":"))
                stats["colon_first"] += int(piece.startswith(":") or piece.startswith('":'))
                if not piece.endswith(":"):
                    stats["straddle"] += 1
                    if stats["straddle"] <= 5:
                        print("   straddle:", repr(piece), "|", it["answer"][:80])
    return stats


def t2(tok):
    tb = layout.token_bytes(tok)
    stats = collections.Counter()
    for name, limit in (("DEV", 0), (TRAIN, 4000)):
        for r in rows(name, limit):
            it = ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok)
            it["slots"] = layout.colon_slots(it, tok)
            buf, prev, seen = bytearray(), 0, []
            for token in it["answer_ids"][:-1]:
                buf += tb[token]
                s = layout.next_slot(prev, bytes(buf), it["schema_fields"])
                prev = len(buf)
                if s is not None and s >= 0:
                    seen.append(s)
            stats["items"] += 1
            stats["parity_fail"] += int(seen != [s for _, s in it["slots"]])
            if seen != [s for _, s in it["slots"]] and stats["parity_fail"] <= 3:
                print("   PARITY FAIL", r["query_id"], it["answer"][:120], seen, it["slots"])
    return stats


def t3(tok):
    stats = collections.Counter()
    for r in rows("DEV", 1500):
        it = ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok)
        it["slots"] = layout.colon_slots(it, tok)
        n = len(it["answer_ids"])
        seq0, pred0 = layout.layout(n, [])
        assert pred0 == [i - 1 for i in range(n)] and [v for _, v in seq0] == list(range(n - 1))
        seq, pred = layout.layout(n, it["slots"])
        assert len(pred) == n and len(seq) == n - 1 + len(it["slots"])
        assert len(set(pred)) == n, "each answer token must have exactly one predictor"
        toks = [v for k, v in seq if k == "t"]
        assert toks == list(range(n - 1))
        for t, s in it["slots"]:                       # 状态紧随冒号 token；由状态位预测 a_{t+1}
            j = seq.index(("t", t))
            assert seq[j + 1] == ("s", s) and pred[t + 1] == j + 1
        stats["items"] += 1
    return stats


def t4(tok, model, n_items=12):
    tb = layout.token_bytes(tok)
    worst, count = 0.0, 0
    for r in rows(TRAIN, 200)[:n_items]:
        it = ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok)
        it["slots"] = layout.colon_slots(it, tok)
        for specialize in (False, True):
            logits, _ = local.build_inputs(model, it, specialize)
            gold = it["answer_ids"]
            out = local.decode(model, tok, it, len(gold), stops=[gold[-1]], mode="local",
                               choose=lambda i, lg: gold[min(i, len(gold) - 1)], trace=True, tbytes=tb)
            assert out["logits"].shape[0] == len(gold), (out["logits"].shape, len(gold))
            worst = max(worst, float((out["logits"] - logits).abs().max()))
            count += 1
    return dict(forwards=count, max_abs_diff=worst)


def t5(model, tok):
    it = ITEMS.tokenize_item(ITEMS.build_item(rows(TRAIN, 50)[-1], tok), tok)
    local.prepare([it], tok)
    expert_classes = {it["labels"][f]["action"] for f in it["fields"] if f in it["schema_fields"]} \
        & {"infer_symbol", "infer_number", "transform"}
    out = {}
    for specialize in (False, True):
        model.zero_grad(set_to_none=True)
        loss, row = local.item_loss(model, it, 1, specialize)
        assert torch.isfinite(loss) and loss.requires_grad
        loss.backward()
        grads = {n: float(p.grad.abs().sum()) for n, p in model.pyramid.named_parameters()
                 if p.grad is not None and float(p.grad.abs().sum()) > 0}
        # 软门控下所有专家都应收到梯度；硬路由下只有金标类别所属专家收到（base_copy 类无专家）
        hit = [n for n in grads if n.startswith("experts")]
        if not specialize:
            assert len(hit) == 3, grads
        else:
            assert bool(hit) == bool(expert_classes), (hit, expert_classes)
        assert "field_encode.weight" in grads
        out["hard" if specialize else "soft"] = dict(loss=round(float(loss), 4), expert_grads=len(hit))
    return out


def t6(model, tok):
    """干预有效性：在金标路径上 teacher forcing，注入之前各模式 logits 完全一致，注入之后 local 与 zero/perm/none 分离。"""
    row = next(r for r in rows("DEV", 400) if len(r["tool"]["parameters"]) >= 3 and len(r["arguments"]) >= 2)
    it = ITEMS.tokenize_item(ITEMS.build_item(row, tok), tok)
    local.prepare([it], tok)
    assert len(it["schema_fields"]) >= 2 and it["slots"]
    with torch.no_grad():                       # 放大 composer 状态，使随机小模型对状态敏感
        model.pyramid.field_encode.weight.mul_(5000.0)
        model.pyramid.bind_q.weight.mul_(5000.0)
    gold = it["answer_ids"]
    tb = layout.token_bytes(tok)
    tr = {}
    for mode in ("local", "zero", "perm", "none"):
        tr[mode] = local.decode(model, tok, it, len(gold), stops=[gold[-1]], mode=mode,
                                choose=lambda i, lg: gold[min(i, len(gold) - 1)], trace=True,
                                tbytes=tb)["logits"]
    first = min(t for t, _ in it["slots"]) + 1        # 首个由状态位预测的答案 token
    pre = float((tr["local"][:first] - tr["zero"][:first]).abs().max())
    post = {m: float((tr["local"][first:] - tr[m][first:]).abs().max()) for m in ("zero", "perm", "none")}
    assert pre < 1e-5, pre
    assert all(v > 1e-3 for v in post.values()), post
    return dict(first_state_prediction=first, pre_diff=pre, post_diff=post)


def main():
    tok = AutoTokenizer.from_pretrained(TOK)
    started = time.time()
    results = {}
    for name, fn in (("T1_layout", lambda: t1(tok)), ("T2_parity_tracker", lambda: t2(tok)),
                     ("T3_positions", lambda: t3(tok))):
        results[name] = dict(fn())
        print(name, json.dumps(results[name], ensure_ascii=False), f"({time.time() - started:.0f}s)")
    torch.manual_seed(0)
    model = tiny(tok)
    results["T4_forward_parity"] = t4(tok, model)
    print("T4_forward_parity", results["T4_forward_parity"], f"({time.time() - started:.0f}s)")
    results["T5_loss_grad"] = t5(model, tok)
    print("T5_loss_grad", results["T5_loss_grad"])
    results["T6_intervention"] = t6(model, tok)
    print("T6_intervention", json.dumps(results["T6_intervention"]))
    ok = (results["T1_layout"].get("slot_mismatch", 0) == 0
          and results["T2_parity_tracker"].get("parity_fail", 0) == 0
          and results["T4_forward_parity"]["max_abs_diff"] < 2e-3)
    print("I1_TESTS_RESULT", "PASS" if ok else "FAIL", f"({time.time() - started:.0f}s)")
    json.dump(results, open(os.environ.get("I1_OUT", ROOT + "/output/temp_scripts/I1_LOCAL_TESTS.json"), "w",
                           encoding="utf-8"),
              ensure_ascii=False, indent=1, default=str)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
