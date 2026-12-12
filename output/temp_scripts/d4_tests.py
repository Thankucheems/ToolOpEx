"""D4（证据绑定修复）的 CPU 测试：真实 tokenizer + 小型随机 Llama，不需要 GPU。

T1 接口      D4 composer 的返回与 I1 的 local.composer 同构（状态形状、aux 键、注意力归一）；键宽随邻居数变化；
             位置特征置零改变注意力；Binder 不注册为子模块；VD 的 oracle 注意力（跨度首 token 全质量）
T2 奇偶      teacher forcing 的 build_inputs logits ≡ 逐步解码（KV 缓存 + 注入）在金标路径上的 logits；两种读出 × 三种邻居数 + oracle 读出 × 两臂
T3 损失梯度  item_loss 有限；梯度到达 Binder 的 q/k/温度与 field_encode；bind.step 不会把 Binder 冻结；VD（无 Binder）下同样可训
T4 预阶段    只训绑定时，训练流上的跨度质量上升、bind 损失下降；换回原参数化 + 原损失（探针的 A1 格）同样可跑
T5 G 格      全部状态换成平均状态后状态位 logits 改变；评测时 G 格走替换路径、结束后 composer 复原
T6 基线兼容  不装 Binder（原 composer）时，绑定统计与敏感度诊断可运行
T7 全链路    worker 的预检 / 训练循环 / 检查点（含 Binder）/ 验证 / 六个评测格 / 诊断
T8 探针      六个格子逐格跑通；每格后 bind_q / field_encode 复原；预阶段配置的预定规则
T9 配置优先级 命令行 > 探针写下的配置 > 缺省；只做评测时沿用本 run 训练时的配置；取"自动"且探针未结束时会等
T10 VD 全链路 oracle 读出下：预检 / 训练循环（检查点不含 Binder）/ 六格 / 诊断（抄写类跨度质量恒为 1）

用法：python output/temp_scripts/d4_tests.py
"""
import argparse
import json
import math
import pathlib
import sys
import tempfile
import time

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
sys.path.insert(0, ROOT + "/output/temp_scripts")
import torch

from operation_bind import bind
from operation_bind import worker_bind as WB
from operation_local import local
from operation_pyramid import items as ITEMS, runtime, scoring_v2 as S2
import d4_probe as PR
import i1_local_tests as T
import i1_worker_smoke as SM
import plan_decode as PD

ORIG_COMPOSER = local.composer            # I1 的原 composer；T6 用它确认诊断不依赖 Binder
tok_global = None


def items_of(name, n, tok):
    rows = T.rows(name, n)
    return local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)


def fresh(tok, arm="experts"):
    torch.manual_seed(0)
    model = T.tiny(tok)
    object.__setattr__(model, "_arm", arm)
    runtime.trainable_parameters(model)
    return model


def with_bind_target(its):
    return [it for it in its if bind.has_bind_target(it)]


def t1(model, its):
    it = next(x for x in its if len(x["schema_fields"]) >= 2)
    _, ref = local.composer(model, it, False)                  # I1 原 composer 的 aux 键
    hidden = model.config.hidden_size
    widths = {}
    for context in (0, 1, 2):
        for read in ("embedding", "value"):
            bind.install(model, read=read, context=context)
            widths[context] = model.binder.k.weight.shape[1]
            for specialize in (False, True):
                cs, aux = bind.composer(model, it, specialize)
                assert cs.shape == (len(it["schema_fields"]), hidden), cs.shape
                assert set(aux) >= set(ref) | {"attention_heads", "parts"}, set(ref) - set(aux)
                assert aux["attention"].shape == (len(it["schema_fields"]), len(it["request_ids"]))
                assert abs(float(aux["attention"].sum(-1).mean()) - 1.0) < 1e-5
                assert aux["attention_heads"].shape == (model.binder.heads, len(it["schema_fields"]), len(it["request_ids"]))
                assert abs(float(aux["attention_heads"].sum(-1).mean()) - 1.0) < 1e-5
                assert torch.isfinite(cs).all() and aux["parts"]["read"].shape == cs.shape
    assert widths == {c: hidden * (2 * c + 1) + bind.FEAT for c in (0, 1, 2)}, widths
    assert "binder" not in model._modules, "Binder 不应注册为子模块（否则会被 runtime.trainable_parameters 冻结）"
    spec, request = runtime.embeddings_for(model, it)
    states = model.pyramid.field_states(spec.float())
    att = model.binder(states, request.float())
    nopos = model.binder(states, request.float(), pos=False)
    assert att.shape == nopos.shape == (model.binder.heads, len(states), len(request))
    assert not torch.allclose(att, nopos), "位置特征置零后注意力应改变"
    single = model.binder(states[:1], request.float()[:1])    # 只有一个请求 token：边界重复不出错
    assert single.shape == (model.binder.heads, 1, 1) and abs(float(single.sum()) - model.binder.heads) < 1e-5
    bind.install(model, read="oracle")
    assert getattr(model, "binder", None) is None and local.composer is bind.composer_oracle
    spanned = list(bind.spanned(it, len(it["schema_fields"])))
    assert spanned, "这题需要有带跨度的字段"
    att = bind.oracle_attention(it, torch.eye(len(it["request_ids"])))
    assert abs(float(att.sum(-1).mean()) - 1.0) < 1e-6
    for i, positions in spanned:                            # 跨度首 token 拿到全部质量；没有跨度的字段均匀
        assert int(att[i].argmax()) == positions[0] and abs(float(att[i, positions[0]]) - 1.0) < 1e-6
    rest = [i for i in range(len(att)) if i not in {i for i, _ in spanned}]
    assert all(abs(float(att[i].max()) - float(att[i].min())) < 1e-6 for i in rest)
    cs, aux = bind.composer_oracle(model, it, False)
    assert set(aux) >= set(ref) | {"parts"} and "attention_heads" not in aux and torch.isfinite(cs).all()
    return dict(hidden=hidden, heads=8, k_in=widths,
                pos_vs_nopos_max_diff=round(float((att - nopos).abs().max()), 5), ref_keys=sorted(ref))


def t2(model, its, n_items=10):
    tb = local.layout.token_bytes(tok_global)
    worst = {}
    configs = [(c, r) for c in (0, 1, 2) for r in ("embedding", "value")] + [(1, "oracle")]
    for context, read in configs:
        bind.install(model, read=read, context=context)
        w = 0.0
        for it in its[:n_items]:
            for specialize in (False, True):
                logits, _ = local.build_inputs(model, it, specialize)
                gold = it["answer_ids"]
                out = local.decode(model, tok_global, it, len(gold), stops=[gold[-1]], mode="local",
                                   choose=lambda i, lg: gold[min(i, len(gold) - 1)], trace=True, tbytes=tb)
                assert out["logits"].shape[0] == logits.shape[0]
                w = max(w, float((out["logits"] - logits).abs().max()))
        worst[f"{read}_c{context}"] = w
    return worst


def t3(model, its):
    bind.install(model, read="embedding")
    it = max(its, key=lambda x: len(x["span_positions"]))
    assert it["span_positions"], "测试题需要带证据跨度"
    out = {}
    for specialize in (False, True):
        model.zero_grad(set_to_none=True)
        loss, row = bind.item_loss(model, it, 1, specialize)
        assert torch.isfinite(loss) and loss.requires_grad
        loss.backward()
        grads = {n: float(p.grad.abs().sum()) for n, p in model.binder.named_parameters() if p.grad is not None}
        assert set(grads) == {"q.weight", "k.weight", "log_tau"} and all(v > 0 for v in grads.values()), grads
        assert float(model.pyramid.field_encode.weight.grad.abs().sum()) > 0
        optimizer = torch.optim.AdamW(bind.trainable(model), lr=1e-3)
        before = model.binder.k.weight.detach().clone()
        r = bind.step(model, optimizer, [it], 1, specialize, time.monotonic() + 60)
        assert math.isfinite(r["loss"]) and r["grad_norm"] > 0
        assert all(p.requires_grad for p in model.binder.parameters()), "runtime.trainable_parameters 冻结了 Binder"
        assert not torch.equal(before, model.binder.k.weight), "Binder 没有被更新"
        out["hard" if specialize else "soft"] = dict(loss=round(float(loss), 4), bind=round(row["bind"], 4))
    no_target = next(x for x in its if not bind.has_bind_target(x))
    loss, row = bind.item_loss(model, no_target, 1, False)    # 没有绑定目标的题：绑定项为 0，总损失仍有梯度
    assert row["bind"] == 0.0 and loss.requires_grad
    r = bind.step(model, torch.optim.AdamW(bind.trainable(model), lr=1e-3), [no_target], 1, False, time.monotonic() + 60)
    assert r["bind"] == 0.0 and r["items"] == 1 and math.isfinite(r["loss"])
    bind.install(model, read="oracle")                      # VD：没有 Binder，损失仍有限、可训；可训参数里没有 Binder
    assert getattr(model, "binder", None) is None and len(bind.trainable(model)) == len(
        [p for p in runtime.trainable_parameters(model) if p.requires_grad])     # 没有 Binder：可训参数只有 LoRA + composer
    loss, row = bind.item_loss(model, it, 1, False)
    assert torch.isfinite(loss) and loss.requires_grad and abs(row["bind"]) < 1e-6      # oracle 注意力下 bind 损失为 0
    r = bind.step(model, torch.optim.AdamW(bind.trainable(model), lr=1e-3), [it], 1, False, time.monotonic() + 60)
    assert math.isfinite(r["loss"]) and r["grad_norm"] > 0
    out["oracle"] = dict(loss=round(float(loss), 4), bind=row["bind"], trainable=sum(p.numel() for p in bind.trainable(model)))
    bind.install(model, read="embedding")
    return out


def t4(model, its):
    sub = with_bind_target(its)
    assert len(sub) >= 24, len(sub)
    sub = sub[:24]
    batches = [sub[i:i + 8] for i in range(0, 24, 8)]
    history = bind.b1_train(model, batches * 20, dict(train=sub), lr=2e-2, eval_every=10, log=lambda s: None)
    first_train = next(h for h in history if h["train_loss"] is not None)
    assert history[-1]["train"]["n"] > 0 and history[-1]["train"]["uniform"] > 0
    P = model.pyramid
    worst = PR.check_orig(model, sub)                         # 原参数化的逐头算式复现冻结 evidence
    saved = {n: getattr(P, n).weight.detach().clone() for n in ("bind_q", "field_encode")}
    attention, loss, params = PR.setup_cell(model, PR.CELLS[0])
    a1 = bind.b1_train(model, batches * 5, dict(train=sub), lr=2e-2, eval_every=5, log=lambda s: None,
                       attention=attention, loss=loss, params=params)
    changed = [n for n, p in zip(("bind_q", "field_encode"), params) if not torch.equal(p.detach(), saved[n])]
    assert changed, "原参数化这一格没有训练"
    with torch.no_grad():                                     # 小模型上嵌入范数极小，logit ≈ 0，质量停在均匀基线属正常
        for n, v in saved.items():
            getattr(P, n).weight.copy_(v)
    assert a1[-1]["train"]["n"] > 0 and "train_nopos" not in a1[-1]   # 原参数化没有位置特征可消融
    return dict(mass_init=history[0]["train"]["mass"], mass_end=history[-1]["train"]["mass"],
                entropy_init=history[0]["train"]["entropy"], entropy_end=history[-1]["train"]["entropy"],
                loss_first=first_train["train_loss"], loss_end=history[-1]["train_loss"], steps=len(batches) * 20,
                orig_mass_init=a1[0]["train"]["mass"], orig_mass_end=a1[-1]["train"]["mass"],
                orig_reproduce_evidence=worst)


def t5(model, its):
    out_dir = pathlib.Path(tempfile.mkdtemp(prefix="d4_g_"))
    with torch.no_grad():                     # 放大 composer 参数，使随机小模型对状态敏感（未放大时输出与状态无关）
        for p in model.pyramid.parameters():
            p.mul_(6.0)
    bind.install(model, read="embedding")
    items = its[:12]
    rows = bind.sensitivity(model, tok_global, items, items, bind.states_table(model, items), bind.schema_pairs(items))
    agg = bind.aggregate_sensitivity(rows)
    assert agg["all_G"]["mean_kl"] > 0 and agg["all_L"]["state"] == agg["all_G"]["state_positions"], agg["all_G"]
    real, calls = local.composer, []

    def spy(m, i, s):                         # 计数：G 格的常量 composer 内部仍会调用真 composer 求 aux
        calls.append(1)
        return real(m, i, s)
    local.composer = spy
    WB.eval_cells(S2, model, tok_global, items, out_dir, ["L", "G"], time.monotonic() + 600)
    assert local.composer is spy, "评测后 composer 未复原"
    local.composer = real
    n = {c: sum(1 for _ in open(out_dir / f"{c}_DEV.jsonl", encoding="utf-8")) for c in "LG"}
    # L 格 12 次 + G 格求平均状态 12 次 + G 格逐题求 aux 12 次
    assert n == dict(L=len(items), G=len(items)) and len(calls) == 3 * len(items), (n, len(calls))
    return dict(G_kl=agg["all_G"]["mean_kl"], G_disagree_rate=agg["all_G"]["disagree_rate"],
                P_disagree_rate=agg["all_P"]["disagree_rate"], composer_calls=len(calls))


def t6(model, its):
    local.composer = ORIG_COMPOSER            # 不装 Binder：I1 原 composer 下诊断须可运行
    stats = bind.binding_stats(model, its[:40])
    keys = stats["stats"]
    assert keys["mass_copy"]["n"] > 0 and "att_cos_across_fields" in keys
    assert "att_cos_across_fields_per_head" not in keys and keys["norms_per_field"] == {}
    assert "copy_fields" not in stats and stats["fields"] > 0
    dev = its[:60]
    rows = bind.sensitivity(model, tok_global, dev, dev[::3], bind.states_table(model, dev), bind.schema_pairs(dev))
    agg = bind.aggregate_sensitivity(rows)
    assert agg["all_G"]["state_positions"] == agg["all_L"]["state"]
    assert agg["all_G"]["delta_hit"] == agg["all_G"]["gold_hit"] - agg["all_G"]["gold_hit_L"]
    return dict(mass_copy=keys["mass_copy"]["mean"], G_rate=agg["all_G"]["disagree_rate"])


def t7(model, its):
    W = SM.W
    b1 = WB.b1_config(argparse.Namespace(skip_train=False, b1_field_encode="auto", b1_context=1, variant="VB", b1_wait=0),
                      pathlib.Path(tempfile.mkdtemp(prefix="d4_root_")), pathlib.Path(tempfile.mkdtemp()))
    bind.install(model, read="embedding", context=b1["context"])
    params = bind.trainable(model)
    train, val = its[:30], its[30:]
    out = pathlib.Path(tempfile.mkdtemp(prefix="d4_smoke_"))
    model.eval()
    pre = SM.WL.preflight(S2, model, tok_global, train[:4], local.layout.token_bytes(tok_global))
    assert pre["passed"], pre
    history = bind.b1_train(model, [train[i:i + 8] for i in range(0, 24, 8)], dict(train=train[:24]), lr=1e-2,
                            eval_every=1, log=lambda s: None, train_field_encode=True, ablate_pos=True)
    # 没有带跨度的 schema 字段的题在预阶段没有绑定目标：跳过而不是对一个不带梯度的 0 做 backward
    no_target = sum(not bind.has_bind_target(it) for it in train[:24])
    assert no_target > 0 and history[-1]["items_without_target"] == no_target, (no_target, history[-1])
    assert "train_nopos" in history[-1] and history[-1]["train_nopos"]["n"] == history[-1]["train"]["n"]
    optimizer = torch.optim.AdamW(params, lr=W.LR, weight_decay=0.01)
    info = WB.train_loop(W, S2, model, tok_global, optimizer, train, val, out, 20270211,
                         time.monotonic() + 600, max_steps=3)
    updates = [json.loads(l) for l in open(out / "UPDATES.jsonl", encoding="utf-8")]
    assert len(updates) == 3 and all(math.isfinite(u["loss"]) for u in updates)
    assert (out / "checkpoint_final.pt").exists() and (out / "binder_final.pt").exists()
    assert (out / "VALIDATION.json").exists() and info["steps"] == 3
    saved = torch.load(out / "binder_final.pt", weights_only=True)
    assert set(saved) == set(model.binder.state_dict())
    dev = its[30:36]
    summary = WB.eval_cells(S2, model, tok_global, dev, out, ["L", "Z", "P", "N", "O", "G"],
                            time.monotonic() + 600, PD=PD)
    assert all(summary[c]["n"] == len(dev) for c in "LZPNOG")
    stats = bind.binding_stats(model, dev)
    assert stats["copy_fields"]["with_pos"]["n"] == stats["copy_fields"]["without_pos"]["n"] > 0
    nrm = stats["stats"]["norms_per_field"]             # composer 状态 = 字段编码 + 证据读取 + 专家输出：范数应各不相同，
    assert len(set(nrm.values())) == 4 and nrm["composer_state"] <= sum(       # 且合向量的范数不超过各分量范数之和
        nrm[k] for k in ("field_encode", "evidence_read", "expert_out")) + 1e-3, nrm
    sens = bind.sensitivity(model, tok_global, dev, dev[::2], bind.states_table(model, dev), bind.schema_pairs(dev))
    assert stats["fields"] > 0 and sens
    return dict(b1_mass=[h["train"]["mass"] for h in history], steps=info["steps"], items_without_target=no_target,
                copy_fields=stats["copy_fields"], cells={c: summary[c]["semantic"] for c in summary})


def t8(model, its):
    sub = with_bind_target(its)
    sub, dev = sub[:24], sub[24:40]
    batches = [sub[i:i + 8] for i in range(0, 24, 8)]
    P = model.pyramid
    saved = (P.bind_q.weight.detach().clone(), P.field_encode.weight.detach().clone())
    results = [PR.run_cell(model, cell, batches * 2, dict(train=sub, dev=dev), lr=2e-2, eval_every=2, log=lambda s: None)
               for cell in PR.CELLS]
    assert all(torch.equal(getattr(P, n).weight, v) for n, v in zip(("bind_q", "field_encode"), saved)), "各格须回到同一状态"
    assert not hasattr(model, "binder") and not hasattr(model, "bind_cfg")
    for r in results:
        last = r["history"][-1]
        assert r["n_params"] > 0 and last["train"]["n"] > 0 and last["dev"]["n"] > 0
        assert (("dev_nopos" in last) == (r["param"] == "d4")), r["name"]
        assert (r["tau"] is None) == (r["param"] == "orig")
        assert math.isfinite(last["train_loss"])
        if r["param"] == "d4":                               # Binder 尺度不敏感：几十步内跨度质量应上升
            assert last["train"]["mass"] > r["history"][0]["train"]["mass"], r["name"]
    n = {r["name"]: r["n_params"] for r in results}
    hidden = model.config.hidden_size
    binder_only = sum(p.numel() for p in bind.Binder(hidden, context=1).parameters())
    assert n["A1_orig_param__orig_loss"] == 2 * hidden * hidden            # bind_q + field_encode
    assert n["B3_d4_param__d4_loss__binder_only"] == binder_only
    assert n["B4_d4_param__d4_loss__binder_only_unigram"] < binder_only    # 键只看单个 token，键投影更窄
    assert n["B2_d4_param__d4_loss__field_encode"] == binder_only + hidden * hidden
    cfg = PR.select_b1_config(results)
    selectable = {r["name"] for r in results if "selectable" in r}
    assert cfg["chosen"] in selectable and set(cfg["dev_mass"]) == selectable
    assert cfg["field_encode"] == next(r for r in results if r["name"] == cfg["chosen"])["field_encode"]

    def case(name, mass, prefer, field_encode, context):    # 规则的单元检查
        return dict(name=name, selectable=prefer, field_encode=field_encode, context=context,
                    history=[dict(dev=dict(mass=mass))])
    rule = lambda cells: PR.select_b1_config(cells)["chosen"]
    assert rule([case("B2", 0.60, 1, True, 1), case("B3", 0.59, 0, False, 1), case("B4", 0.30, 2, False, 0)]) == "B3"
    assert rule([case("B2", 0.60, 1, True, 1), case("B3", 0.55, 0, False, 1), case("B4", 0.30, 2, False, 0)]) == "B2"
    assert rule([case("B2", 0.20, 1, True, 1), case("B3", 0.30, 0, False, 1), case("B4", 0.50, 2, False, 0)]) == "B4"
    return dict(cells={r["name"]: dict(mass_train=r["history"][-1]["train"]["mass"], mass_dev=r["history"][-1]["dev"]["mass"],
                                       tau=r["tau"], n_params=r["n_params"]) for r in results},
                chosen=cfg["chosen"])


def t9():
    args = lambda **kw: argparse.Namespace(**{**dict(skip_train=False, b1_field_encode="auto", b1_context=-1, variant="VB",
                                                   b1_wait=0.02), **kw})
    run_root = pathlib.Path(tempfile.mkdtemp(prefix="d4_cfg_"))
    run_dir = run_root / "S1_shared_VB"
    run_dir.mkdir()
    every, WB.B1_WAIT_EVERY = WB.B1_WAIT_EVERY, 0.2
    try:
        t0 = time.monotonic()
        WB.b1_config(args(b1_context=1), run_root, run_dir)  # 命令行指定了配置 / 不跑预阶段的变体：不等
        WB.b1_config(args(variant="VD"), run_root, run_dir)
        WB.b1_config(args(variant="I1"), run_root, run_dir)
        assert time.monotonic() - t0 < 5
        t0 = time.monotonic()
        c = WB.b1_config(args(), run_root, run_dir)          # 探针没跑也没写配置：等到超时，用缺省
        assert time.monotonic() - t0 >= 1.0 and c == dict(field_encode=False, context=1, source="default"), c
        (run_root / "logs").mkdir()
        (run_root / "logs" / "PROBE.EXIT.json").write_text("{}", encoding="utf-8")
        t0 = time.monotonic()
        WB.b1_config(args(), run_root, run_dir)              # 探针已结束（即使失败）即返回
        WB.b1_config(args(b1_context=1), run_root, run_dir)  # 命令行指定了配置 / 基线补格：不等
        WB.b1_config(args(variant="I1"), run_root, run_dir)
        assert time.monotonic() - t0 < 5
    finally:
        WB.B1_WAIT_EVERY = every
    (run_root / "logs" / "PROBE.EXIT.json").unlink()
    (run_root / "PROBE").mkdir()
    (run_root / "PROBE" / "B1_CONFIG.json").write_text(json.dumps(dict(field_encode=True, context=0, chosen="x")), encoding="utf-8")
    c = WB.b1_config(args(), run_root, run_dir)
    assert c == dict(field_encode=True, context=0, source="probe"), c
    c = WB.b1_config(args(b1_field_encode="no"), run_root, run_dir)
    assert c["field_encode"] is False and c["context"] == 0 and c["source"] == "cli", c
    c = WB.b1_config(args(b1_context=2), run_root, run_dir)
    assert c["field_encode"] is True and c["context"] == 2, c
    (run_dir / "B1.json").write_text(json.dumps(dict(steps=1500, config=dict(field_encode=True, context=2, source="probe"))),
                                     encoding="utf-8")
    c = WB.b1_config(args(skip_train=True), run_root, run_dir)
    assert c["field_encode"] is True and c["context"] == 2 and c["source"] == "saved", c
    return dict(default="binder_only_ctx1", precedence="cli > probe > default; skip-train uses B1.json; waits for probe when auto")


def t10(model, its):
    W = SM.W
    assert bind.install(model, read="oracle") is None and getattr(model, "binder", None) is None
    train, val = its[:30], its[30:]
    out = pathlib.Path(tempfile.mkdtemp(prefix="d4_oracle_"))
    model.eval()
    pre = SM.WL.preflight(S2, model, tok_global, train[:4], local.layout.token_bytes(tok_global))
    assert pre["passed"], pre
    info = WB.train_loop(W, S2, model, tok_global, torch.optim.AdamW(bind.trainable(model), lr=W.LR, weight_decay=0.01),
                         train, val, out, 20270211, time.monotonic() + 600, max_steps=3)
    assert info["steps"] == 3 and (out / "checkpoint_final.pt").exists() and not list(out.glob("binder_*.pt"))
    dev = its[30:36]
    summary = WB.eval_cells(S2, model, tok_global, dev, out, ["L", "Z", "P", "N", "O", "G"], time.monotonic() + 600, PD=PD)
    assert all(summary[c]["n"] == len(dev) for c in "LZPNOG")
    stats = bind.binding_stats(model, dev)
    assert "copy_fields" not in stats and stats["stats"]["mass_copy"]["n"] > 0
    assert stats["stats"]["mass_copy"]["mean"] == 1.0 and stats["stats"]["argmax_in_span"]["mean"] == 1.0
    sens = bind.sensitivity(model, tok_global, dev, dev[::2], bind.states_table(model, dev), bind.schema_pairs(dev))
    agg = bind.aggregate_sensitivity(sens)
    return dict(mass_copy=stats["stats"]["mass_copy"]["mean"], G_kl=agg["all_G"]["mean_kl"],
                G_disagree_rate=agg["all_G"]["disagree_rate"], cells={c: summary[c]["semantic"] for c in summary})


def main():
    global tok_global
    tok_global = T.AutoTokenizer.from_pretrained(T.TOK)
    its = items_of("TRAIN", 120, tok_global)
    r = {}
    model = fresh(tok_global)
    r["T1"] = t1(model, its); print("T1 接口", r["T1"])
    r["T2"] = t2(model, its); print("T2 奇偶 最大绝对差", r["T2"])
    assert max(r["T2"].values()) < 1e-4, r["T2"]
    r["T3"] = t3(model, its); print("T3 损失梯度", r["T3"])
    bind.install(model, read="embedding")
    r["T4"] = t4(model, its); print("T4 预阶段", r["T4"])
    assert r["T4"]["mass_end"] > r["T4"]["mass_init"] and r["T4"]["loss_end"] < r["T4"]["loss_first"], r["T4"]
    r["T5"] = t5(model, its); print("T5 G 格", r["T5"])
    r["T6"] = t6(model, its); print("T6 基线兼容", r["T6"])
    r["T7"] = t7(fresh(tok_global), its); print("T7 全链路", r["T7"])
    r["T8"] = t8(fresh(tok_global), its); print("T8 探针", r["T8"])
    r["T9"] = t9(); print("T9 配置优先级", r["T9"])
    r["T10"] = t10(fresh(tok_global), its); print("T10 VD 全链路", r["T10"])
    print("全部通过")


if __name__ == "__main__":
    main()
