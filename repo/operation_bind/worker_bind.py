"""D4 worker：证据绑定修复的训练与评测（服务器端入口）。

变体（均用 I1 布局：composer 状态插在各字段自己的冒号之后；调度、学习率、损失权重与 I1 相同）：
  VB  预阶段（只训绑定，1e-3 × 1500 步，批序与联合训练相同）→ 联合训练，读出 = 请求 token 嵌入（主实验）
  VC  预阶段 → 联合训练，读出 = 基座第 13 层的 v 投影（原设计的读出空间）
  VD  上限诊断：不用 Binder，读出 = 金标证据跨度首 token 的嵌入（用了标注，只用来量上限，不是可用的方法）
  I1  基线补格：不装 Binder，读已有的 I1 checkpoint，只跑评测格
预阶段配置（是否连 field_encode 一起训、键取几个邻居）缺省读探针按预定规则写下的 runs/OP16_BIND/PROBE/B1_CONFIG.json，
没有则只训 Binder、键含左右各 1 个邻居；--b1-field-encode / --b1-context 可覆盖。

评测格（写在 run 目录下的 {格}_DEV.jsonl，评分用 scoring_v2 的当前主判据）：
  L 正常注入    O 金标计划 + 注入    G 所有字段的状态换成 DEV 上的平均状态（自由解码下"解码器是否读状态"）
  Z 零向量  P 错位字段状态  N 不注入（同 I1）
另写 BIND.json（绑定是否形成，含位置特征消融）与 SENS.json（金标路径上把状态换成 P/X/M/G 的逐位比较）。

用法（服务器，项目父目录下）：
  python -m TokMem_OP8_composable_20261110.operation_bind.worker_bind shared 20270211 --variant VB --cells L,P,O,G
  python -m TokMem_OP8_composable_20261110.operation_bind.worker_bind shared 20270211 --variant I1 --cells G --no-diag
"""
import argparse
import collections
import json
import os
import sys
import time
import traceback

import torch

from . import bind

try:                                   # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from ..operation_local import local, worker_local
except ImportError:                    # 本地：repo/ 直接在 sys.path 上
    from operation_local import local, worker_local

RUN_NAME = "OP16_BIND"
VARIANTS = {"VB": dict(b1=1500, read="embedding"), "VC": dict(b1=1500, read="value"),
            "VD": dict(b1=0, read="oracle")}
CELLS = ("L", "Z", "P", "N", "O", "G")
MODE_OF = {"Z": "zero", "P": "perm", "N": "none"}
B1_LR, B1_EVAL_EVERY, B1_DEV_STRIDE = 1e-3, 250, 3
B1_DEFAULT = dict(field_encode=False, context=1)    # 预阶段缺省只训 Binder，键含左右各 1 个邻居
B1_WAIT_EVERY = 60                                  # 等探针时的查询间隔（秒）
SENS_FOCUS = "euclidean_distance"
NO_B1 = ("I1", "VD")                        # 不跑预阶段、也不必等探针配置的变体


def wait_for_probe(run_root, minutes):
    """本道的作业可能先于探针启动：等探针写下配置（或已结束）再取，超时则用缺省。"""
    deadline = time.monotonic() + minutes * 60
    while time.monotonic() < deadline:
        if (run_root / "PROBE" / "B1_CONFIG.json").exists() or (run_root / "logs" / "PROBE.EXIT.json").exists():
            return
        time.sleep(B1_WAIT_EVERY)


def b1_config(args, run_root, run_dir):
    """预阶段配置（是否连 field_encode 一起训、键的邻居数）：
    命令行 > 探针按预定规则写下的 PROBE/B1_CONFIG.json > 缺省；只做评测（--skip-train）时沿用本 run 训练时的配置。
    配置取"自动"的 D4 run 若先于探针启动，先等探针（上限 --b1-wait 分钟）。"""
    cfg = dict(B1_DEFAULT, source="default")
    if (args.b1_field_encode == "auto" and args.b1_context < 0 and not args.skip_train
            and args.variant not in NO_B1):
        wait_for_probe(run_root, args.b1_wait)
    saved = run_dir / "B1.json" if args.skip_train else run_root / "PROBE" / "B1_CONFIG.json"
    if saved.exists():
        stored = json.loads(saved.read_text(encoding="utf-8"))
        cfg.update({k: v for k, v in stored.get("config", stored).items() if k in B1_DEFAULT},
                   source="saved" if args.skip_train else "probe")
    if args.b1_field_encode != "auto":
        cfg.update(field_encode=args.b1_field_encode == "yes", source="cli")
    if args.b1_context >= 0:
        cfg.update(context=args.b1_context, source="cli")
    return cfg


def train_loop(W, S, model, tok, optimizer, train, val, out, seed, deadline, writer=None, max_steps=0):
    """与 worker_local.train_loop 相同的调度；每步用 bind.step，检查点旁另存 Binder。"""
    batches = W.schedule(train, seed)
    if max_steps:
        batches = batches[:max_steps]
    total = len(batches)
    checkpoints = {total * i // 4 for i in range(1, 5)}
    specialize = getattr(model, "_arm", "") == "experts"
    validation_log = []
    started = time.monotonic()
    model.train()
    with open(out / "UPDATES.jsonl", "w", encoding="utf-8") as log:
        for i, batch in enumerate(batches, 1):
            phase = W.phase_of(i, total)
            lr = W.lr_at(i, total)
            for group in optimizer.param_groups:
                group["lr"] = lr
            row = bind.step(model, optimizer, batch, phase, specialize, deadline)
            row.update(step=i, phase=phase, lr=lr, seconds=time.monotonic() - started)
            log.write(json.dumps(row, default=str) + "\n")
            log.flush()
            if writer:
                writer.add(i, {k: v for k, v in row.items() if isinstance(v, (int, float))
                               and k not in ("step", "phase", "seconds")}, time.time())
            if i in checkpoints:
                path = out / (f"checkpoint_{i:05d}.pt" if i != total else "checkpoint_final.pt")
                W.save_ckpt(path, model, optimizer, i, seed)
                if getattr(model, "binder", None) is not None:
                    torch.save(model.binder.state_dict(), path.with_name(path.name.replace("checkpoint", "binder")))
                model.eval()
                score, n, macro = worker_local.validate(W, S, model, tok, val)
                validation_log.append(dict(step=i, semantic=score, class_macro=macro, n=n))
                json.dump(validation_log, open(out / "VALIDATION.json", "w", encoding="utf-8"))
                model.train()
    chosen = max(validation_log, key=lambda x: (x["semantic"], x["class_macro"], -x["step"])) \
        if validation_log else dict(step=0, semantic=0, class_macro=0.0, n=0)
    return dict(steps=total, selected=chosen["step"], validation=validation_log)


@torch.inference_mode()
def eval_cells(S, model, tok, items, out, cells, deadline, PD=None, limit=0):
    """逐格生成并评分。G 格把所有字段的状态换成评测集上的平均状态（aux 照常计算，供 copy 头使用）。"""
    if limit:
        items = items[:limit]
    tbytes = local.layout.token_bytes(tok)
    V = masker = None
    if "O" in cells and PD is not None:
        V = PD.Vocab(tok)
        masker = PD.Masker(V, next(model.parameters()).device, model.get_output_embeddings().weight.shape[0])
    hard = getattr(model, "_arm", "") == "experts"
    ORIG = local.composer
    summary = {}
    for cell in cells:
        if cell == "G":
            mean = torch.cat([ORIG(model, it, hard)[0] for it in items]).mean(0)

            def const(model_, item, specialize, _m=mean, _o=ORIG):
                cs, aux = _o(model_, item, specialize)
                return _m.to(cs).expand(len(cs), -1).clone(), aux
            local.composer = const
        totals = collections.Counter()
        started = time.monotonic()
        try:
            with open(out / f"{cell}_DEV.jsonl", "w", encoding="utf-8") as fo:
                for it in items:
                    if time.monotonic() > deadline:
                        raise TimeoutError("evaluation_deadline")
                    plan = dict(V=V, masker=masker, state=PD.PlanState(it["fields"], "O")) if cell == "O" else None
                    try:
                        stream = local.decode(model, tok, it, 512, stops=[tok.eos_token_id],
                                              mode=MODE_OF.get(cell, "local"), plan=plan, tbytes=tbytes)
                        text = stream["text"]
                    except RuntimeError as exc:                 # 计划约束被违反：记为无效输出
                        text, stream = "", dict(text="", terminated=False, error=str(exc)[:200])
                    res = S.evaluate(text, json.loads(it["answer"]), it["schema_params"])
                    totals.update(n=1, valid=res["valid"], semantic=res["semantic"], strict=res["strict"],
                                  conv=res["semantic_conv_l4"])
                    fo.write(json.dumps(dict(query_id=it["query_id"], family_id=it["family_id"], text=text[:600],
                                             terminated=stream.get("terminated"), tokens=stream.get("output_tokens"),
                                             error=stream.get("error"), result=res), ensure_ascii=False) + "\n")
        finally:
            local.composer = ORIG
        summary[cell] = dict(totals, seconds=round(time.monotonic() - started, 1))
    return summary


def main():
    from ..op_direct.common import E, ROOT
    from ..op_direct.wait_exit import start_ticks
    from ..operation_pyramid import items as ITEMS, scoring_v2 as S2, worker as W

    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=("shared", "experts"))
    parser.add_argument("seed", type=int)
    parser.add_argument("--variant", default="VB", choices=("VB", "VC", "VD", "I1"))
    parser.add_argument("--cells", default="L,O,G", help="逗号分隔，取值 L Z P N O G")
    parser.add_argument("--b1-steps", type=int, default=0, help="覆盖变体默认的预阶段步数")
    parser.add_argument("--b1-field-encode", default="auto", choices=("auto", "yes", "no"),
                        help="预阶段是否连 field_encode 一起训（auto：用探针选定的配置，无则缺省只训 Binder）")
    parser.add_argument("--b1-context", type=int, default=-1,
                        help="Binder 的键取左右各几个邻居（-1：用探针选定的配置，无则缺省 1）")
    parser.add_argument("--b1-wait", type=int, default=180, help="探针还没写下配置时最多等多少分钟（超时用缺省）")
    parser.add_argument("--sens-stride", type=int, default=3, help="SENS 诊断的抽样步长（冒烟用大步长）")
    parser.add_argument("--no-diag", action="store_true", help="不写 BIND.json / SENS.json（基线补格用）")
    parser.add_argument("--max-steps", type=int, default=0, help="冒烟测试：联合训练只跑前 N 步")
    parser.add_argument("--limit", type=int, default=0, help="冒烟测试：评测只取前 N 题")
    parser.add_argument("--skip-train", action="store_true", help="用本 run 目录已有的 checkpoint 只做评测")
    parser.add_argument("--tag", default="", help="run 目录名后缀（冒烟用，如 _SMOKE）")
    parser.add_argument("--val-cap", type=int, default=0, help="冒烟测试：验证只取前 N 题")
    args = parser.parse_args()
    cells = [c.strip().upper() for c in args.cells.split(",") if c.strip()]
    assert all(c in CELLS for c in cells), cells

    name = f"S{args.seed}_{args.arm}_{args.variant}{args.tag}"
    run_root = ROOT / "runs" / RUN_NAME
    out = run_root / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "EXIT.json").exists() and not args.skip_train and args.variant != "I1":
        previous = out.with_name(f"{name}_old_{int(time.time())}")    # 上次尝试的产物整体挪开，避免新旧混淆
        out.rename(previous)
        out.mkdir()
    handle = dict(run_id=f"{RUN_NAME}/{name}", pid=os.getpid(), start_ticks=start_ticks(os.getpid()),
                  uid=os.getuid(), gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), cells=cells, variant=args.variant,
                  argv=sys.argv[1:])
    E.write(out / "HANDLE.json", handle)
    started = time.monotonic()
    error = None
    try:
        model, tok, _ = W.load_model(args.arm)
        cfg = VARIANTS.get(args.variant, dict(b1=0, read="embedding"))
        b1 = b1_config(args, run_root, out)
        handle.update(b1=b1, read=cfg["read"])
        E.write(out / "HANDLE.json", handle)
        if args.variant == "I1":                   # 基线：沿用 I1 的 composer 与 checkpoint，只补评测格
            src = ROOT / "runs" / worker_local.RUN_NAME / f"S{args.seed}_{args.arm}"
            ckpt = torch.load(src / "checkpoint_final.pt", map_location="cpu", weights_only=True)
            model.pyramid.load_state_dict(ckpt["pyramid"])
            W.load_lora(model, ckpt["lora"])
        else:
            bind.install(model, read=cfg["read"], context=b1["context"])
            train, val = W.build_cache(tok)
            local.prepare(train + val, tok)
            if args.val_cap:
                val = val[:args.val_cap]
            if not args.skip_train:
                stage_a = W.RUN / f"S{args.seed}_plain" / "checkpoint_final.pt"
                assert stage_a.exists(), "stage A checkpoint missing"
                W.load_lora(model, torch.load(stage_a, map_location="cpu", weights_only=True)["lora"])
                b1_steps = args.b1_steps or cfg["b1"]
                if b1_steps:
                    batches = W.schedule(train, args.seed)
                    sample = [it for b in batches[:64] for it in b]
                    rows_b1 = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
                    dev_b1 = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows_b1], tok)
                    history = bind.b1_train(model, batches[:b1_steps], dict(train_sample=sample, dev=dev_b1[::B1_DEV_STRIDE]),
                                            lr=B1_LR, eval_every=B1_EVAL_EVERY, train_field_encode=b1["field_encode"],
                                            ablate_pos=True)
                    E.write(out / "B1.json", dict(steps=b1_steps, lr=B1_LR, read=cfg["read"], config=b1, history=history))
                    torch.save(model.binder.state_dict(), out / "binder_b1.pt")
                model.eval()
                pre = worker_local.preflight(S2, model, tok, train[:6], local.layout.token_bytes(tok))
                E.write(out / "PREFLIGHT.json", dict(pre, peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)))
                assert pre["passed"], pre
                torch.cuda.reset_peak_memory_stats()
                optimizer = torch.optim.AdamW(bind.trainable(model), lr=W.LR, weight_decay=0.01)
                info = train_loop(W, S2, model, tok, optimizer, train, val, out, args.seed, started + 259200,
                                  writer=worker_local._writer(out), max_steps=args.max_steps)
                info["peak_reserved_GiB_after_train"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
                E.write(out / "TRAIN.json", info)
            else:
                ckpt = torch.load(out / "checkpoint_final.pt", map_location="cpu", weights_only=True)
                model.pyramid.load_state_dict(ckpt["pyramid"])
                W.load_lora(model, ckpt["lora"])
                if getattr(model, "binder", None) is not None:
                    model.binder.load_state_dict(torch.load(out / "binder_final.pt", map_location="cpu", weights_only=True))
        model.eval()
        rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
        if args.limit:
            rows = rows[:args.limit]
        dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
        PD = None
        if "O" in cells:
            sys.path.insert(0, str(ROOT))
            import plan_decode as PD
            ok, _ = PD.selftest(dict(ITEMS=ITEMS, DATA=str(W.DATA)), tok, PD.Vocab(tok))
            assert ok, "plan decoder selftest failed"
        if not args.no_diag:
            E.write(out / "BIND.json", bind.binding_stats(model, dev))
            sample = [it for k, it in enumerate(dev) if k % args.sens_stride == 0 or it["family_id"] == SENS_FOCUS]
            sens = bind.sensitivity(model, tok, dev, sample, bind.states_table(model, dev), bind.schema_pairs(dev))
            E.write(out / "SENS.json", dict(sample=len(sample), agg=bind.aggregate_sensitivity(sens), rows=sens))
        summary = eval_cells(S2, model, tok, dev, out, cells, started + 259200, PD=PD)
        E.write(out / "EVALUATION.json", summary)
        print("CELLS", json.dumps(summary, default=str), flush=True)
        E.write(out / "DONE.json", dict(seconds=time.monotonic() - started))
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
    E.write(out / "EXIT.json", dict(handle, exit_code=int(error is not None), error=error,
                                    seconds=time.monotonic() - started))
    raise SystemExit(int(error is not None))


if __name__ == "__main__":
    main()
