"""D4 探针（服务器端；只读冻结 OP13 的 checkpoint，产物写 runs/OP16_BIND/PROBE/）。

问：绑定形不成，卡在参数化上，还是卡在目标 / 训练压力上？
在冻结布局的最终 checkpoint（S20270211_shared）上只训绑定（学习率 1e-3、1500 步、批序与联合训练相同），
每 250 步在训练流样本与 DEV 上量抄写类字段的证据跨度质量：
  A1 原参数化 × 原损失   训 bind_q + field_encode；损失 = −log 跨度质量（头平均），即冻结训练里那一项
  A2 原参数化 × D4 损失   同上参数；损失 = 跨度质量 + 跨度首 token，头平均 + 逐头
  B1 D4 参数化 × 原损失   训 Binder + field_encode
  B2 D4 参数化 × D4 损失  训 Binder + field_encode（键含左右各 1 个邻居）
  B3 同 B2，只训 Binder
  B4 同 B3，键只看单个 token
"原参数化" = bind_q(状态) 对基座第 13 层 K 投影的注意力，与冻结 evidence 同一算式（开头断言逐头复现）。
D4 参数化的格子另报"位置特征置零"的一份，看绑定靠内容还是靠位置先验。

结束时按预定规则写下预阶段配置 PROBE/B1_CONFIG.json（worker_bind 缺省读取）：
  在 B2 / B3 / B4 中取最终 DEV 跨度质量最高者；与最高者相差不足 0.02 的格子里取优先级高者（B3 > B2 > B4）。

用法（服务器，项目父目录）：
  CUDA_VISIBLE_DEVICES=<卡> PYTHONPATH=<deps> /opt/anaconda3/bin/python3 -u \
      TokMem_OP8_composable_20261110/d4_probe.py [--seed 20270211] [--steps 1500] [--limit N]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
W = None                                  # 冻结 worker 只在 main() 里用（本地导入时不一定可导入）
try:                                      # 服务器：包位于 TokMem_OP8_composable_20261110 之下
    from TokMem_OP8_composable_20261110.op_direct.common import ROOT
    from TokMem_OP8_composable_20261110.operation_bind import bind
    from TokMem_OP8_composable_20261110.operation_local import local
    from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS, objective, runtime
except ImportError:                       # 本地：repo/ 已在 sys.path 上（只导入函数，不走 main）
    from operation_bind import bind
    from operation_local import local
    from operation_pyramid import items as ITEMS, objective, runtime

RUN_NAME = "OP16_BIND"
CELLS = [
    dict(name="A1_orig_param__orig_loss", param="orig", loss="orig", field_encode=True),
    dict(name="A2_orig_param__d4_loss", param="orig", loss="d4", field_encode=True),
    dict(name="B1_d4_param__orig_loss", param="d4", loss="orig", field_encode=True),
    dict(name="B2_d4_param__d4_loss__field_encode", param="d4", loss="d4", field_encode=True, context=1, selectable=1),
    dict(name="B3_d4_param__d4_loss__binder_only", param="d4", loss="d4", field_encode=False, context=1, selectable=0),
    dict(name="B4_d4_param__d4_loss__binder_only_unigram", param="d4", loss="d4", field_encode=False, context=0, selectable=2),
]
MARGIN = 0.02


def attention_orig(model, item, pos=True):
    """原参数化的逐头注意力：与冻结 PyramidComposer.evidence 同一算式（pos 参数只为接口一致，无位置特征）。"""
    P = model.pyramid
    spec, request = runtime.embeddings_for(model, item)
    k = P.k_proj(request.to(P.k_proj.weight.dtype)).float()
    q = P.bind_q(P.field_states(spec.float())).view(len(spec), P.heads, P.head_dim).transpose(0, 1)
    k = k.view(len(request), P.kv_heads, P.head_dim).transpose(0, 1).repeat_interleave(P.heads // P.kv_heads, 0)
    return (q @ k.transpose(-2, -1) / math.sqrt(P.head_dim)).softmax(-1)


def loss_orig(item, att_mean, att_heads):
    return objective.bind_loss(item, att_mean)


def setup_cell(model, cell):
    """按格安装参数化，返回 (attention, loss, params)。bind_q / field_encode 由调用方保存并在格后恢复。"""
    P = model.pyramid
    context = int(cell.get("context", 1))
    if cell["param"] == "d4":
        torch.manual_seed(20261120)
        binder = bind.Binder(model.config.hidden_size, context=context).to(P.field_encode.weight.device)
        object.__setattr__(model, "binder", binder)
        object.__setattr__(model, "bind_cfg", dict(read="embedding", context=context))
        attention, params = bind.bind_attention, list(binder.parameters())
    else:
        attention, params = attention_orig, [P.bind_q.weight]
    if cell["field_encode"]:
        params.append(P.field_encode.weight)
    return attention, (loss_orig if cell["loss"] == "orig" else bind.bind_loss), params


def run_cell(model, cell, batches, eval_sets, lr, eval_every, log=print):
    """跑一格并恢复 bind_q / field_encode；各格从同一 checkpoint 状态出发。"""
    P = model.pyramid
    saved = {n: getattr(P, n).weight.detach().clone() for n in ("bind_q", "field_encode")}
    attention, loss, params = setup_cell(model, cell)
    is_d4 = cell["param"] == "d4"
    history = bind.b1_train(model, batches, eval_sets, lr=lr, eval_every=eval_every, log=log, attention=attention,
                            loss=loss, params=params, ablate_pos=is_d4)
    res = dict(cell, history=history, tau=round(float(model.binder.log_tau.exp()), 4) if is_d4 else None,
               n_params=sum(p.numel() for p in params))
    with torch.no_grad():
        for n, v in saved.items():
            getattr(P, n).weight.copy_(v)
    for n in ("binder", "bind_cfg"):
        if hasattr(model, n):
            delattr(model, n)
    assert all(torch.equal(getattr(P, n).weight, v) for n, v in saved.items()), "checkpoint 状态未恢复"
    return res


def select_b1_config(results):
    """预定规则：可选格里取最终 DEV 跨度质量最高者；与最高者相差不足 MARGIN 的格里取优先级高者（数值小者优先）。"""
    cand = [r for r in results if r.get("selectable") is not None]
    mass = {r["name"]: r["history"][-1]["dev"]["mass"] for r in cand}
    best = max(mass.values())
    pick = min((r for r in cand if mass[r["name"]] >= best - MARGIN), key=lambda r: r["selectable"])
    return dict(field_encode=bool(pick["field_encode"]), context=int(pick.get("context", 1)), chosen=pick["name"],
                margin=MARGIN, dev_mass=mass,
                rule="DEV 跨度质量最高者；与最高者相差不足 margin 时取优先级高者（B3 > B2 > B4）")


def check_orig(model, items):
    """原参数化的逐头算式须复现冻结 evidence 的头平均注意力。"""
    worst = 0.0
    with torch.inference_mode():
        for it in items:
            spec, request = runtime.embeddings_for(model, it)
            _, ref = model.pyramid.evidence(model.pyramid.field_states(spec.float()), request.float())
            worst = max(worst, float((attention_orig(model, it).mean(0) - ref).abs().max()))
    assert worst < 2e-5, f"per-head attention does not reproduce evidence(): {worst}"
    return worst


def main():
    global W
    from TokMem_OP8_composable_20261110.operation_pyramid import worker as W
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20270211)
    ap.add_argument("--arm", default="shared")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0, help="冒烟：训练批数与 DEV 题数取前 N")
    ap.add_argument("--tag", default="", help="产物目录名后缀（冒烟用，如 _SMOKE；冒烟结果不得留作正式配置）")
    a = ap.parse_args()
    started = time.monotonic()
    out = ROOT / "runs" / RUN_NAME / ("PROBE" + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, _ = W.load_model(a.arm)
    ckpt_path = W.RUN / f"S{a.seed}_{a.arm}" / "checkpoint_final.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.pyramid.load_state_dict(ckpt["pyramid"])
    W.load_lora(model, ckpt["lora"])
    model.eval()
    train, _ = W.build_cache(tok)
    local.prepare(train, tok)
    batches = W.schedule(train, a.seed)[:a.steps]
    rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
    if a.limit:
        rows = rows[:a.limit]
    dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
    eval_sets = dict(train_sample=[it for b in batches[:64] for it in b], dev=dev[::3])
    res = dict(run=f"{RUN_NAME}/PROBE", ckpt=str(ckpt_path.relative_to(ROOT)), seed=a.seed, arm=a.arm, steps=len(batches),
               lr=a.lr, eval_every=a.eval_every, train_items=len(train), dev_items=len(eval_sets["dev"]),
               train_sample_items=len(eval_sets["train_sample"]),
               items_without_target=sum(not bind.has_bind_target(it) for it in train),
               orig_reproduces_evidence_max_abs_diff=check_orig(model, train[:20]), cells=[])
    for cell in CELLS:
        t0 = time.monotonic()
        res["cells"].append(run_cell(model, cell, batches, eval_sets, a.lr, a.eval_every))
        res["seconds"] = round(time.monotonic() - started, 1)
        res["peak_GiB"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
        (out / "PROBE.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")   # 每格落盘
        print("CELL", cell["name"], round(time.monotonic() - t0, 1), "s", json.dumps(res["cells"][-1]["history"][-1]["dev"]),
              flush=True)
    res["b1_config"] = select_b1_config(res["cells"])
    (out / "B1_CONFIG.json").write_text(json.dumps(res["b1_config"], ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "PROBE.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("PROBE_DONE", round(time.monotonic() - started, 1), "s", json.dumps(res["b1_config"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
