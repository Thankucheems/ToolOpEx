"""i1_state_diag.py 与 i1_state_diag2.py 的本地自检：真实 tokenizer + 小型随机 Llama，用桩模块替换服务器专有的导入，
在约 60 题上跑通 main()（状态区分度 + 敏感度 + 绑定注意力），并核对聚合数字与逐题记录自洽。
用法：python output/temp_scripts/i1_state_diag_selftest.py
"""
import importlib.util
import json
import os
import sys
import tempfile
import types
from pathlib import Path

ROOT = os.environ.get("I1_ROOT", r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx")
sys.path.insert(0, ROOT + "/repo")
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from operation_local import layout, local
from operation_pyramid import items as ITEMS, runtime

TOK = os.environ.get("I1_TOK", "C:/Users/<USER>/.codex/tmp/zcode_takeover/llamatk")
DATA = os.environ.get("I1_DATA", ROOT + "/data/CYCLE3_DATA")


def tiny(tok):
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096)
    model = LlamaForCausalLM(cfg)
    cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
    model.eval()
    for layer in model.model.layers:
        layer.self_attn.q_proj = runtime.LoRA(layer.self_attn.q_proj)
        layer.self_attn.v_proj = runtime.LoRA(layer.self_attn.v_proj)
    torch.manual_seed(20261120)
    model.pyramid = runtime.PyramidComposer(model.model.layers[-1], model.config)
    # 让随机模型的状态对"字段"与"证据"都有依赖：放大 composer 参数，避免各字段状态近乎相同
    with torch.no_grad():
        for p in model.pyramid.parameters():
            p.mul_(6.0)
    return model


def lora_state(model):
    out = {}
    for li, layer in enumerate(model.model.layers):
        for name in ("q_proj", "v_proj"):
            proj = getattr(layer.self_attn, name)
            out[f"{li}.{name}.a"] = proj.a.detach().cpu().clone()
            out[f"{li}.{name}.b"] = proj.b.detach().cpu().clone()
    return out


def load_lora(model, state):
    with torch.no_grad():
        for k, v in state.items():
            li, name, ab = k.split(".")
            proj = getattr(model.model.layers[int(li)].self_attn, name)
            getattr(proj, ab).copy_(v)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="i1_diag_"))
    data = tmp / "data"
    data.mkdir()
    rows = [l for l in open(f"{DATA}/DEV.jsonl", encoding="utf-8")][:60]
    # 多补几题同一家族，保证 X 模式与跨题余弦有样本
    fam = json.loads(rows[0])["family_id"]
    extra = [l for l in open(f"{DATA}/DEV.jsonl", encoding="utf-8") if json.loads(l)["family_id"] == fam][1:4]
    (data / "DEV.jsonl").write_text("".join(rows + extra), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(TOK)
    run = "S20270211_shared"
    ck = tmp / "runs" / "OP15_I1_LOCAL" / run
    ck.mkdir(parents=True)
    model = tiny(tok)
    torch.save(dict(lora=lora_state(model), pyramid=model.pyramid.state_dict()), ck / "checkpoint_final.pt")
    object.__setattr__(model, "_arm", "shared")

    pkg = "TokMem_OP8_composable_20261110"
    stubs = {
        pkg: types.ModuleType(pkg),
        f"{pkg}.op_direct": types.ModuleType(f"{pkg}.op_direct"),
        f"{pkg}.op_direct.common": types.ModuleType(f"{pkg}.op_direct.common"),
        f"{pkg}.operation_local": types.ModuleType(f"{pkg}.operation_local"),
        f"{pkg}.operation_pyramid": types.ModuleType(f"{pkg}.operation_pyramid"),
        f"{pkg}.operation_pyramid.worker": types.ModuleType(f"{pkg}.operation_pyramid.worker"),
    }
    stubs[f"{pkg}.op_direct"].__path__ = []
    stubs[f"{pkg}.operation_local"].__path__ = []
    stubs[f"{pkg}.operation_pyramid"].__path__ = []
    stubs[f"{pkg}.op_direct.common"].ROOT = tmp
    stubs[f"{pkg}.operation_local"].layout, stubs[f"{pkg}.operation_local"].local = layout, local
    stubs[f"{pkg}.operation_pyramid"].items = ITEMS
    stubs[f"{pkg}.operation_pyramid"].runtime = runtime
    stubs[f"{pkg}.operation_pyramid.worker"].DATA = data
    stubs[f"{pkg}.operation_pyramid.worker"].load_model = lambda arm: (model, tok, [])
    stubs[f"{pkg}.operation_pyramid.worker"].load_lora = load_lora
    sys.modules.update(stubs)
    for name, stub in stubs.items():                    # 让 "from 包.子包 import 名字" 能解析到桩
        if "." in name:
            setattr(sys.modules[name.rsplit(".", 1)[0]], name.rsplit(".", 1)[1], stub)

    spec = importlib.util.spec_from_file_location("i1_state_diag", Path(__file__).with_name("i1_state_diag.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT = tmp / "diag"
    mod.OUT.mkdir()
    sys.argv = ["i1_state_diag.py", run, "--limit", "0"]
    mod.main()
    res = json.load(open(mod.OUT / f"{run}.json", encoding="utf-8"))
    agg = res["agg"]
    assert agg["all_L"]["state"] > 0 and agg["all_L"]["items"] == res["sample"], agg["all_L"]
    sens = res["sensitivity"]
    for m in mod.MODES:
        a = agg[f"all_{m}"]
        used = [r for r in sens if m in r["modes"]]
        assert a["items"] == len(used) and a["state_positions"] == sum(len(r["modes"][m]["kl"]) for r in used), (m, a)
        assert a["argmax_disagree"] == sum(len(r["modes"][m]["conf_at_disagree"]) for r in used), m
        assert a["gold_hit"] == sum(r["modes"][m]["hit"] for r in used), m
    n_modes = sorted({len(s) - 1 for r in sens for s in r["slots"]})      # 槽位串 = [金标, L, 已有替换模式...]
    assert n_modes in ([4], [3, 4]), n_modes
    assert all(len(s) - 1 == len(r["modes"]) for r in sens for s in r["slots"])
    # P 在单字段工具上是恒等变换：状态位与其余位置的 argmax 都必须不变
    single = [r for r in sens if r["n_schema"] == 1]
    assert single and all(not r["modes"]["P"]["conf_at_disagree"] and r["modes"]["P"]["other_disagree"] == 0
                          for r in single)
    stats = res["stats"]
    assert stats["within_rel_dist"]["n"] == stats["within_cos_sameclass"]["n"] + stats["within_cos_diffclass"]["n"]
    assert all(0 <= stats[k]["p50"] <= 1.0001 for k in ("cross_state_cos", "within_read_cos") if stats[k]["n"])
    assert set(stats["norms_per_field"]) == set(mod.COMPONENTS)
    # 余弦与相对距离是同一对向量的两个一致度量：等范数时 rel = sqrt(2·(1 − cos))；一般有 rel ≥ sqrt(2·(1 − cos))
    for _ in range(200):
        x, y = torch.randn(64, dtype=torch.float64), torch.randn(64, dtype=torch.float64)
        assert abs(mod.rel(x, y) - float((x - y).norm() / (0.5 * (x.norm() + y.norm())))) < 1e-12
        assert mod.rel(x, y) >= (2 * (1 - mod.cos(x, y))) ** 0.5 - 1e-9
    assert abs(mod.rel(torch.ones(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64) * 2) - 2 / 3) < 1e-12
    print("自检通过：题", res["sample"], "槽位", agg["all_L"]["state"], "单字段题", len(single),
          "各题槽位串数", n_modes, "| 峰值显存", res["peak_GiB"], "| 用时", res["seconds"])
    print(json.dumps({k: v for k, v in agg.items() if k.startswith("all_")}, ensure_ascii=False))
    print(json.dumps(res["stats"], ensure_ascii=False)[:600])

    # 第二个诊断：绑定注意力（写出位置为 <tmp>/runs/OP15_I1_LOCAL/STATE_DIAG/）
    spec = importlib.util.spec_from_file_location("i1_state_diag2", Path(__file__).with_name("i1_state_diag2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.argv = ["i1_state_diag2.py", run]
    mod.main()
    res = json.load(open(mod.OUT / f"BIND_{run}.json", encoding="utf-8"))
    st = res["stats"]
    assert st["mass"]["n"] > 0 and st["mass"]["n"] == st["uniform_baseline"]["n"] == st["argmax_in_span"]["n"], st["mass"]
    assert st["att_cos_across_fields"]["n"] > 0 and st["heads_all_fields_same_argmax"]["n"] > 0
    for k in ("mass", "argmax_in_span", "heads_all_fields_same_argmax", "att_cos_across_fields", "spec_cos"):
        assert -0.0001 <= st[k]["mean"] <= 1.0001, (k, st[k])
    assert st["field_encode_cos"]["n"] == st["spec_rel_dist"]["n"] == st["field_encode_rel_dist"]["n"]
    print("诊断 II 自检通过：带跨度字段", st["mass"]["n"], "| 用时", res["seconds"])


if __name__ == "__main__":
    main()
