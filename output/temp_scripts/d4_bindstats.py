"""重算 D4 各 run 的 BIND.json（服务器端，只读最终 checkpoint；显存空闲 ≥ 20GB 即可）。

初版 binding_stats 把四个分量的范数全部加成了同一个数（BIND.json 里 norms_per_field 的四项相等）。
门槛只用跨度质量与熵，不受影响；这里用修正后的代码基于最终 checkpoint 重算整份统计，
旧文件改名 BIND_v0.json 保留。跨度质量 / 熵 / 首 token 质量 / argmax 在跨度内四项应与旧文件逐项相同，脚本会核对。

用法（服务器，项目父目录）：
  CUDA_VISIBLE_DEVICES=<卡> PYTHONPATH=<deps> /opt/anaconda3/bin/python3 -u \
      TokMem_OP8_composable_20261110/d4_bindstats.py S20270211_shared_VB S20270211_shared_VC ...
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from TokMem_OP8_composable_20261110.op_direct.common import E, ROOT
from TokMem_OP8_composable_20261110.operation_bind import bind, worker_bind as WB
from TokMem_OP8_composable_20261110.operation_local import local
from TokMem_OP8_composable_20261110.operation_pyramid import items as ITEMS, worker as W

SAME = ("mass_copy", "norm_entropy", "first_mass", "argmax_in_span", "att_cos_across_fields")


def main():
    model = tok = dev = None
    for run in sys.argv[1:]:
        _, arm, variant = run.split("_")
        d = ROOT / "runs" / WB.RUN_NAME / run
        if model is None or getattr(model, "_arm", "") != arm:
            model, tok, _ = W.load_model(arm)
            rows = [json.loads(line) for line in open(W.DATA / "DEV.jsonl", encoding="utf-8")]
            dev = local.prepare([ITEMS.tokenize_item(ITEMS.build_item(r, tok), tok) for r in rows], tok)
        ckpt = torch.load(d / "checkpoint_final.pt", map_location="cpu", weights_only=True)
        model.pyramid.load_state_dict(ckpt["pyramid"])
        W.load_lora(model, ckpt["lora"])
        bind.install(model, read=WB.VARIANTS[variant]["read"])
        if variant != "VD":
            model.binder.load_state_dict(torch.load(d / "binder_final.pt", map_location="cpu", weights_only=True))
        model.eval()
        stats = bind.binding_stats(model, dev)
        old = json.loads((d / "BIND.json").read_text(encoding="utf-8"))
        same = {k: abs(old["stats"][k]["mean"] - stats["stats"][k]["mean"]) < 1e-6 for k in SAME}
        print("REBIND", run, json.dumps(dict(same_as_old=same, norms_per_field=stats["stats"]["norms_per_field"],
                                            mass_copy=stats["stats"]["mass_copy"]["mean"],
                                            entropy=stats["stats"]["norm_entropy"]["mean"]), ensure_ascii=False), flush=True)
        if not (d / "BIND_v0.json").exists():
            (d / "BIND.json").rename(d / "BIND_v0.json")
        E.write(d / "BIND.json", stats)


if __name__ == "__main__":
    main()
