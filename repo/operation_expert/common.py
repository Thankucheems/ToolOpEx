"""D5 服务器作业共用的部分：靶子配置、数据读取、装基座 B0、作业的开始与结束记录。

服务器专用（依赖冻结栈的 worker 与部署包的目录结构）；本地测试不导入本模块。
"""
import collections
import json
import os
import sys
import time

RUN = "OP17_MINIMAL"
SEED = 20270211
DEADLINE = 48 * 3600            # 单个作业的最长运行时间（秒），与冻结栈一致


def root():
    from ..op_direct.common import ROOT
    return ROOT / "runs" / RUN


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def targets():
    """TARGETS.json = {"ops": [专家 1 的操作, 专家 2 的操作], "files": {"train": …, "val": …, "test": …}}。"""
    return json.loads((root() / "TARGETS.json").read_text(encoding="utf-8"))


def cut(seq, limit):
    """冒烟：每一路数据各只取前 limit 条（0 表示不截）。"""
    return seq[:limit] if limit else seq


def items_of(rows, tok):
    """原始数据行 → 冻结栈的 item；构造数据带的 _op / _variant / _targets / _controls 一并带上。"""
    from ..operation_pyramid import items as ITEMS
    out = []
    for row in rows:
        it = ITEMS.tokenize_item(ITEMS.build_item(row, tok), tok)
        out.append(dict(it, **{k: row[k] for k in ("_op", "_variant", "_targets", "_controls") if k in row}))
    return out


def constructed(kind, tok):
    """构造数据：kind = train / val / test。各操作的题轮流排列，冒烟截短时每个操作都能取到一些。"""
    queues = collections.OrderedDict()
    for row in load(root() / targets()["files"][kind]):
        queues.setdefault(row.get("_op"), []).append(row)
    rows = []
    while any(queues.values()):
        rows += [q.pop(0) for q in queues.values() if q]
    return items_of(rows, tok)


def natural_split(tok):
    """自然训练集，按冻结栈 build_cache 的家族隔离划分成 (train, val)。"""
    from ..operation_pyramid import worker as W
    return W.build_cache(tok)


def natural_dev(tok):
    """自然开发集（未见工具）。"""
    from ..operation_pyramid import worker as W
    return items_of(load(W.DATA / "DEV.jsonl"), tok)


def b0_state(seed=SEED):
    """基座 B0 的 LoRA。冒烟时用环境变量 D5_B0_RUN 指向别的 run 目录（如 S20270211_B0_SMOKE）。"""
    import torch
    run = os.environ.get("D5_B0_RUN", f"S{seed}_B0")
    return torch.load(root() / run / "checkpoint_final.pt", map_location="cpu", weights_only=True)["lora"]


def model_path(W):
    """共享盘慢时可把权重拷到本地盘，用环境变量 D5_MODEL 指过去。
    冒烟时可设 D5_MAX_TOKENS 调低生成长度上限（没怎么训的冒烟检查点会一直写到上限）。"""
    W.MODEL = os.environ.get("D5_MODEL", W.MODEL)
    W.MAX_TOKENS = int(os.environ.get("D5_MAX_TOKENS", W.MAX_TOKENS))


def load_b0(seed=SEED):
    """冻结底座 + q/v LoRA，装入训好的 B0；除 LoRA 外全部冻结。"""
    from ..operation_pyramid import worker as W
    from . import b0
    model_path(W)
    model, tok, _ = W.load_model("plain")
    b0.freeze_everything_else(model)
    b0.load_lora(model, b0_state(seed))
    model.eval()
    return model, tok


def state_of(group, tag=""):
    import torch
    return torch.load(root() / f"{group}{tag}" / "checkpoint_final.pt", map_location="cpu", weights_only=True)


def begin(out, **extra):
    """作业开始：建目录、写 HANDLE.json。返回 (started, finish)；finish(error) 写 EXIT.json。"""
    from ..op_direct.wait_exit import start_ticks
    out.mkdir(parents=True, exist_ok=True)
    base = dict(run_id=f"{RUN}/{out.name}", pid=os.getpid(), start_ticks=start_ticks(os.getpid()),
                gpu=os.environ.get("CUDA_VISIBLE_DEVICES"), argv=sys.argv[1:], **extra)
    (out / "HANDLE.json").write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    started = time.monotonic()

    def finish(error=None):
        (out / "EXIT.json").write_text(json.dumps(dict(base, exit_code=int(error is not None), error=error,
                                                       seconds=time.monotonic() - started), ensure_ascii=False),
                                       encoding="utf-8")
    return started, finish


def guarded(out, work, **extra):
    """跑 work(started)；异常时打印 traceback 并写 EXIT.json（退出码 1），正常结束退出码 0。"""
    import traceback
    started, finish = begin(out, **extra)
    error = None
    try:
        work(started)
    except Exception:
        error = traceback.format_exc()
        print(error, flush=True)
    finish(error)
    raise SystemExit(int(error is not None))
