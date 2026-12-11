"""D3（I1 字段局部条件前缀）挂载器（服务器端）。四卡中任意最多两卡；挂载前复查空闲显存，不足即退出不启动。

用法（服务器，任意目录）：
  /opt/anaconda3/bin/python3 i1_launch.py [--dry-run] [--gpus 0,1,2,3] [--max-gpus 2] [--min-free-mib 30000]
        [--seeds 20270211,20270225] [--cells L,Z,P,N,O] [--cells2 L,O]
  退出码：0 已挂载；3 显存不足（未启动）；4 已有挂载记录（未启动）。

每张空闲显卡一个串行 runner；runner 逐个启动
  python -m TokMem_OP8_composable_20261110.operation_local.worker_local <arm> <seed> --cells <格>
每个 run 先做 GPU 预检（teacher forcing 与逐步解码一致）再训练；预检不过则该 run 以非零码退出，不产生评测。
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PARENT = Path("/user_home/<SERVER_USER>/Project/PaperMaker")
PKG = "TokMem_OP8_composable_20261110"
RUN = PARENT / PKG / "runs" / "OP15_I1_LOCAL"
DEPS = "/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP7_residual_20261108/deps"
PY = "/opt/anaconda3/bin/python3"


def free_mib(gpus):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                                  text=True)
    table = {r.split(",")[0].strip(): int(r.split(",")[1]) for r in out.splitlines() if "," in r}
    return {g: table.get(g, 0) for g in gpus}


def start_ticks(pid):
    return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19])


def runner(gpu, jobs):
    """串行跑完分到本卡的 run；写 QUEUE_EXIT.json。"""
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "logs").mkdir(exist_ok=True)
    results = []
    for job in jobs:
        name = f"S{job['seed']}_{job['arm']}"
        cmd = [PY, "-u", "-m", f"{PKG}.operation_local.worker_local", job["arm"], str(job["seed"]),
               "--cells", job["cells"]]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=DEPS)
        started = time.time()
        with open(RUN / "logs" / f"{name}.log", "a") as log:
            code = subprocess.call(cmd, cwd=PARENT, stdout=log, stderr=subprocess.STDOUT, env=env)
        results.append(dict(run=name, gpu=gpu, cells=job["cells"], exit_code=code, seconds=round(time.time() - started)))
        (RUN / "logs" / f"queue_exit_{os.environ.get('I1_RECORD', 'LANE')}_gpu{gpu}.json").write_text(
            json.dumps(results, indent=1))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--max-gpus", type=int, default=2, help="最多同时使用的显卡数（四卡中任意）")
    ap.add_argument("--min-free-mib", type=int, default=30000)
    ap.add_argument("--seeds", default="20270211,20270225")
    ap.add_argument("--cells", default="L,Z,P,N,O", help="第一个种子的评测格")
    ap.add_argument("--cells2", default="L,O", help="第二个及以后种子的评测格")
    ap.add_argument("--arms", default="shared,experts")
    ap.add_argument("--runner-gpu")
    ap.add_argument("--runner-jobs")
    ap.add_argument("--jobs", default="", help="显式作业列表 JSON：[{seed, arm, cells}, ...]（给定则忽略 --seeds/--cells）")
    ap.add_argument("--record", default="LAUNCH", help="挂载记录文件名前缀（分道挂载时各用一个）")
    a = ap.parse_args()
    if a.runner_gpu is not None:
        runner(a.runner_gpu, json.loads(a.runner_jobs))
        return
    if a.jobs:
        jobs = json.loads(a.jobs)
    else:
        seeds = [int(s) for s in a.seeds.split(",")]
        jobs = [dict(seed=s, arm=arm, cells=(a.cells if i == 0 else a.cells2))
                for i, s in enumerate(seeds) for arm in a.arms.split(",")]
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    free = free_mib(gpus)
    eligible = sorted([g for g in gpus if free[g] >= a.min_free_mib], key=lambda g: -free[g])[:a.max_gpus]
    print(json.dumps(dict(jobs=jobs, free_mib=free, eligible=eligible), ensure_ascii=False))
    if a.dry_run:
        return
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / f"{a.record}.json").exists():
        print("已有挂载记录：", RUN / f"{a.record}.json", "（如需重挂请先处理旧记录）")
        raise SystemExit(4)
    if not eligible:
        print(f"显存不足：GPU {gpus} 空闲 {free} MiB，要求 ≥ {a.min_free_mib} MiB；未启动。")
        raise SystemExit(3)
    lanes = {g: [] for g in eligible}
    for i, job in enumerate(jobs):                       # 负载均分：干预格多的 run 先分配
        lanes[eligible[i % len(eligible)]].append(job)
    handles = []
    for gpu, lane in lanes.items():
        cmd = [PY, "-u", __file__, "--runner-gpu", gpu, "--runner-jobs", json.dumps(lane)]
        with open(RUN / "logs" / f"runner_gpu{gpu}.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=PARENT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    env=dict(os.environ, I1_RECORD=a.record))   # 队列汇总文件名带道名，同卡多道不互相覆盖
        handles.append(dict(pid=proc.pid, start_ticks=start_ticks(proc.pid), gpu=gpu, lane=lane, command=cmd))
    record = dict(at=time.time(), min_free_mib=a.min_free_mib, free_mib=free, runners=handles,
                  cells=dict(L="正常注入", Z="注入零向量", P="注入错位字段状态", N="不注入", O="金标计划+注入"))
    (RUN / f"{a.record}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1))
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
