"""通用挂载器（服务器端）：按计划文件把作业分到若干条串行道上。四卡中任意最多两卡；挂载前复查空闲显存，不足即退出不启动。

计划文件（JSON）：{"name": "<run 目录名，如 OP16_BIND>", "lanes": [[job, ...], [job, ...]]}，每条道占一张卡、道内串行。
  job = {"name": "<作业名>", "module": "<包内模块，如 operation_bind.worker_bind>", "argv": [...]}
      或 {"name": "<作业名>", "script": "<包根目录下的脚本，如 d4_probe.py>", "args": [...]}        （可选 "dir": 日志与队列汇总所在目录）
  两类作业都可以带 "env": {名: 值}，追加到该作业的环境变量里（如 D5_MODEL 指向本地盘上的权重副本）。

用法（服务器，任意目录）：
  /opt/anaconda3/bin/python3 queue_launch.py --plan <计划文件> [--dry-run] [--gpus 0,1,2,3] [--max-gpus 2]
        [--min-free-mib 30000] [--record LAUNCH]
  退出码：0 全部道已挂载；3 没有任何一张卡够用（未启动）；5 只挂了一部分道（其余未启动）；4 已有挂载记录（未启动）。
挂载后用 queue_status.py 确认：runners 存活、作业为 running。

每个作业的 stdout/stderr 追加写到 <run 目录>/logs/<作业名>.log；开始与结束时写 <作业名>.START.json / <作业名>.EXIT.json；
每条道每结束一个作业就把已完成的作业汇总写到 logs/queue_exit_<record>_gpu<卡>.json。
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
PKG_DIR = PARENT / PKG
DEPS = "/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP7_residual_20261108/deps"
PY = "/opt/anaconda3/bin/python3"


def free_mib(gpus):
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                                  text=True)
    table = {r.split(",")[0].strip(): int(r.split(",")[1]) for r in out.splitlines() if "," in r}
    return {g: table.get(g, 0) for g in gpus}


def start_ticks(pid):
    return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19])


def job_dir(plan, job):
    return PARENT / PKG / "runs" / job.get("dir", plan["name"])


def job_command(job):
    if "script" in job:
        return [PY, "-u", str(PKG_DIR / job["script"]), *job.get("args", [])]
    return [PY, "-u", "-m", f"{PKG}.{job['module']}", *job.get("argv", [])]


def runner(plan_path, lane_no, gpu, record):
    """串行跑完一条道上的作业。"""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    jobs = plan["lanes"][lane_no]
    results = []
    for job in jobs:
        out = job_dir(plan, job)
        (out / "logs").mkdir(parents=True, exist_ok=True)
        cmd = job_command(job)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONPATH=DEPS, **job.get("env", {}))   # job 可带 env（如 D5_MODEL）
        started = time.time()
        (out / "logs" / f"{job['name']}.START.json").write_text(
            json.dumps(dict(at=started, gpu=gpu, lane=lane_no, command=cmd), ensure_ascii=False), encoding="utf-8")
        with open(out / "logs" / f"{job['name']}.log", "a", encoding="utf-8") as log:
            code = subprocess.call(cmd, cwd=PARENT, stdout=log, stderr=subprocess.STDOUT, env=env)
        row = dict(name=job["name"], gpu=gpu, exit_code=code, seconds=round(time.time() - started))
        (out / "logs" / f"{job['name']}.EXIT.json").write_text(json.dumps(row), encoding="utf-8")
        results.append(row)
        (out / "logs" / f"queue_exit_{record}_gpu{gpu}.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--gpus", default="0,1,2,3")
    ap.add_argument("--max-gpus", type=int, default=2, help="最多同时使用的显卡数（四卡中任意）")
    ap.add_argument("--min-free-mib", type=int, default=30000)
    ap.add_argument("--record", default="LAUNCH", help="挂载记录文件名前缀（分批挂载时各用一个）")
    ap.add_argument("--lane", type=int, help="（挂载器内部用）作为第几条道的 runner 运行")
    ap.add_argument("--runner-gpu", help="（挂载器内部用）runner 使用的显卡")
    a = ap.parse_args()
    if a.lane is not None and a.runner_gpu is not None:
        runner(a.plan, a.lane, a.runner_gpu, os.environ.get("QUEUE_RECORD", "LAUNCH"))
        return
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    run = PARENT / PKG / "runs" / plan["name"]
    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    free = free_mib(gpus)
    eligible = sorted([g for g in gpus if free[g] >= a.min_free_mib], key=lambda g: -free[g])[:a.max_gpus]
    lanes = plan["lanes"]
    started, deferred = list(zip(eligible, lanes[:len(eligible)])), lanes[len(eligible):]
    print(json.dumps(dict(plan=plan["name"], lanes=[[j["name"] for j in lane] for lane in lanes], free_mib=free,
                          eligible=eligible, deferred=[[j["name"] for j in lane] for lane in deferred]), ensure_ascii=False))
    if a.dry_run:
        return
    run.mkdir(parents=True, exist_ok=True)
    if (run / f"{a.record}.json").exists():
        print("已有挂载记录：", run / f"{a.record}.json", "（如需重挂请先处理旧记录）")
        raise SystemExit(4)
    if not started:
        print(f"显存不足：GPU {gpus} 空闲 {free} MiB，要求 ≥ {a.min_free_mib} MiB；未启动。")
        raise SystemExit(3)
    handles = []
    for lane_no, (gpu, lane) in enumerate(started):
        cmd = [PY, "-u", __file__, "--plan", a.plan, "--lane", str(lane_no), "--runner-gpu", gpu]
        with open(run / "logs" / f"runner_lane{lane_no}_gpu{gpu}.log", "w") as log:
            proc = subprocess.Popen(cmd, cwd=PARENT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    env=dict(os.environ, QUEUE_RECORD=a.record))   # 队列汇总文件名带记录名，同卡多批不互相覆盖
        handles.append(dict(pid=proc.pid, start_ticks=start_ticks(proc.pid), gpu=gpu, lane=lane_no,
                            jobs=[j["name"] for j in lane], command=cmd))
    record = dict(at=time.time(), plan=plan, plan_path=str(a.plan), min_free_mib=a.min_free_mib, free_mib=free,
                  runners=handles, deferred=deferred)
    (run / f"{a.record}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False))
    if deferred:
        raise SystemExit(5)


if __name__ == "__main__":
    main()
