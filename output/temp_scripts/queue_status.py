"""队列运行状态（服务器端）：一行 JSON，供本地轮询。

用法：/opt/anaconda3/bin/python3 queue_status.py --name OP16_BIND [--record LAUNCH]
以挂载记录里的作业名单为准：每个作业 none（未开始）/ running / done（带退出码）；
run 目录下有进度文件的另报预阶段与联合训练的步数、已完成的评测格。
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

PKG_DIR = Path("/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110")
# 模式用 [x] 写法：正则匹配进程名本身，但不匹配"把自己的命令行也写出来"的包装 shell（否则会自匹配）
WORKERS = "[o]peration_bind.worker_bind|[o]peration_local.worker_local|[o]peration_expert.worker_|[d]4_probe.py|[m]inimal_probe.py"
LAUNCHERS = "[q]ueue_launch.py"


def alive(pid, ticks):
    try:
        return int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]) == ticks
    except (OSError, IndexError, ValueError):
        return False


def count(pattern):
    try:
        return len(subprocess.check_output(["pgrep", "-u", os.environ.get("USER", "<SERVER_USER>"), "-f", pattern], text=True).split())
    except subprocess.CalledProcessError:
        return 0


def job_row(run, name):
    d = run / name
    row = {"state": "none"}
    start, end = run / "logs" / f"{name}.START.json", run / "logs" / f"{name}.EXIT.json"
    if end.exists():
        e = json.loads(end.read_text(encoding="utf-8"))
        row.update(state="done", exit_code=e.get("exit_code"), seconds=round(e.get("seconds", 0)))
    elif start.exists():
        row["state"] = "running"
        row["started_before_s"] = round(time.time() - json.loads(start.read_text(encoding="utf-8"))["at"])
    try:
        if (d / "B1.json").exists():
            last = json.loads((d / "B1.json").read_text(encoding="utf-8"))["history"][-1]
            row.update(b1_step=last["step"], b1_mass_dev=last["dev"]["mass"],
                       b1_mass_dev_nopos=(last.get("dev_nopos") or {}).get("mass"))
        upd = d / "UPDATES.jsonl"
        if upd.exists():
            lines = upd.read_text().strip().splitlines()
            last = json.loads(lines[-1]) if lines else {}
            row.update(steps=len(lines), ce=round(last.get("ce", 0), 4), bind=round(last.get("bind", 0), 4),
                       train_seconds=round(last.get("seconds", 0)))     # 只是训练循环的耗时；作业总时长在 seconds 里
            row["cells"] = sorted(p.name[:1] for p in d.glob("*_DEV.jsonl"))
        elif (d / "HANDLE.json").exists():
            row["files"] = sorted(p.name for p in d.glob("*.json"))        # 还在预阶段 / 预检 / 载模型
    except Exception as exc:
        row["err"] = str(exc)[:100]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="OP16_BIND")
    ap.add_argument("--record", default="LAUNCH")
    a = ap.parse_args()
    run = PKG_DIR / "runs" / a.name
    out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "run": a.name, "jobs": {}}
    record = json.loads((run / f"{a.record}.json").read_text(encoding="utf-8")) if (run / f"{a.record}.json").exists() else {}
    out["runners"] = [dict(pid=r["pid"], gpu=r["gpu"], alive=alive(r["pid"], r["start_ticks"])) for r in record.get("runners", [])]
    out["deferred"] = record.get("deferred", [])
    for name in [j["name"] for lane in record.get("plan", {}).get("lanes", []) for j in lane]:
        out["jobs"][name] = job_row(run, name)
    probe = run / "PROBE" / "PROBE.json"
    if probe.exists():
        try:
            p = json.loads(probe.read_text(encoding="utf-8"))
            out["probe"] = dict(
                steps=p["steps"], seconds=p.get("seconds"), b1_config=p.get("b1_config"),
                cells={c["name"]: dict(dev=c["history"][-1]["dev"], dev_nopos=c["history"][-1].get("dev_nopos"),
                                       train=c["history"][-1]["train_sample"], tau=c["tau"]) for c in p["cells"]})
        except Exception as exc:
            out["probe"] = dict(err=str(exc)[:100])
    out["workers"], out["launchers"] = count(WORKERS), count(LAUNCHERS)
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.free", "--format=csv,noheader,nounits"],
                                   text=True)
    out["gpu_mib"] = {r.split(",")[0].strip(): dict(used=int(r.split(",")[1]), free=int(r.split(",")[2])) for r in gpus.splitlines()}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
