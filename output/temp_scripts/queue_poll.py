"""队列本地轮询器：每隔一段时间经 ssh 读取服务器 queue_status.py，名单上的作业全部结束（或出现失败 / 进程消失）时退出。

用法：python queue_poll.py --name OP16_BIND [--record LAUNCH] [--interval 600] [--max-hours 20] [--stop-after PROBE]
  --stop-after <作业名>  指定作业结束即退出（用于先看探针结果再决定后续）
日志写到 output/temp_scripts/<name>_POLL.log。
退出码：0 全部结束；2 有作业失败；3 有作业在跑但进程已消失；4 超时。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HOST, PORT = "<SERVER_USER>@<SERVER_HOST>", <SERVER_PORT>
STATUS = ("/opt/anaconda3/bin/python3 /user_home/<SERVER_USER>/Project/PaperMaker/"
          "TokMem_OP8_composable_20261110/queue_status.py")


def status(name, record):
    cmd = f"{STATUS} --name {name} --record {record}"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-p", str(PORT), HOST, cmd],
                       capture_output=True, text=True, encoding="utf-8", timeout=90)
    return json.loads(r.stdout.strip().splitlines()[-1])


def line(s):
    parts = []
    for n, r in s["jobs"].items():
        if r["state"] == "done":
            tail = f"/exit{r['exit_code']}/{round(r['seconds'] / 60)}m"
        elif r["state"] == "running":
            tail = f"/{round(r.get('started_before_s', 0) / 60)}m"
            if r.get("steps"):
                tail += f"/step{r['steps']}/ce{r.get('ce')}/bind{r.get('bind')}"
            elif r.get("b1_step") is not None:
                tail += f"/b1{r['b1_step']}/mass{r['b1_mass_dev']}"
            if r.get("cells"):
                tail += f"/cells{''.join(r['cells'])}"
        else:
            tail = ""
        parts.append(f"{n}:{r['state']}{tail}")
    return (f"{s['at']} workers={s['workers']} launchers={s['launchers']} "
            f"gpu={ {g: v['free'] for g, v in s['gpu_mib'].items()} } " + " ".join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="OP16_BIND")
    ap.add_argument("--record", default="LAUNCH")
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--max-hours", type=float, default=20)
    ap.add_argument("--stop-after", default="")
    ap.add_argument("--no-log", action="store_true", help="只打印不写日志文件（多个轮询器并行时避免交错）")
    a = ap.parse_args()
    log = None if a.no_log else Path(__file__).with_name(f"{a.name}_POLL.log")
    started, probe_logged = time.time(), False
    while time.time() - started < a.max_hours * 3600:
        try:
            s = status(a.name, a.record)
        except Exception as exc:
            if log:
                with open(log, "a", encoding="utf-8") as fo:
                    fo.write(f"{time.strftime('%H:%M:%S')} ssh/parse error: {exc}\n")
            time.sleep(120)
            continue
        if log:
            with open(log, "a", encoding="utf-8") as fo:
                fo.write(line(s) + "\n")
                if s.get("probe", {}).get("b1_config") and not probe_logged:    # 探针跑完时记一行汇总
                    probe_logged = True
                    fo.write("  PROBE " + json.dumps(s["probe"], ensure_ascii=False) + "\n")
        print(line(s), flush=True)
        jobs = s["jobs"]
        if not jobs:
            print("NO_RECORD", json.dumps(s, ensure_ascii=False))
            return 5
        done = {n: r for n, r in jobs.items() if r["state"] == "done"}
        if any(r["exit_code"] != 0 for r in done.values()):
            print("FAILED", json.dumps(done, ensure_ascii=False))
            return 2
        if a.stop_after and a.stop_after in done:
            print("STOP_AFTER_DONE", json.dumps(s, ensure_ascii=False))
            return 0
        if len(done) == len(jobs):
            print("ALL_DONE", json.dumps(s, ensure_ascii=False))
            return 0
        running = [n for n, r in jobs.items() if r["state"] == "running"]
        if running and s["workers"] == 0 and not any(r["alive"] for r in s["runners"]):
            print("NO_WORKERS_BUT_RUNNING", running, json.dumps(s, ensure_ascii=False))
            return 3
        time.sleep(a.interval)
    print("TIMEOUT")
    return 4


if __name__ == "__main__":
    sys.exit(main())
