"""D3 本地轮询器：每隔一段时间经 ssh 读取服务器 i1_status.py，四个 run 全部结束（或出现失败/进程消失）时退出。

用法：python i1_poll.py [--interval 600] [--max-hours 20]
日志写到 output/temp_scripts/I1_POLL.log。
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HOST, PORT = "<SERVER_USER>@<SERVER_HOST>", <SERVER_PORT>
STATUS = ("/opt/anaconda3/bin/python3 /user_home/<SERVER_USER>/Project/PaperMaker/"
          "TokMem_OP8_composable_20261110/i1_status.py")
LOG = Path(__file__).with_name("I1_POLL.log")


def status():
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-p", str(PORT), HOST, STATUS],
                       capture_output=True, text=True, encoding="utf-8", timeout=90)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=600)
    ap.add_argument("--max-hours", type=float, default=20)
    a = ap.parse_args()
    started = last_seen = time.time()
    while time.time() - started < a.max_hours * 3600:
        try:
            s = status()
        except Exception as exc:
            s = None
            with open(LOG, "a", encoding="utf-8") as fo:
                fo.write(f"{time.strftime('%H:%M:%S')} ssh/parse error: {exc}\n")
            time.sleep(120)
            continue
        last_seen = time.time()
        runs = s["runs"]
        with open(LOG, "a", encoding="utf-8") as fo:
            parts = []
            for n, r in runs.items():
                tail = (f"/exit{r['exit_code']}" if r["state"] == "done" else
                        f"/step{r.get('steps', 0)}/ce{r.get('ce', 0)}/cells{''.join(sorted(r.get('cells', [])))}")
                parts.append(f"{n[6:]}:{r['state']}{tail}")
            fo.write(f"{s['at']} workers={s['workers']} gpu={s['gpu_used_mib']} " + " ".join(parts) + "\n")
        done = {n: r for n, r in runs.items() if r["state"] == "done"}
        if any(r["exit_code"] != 0 for r in done.values()):
            print("FAILED", json.dumps(done, ensure_ascii=False))
            return 2
        if len(done) == len(runs):
            print("ALL_DONE", json.dumps(s, ensure_ascii=False))
            return 0
        running = [n for n, r in runs.items() if r["state"] == "running"]
        if s["workers"] == 0 and running:
            print("NO_WORKERS_BUT_RUNNING", running, json.dumps(s, ensure_ascii=False))
            return 3
        time.sleep(a.interval)
    print("TIMEOUT")
    return 4


if __name__ == "__main__":
    sys.exit(main())
