"""D3 运行状态（服务器端）：一行 JSON，供本地轮询。用法：/opt/anaconda3/bin/python3 i1_status.py"""
import json
import os
import subprocess
import time
from pathlib import Path

RUN = Path("/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/OP15_I1_LOCAL")
RUNS = ("S20270211_shared", "S20270211_experts", "S20270225_shared", "S20270225_experts")


def main():
    out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": {}}
    for name in RUNS:
        d = RUN / name
        row = {"state": "none"}
        if (d / "EXIT.json").exists():
            e = json.loads((d / "EXIT.json").read_text())
            row.update(state="done", exit_code=e.get("exit_code"), seconds=round(e.get("seconds", 0)),
                       error=(e.get("error") or "")[-300:])
        elif d.exists():
            row["state"] = "running"
            try:
                upd = d / "UPDATES.jsonl"
                if upd.exists():
                    lines = upd.read_text().strip().splitlines()
                    last = json.loads(lines[-1]) if lines else {}
                    row.update(steps=len(lines), ce=round(last.get("ce", 0), 4), seconds=round(last.get("seconds", 0)))
                if (d / "TRAIN.json").exists():
                    row["trained"] = True
                row["cells"] = sorted(p.name[:1] for p in d.glob("*_DEV.jsonl"))
            except Exception as exc:
                row["err"] = str(exc)[:100]
        out["runs"][name] = row
    try:
        pids = subprocess.check_output(["pgrep", "-u", os.environ.get("USER", "<SERVER_USER>"), "-f",
                                        "operation_local.worker_local"], text=True).split()
        out["workers"] = len(pids)
    except subprocess.CalledProcessError:
        out["workers"] = 0
    gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                                    "--format=csv,noheader,nounits"], text=True)
    out["gpu_used_mib"] = {r.split(",")[0].strip(): int(r.split(",")[1]) for r in gpus.splitlines()}
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
