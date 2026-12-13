"""D5 回收校验（本地，只读）：把 data/OP17_MINIMAL/ 下的文件与服务器上的原件逐个比 sha256。

用法：
  1. 在服务器上生成清单（Git Bash 里先设 MSYS_NO_PATHCONV=1）：
     ssh -p <端口> <用户>@<主机> 'cd <项目>/runs/OP17_MINIMAL; find . -maxdepth 3 -type f ! -name "*.pt" ! -path "./logs/*"
        ! -path "./_v1_records/*" ! -name "*_SMOKE*" ! -path "*_SMOKE/*" ! -path "*_v1*" ! -name "*.log" -print0 | sort -z | xargs -0 sha256sum'
        > output/temp_scripts/_d5_server_sha.txt
  2. python output/temp_scripts/d5_verify.py
"""
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "OP17_MINIMAL"
SERVER = ROOT / "output" / "temp_scripts" / "_d5_server_sha.txt"
LOCAL_ONLY = {"D5_READOUT.json", "D5_SUPPLE.json", "PRECHECK.json", "TARGETS_DECISION.json", "BATTERY_META.json",
              "EVAL/P1/OUTPUT.json", "EVAL/P1/OUTPUT.jsonl"}      # 本地生成或由训练作业的输出转换而来


def main():
    server = {}
    for line in SERVER.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+\*?(.+)$", line.strip())
        if m:
            server[m.group(2).strip().lstrip("./")] = m.group(1)
    same = diff = missing = archived = 0
    for p in sorted(BASE.rglob("*")):
        if not p.is_file() or "_v1_d2p_swap" in p.parts:
            continue
        rel = p.relative_to(BASE).as_posix()
        if "_v1_swap_no_swap" in p.parts:
            # 作废的换错组第一次运行：只留了记录文件，服务器上的原目录改了名、收尾时删除，不参与比对
            archived += 1
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        cands = [rel, rel.split("/")[-1]]
        hit = [c for c in cands if c in server]
        if not hit:
            if rel not in LOCAL_ONLY:
                print("  服务器上没有对应文件：", rel)
                missing += 1
        elif any(server[c] == h for c in hit):
            same += 1
        else:
            print("  内容不同：", rel)
            diff += 1
    print(f"服务器清单 {len(server)} 个文件；本地比对：相同 {same}，不同 {diff}，缺 {missing}；作废归档不比对 {archived}")
    return int(diff > 0 or missing > 0)


if __name__ == "__main__":
    sys.exit(main())
