"""D1：全部既有实验格的 v1 / v2(P1 一致化) / 惯例附注 三口径并排重评（只读历史输出，不回写）。"""
import collections
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")
CELLS = {"A": "FINAL_DEV.jsonl", "E": "E_DEV.jsonl", "F": "F_DEV.jsonl",
         "G": "PLAN_G_DEV.jsonl", "O": "PLAN_O_DEV.jsonl"}


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l)
            for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    out = {}
    for arm in ("shared", "experts"):
        for cell, fn in CELLS.items():
            acc = collections.Counter()
            for s in SEEDS:
                for line in open(f"{RUNS}/{s}_{arm}/{fn}", encoding="utf-8"):
                    r = json.loads(line)
                    rec = gold[r["query_id"]]
                    text = r["stream"]["text"] if "stream" in r else r["text"]
                    res = S2.evaluate(text, rec["arguments"], rec["tool"]["parameters"])
                    acc["n"] += 1
                    acc["v1"] += r["result"]["semantic"]
                    acc["v2"] += res["semantic"]
                    acc["conv_l1"] += res["semantic_conv_l1"]
                    acc["conv_l2"] += res["semantic_conv_l2"]
                    acc["conv_l3"] += res["semantic_conv"]
                    acc["conv_l4"] += res["semantic_conv_l4"]
                    acc["raw_v2"] += res["semantic_raw"]
                    acc["truncated"] += int("stream" in r and len(r["stream"]["text"]) >= 400)
            out[f"{arm}_{cell}"] = {k: round(v / 4, 1) for k, v in acc.items()}
    print("语义正确数（4 种子均值，/4140）  v1=冻结旧口径  v2=采用口径  conv=惯例附注(L1 表达式求值 / L2 +布尔型 / L3 +大小写 / L4 +空白)")
    print(f"{'格':4s} {'臂':8s} {'v1':>7s} {'v2':>7s} {'Δ':>5s} | {'raw_v2':>7s} {'L1':>7s} {'L2':>7s} {'L3':>7s} {'L4':>7s}")
    for cell in "AEFGO":
        for arm in ("shared", "experts"):
            d = out[f"{arm}_{cell}"]
            print(f"{cell:4s} {arm:8s} {d['v1']:7.1f} {d['v2']:7.1f} {d['v2']-d['v1']:+5.1f} | {d['raw_v2']:7.1f}"
                  f" {d['conv_l1']:7.1f} {d['conv_l2']:7.1f} {d['conv_l3']:7.1f} {d['conv_l4']:7.1f}   (截断文本 {d['truncated']:.1f})")
    json.dump(out, open(RUNS + "/RESCORE_V2.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
