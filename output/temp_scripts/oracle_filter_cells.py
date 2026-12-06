"""C'/E'/F' 格：Oracle 字段过滤（把生成结果限制在金标字段集合内），本地后置计算。
C' = 过滤 A 格（FINAL_DEV，裸基座正常推理）；E'/F' 待 E/F 完成后同法过滤。
过滤规则：解析生成 JSON，丢弃不在金标参数中的字段（缺失字段不会补回），重打语义分。
"""
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring as S

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")


def filter_score(text, gold, schema_params):
    gen = S.parse_output(text)
    if gen is None:
        return 0
    kept = {f: v for f, v in gen.items() if f in gold}
    return int(S.evaluate(json.dumps(kept, ensure_ascii=False), gold, schema_params)["semantic"])


def main(infix):
    gold_rows = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    out = {}
    for seed in SEEDS:
        for arm in ("shared", "experts"):
            run = f"{seed}_{arm}"
            path = f"{RUNS}/{run}/FINAL_DEV.jsonl" if infix == "C" else f"{RUNS}/{run}/{infix}_DEV.jsonl"
            try:
                rows = [json.loads(l) for l in open(path, encoding="utf-8")]
            except FileNotFoundError:
                continue
            if len(rows) < 4000:
                print(f"skip {run} ({len(rows)} rows)")
                continue
            base = sum(r["result"]["semantic"] for r in rows)
            filt = 0
            for r in rows:
                rec = gold_rows[r["query_id"]]
                filt += filter_score(r["stream"]["text"], rec["arguments"], rec["tool"]["parameters"])
            out[run] = dict(n=len(rows), base=base, filtered=filt, gain=filt - base)
            print(f"{run}: base={base} ({100*base/len(rows):.2f}%)  oracle-filtered={filt} ({100*filt/len(rows):.2f}%)  gain=+{filt-base}")
    json.dump(out, open(f"{RUNS}/CELL_{infix}PRIME.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "C")
