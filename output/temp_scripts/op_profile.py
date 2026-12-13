"""按"操作类别 / 细类"统计训练材料量与 DEV 上的值错误（本地，无 GPU，只读）。

细类：先取分类器的 v1 判定；v2 的 transform / infer_number 来自 classify_v2 尾部规则时，按原规则的先后顺序再细分。
值错误取 D4 `S20270211_shared_VB` 的 O 格（金标计划约束解码，包含决策完美，只看值）与 L 格（自由生成）。
用法：python output/temp_scripts/op_profile.py [run 目录名，缺省 S20270211_shared_VB]
"""
import collections
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import taxonomy as TX, scoring_v2 as S2

DATA = ROOT + "/data"


def subtype(value, spec, query):
    qnums = TX.query_numbers(query)
    v1 = TX.classify(None, value, spec, query, qnums)
    v2 = TX.classify_v2(None, value, spec, query, qnums)
    if v1 in ("unit_convert", "computed_pair"):
        return v1
    if v2 == "transform":
        if isinstance(value, str):
            dv = TX.date_value(value)
            if dv and any(dv == x for x in TX.query_dates(query)):
                return "date_reformat"
        try:
            v = float(str(value).replace(",", ""))
        except Exception:
            return "transform_other"
        for x in qnums:
            if abs(v * 100 - x) <= 1e-9 * max(1, abs(x)):
                return "percent_to_decimal"            # 2% → 0.02
            if x != 0 and abs(v - x / 100.0) <= 1e-9 * max(1e-9, abs(v)):
                return "decimal_to_percent"            # 0.02 → 2
        parts = [p.strip() for p in str(value).strip().split(",") if p.strip()]
        if len(parts) >= 2:
            try:
                nums = [float(p.replace(",", "")) for p in parts]
                if all(any(abs(n - x) <= 1e-9 * max(1, abs(x)) for x in qnums) for n in nums):
                    return "num_list"
            except Exception:
                pass
        return "transform_other"
    if v2 == "infer_number":
        return "number_absent"
    if v2 == "infer_symbol":
        return "enum_choice" if v1 == "enum_choice" else "string_absent"
    return v1


def label(row, f):
    params = row["tool"]["parameters"]
    return (TX.classify_v2(f, row["arguments"][f], params[f], row["query"], TX.query_numbers(row["query"])),
            subtype(row["arguments"][f], params[f], row["query"]))


def percent_breakdown(rows, gold):
    """unit_convert 命中的是不是百分数比例（×100 / ÷100）；给出 DEV 字段数与 O 格值错数。"""
    cnt, bad = collections.Counter(), collections.Counter()
    for row in rows:
        params = row["tool"]["parameters"]
        gen = S2.parse_output(gold[row["query_id"]]["text"])
        for f, v in row["arguments"].items():
            if f not in params or label(row, f) != ("transform", "unit_convert"):
                continue
            try:
                x = float(str(v).replace(",", ""))
            except Exception:
                continue
            kind = "other"
            if any(q and any(abs(abs(x / q) - r) / r < 2e-3 for r in (100, 1 / 100)) for q in TX.query_numbers(row["query"])):
                kind = "percent"
            cnt[kind] += 1
            bad[kind] += int(not (isinstance(gen, dict) and f in gen and S2.value_eq(gen[f], v)))
    return [dict(kind=k, dev_fields=cnt[k], wrong_O=bad[k]) for k in ("percent", "other")]


def main(run="S20270211_shared_VB"):
    train = collections.Counter()
    for line in open(f"{DATA}/CYCLE3_DATA/OPERATIONS_TRAIN.jsonl", encoding="utf-8"):
        row = json.loads(line)
        for f in row["arguments"]:
            if f in row["tool"]["parameters"]:
                train[label(row, f)] += 1
    rows = [json.loads(l) for l in open(f"{DATA}/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")]
    load = lambda cell: {json.loads(l)["query_id"]: json.loads(l)
                         for l in open(f"{DATA}/OP16_BIND/{run}/{cell}_DEV.jsonl", encoding="utf-8")}
    gold, free = load("O"), load("L")
    n = collections.Counter()
    wrong = {"O": collections.Counter(), "L": collections.Counter()}
    examples = collections.defaultdict(list)
    for row in rows:
        q = row["query_id"]
        gen = {c: S2.parse_output(recs[q]["text"]) for c, recs in (("O", gold), ("L", free))}
        for f, v in row["arguments"].items():
            if f not in row["tool"]["parameters"]:
                continue
            lab = label(row, f)
            n[lab] += 1
            for c, g in gen.items():
                ok = isinstance(g, dict) and f in g and S2.value_eq(g[f], v)
                wrong[c][lab] += int(not ok)
                if c == "O" and not ok and len(examples[lab]) < 2:
                    examples[lab].append((row["query"][:120], f, v, g.get(f) if isinstance(g, dict) else None))
    print(f"run = {run}；值错 = 该字段缺失或值不等\n")
    print(f"{'类别 / 细类':30s} {'训练字段':>8s} {'DEV字段':>7s} {'O格值错':>7s} {'O格正确率':>8s} {'L格值错':>7s}")
    for lab, k in sorted(n.items(), key=lambda x: (x[0][0], -x[1])):
        print(f"{lab[0] + ' / ' + lab[1]:30s} {train[lab]:8d} {k:7d} {wrong['O'][lab]:7d} {100 * (1 - wrong['O'][lab] / k):7.1f}% {wrong['L'][lab]:7d}")
    print("\n== 变换类在 O 格下的错例（最多两类各 2 条）==")
    for lab, ex in examples.items():
        if lab[0] == "transform":
            for e in ex:
                print(f"  [{lab[1]}] 请求: {e[0]!r} | 字段 {e[1]} 金标 {e[2]!r} 模型 {e[3]!r}")
    table = [dict(cls=lab[0], subtype=lab[1], train_fields=train[lab], dev_fields=k,
                  wrong_O=wrong["O"][lab], wrong_L=wrong["L"][lab])
             for lab, k in sorted(n.items(), key=lambda x: (x[0][0], -x[1]))]
    path = f"{DATA}/OP16_BIND/OP_PROFILE.json"
    json.dump(dict(run=run, note="值错 = 该字段缺失或值不等；O 格 = 金标计划约束解码（包含决策完美）；L 格 = 自由生成；DEV 全量 4140 题",
                   percent_of_unit_convert=percent_breakdown(rows, gold), table=table),
              open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n已写 {path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
