"""按事先写定的规则量靶子操作（本地，只读，无 GPU）。

对一份 DEV 输出（FINAL_DEV.jsonl 格式：query_id / text），逐个候选操作（repo/operation_expert/profile.py 的 CANDIDATES）统计：
DEV 字段数、值正确数（字段存在且按 v2.1 相等）、正确率、含该操作字段的题数、这些题的整题正确数、涉及的工具家族数。
选法（设计稿 §五，写于测量之前）：P0 的值正确率在 30%–92% 之间；测试字段数不少于 200（自然 + 合成）；优先选自然数据里有错误的。
合成侧另由体检集 / 构造测试补足，这里不合并。

用法：python output/temp_scripts/d5_targets.py <DEV 输出.jsonl> [--out 结果.json]
"""
import collections
import json
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_expert import profile as PF
from operation_pyramid import scoring_v2 as S2

DEV = ROOT + "/data/CYCLE3_DATA/DEV.jsonl"
LOW, HIGH, MIN_FIELDS = 0.30, 0.92, 200


def measure(rows, outputs):
    n, ok, item_total, item_ok = (collections.Counter() for _ in range(4))
    families, wrong_examples = collections.Counter(), collections.defaultdict(list)
    for row in rows:
        rec = outputs.get(row["query_id"])
        text = (rec.get("text") or rec.get("stream", {}).get("text")) if rec else None   # 冻结栈的旧格式把文本放在 stream 里
        gen = S2.parse_output(text) if rec else None
        gen = gen if isinstance(gen, dict) else {}
        whole = bool(rec and rec["result"]["semantic"])
        ops_here = set()
        for field in PF.scalar_fields(row):
            op = PF.op_of(row, field)
            if op is None:
                continue
            ops_here.add(op)
            n[op] += 1
            good = field in gen and S2.value_eq(gen[field], row["arguments"][field])
            ok[op] += int(good)
            if not good and len(wrong_examples[op]) < 3:
                wrong_examples[op].append((row["query"][:110], field, row["arguments"][field], gen.get(field)))
        for op in ops_here:
            item_total[op] += 1
            item_ok[op] += int(whole)
            families[(op, row["family_id"])] += 1
    table = []
    for op in PF.CANDIDATES:
        if not n[op]:
            continue
        fam = sum(1 for (o, _) in families if o == op)
        acc = ok[op] / n[op]
        table.append(dict(op=op, dev_fields=n[op], correct=ok[op], accuracy=round(acc, 4),
                          items_with_op=item_total[op], item_correct=item_ok[op],
                          item_accuracy=round(item_ok[op] / item_total[op], 4), families=fam,
                          in_band=LOW <= acc <= HIGH, natural_enough=n[op] >= MIN_FIELDS,
                          wrong_examples=wrong_examples[op]))
    return table


def main(path, out=""):
    rows = [json.loads(line) for line in open(DEV, encoding="utf-8")]
    outputs = {json.loads(line)["query_id"]: json.loads(line) for line in open(path, encoding="utf-8")}
    assert len(outputs) == len(rows), (len(outputs), len(rows))
    table = measure(rows, outputs)
    print(f"DEV 输出：{path}  （{len(rows)} 题；值正确 = 字段存在且按 v2.1 相等）\n")
    print(f"{'操作':14s} {'DEV字段':>7s} {'正确':>6s} {'正确率':>7s} {'含该类题':>7s} {'整题正确率':>9s} {'家族':>4s}  30%–92%")
    for t in table:
        print(f"{t['op']:14s} {t['dev_fields']:7d} {t['correct']:6d} {100 * t['accuracy']:6.1f}% {t['items_with_op']:7d} "
              f"{100 * t['item_accuracy']:8.1f}% {t['families']:4d}  {'是' if t['in_band'] else '否'}")
    print("\n自然 DEV 字段数 ≥ 200 且正确率在 30%–92% 的候选：",
          [t["op"] for t in table if t["in_band"] and t["natural_enough"]] or "无")
    print("DEV 字段不足 200、需要合成测试补足的在带候选：",
          [t["op"] for t in table if t["in_band"] and not t["natural_enough"]] or "无")
    print("\n错例（最多 3 条）：")
    for t in table:
        if t["correct"] < t["dev_fields"]:
            for q, f, gold, got in t["wrong_examples"]:
                print(f"  [{t['op']}] 请求 {q!r} | 字段 {f} 金标 {gold!r} 模型 {got!r}")
    if out:
        json.dump(dict(source=path, rule=dict(low=LOW, high=HIGH, min_fields=MIN_FIELDS), table=table),
                  open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已写", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
