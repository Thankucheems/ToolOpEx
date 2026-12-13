"""D5 读数（本地，只读，无 GPU）：把各组的端到端输出汇总成"靶子操作字段上的值正确率"，并按事先写定的规则算判据。

输入（从服务器回收后放在 data/OP17_MINIMAL/ 下）：
  EVAL/<组>/OUTPUT.jsonl   每组一份，逐题（split = DEV / TEST），由 worker_eval 产出
  EVAL/ROUTER.json、E1/E2/S1/SELECT.json 等只作附注
主读数：靶子操作的金标字段上，"字段存在且按 v2.1 相等"的比例；输出不是合法 JSON 时该题所有字段记错。
判据（设计稿 §七）在构造测试集（每个操作 288 个字段，标签干净）上判，自然开发集并列报告（规则标注，字段少）。
配对检验：逐字段 McNemar（精确二项）。

用法：python output/temp_scripts/d5_readout.py [目录，缺省 data/OP17_MINIMAL]
"""
import collections
import json
import math
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_expert import profile as PF
from operation_pyramid import scoring_v2 as S2

GROUPS = ("P0", "P1", "D0", "S1", "EGOLD", "EPRED", "OFF", "SWAP")
PRIMARY = "TEST"


def load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def classify(row, ops):
    """这道题的金标字段分成 (靶子操作字段 [(字段, op)], 其余 schema 字段 [字段])。"""
    params = row["tool"]["parameters"]
    if row.get("_op"):                                           # 构造数据：按构造记录
        targets = [(f, row["_op"]) for f in row["_targets"] if row["_op"] in ops]
        return targets, [f for f in row["arguments"] if f in params and f not in row["_targets"]]
    targets, other = [], []
    for f in PF.gold_fields(row):
        op = PF.op_of(row, f)
        if op in ops:
            targets.append((f, op))
        else:
            other.append(f)
    return targets, other


def field_hits(rec, row):
    """{字段: (有没有写, 写了且值对)}。"""
    gen = S2.parse_output(rec["text"]) if rec.get("text") else None
    gen = gen if isinstance(gen, dict) else {}
    return {f: (f in gen, f in gen and S2.value_eq(gen[f], v))
            for f, v in row["arguments"].items() if f in row["tool"]["parameters"]}


def mcnemar(a, b):
    """两组在同一批字段上的配对比较。a、b 是 {键: 对/错}。返回 (a 对 b 错, b 对 a 错, 双侧 p)。"""
    keys = sorted(set(a) & set(b))
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def main(base):
    ops = json.load(open(f"{base}/TARGETS.json", encoding="utf-8"))["ops"]
    rows = {}
    for r in load(f"{ROOT}/data/CYCLE3_DATA/DEV.jsonl"):
        rows[("DEV", r["query_id"])] = r
    for r in load(f"{base}/CONSTRUCT_test.jsonl"):
        rows[("TEST", r["query_id"])] = r
    targets = {key: classify(row, ops) for key, row in rows.items()}
    groups = [g for g in GROUPS if os.path.exists(f"{base}/EVAL/{g}/OUTPUT.jsonl")]

    correct = collections.defaultdict(dict)      # (组, split, op) → {键: 对/错}，键 = (题, 字段)
    written = collections.defaultdict(collections.Counter)
    other = collections.defaultdict(dict)        # (组, split) → {键: 对/错}
    item = collections.defaultdict(dict)         # (组, split) → {题: 整题对/错}
    events = collections.defaultdict(collections.Counter)     # (组, split) → (事件字段的类别, 是否分派) 计数
    for g in groups:
        for rec in load(f"{base}/EVAL/{g}/OUTPUT.jsonl"):
            key = (rec["split"], rec["query_id"])
            row, (tfields, ofields) = rows.get(key), targets.get(key)
            if row is None:
                continue
            hits = field_hits(rec, row)
            for f, op in tfields:
                k = (key, f)
                correct[(g, key[0], op)][k] = hits[f][1]
                written[(g, key[0], op)].update(written=hits[f][0])
            for f in ofields:
                other[(g, key[0])][(key, f)] = hits[f][1]
            if tfields:
                item[(g, key[0])][key] = bool(rec["result"]["semantic"])
            tset = {f: op for f, op in tfields}
            for e in rec.get("events", []):
                events[(g, key[0])][(tset.get(e["field"], "other"), bool(e["key"]))] += 1

    def acc(d):
        return (sum(d.values()) / len(d), len(d)) if d else (float("nan"), 0)

    report = dict(ops=ops, groups=groups, targets={}, other={}, item={}, events={}, gates={})
    print(f"靶子操作：{ops}；组：{groups}\n")
    print("## 一、靶子操作字段上的值正确率（字段存在且按 v2.1 相等）\n")
    print("| 组 | " + " | ".join(f"{op}（DEV）" for op in ops) + " | " + " | ".join(f"{op}（TEST）" for op in ops) + " |")
    print("|---|" + "---|" * (2 * len(ops)))
    for g in groups:
        cells = []
        for split in ("DEV", "TEST"):
            for op in ops:
                a, n = acc(correct[(g, split, op)])
                w = written[(g, split, op)]["written"]
                cells.append(f"{100 * a:5.1f}%（{n}，写了 {w}）" if n else "—")
                report["targets"][f"{g}|{split}|{op}"] = dict(acc=a, n=n, written=w)
        print(f"| {g} | " + " | ".join(cells) + " |")

    print("\n## 二、逐级差与配对检验（每一行：前者相对后者高多少个百分点；b = 前者对后者错，c = 反之）\n")
    pairs = [("EGOLD", "P0", "G-E1 专家有用：≥ 5pp 且 p < 0.05"), ("D0", "P0", "只拆任务值多少"),
             ("S1", "D0", "专门练写值值多少"), ("EGOLD", "S1", "G-E4 专化增量：合计 ≥ 3pp"),
             ("EGOLD", "D0", "专化 + 练写值"), ("EPRED", "P0", "G-E3：≥ 三分之二的 E-gold 增益"),
             ("EGOLD", "SWAP", "G-E2 换错：至少丢掉一半增益"), ("OFF", "D0", "G-E2 关掉：应等于 D0"),
             ("EPRED", "P1", "G-E4 整题：≥ 3pp")]
    tests = {}
    for a, b, what in pairs:
        if a in groups and b in groups:
            for split in ("DEV", "TEST"):
                for op in ops + ["合计"]:
                    da = {k: v for o in (ops if op == "合计" else [op]) for k, v in correct[(a, split, o)].items()}
                    db = {k: v for o in (ops if op == "合计" else [op]) for k, v in correct[(b, split, o)].items()}
                    if not da:
                        continue
                    win, loss, p = mcnemar(da, db)
                    delta = 100 * (sum(da.values()) / len(da) - sum(db.values()) / len(db))
                    tests[f"{a}|{b}|{split}|{op}"] = dict(delta=delta, b=win, c=loss, p=p, n=len(da))
                    if op == "合计" or len(ops) == 1:
                        print(f"{a} − {b} [{split}] {op}: {delta:+.1f}pp（b={win}, c={loss}, p={p:.3g}，n={len(da)}）　← {what}")
    report["tests"] = tests

    print("\n## 三、其余字段（不该被分派影响的）与整题正确率（含靶子字段的题）\n")
    print("| 组 | 其余字段 DEV | 其余字段 TEST | 整题 DEV | 整题 TEST |")
    print("|---|---|---|---|---|")
    for g in groups:
        cells = []
        for split in ("DEV", "TEST"):
            a, n = acc(other[(g, split)])
            cells.append(f"{100 * a:5.1f}%（{n}）" if n else "—")
            report["other"][f"{g}|{split}"] = dict(acc=a, n=n)
        for split in ("DEV", "TEST"):
            a, n = acc(item[(g, split)])
            cells.append(f"{100 * a:5.1f}%（{n}）" if n else "—")
            report["item"][f"{g}|{split}"] = dict(acc=a, n=n)
        print(f"| {g} | " + " | ".join(cells) + " |")
    for key, c in sorted(events.items()):
        report["events"]["|".join(key)] = {f"{k[0]}|{'派' if k[1] else '不派'}": v for k, v in c.items()}
    if report["events"]:
        print("\n分派情况（事件 = 基座写完某个字段的冒号）：")
        for key, c in sorted(events.items()):
            print(f"  {key[0]} [{key[1]}] " + "  ".join(f"{k[0]}·{'派' if k[1] else '不派'}={v}" for k, v in sorted(c.items())))

    out = f"{base}/D5_READOUT.json"
    json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n已写", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/OP17_MINIMAL")
