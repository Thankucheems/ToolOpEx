"""D5 补充读数（本地，只读，无 GPU）：把端到端输出拆开看，回答判据之外的问题。

1. 靶子操作的题上，字段分三类——被考察的靶子字段、形状相同但要原样抄的诱饵字段（_controls[0]）、其余对照字段——各组的正确率。
   用来把"整题对不对"拆成：值写错了，还是把不该换的也换了，还是多填了 note。
2. 非靶子操作的题（构造测试集里另外 864 题）上各组的整题正确率：P1 见过构造数据、E-pred 的基座没见过，这一项量这个差别。
3. 整题失败的分解：靶子操作题里，按"错在哪"分成互不重叠的四类（整题对 / 字段全对但多填 note / 靶子字段错 / 靶子字段对但诱饵或对照字段错）。
4. 单位换算靶子字段的错法分类：照抄输入 / 换算对了但没按说明舍入 / 用了别的换算的系数 / 其它。
5. 百分数靶子字段：小数 → 百分数一支上"照抄了小数"的个数。

用法：python output/temp_scripts/d5_supple.py [目录，缺省 data/OP17_MINIMAL]
"""
import collections
import json
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/output/temp_scripts")
sys.path.insert(0, ROOT + "/repo")
from d5_readout import S2, field_hits, load

FACTORS = {  # 单位换算各细类的系数（金标 = 输入 × 系数，再按说明舍入）
    "x1000": 1000.0, "d1000": 0.001, "x60": 60.0, "x24": 24.0, "x7": 7.0, "kg_to_lb": 2.20462,
    "ft_to_m": 0.3048, "lb_to_kg": 1 / 2.20462, "x3600": 3600.0, "d60": 1 / 60.0, "f_to_c": None,
}


def num(v):
    if isinstance(v, bool) or v is None:
        return None
    try:
        return float(str(v).strip().rstrip("%"))
    except ValueError:
        return None


def unit_error(pred, x, raw, gold, variant):
    """单位换算靶子字段的错法。pred 是模型写的值（可能是字符串），x 是请求里的原数（按请求里的单位），
    raw 是没舍入的金标。诱饵字段里的数不是请求里的原数，原数从 _raw 反推。"""
    if S2.value_eq(pred, gold):
        return "正确"
    if pred is None:
        return "没写"
    p = num(pred)
    if p is None:
        return "不是数"
    x = float(x)
    if abs(p - x) <= 1e-9 * max(1.0, abs(p)):
        return "照抄输入"
    if abs(p - float(raw)) <= 1e-6 * max(1.0, abs(p)):
        return "换算对了但没舍入"
    for other, g in FACTORS.items():
        if other != variant and g is not None and abs(p - g * x) <= 1e-3 * max(1.0, abs(p)):
            return f"用错系数（{other}）"
    if variant != "f_to_c" and abs(p - (x * 9 / 5 + 32)) <= 1e-3 * max(1.0, abs(p)):
        return "用错系数（f_to_c）"
    return "其它"


def source_number(row):
    """单位换算题里请求写的原数：由没舍入的金标 _raw 反推（摄氏 → 华氏是仿射变换，单独处理）。"""
    raw = float(row["_raw"])
    f = FACTORS[row["_variant"]]
    return (raw - 32) * 5 / 9 if row["_variant"] == "f_to_c" else raw / f


def own_number(row):
    """百分数题里"归被考察字段自己的那个数"的另一种写法：模型照抄请求里的写法时写出的值。"""
    t = row["_targets"][0]
    if row["_variant"] == "d2p":                       # 请求写小数，字段要百分数：照抄 = 金标 / 100
        return float(row["arguments"][t]) / 100.0
    return 100.0 * float(row["arguments"][t])           # 请求写百分数，字段要小数：照抄 = 金标 × 100


def main(base):
    ops = json.load(open(f"{base}/TARGETS.json", encoding="utf-8"))["ops"]
    rows = {("TEST", r["query_id"]): r for r in load(f"{base}/CONSTRUCT_test.jsonl")}
    groups = [g for g in ("P0", "P1", "D0", "S1", "S1B", "EGOLD", "EPRED", "SWAP") if os.path.exists(f"{base}/EVAL/{g}/OUTPUT.jsonl")]
    report = {}
    print(f"组：{groups}\n")

    print("## 1. 靶子操作的题（构造测试集 576 题）：字段分三类")
    print("\n| 组 | 靶子字段（576） | 诱饵字段（576） | 其余对照字段 | 整题正确 | 金标字段全对（不计多填） | 多填 note |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    table = {}
    for g in groups:
        recs = [r for r in load(f"{base}/EVAL/{g}/OUTPUT.jsonl") if r["split"] == "TEST" and ("TEST", r["query_id"]) in rows]
        c = collections.Counter()
        for rec in recs:
            row = rows[("TEST", rec["query_id"])]
            if row["_op"] not in ops:
                continue
            hits = field_hits(rec, row)
            t, lure = row["_targets"][0], row["_controls"][0]
            ctx = [f for f in row["_controls"][1:] if f in row["arguments"]]
            c["t"] += hits[t][1]; c["tn"] += 1
            c["l"] += hits[lure][1]; c["ln"] += 1
            c["c"] += sum(hits[f][1] for f in ctx); c["cn"] += len(ctx)
            c["item"] += bool(rec["result"]["semantic"]); c["n"] += 1
            gen = S2.parse_output(rec["text"])
            c["whole"] += all(hits[f][1] for f in hits)
            c["note"] += int(isinstance(gen, dict) and "note" in gen and "note" not in row["arguments"])
        table[g] = dict(c)
        pct = lambda a, b: f"{a}（{100 * a / b:.1f}%）" if b else "—"
        print(f"| {g} | {pct(c['t'], c['tn'])} | {pct(c['l'], c['ln'])} | {pct(c['c'], c['cn'])} | {pct(c['item'], c['n'])} | {pct(c['whole'], c['n'])} | {c['note']} / {c['n']} |")
    report["target_items"] = table

    print("\n## 2. 非靶子操作的题（构造测试集里其余题，金标里没有靶子字段）：整题正确率与多填 note")
    others = sorted({r["_op"] for r in rows.values() if r["_op"] not in ops})
    names = {"arith_pair": "两数四则", "case_norm": "改大小写", "date_reformat": "日期重排"}
    print("\n| 组 | " + " | ".join(f"{names.get(o, o)}（整题）" for o in others) + " | 合计 | 多填 note / 题数 |")
    print("|---|---:|---:|---:|---:|---:|")
    table = {}
    for g in groups:
        recs = [r for r in load(f"{base}/EVAL/{g}/OUTPUT.jsonl") if r["split"] == "TEST" and ("TEST", r["query_id"]) in rows]
        c = collections.Counter()
        for rec in recs:
            row = rows[("TEST", rec["query_id"])]
            if row["_op"] in ops:
                continue
            o = row["_op"]
            c[f"{o}_ok"] += bool(rec["result"]["semantic"]); c[f"{o}_n"] += 1
            c["ok"] += bool(rec["result"]["semantic"]); c["n"] += 1
            gen = S2.parse_output(rec["text"])
            c["note"] += int(isinstance(gen, dict) and "note" in gen and "note" not in row["arguments"])
        table[g] = dict(c)
        cells = [f"{c[f'{o}_ok']} / {c[f'{o}_n']}" if c[f"{o}_n"] else "未评" for o in others]
        print(f"| {g} | " + " | ".join(cells) + f" | {c['ok']} / {c['n']} | {c['note']} / {c['n']} |")
    report["other_items"] = table

    print("\n## 3. 靶子操作的题（576 题）按'错在哪'分成互不重叠的四类（后两类不论有没有多填 note）")
    print("\n| 组 | 整题对 | 金标字段全对、但多填了 note | 靶子字段错 | 靶子字段对、诱饵或对照字段错 |")
    print("|---|---:|---:|---:|---:|")
    labels = ("整题对", "字段全对但多填 note", "靶子字段错", "靶子字段对、诱饵或对照字段错")
    table = {}
    for g in groups:
        recs = [r for r in load(f"{base}/EVAL/{g}/OUTPUT.jsonl") if r["split"] == "TEST" and ("TEST", r["query_id"]) in rows]
        c = collections.Counter()
        for rec in recs:
            row = rows[("TEST", rec["query_id"])]
            if row["_op"] not in ops:
                continue
            hits = field_hits(rec, row)
            t, lure = row["_targets"][0], row["_controls"][0]
            ctx = [f for f in row["_controls"][1:] if f in row["arguments"]]
            gen = S2.parse_output(rec["text"])
            note = isinstance(gen, dict) and "note" in gen and "note" not in row["arguments"]
            te, oe = not hits[t][1], any(not hits[f][1] for f in ctx + [lure])
            key = (labels[0] if rec["result"]["semantic"] else
                   labels[1] if not te and not oe else
                   labels[2] if te else labels[3])
            c[key] += 1
        table[g] = dict(c)
        print(f"| {g} | " + " | ".join(str(c[k]) for k in labels) + " |")
    report["failure_decomposition"] = table

    print("\n## 4. 单位换算靶子字段（288 个）的错法")
    print("\n| 组 | 正确 | 照抄输入 | 换算对了但没舍入 | 用错系数 | 其它 | 不是数 / 没写 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    table = {}
    for g in groups:
        recs = [r for r in load(f"{base}/EVAL/{g}/OUTPUT.jsonl") if r["split"] == "TEST" and ("TEST", r["query_id"]) in rows]
        c = collections.Counter()
        wrong_factor = collections.Counter()
        for rec in recs:
            row = rows[("TEST", rec["query_id"])]
            if row["_op"] != "unit_convert":
                continue
            hits = field_hits(rec, row)
            t = row["_targets"][0]
            gen = S2.parse_output(rec["text"])
            gen = dict(gen) if isinstance(gen, dict) else {}
            e = unit_error(gen.get(t), source_number(row), row["_raw"], row["arguments"][t], row["_variant"])
            if e.startswith("用错系数"):
                wrong_factor[e[6:-1]] += 1
                e = "用错系数"
            c[e] += 1
        table[g] = dict(c, wrong_factor=dict(wrong_factor))
        last = c["不是数"] + c["没写"]
        print(f"| {g} | {c['正确']} | {c['照抄输入']} | {c['换算对了但没舍入']} | {c['用错系数']}（{dict(wrong_factor)}） | {c['其它']} | {last} |")
    report["unit_errors"] = table

    print("\n## 5. 百分数靶子字段（288 个）：照抄了请求里的写法（没换算）的个数")
    table = {}
    for g in groups:
        recs = [r for r in load(f"{base}/EVAL/{g}/OUTPUT.jsonl") if r["split"] == "TEST" and ("TEST", r["query_id"]) in rows]
        c = collections.Counter()
        for rec in recs:
            row = rows[("TEST", rec["query_id"])]
            if row["_op"] != "pct_convert":
                continue
            hits = field_hits(rec, row)
            t = row["_targets"][0]
            gen = S2.parse_output(rec["text"])
            gen = dict(gen) if isinstance(gen, dict) else {}
            v = row["_variant"]
            c[f"{v}_n"] += 1
            c[f"{v}_ok"] += hits[t][1]
            p, o = num(gen.get(t)), own_number(row)
            if p is not None and abs(p - o) <= 1e-9 * max(1.0, abs(p), abs(o)):
                c[f"{v}_copy"] += 1
        table[g] = dict(c)
        print(f"- {g}：" + "；".join(
            f"{v}：对 {c[f'{v}_ok']} / {c[f'{v}_n']}，照抄了请求里的写法 {c[f'{v}_copy']}" for v in ("d2p", "p2d")))
    report["pct_copy"] = table

    print("\n## 6. P1（同预算纯 LoRA）到底见过多少构造题：回放它的批序")
    table = p1_exposure(base)
    for g, v in table.items():
        print(f"- {g}：共 {v['seen']} 条样本，其中自然题 {v['natural']}、构造题 {v['constructed']}")
        for op, n in sorted(v["by_op"].items()):
            detail = [f"{k.split('|')[1]} {w}" for k, w in v["by_variant"].items() if k.split("|")[0] == op]
            print(f"    - {op}：{n}" + ("" if op not in ops else "；按细类 " + "、".join(detail)))
    report["p1_exposure"] = table

    out = f"{base}/D5_SUPPLE.json"
    json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n已写", out)


def p1_exposure(base):
    """回放 P1 的批序（worker_p1.py：自然训练题 + 构造训练题，3 轮打乱后取前 451 步、批 16），数它见过多少构造题。
    样本的下标只取决于三个数（自然训练题数、构造训练题数、随机种子）；自然训练题数按冻结栈 build_cache 的家族划分在本地重算。
    构造题按 common.constructed 的排法（各操作轮流取一道）排下标。"""
    import random
    import re
    src = open(f"{ROOT}/repo/operation_pyramid/worker.py", encoding="utf-8").read()      # 冻结栈 build_cache 的划分参数
    val_fraction = float(re.search(r"^VAL_FRACTION\s*=\s*([0-9.]+)", src, re.M).group(1))
    rows = [json.loads(line) for line in open(f"{ROOT}/data/CYCLE3_DATA/OPERATIONS_TRAIN.jsonl", encoding="utf-8")]
    families = sorted({r["family_id"] for r in rows})
    val_families = set(random.Random(20261120).sample(families, max(20, int(len(families) * val_fraction))))
    n_nat = sum(r["family_id"] not in val_families for r in rows)
    crows = load(f"{base}/CONSTRUCT_train.jsonl")
    queues = collections.OrderedDict()
    for r in crows:
        queues.setdefault(r.get("_op"), []).append(r)
    order = []
    while any(queues.values()):
        order += [q.pop(0) for q in queues.values() if q]
    items = [("natural", None)] * n_nat + [("constructed", r["_op"]) for r in order]
    budget = json.load(open(f"{base}/P1/BUDGET.json", encoding="utf-8"))
    variants = collections.Counter((r["_op"], r["_variant"]) for r in crows)
    out = {}
    for seed in {json.load(open(f"{base}/P1/SELECT.json", encoding="utf-8")).get("seed", 20270211)}:
        idx, flat = list(range(len(items))), []
        rng = random.Random(seed)
        for _ in range(3):
            rng.shuffle(idx)
            flat += idx
        seen = [items[i] for i in flat[:budget["steps"] * budget["size"]]]
        cons = [x[1] for x in seen if x[0] == "constructed"]
        by_op = collections.Counter(cons)
        # 细类：回放只能定位到"第几道构造题"，下标与 order 一致，可以直接取细类
        by_variant = collections.Counter()
        pos = n_nat
        con_pos = {i: order[i - n_nat] for i in range(n_nat, len(items))}
        for i in flat[:budget["steps"] * budget["size"]]:
            if i >= n_nat:
                by_variant[f"{con_pos[i]['_op']}|{con_pos[i]['_variant']}"] += 1
        out[f"P1（种子 {seed}，{budget['steps']} 步 × 批 {budget['size']}）"] = dict(
            seen=len(seen), natural=len(seen) - len(cons), constructed=len(cons),
            by_op=dict(sorted(by_op.items())), by_variant=dict(sorted(by_variant.items())),
            pool=dict(natural=n_nat, constructed=len(crows)))
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/OP17_MINIMAL")
