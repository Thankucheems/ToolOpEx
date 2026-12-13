"""D5 读数（本地，只读，无 GPU）：把各组的端到端输出汇总成"靶子操作字段上的值正确率"，并按事先写定的规则算判据。

输入（从服务器回收后放在 data/OP17_MINIMAL/ 下）：
  EVAL/<组>/OUTPUT.jsonl   每组一份，逐题（split = DEV / TEST），由 worker_eval 产出
  EVAL/ROUTER.json、E1/E2/S1/SELECT.json 等只作附注
主读数：靶子操作的金标字段上，"字段存在且按 v2.1 相等"的比例；输出不是合法 JSON 时该题所有字段记错。
判据（设计稿 §七）在构造测试集（每个操作 288 个字段，标签干净）上判，自然开发集并列报告（规则标注，字段少）。
配对检验：逐字段 McNemar（精确二项），只在两组都评过的字段上算；另报差的 95% 区间（McNemar 区间的常用式）。
附带三项一致性检查：P0 的输出与 B0 训练作业里 FINAL_DEV 的同题输出是否逐字相同；关掉（OFF）与 D0 是否逐字相同；
专家写出空值（0 个 token，由基座接着写）的次数。
交叉核对：金标路由的组，端到端写对的数量不应超过"实际执笔的写值模块"单独验收的数量（允许差 1 个，近似平局会翻转）。
执笔对照与评测作业共用 worker_eval.writer_names / gold_route，不在这里另写一遍。
补充读数（不进判据，设计稿 §十二第 20 条）：整题一项另报"金标字段全部写对（不计多填的字段）"的比例和多填 note 的题数——
P1 见过构造数据、会学会省略 note，E-pred 的基座没见过，G-E4 的整题那一条可能被这件事左右。
D0′：基座没练过"只写值"，分派后写出的是单字段调用，拼进去会把调用弄坏；D0′ 从原文里取出那个值再判，不看调用是否合法。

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

GROUPS = ("P0", "P1", "D0", "S1", "S1B", "EGOLD", "EPRED", "OFF", "SWAP")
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


def nested_value(text, field):
    """从拼接后的调用原文里取出"只含这一格的单字段调用"里的值，不看整条调用是否合法。
    基座没练过"只写值"，在写值的上下文里照老习惯写出 {"字段": 值}；拼进调用后成了嵌套的对象，
    还常把后面的逗号 / 右花括号带坏（D0 有 211 / 576 题因此不是合法 JSON）。取不到返回 None。"""
    key = json.dumps(field, ensure_ascii=False)
    start = 0
    while True:
        i = text.find(key, start)
        if i < 0:
            return None
        j = i + len(key)
        while j < len(text) and text[j] in " \t\r\n":
            j += 1
        if j < len(text) and text[j] == ":":
            j += 1
            while j < len(text) and text[j] in " \t\r\n":
                j += 1
            if j < len(text) and text[j] == "{":
                try:
                    obj, _ = json.JSONDecoder().raw_decode(text, j)
                except ValueError:
                    obj = None
                if isinstance(obj, dict) and list(obj) == [field]:
                    return obj[field]
        start = i + len(key)


def field_hits(rec, row, unwrap=False):
    """{字段: (有没有写, 写了且值对)}。unwrap=True 是补充读数 D0′：分派出去的字段如果被写成了"只含这个字段名的
    单字段调用"，取里面的那个值——基座没练过"只写值"，照老习惯写出一个调用（第 3 步单独验收里 B0 写值 0 / 576）。"""
    gen = S2.parse_output(rec["text"]) if rec.get("text") else None
    gen = dict(gen) if isinstance(gen, dict) else {}
    if unwrap:
        for e in rec.get("events", []):
            if e.get("key"):
                v = nested_value(rec.get("text") or "", e["field"])
                if v is not None:
                    gen[e["field"]] = v
    return {f: (f in gen, f in gen and S2.value_eq(gen[f], v))
            for f, v in row["arguments"].items() if f in row["tool"]["parameters"]}


def mcnemar(a, b):
    """两组在同一批键上的配对比较。a、b 是 {键: 对/错}。返回 (差（百分点）, a 对 b 错, b 对 a 错, 双侧 p, 键数)。"""
    keys = sorted(set(a) & set(b))
    only_a = sum(1 for k in keys if a[k] and not b[k])
    only_b = sum(1 for k in keys if b[k] and not a[k])
    n = only_a + only_b
    if n == 0:
        p = 1.0
    else:
        k = min(only_a, only_b)
        p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    delta = 100 * (only_a - only_b) / len(keys) if keys else float("nan")
    return delta, only_a, only_b, p, len(keys)


def ci(only_a, only_b, n):
    """差的 95% 区间（百分点）。配对差 (a − c) / n 的方差按 McNemar 区间的常用式：(a + c − (a − c)² / n) / n²。"""
    if not n:
        return (float("nan"), float("nan"))
    d = only_a - only_b
    var = (only_a + only_b - d * d / n) / (n * n)
    half = 1.96 * math.sqrt(max(var, 0.0)) * 100
    mid = 100 * d / n
    return (mid - half, mid + half)


def end_to_end_writer(group, op, ops, WE, PF):
    """金标路由的组里，操作 op 的靶子字段最后由哪个写值模块执笔（模块名；None = 基座自己的 LoRA）。
    对照与评测作业共用 worker_eval 的 writer_names / gold_route——换错组的对调只在那里的路由规则里做一次。"""
    if group not in WE.ROUTE_KEYS:
        return None
    view = dict(_op=op, _targets=[op], schema_fields=[op], answer=json.dumps({op: 1}))
    return WE.writer_names(group)[WE.gold_route(view, ops, PF, WE.ROUTE_KEYS[group])(0, None)]


def judge_gates(ops, tests, item_tests, same_off):
    """按设计稿 §七 算四道判据。tests / item_tests 的键是 "甲|乙|划分|操作"。返回 {判据: {passed, ...}}；
    passed = None 表示缺数据、无法判定。"""
    out = {}
    for split in ("TEST", "DEV"):
        t = lambda a, b, op: tests.get(f"{a}|{b}|{split}|{op}")
        g = {}
        rows = [t("EGOLD", "P0", op) for op in ops]
        g["G-E1"] = dict(passed=all(r and r["delta"] >= 5 and r["p"] < 0.05 for r in rows) if all(rows) else None,
                         detail=[dict(op=op, delta=r["delta"] if r else None, p=r["p"] if r else None) for op, r in zip(ops, rows)])
        gains, kept = [t("EGOLD", "P0", op) for op in ops], [t("SWAP", "P0", op) for op in ops]
        swap_ok = None
        if all(gains) and all(kept) and all(r["delta"] > 0 for r in gains):
            swap_ok = all(k["delta"] <= 0.5 * r["delta"] for r, k in zip(gains, kept))    # 换错后剩下的增益 ≤ 一半
        other = t("EGOLD", "P0", "其余字段")
        other_ok = None if other is None else abs(other["delta"]) <= 0.3
        off_ok = same_off["equal"] == same_off["common"] > 0
        g["G-E2"] = dict(passed=None if swap_ok is None or other_ok is None else bool(swap_ok and other_ok and off_ok),
                         swap_kept_at_most_half=swap_ok, off_equals_d0=same_off,
                         other_field_change_pp=None if other is None else other["delta"], other_within_0_3pp=other_ok)
        routed, gain = t("EPRED", "P0", "合计"), t("EGOLD", "P0", "合计")
        route_ok = None
        if routed and gain and gain["delta"] > 0:
            route_ok = routed["delta"] >= (2 / 3) * gain["delta"]
        g["G-E3"] = dict(passed=route_ok, routed_gain=None if routed is None else routed["delta"],
                         gold_gain=None if gain is None else gain["delta"])
        spec, whole = t("EGOLD", "S1", "合计"), item_tests.get(f"EPRED|P1|{split}")
        g["G-E4"] = dict(passed=None if spec is None or whole is None else bool(spec["delta"] >= 3 and whole["delta"] >= 3),
                         expert_minus_s1_pp=None if spec is None else spec["delta"],
                         epred_minus_p1_whole_pp=None if whole is None else whole["delta"])
        for name, v in g.items():
            out[f"{name}|{split}"] = v
        print(f"[{split}] 判据：" + "；".join(
            f"{name} {'通过' if v['passed'] else '不过'}" if v["passed"] is not None else f"{name} 无法判定" for name, v in g.items()))
    return out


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
    lenient = collections.defaultdict(dict)      # D0′：同上，靶子字段被写成单字段调用时取里面的值
    lenient_tests = {}                           # D0′ 对 P0 的配对检验（并入 report["tests"]）
    written = collections.defaultdict(collections.Counter)
    other = collections.defaultdict(dict)        # (组, split) → {键: 对/错}
    item = collections.defaultdict(dict)         # (组, split) → {题: 整题对/错}
    whole = collections.defaultdict(dict)        # (组, split) → {题: 金标字段全对（不计多填的字段）}，补充读数
    extra = collections.defaultdict(collections.Counter)       # (组, split) → 多填了金标里没有的 note 的题数
    events = collections.defaultdict(collections.Counter)     # (组, split) → (事件字段的类别, 是否分派) 计数
    empty = collections.defaultdict(collections.Counter)      # (组, split) → 分派后写出 0 个 token 的次数（按操作）
    unended = collections.defaultdict(collections.Counter)    # (组, split) → 没有以结束符收尾的题数
    texts = {}
    for g in groups:
        recs = load(f"{base}/EVAL/{g}/OUTPUT.jsonl")
        texts[g] = {(r["split"], r["query_id"]): r["text"] for r in recs}
        for rec in recs:
            key = (rec["split"], rec["query_id"])
            row, (tfields, ofields) = rows.get(key), targets.get(key)
            if row is None:
                continue
            hits = field_hits(rec, row)
            if g == "D0":                           # 补充读数 D0′（见 field_hits 的 unwrap）
                loose = field_hits(rec, row, unwrap=True)
                for f, op in tfields:
                    lenient[(g, key[0], op)][(key, f)] = loose[f][1]
            unended[g, key[0]]["open"] += int(not rec.get("terminated", True))
            unended[g, key[0]]["n"] += 1
            for f, op in tfields:
                k = (key, f)
                correct[(g, key[0], op)][k] = hits[f][1]
                written[(g, key[0], op)].update(written=hits[f][0])
            for f in ofields:
                other[(g, key[0])][(key, f)] = hits[f][1]
            if tfields:
                item[(g, key[0])][key] = bool(rec["result"]["semantic"])
                whole[(g, key[0])][key] = all(hits[f][1] for f in hits)
                gen = S2.parse_output(rec["text"])
                extra[g, key[0]]["n"] += 1
                extra[g, key[0]]["note"] += int(isinstance(gen, dict) and "note" in gen and "note" not in row["arguments"])
            tset = {f: op for f, op in tfields}
            for e in rec.get("events", []):
                tag = (tset.get(e["field"], "other"), bool(e["key"]))
                events[(g, key[0])][tag] += 1
                if e["key"] and not e.get("tokens"):
                    empty[(g, key[0])][tag[0]] += 1

    def acc(d):
        return (sum(d.values()) / len(d), len(d)) if d else (float("nan"), 0)

    report = dict(ops=ops, groups=groups, targets={}, other={}, item={}, events={}, gates={}, writer={})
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
    if "D0" in groups and any(lenient.values()):
        cells = []
        for split in ("DEV", "TEST"):
            for op in ops:
                a, n = acc(lenient[("D0", split, op)])
                cells.append(f"{100 * a:5.1f}%（{n}）" if n else "—")
                report["targets"][f"D0lenient|{split}|{op}"] = dict(acc=a, n=n)
        print(f"| D0′ | " + " | ".join(cells) + " |")
        for split in ("DEV", "TEST"):
            da = {k: v for o in ops for k, v in lenient[("D0", split, o)].items()}
            db = {k: v for o in ops for k, v in correct[("P0", split, o)].items()}
            if set(da) & set(db):
                delta, win, loss, p, n = mcnemar(da, db)
                lo, hi = ci(win, loss, n)
                lenient_tests[f"D0lenient|P0|{split}|合计"] = dict(delta=delta, b=win, c=loss, p=p, n=n, ci=[lo, hi])
                print(f"D0′ − P0 [{split}] 合计: {delta:+.2f}pp（95% 区间 {lo:+.2f} 到 {hi:+.2f}；b={win}, c={loss}, p={p:.3g}，n={n}）")
        print("（D0′ 是补充读数：基座在单独的上下文里不会「只写值」，仍写出一个只含该字段的调用；这里把它里面的值取出来再判。"
              "正式的 D0 按原样拼接，不取。）")

    print("\n## 二、逐级差与配对检验（每一行：前者相对后者高多少个百分点；b = 前者对后者错，c = 反之；只在两组都评过的字段上算）\n")
    pairs = [("EGOLD", "P0", "G-E1 专家有用：每个操作 ≥ 5pp 且 p < 0.05"), ("D0", "P0", "只拆任务值多少"),
             ("S1", "D0", "专门练写值值多少"), ("EGOLD", "S1", "G-E4 专化增量：合计 ≥ 3pp"), ("S1B", "S1", "补充对照：见到靶子样本的价值"),
             ("EGOLD", "S1B", "补充对照：数据相同，只差按操作分开"),
             ("EGOLD", "D0", "专化 + 练写值"), ("EPRED", "P0", "G-E3：≥ 三分之二的 E-gold 增益"),
             ("EGOLD", "SWAP", "G-E2 换错：该操作至少丢掉一半增益"), ("SWAP", "P0", "换错后还剩多少"),
             ("OFF", "D0", "G-E2 关掉：应等于 D0"),
             ("EPRED", "P1", "靶子字段：同样的数据与预算，分派写值对一次写完；整题那两行 ← G-E4 整题 ≥ 3pp"),
             ("S1B", "P1", "补充对照：同样的数据与预算，不分操作"), ("EGOLD", "P1", "补充：专家对同预算纯 LoRA（靶子字段）")]
    tests, item_tests = {}, {}
    for a, b, what in pairs:
        if a in groups and b in groups:
            for split in ("DEV", "TEST"):
                for op in ops + ["合计", "其余字段"]:
                    if op == "其余字段":
                        da, db = other[(a, split)], other[(b, split)]
                    else:
                        da = {k: v for o in (ops if op == "合计" else [op]) for k, v in correct[(a, split, o)].items()}
                        db = {k: v for o in (ops if op == "合计" else [op]) for k, v in correct[(b, split, o)].items()}
                    if not (set(da) & set(db)):
                        continue
                    delta, win, loss, p, n = mcnemar(da, db)
                    lo, hi = ci(win, loss, n)
                    tests[f"{a}|{b}|{split}|{op}"] = dict(delta=delta, b=win, c=loss, p=p, n=n, ci=[lo, hi])
                    if op in ("合计", "其余字段") or len(ops) == 1:
                        print(f"{a} − {b} [{split}] {op}: {delta:+.2f}pp（95% 区间 {lo:+.2f} 到 {hi:+.2f}；b={win}, c={loss}, p={p:.3g}，n={n}）　← {what}")
                if a == "EPRED" and b == "P1":
                    delta, win, loss, p, n = mcnemar(item[(a, split)], item[(b, split)])
                    lo, hi = ci(win, loss, n)
                    item_tests[f"{a}|{b}|{split}"] = dict(delta=delta, b=win, c=loss, p=p, n=n, ci=[lo, hi])
                    print(f"{a} − {b} [{split}] 整题正确率: {delta:+.2f}pp（95% 区间 {lo:+.2f} 到 {hi:+.2f}；b={win}, c={loss}, p={p:.3g}，n={n}）　← G-E4 整题：≥ 3pp")
                    delta, win, loss, p, n = mcnemar(whole[(a, split)], whole[(b, split)])
                    lo, hi = ci(win, loss, n)
                    item_tests[f"{a}|{b}|{split}|字段全对"] = dict(delta=delta, b=win, c=loss, p=p, n=n, ci=[lo, hi])
                    print(f"{a} − {b} [{split}] 金标字段全对（不计多填）: {delta:+.2f}pp（95% 区间 {lo:+.2f} 到 {hi:+.2f}；b={win}, c={loss}, p={p:.3g}，n={n}）　← 补充读数")
    for key, v in tests.items():                     # 合计行另存逐操作的差，判据里逐操作比
        a, b, split, op = key.split("|")
        if op == "合计":
            v["by_op"] = {o: tests.get(f"{a}|{b}|{split}|{o}", {}).get("delta") for o in ops}
    report["tests"] = {k: {x: (round(y, 4) if isinstance(y, float) else y) for x, y in v.items()}
                       for k, v in {**lenient_tests, **tests}.items()}
    report["item_tests"] = item_tests

    print("\n## 三、其余字段（不该被分派影响的）与整题正确率（含靶子字段的题）\n")
    print("| 组 | 其余字段 DEV | 其余字段 TEST | 整题 DEV | 整题 TEST | 金标字段全对（不计多填）DEV / TEST | 多填 note DEV / TEST | 没有收尾的题 DEV / TEST |")
    print("|---|---|---|---|---|---|---|---|")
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
        cells.append(" / ".join(f"{100 * acc(whole[(g, s)])[0]:5.1f}%" for s in ("DEV", "TEST")))
        report["whole_fields"] = report.get("whole_fields", {})
        report["whole_fields"][g] = {s: dict(zip(("acc", "n"), acc(whole[(g, s)]))) for s in ("DEV", "TEST")}
        cells.append(" / ".join(f"{extra[(g, s)]['note']}/{extra[(g, s)]['n']}" for s in ("DEV", "TEST")))
        report["note_filled"] = report.get("note_filled", {})
        report["note_filled"][g] = {s: dict(extra[(g, s)]) for s in ("DEV", "TEST")}
        cells.append(f"{unended[(g, 'DEV')]['open']} / {unended[(g, 'TEST')]['open']}")
        report["unterminated"] = report.get("unterminated", {})
        report["unterminated"][g] = {s: dict(unended[(g, s)]) for s in ("DEV", "TEST")}
        print(f"| {g} | " + " | ".join(cells) + " |")
    for key, c in sorted(events.items()):
        report["events"]["|".join(key)] = {f"{k[0]}|{'派' if k[1] else '不派'}": v for k, v in c.items()}
    if report["events"]:
        print("\n分派情况（事件 = 基座写完某个字段的冒号）：")
        for key, c in sorted(events.items()):
            print(f"  {key[0]} [{key[1]}] " + "  ".join(f"{k[0]}·{'派' if k[1] else '不派'}={v}" for k, v in sorted(c.items())))
    empties = {"|".join(k): dict(v) for k, v in empty.items()}
    report["empty_expert_output"] = empties
    print("\n专家写出空值（0 个 token，由基座接着写——不设回退，这里单独列出）：", empties or "无")

    same_off = dict(common=0, equal=0)
    if "OFF" in groups and "D0" in groups:
        common = sorted(set(texts["OFF"]) & set(texts["D0"]))
        same_off = dict(common=len(common), equal=sum(texts["OFF"][k] == texts["D0"][k] for k in common))
    report["off_equals_d0"] = same_off
    print(f"关掉（OFF）与 D0 逐字相同的题：{same_off['equal']}/{same_off['common']}")
    final = f"{base}/S20270211_B0/FINAL_DEV.jsonl"
    if "P0" in groups and os.path.exists(final):
        dev = {("DEV", r["query_id"]): r["text"] for r in load(final)}
        common = sorted(set(dev) & set(texts["P0"]))
        same = sum(dev[k] == texts["P0"][k] for k in common)
        report["p0_equals_final_dev"] = dict(common=len(common), equal=same)
        print(f"一致性检查：P0 评测输出与 B0 训练作业的 FINAL_DEV 同题逐字相同 {same}/{len(common)}")

    for split in ("DEV", "TEST"):
        names = [g for g in ("B0", "E1", "E2", "S1", "S1B") if os.path.exists(f"{base}/{g}/{g}_WRITER_{split}.jsonl")]
        if not names:
            continue
        print()
        print(f"## 四、单独验收（{split}）：各写值模块在单独的上下文里只写这一格")
        print()
        print("| 写值模块 | " + " | ".join(ops) + " |")
        print("|---|" + "---|" * len(ops))
        table = {}
        for g in names:
            cells = []
            rs_all = load(f"{base}/{g}/{g}_WRITER_{split}.jsonl")
            for op in ops:
                rs = [r for r in rs_all if r["op"] == op]
                a = sum(int(bool(r["correct"])) for r in rs) / len(rs) if rs else float("nan")
                table[(g, op)] = {(r["query_id"], r["field"]): bool(r["correct"]) for r in rs}
                cells.append(f"{100 * a:5.1f}%（{len(rs)}）" if rs else "—")
                report["writer"][f"{g}|{split}|{op}"] = dict(acc=a, n=len(rs))
            print(f"| {g} | " + " | ".join(cells) + " |")
        for g in [x for x in names if x != "B0"]:
            for op in ops:
                if table.get(("B0", op)) and table.get((g, op)):
                    delta, win, loss, pv, n = mcnemar(table[(g, op)], table[("B0", op)])
                    print(f"{g} 对 B0 写值 [{split} / {op}]：{delta:+.1f}pp，b={win}, c={loss}, p={pv:.3g}")
                    report["writer"][f"{g}|{split}|{op}"]["vs_b0_writer"] = dict(delta=delta, b=win, c=loss, p=pv, n=n)
        # 交叉核对：金标路由的组，端到端写对的数量不应超过"实际执笔的那个写值模块"单独验收的数量。
        # 写值模块的对照与评测作业共用同一份函数（worker_eval.writer_names / gold_route），不在这里另写一遍。
        from operation_expert import worker_eval as WE
        print("\n交叉核对（端到端 / 执笔模块的单独验收；端到端高于单独验收就是接线有问题）：")
        cross = {}
        for g in groups:
            if g not in WE.ROUTE_KEYS:
                continue
            for op in ops:
                who = end_to_end_writer(g, op, ops, WE, PF)
                got = correct.get((g, split, op))
                if not got:
                    continue
                n_ok = sum(got.values())
                if who is None:
                    bound, label = 0, "基座自己（没练过写值）"
                else:
                    b = report["writer"].get(f"{who}|{split}|{op}")
                    if not b:
                        continue
                    bound, label = round(b["acc"] * b["n"]), who
                # 同一个提示词在两次运行里偶尔会在近似平局的 token 上翻转（见到过 1 处），所以允许多 1 个
                flag = "" if n_ok <= bound + 1 else "  ← 超过上限 1 个以上，有问题"
                print(f"  {g} 的 {op} 字段由 {label} 写：端到端 {n_ok} / {len(got)}，单独验收 {bound} / {len(got)}{flag}")
                cross[f"{g}|{split}|{op}"] = dict(writer=who, end_to_end=n_ok, n=len(got), isolated=bound,
                                                  excess=n_ok - bound, ok=n_ok <= bound + 1)
        report["cross_check"] = cross

    print("\n## 五、判据（设计稿 §七；TEST 为主，DEV 并列）")
    report["gates"] = judge_gates(ops, tests, item_tests, same_off)

    out = f"{base}/D5_READOUT.json"
    json.dump(report, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n已写", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/data/OP17_MINIMAL")
