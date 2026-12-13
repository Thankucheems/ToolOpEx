"""D5 第 2 步：按事先写定的规则定靶子操作（本地，只读，无 GPU）。

输入：
  --dev  B0 在自然开发集上的输出（worker_b0 的 FINAL_DEV.jsonl）
  --sel  B0 在构造选靶集上的输出目录（minimal_probe.py --configs b0 --battery CONSTRUCT_sel.jsonl 的 --out 目录）
规则（设计稿 §五、§十二，写于测量之前）：
  候选 = §五的五个操作；在构造选靶集上（每个操作 96 个字段）"被考察字段正确率"落在 30%–92% 的算在带内；
  在带内的多于两个时，按选靶集上的错误数从多到少取前两个；一个都没有时不写 TARGETS.json，停下来报告。
  自然开发集上的数字并列报告（规则标注、字段少、单位换算与两数四则有巧合误标），不参与决定。
输出：TARGETS_DECISION.json（全部数字与决定）；在带内的候选有 1–2 个时写 TARGETS.json。
用法：python output/temp_scripts/d5_select.py [--dev 路径] [--sel 目录] [--out 目录]
（--out 缺省 data/OP17_MINIMAL；试跑时指到别处，免得用非 B0 的输出覆盖正式的 TARGETS.json。）
"""
import collections
import json
import os
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
sys.path.insert(0, ROOT + "/output/temp_scripts")
from operation_expert import profile as PF
import d5_targets

OUT = ROOT + "/data/OP17_MINIMAL"
LOW, HIGH = d5_targets.LOW, d5_targets.HIGH


def main(dev, sel, out_dir=OUT):
    global OUT
    OUT = out_dir
    dev = dev or f"{OUT}/S20270211_B0/FINAL_DEV.jsonl"
    sel = sel or f"{OUT}/B0_SEL"
    natural, rows = {}, []
    if dev and os.path.exists(dev):                # 自然开发集上的数字只是并列报告；B0 的 DEV 输出还没出来时可以先不定这一项
        rows = [json.loads(line) for line in open(f"{ROOT}/data/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")]
        outputs = {json.loads(line)["query_id"]: json.loads(line) for line in open(dev, encoding="utf-8")}
        assert len(outputs) == len(rows), (len(outputs), len(rows))
        natural = {t["op"]: t for t in d5_targets.measure(rows, outputs)}
    records = [json.loads(line) for line in open(f"{sel}/b0_BATTERY.jsonl", encoding="utf-8")]
    by = collections.defaultdict(list)
    for r in records:
        by[r["_op"]].append(r)
    constructed = {}
    for op in PF.SELECTABLE:
        rs = by[op]
        solved = sum(1 for r in rs if r["target"])
        variants = collections.OrderedDict()
        for r in sorted(rs, key=lambda r: r["_variant"]):
            v = variants.setdefault(r["_variant"], [0, 0])
            v[0] += int(bool(r["target"]))
            v[1] += 1
        constructed[op] = dict(n=len(rs), correct=solved, accuracy=round(solved / len(rs), 4) if rs else None,
                               item_correct=sum(1 for r in rs if r["semantic"]), valid=sum(1 for r in rs if r["valid"]),
                               controls=f"{sum(r['controls'] for r in rs)}/{sum(r['n_controls'] for r in rs)}",
                               note_filled=sum(1 for r in rs if r["note_filled"]),
                               by_variant={k: v[0] for k, v in variants.items()},
                               by_variant_n={k: v[1] for k, v in variants.items()})
    band = [op for op in PF.SELECTABLE if constructed[op]["accuracy"] is not None
            and LOW <= constructed[op]["accuracy"] <= HIGH]
    band.sort(key=lambda op: constructed[op]["accuracy"])            # 错得最多的在前
    chosen = band[:2]

    print(f"选靶测量：构造选靶集（{len(records)} 题）与自然开发集（{len(rows)} 题）；规则：选靶集上正确率在 {LOW:.0%}–{HIGH:.0%} 之间\n")
    print(f"{'操作':16s} {'选靶集正确率':>12s} {'整题':>8s} {'合法':>6s} {'对照字段':>10s} {'多填note':>7s}   {'自然DEV正确率':>12s} {'自然字段':>7s}")
    for op in PF.SELECTABLE:
        c, n = constructed[op], natural.get(op)
        acc = f"{100 * c['accuracy']:5.1f}%（{c['correct']}/{c['n']}）" if c["n"] else "—"
        nat = f"{100 * n['accuracy']:5.1f}%" if n else "—"
        print(f"{op:16s} {acc:>12s} {c['item_correct']:4d}/{c['n']:<3d} {c['valid']:6d} {c['controls']:>10s} {c['note_filled']:7d}   {nat:>12s} {str(n['dev_fields']) if n else '—':>7s}")
    print("\n选靶集上按细类（正确数 / 题数）：")
    for op in PF.SELECTABLE:
        c = constructed[op]
        print(f"  {op:14s} " + "  ".join(f"{k}={c['by_variant'][k]}/{c['by_variant_n'][k]}" for k in c["by_variant"]))
    print("\n错例（选靶集，每个操作最多 3 条：请求 | 字段 金标 → 模型）：")
    for op in PF.SELECTABLE:
        shown = 0
        for r in by[op]:
            if not r["target"] and shown < 3:
                shown += 1
                print(f"  [{op}/{r['_variant']}] {r['query_id']} 金标 {r['target_gold']} → 模型 {r['target_gen']} | 输出 {r['text'][:110]!r}")
    print(f"\n在带内的候选（按错误数从多到少）：{band or '无'}")
    print(f"选定的靶子操作：{chosen if chosen else '无——不写 TARGETS.json，停下来报告'}")
    decision = dict(rule=dict(low=LOW, high=HIGH, note="选靶集上的被考察字段正确率；自然开发集数字不参与决定"),
                    dev_output=dev, sel_dir=sel, constructed=constructed, natural=natural, band=band, chosen=chosen)
    json.dump(decision, open(f"{OUT}/TARGETS_DECISION.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if chosen:
        targets = dict(ops=chosen, files=dict(train="CONSTRUCT_train.jsonl", val="CONSTRUCT_val.jsonl", test="CONSTRUCT_test.jsonl"),
                       decision="TARGETS_DECISION.json")
        json.dump(targets, open(f"{OUT}/TARGETS.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已写 TARGETS.json：", targets["ops"])
    return 0 if chosen else 1


if __name__ == "__main__":
    a = sys.argv[1:]
    raise SystemExit(main(a[a.index("--dev") + 1] if "--dev" in a else "", a[a.index("--sel") + 1] if "--sel" in a else "",
                          a[a.index("--out") + 1] if "--out" in a else OUT))
