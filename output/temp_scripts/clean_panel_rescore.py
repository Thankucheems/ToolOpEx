"""D1+D2：既有各格在干净面板上的重评（本地，无 GPU，只读历史输出）。

子集：full（DEV 全 4140）/ clean（DEV_CLEAN 3833）/ core（clean 中去掉 knowledge_declared 打标题）/
      excluded（被面板排除的 307 题，仅作诊断）。
口径：v1（冻结旧口径，取自文件）/ v2（采用口径）/ L3（v2 + 惯例等价附注）。
另给：O 格逐类值错误、残余失败的家族集中度、家族宏平均、A 格失败分解。
"""
import collections
import json
import re
import sys

ROOT = r"D:/Project/PaperMaker/Tool-Use Agent Research/ToolOpEx"
sys.path.insert(0, ROOT + "/repo")
from operation_pyramid import scoring_v2 as S2
from operation_pyramid.taxonomy import classify_v2, query_numbers

DATA = ROOT + "/data"
RUNS = DATA + "/OP13_MULTI_SEED"
SEEDS = ("S20270211", "S20270225", "S20270301", "S20270315")
CELLS = {"A": "FINAL_DEV.jsonl", "E": "E_DEV.jsonl", "F": "F_DEV.jsonl",
         "G": "PLAN_G_DEV.jsonl", "O": "PLAN_O_DEV.jsonl"}
METRICS = ("v1", "v2", "l4")


def main():
    gold = {json.loads(l)["query_id"]: json.loads(l) for l in open(DATA + "/CYCLE3_DATA/DEV.jsonl", encoding="utf-8")}
    judge = json.load(open(DATA + "/CYCLE3_DATA/DEV_JUDGMENT.json", encoding="utf-8"))
    subsets = {
        "full": set(gold),
        "clean": {q for q, j in judge.items() if j["keep"]},
        "core": {q for q, j in judge.items() if j["keep"] and not j["knowledge"]},
        "knowledge": {q for q, j in judge.items() if j["keep"] and j["knowledge"]},
        "excluded": {q for q, j in judge.items() if not j["keep"]},
    }
    subsets["core"] = {q for q in subsets["core"] if not judge[q]["unit_undeclared"]}
    subsets["flags"] = set.union(subsets["knowledge"], {q for q, j in judge.items() if j["keep"] and j["unit_undeclared"]})
    sizes = {k: len(v) for k, v in subsets.items()}
    out = {"sizes": sizes, "cells": {}, "o_class": {}, "o_family": {}, "macro": {}, "a_decomp": {}}
    per = {}                                    # per[arm][cell][qid] = [(v1, v2, l3)] * 4 seeds
    for arm in ("shared", "experts"):
        per[arm] = {}
        for cell, fn in CELLS.items():
            acc = collections.defaultdict(lambda: [0, 0, 0])
            per[arm][cell] = {}
            for s in SEEDS:
                for line in open(f"{RUNS}/{s}_{arm}/{fn}", encoding="utf-8"):
                    r = json.loads(line)
                    qid = r["query_id"]
                    if qid in per[arm][cell]:
                        pass
                    rec = gold[qid]
                    text = r["stream"]["text"] if "stream" in r else r["text"]
                    res = S2.evaluate(text, rec["arguments"], rec["tool"]["parameters"])
                    v = (int(r["result"]["semantic"]), int(res["semantic"]), int(res["semantic_conv_l4"]))
                    per[arm][cell].setdefault(qid, []).append(v)
                    for name, ids in subsets.items():
                        if qid in ids:
                            a = acc[name]
                            a[0] += v[0]; a[1] += v[1]; a[2] += v[2]
            out["cells"][f"{arm}_{cell}"] = {name: {m: round(a[i] / 4, 1) for i, m in enumerate(METRICS)}
                                             for name, a in acc.items()}

    print("子集规模：", sizes)
    print("\n语义正确数（4 种子均值）与正确率：v1=冻结旧口径  v2=采用口径  L4=惯例附注全梯（表达式/布尔/大小写/空白）")
    for name in ("full", "clean", "core", "excluded"):
        n = sizes[name]
        print(f"\n[{name}] n={n}")
        print(f"  {'格':2s} {'臂':8s} {'v1':>16s} {'v2':>16s} {'L4':>16s}")
        for cell in "AEFGO":
            for arm in ("shared", "experts"):
                d = out["cells"][f"{arm}_{cell}"][name]
                f = lambda m: f"{d[m]:7.1f} ({100*d[m]/n:5.2f}%)"
                print(f"  {cell:2s} {arm:8s} {f('v1'):>16s} {f('v2'):>16s} {f('l4'):>16s}")

    # O 格逐类值错误（金标字段的 taxonomy 类别；字段级规范化相等）
    for arm in ("shared", "experts"):
        for name in ("full", "clean"):
            fc, wc = collections.Counter(), collections.Counter()
            items_wrong = 0
            for s in SEEDS:
                for line in open(f"{RUNS}/{s}_{arm}/PLAN_O_DEV.jsonl", encoding="utf-8"):
                    r = json.loads(line)
                    qid = r["query_id"]
                    if qid not in subsets[name]:
                        continue
                    rec = gold[qid]
                    gen = S2.parse_output(r["text"]) or {}
                    qnums = query_numbers(rec["query"])
                    bad = 0
                    for f, v in rec["arguments"].items():
                        spec = rec["tool"]["parameters"].get(f, {})
                        if not isinstance(spec, dict):
                            continue
                        cls = classify_v2(f, v, spec, rec["query"], qnums)
                        fc[cls] += 1
                        if not (f in gen and S2.norm_eq(gen[f], v)):
                            wc[cls] += 1
                            bad += 1
                    items_wrong += int(bad > 0)
            tot = sum(wc.values())
            out["o_class"][f"{arm}_{name}"] = {c: dict(fields=fc[c] / 4, wrong=wc[c] / 4,
                                                       err=round(100 * wc[c] / fc[c], 2) if fc[c] else None)
                                               for c in fc}
            print(f"\nO 格逐类值错误 [{arm} / {name}]：含错值字段的问题 {items_wrong/4:.1f}/run，错值字段 {tot/4:.1f}/run")
            for c in sorted(fc, key=lambda x: -wc[x]):
                if wc[c]:
                    print(f"    {c:18s} 错 {wc[c]/4:6.1f}/{fc[c]/4:6.0f} = {100*wc[c]/fc[c]:5.1f}%   占错值 {100*wc[c]/tot:5.1f}%")

    # 残余失败的家族集中度、家族宏平均、A 格失败分解（clean）
    fam_tot = collections.Counter(gold[q]["family_id"] for q in subsets["clean"])
    for arm in ("shared", "experts"):
        for cell in "AO":
            fam_fail = collections.Counter()
            macro = []
            for si, s in enumerate(SEEDS):
                correct_by_fam = collections.Counter()
                for qid in subsets["clean"]:
                    v = per[arm][cell][qid][si]
                    fam = gold[qid]["family_id"]
                    correct_by_fam[fam] += v[1]
                    if v[1] == 0:
                        fam_fail[fam] += 1
                macro.append(sum(correct_by_fam[f] / n for f, n in fam_tot.items()) / len(fam_tot) * 100)
            fails = sum(fam_fail.values()) / 4
            top = fam_fail.most_common()
            out["o_family"][f"{arm}_{cell}"] = dict(
                fails_per_run=round(fails, 1), families=len(fam_fail),
                top1=top[0], top20_share=round(100 * sum(v for _, v in top[:20]) / sum(fam_fail.values()), 1),
                top10=top[:10])
            out["macro"][f"{arm}_{cell}"] = round(sum(macro) / len(macro), 2)
            print(f"\n[{arm} / {cell} / clean v2] 残余失败 {fails:.1f} 题/run，分布在 {len(fam_fail)} 个家族；"
                  f"Top-1 {top[0][0]}({top[0][1]/4:.1f}) 占 {100*top[0][1]/sum(fam_fail.values()):.1f}%，"
                  f"Top-20 占 {out['o_family'][f'{arm}_{cell}']['top20_share']}%；家族宏平均 {out['macro'][f'{arm}_{cell}']}%")
            print("    Top-8:", ", ".join(f"{f}({n/4:.1f})" for f, n in top[:8]))
        # A 格失败分解（clean）
        dec = collections.Counter()
        for s in SEEDS:
            for line in open(f"{RUNS}/{s}_{arm}/FINAL_DEV.jsonl", encoding="utf-8"):
                r = json.loads(line)
                qid = r["query_id"]
                if qid not in subsets["clean"]:
                    continue
                rec = gold[qid]
                schema = rec["tool"]["parameters"]
                raw = S2.parse_output(r["stream"]["text"] if "stream" in r else r["text"])
                if raw is None:
                    dec["invalid"] += 1
                    continue
                proc = S2.program_layer(raw, schema)
                if S2.score_semantic(proc, rec["arguments"], schema):
                    continue
                g = proc
                ex = any(f not in rec["arguments"] for f in g)
                mi = any(f not in g for f in rec["arguments"])
                wr = any(f in g and not S2.norm_eq(g[f], v) for f, v in rec["arguments"].items())
                dec[{(1, 0, 0): "extra", (0, 1, 0): "missing", (0, 0, 1): "wrong", (0, 0, 0): "equiv"}.get(
                    (ex, mi, wr), "mixed")] += 1
        out["a_decomp"][arm] = {k: round(v / 4, 1) for k, v in dec.items()}
        print(f"[{arm} / A / clean v2] 失败分解：{out['a_decomp'][arm]}")

    # O 格 clean 残余值错误的解剖：表面归一化（空白/引号/Unicode）vs 近似抄错 vs 长串 vs 替换
    import difflib
    import unicodedata
    print("\nO 格 clean 残余错值字段解剖（4 种子合计/run）")
    out["o_anatomy"] = {}
    for arm in ("shared", "experts"):
        kind = collections.Counter()
        samples = collections.defaultdict(list)
        by_fam = collections.Counter()
        for s in SEEDS:
            for line in open(f"{RUNS}/{s}_{arm}/PLAN_O_DEV.jsonl", encoding="utf-8"):
                r = json.loads(line)
                qid = r["query_id"]
                if qid not in subsets["clean"]:
                    continue
                rec = gold[qid]
                gen = S2.parse_output(r["text"]) or {}
                for f, v in rec["arguments"].items():
                    if f not in gen or S2.norm_eq(gen[f], v):
                        continue
                    a, b = json.dumps(gen[f], ensure_ascii=False), json.dumps(v, ensure_ascii=False)
                    norm = lambda t: re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t)).strip().strip("'\"")
                    if norm(a) == norm(b):
                        k = "surface_normalization"
                    elif not isinstance(v, (dict, list)) and isinstance(v, str) and len(v) >= 80:
                        k = "long_value"
                    elif isinstance(v, str) and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8:
                        k = "near_miss_copy"
                    elif isinstance(v, str) and a.casefold() != b.casefold() and a.lower().replace(" ", "") == b.lower().replace(" ", ""):
                        k = "surface_normalization"
                    else:
                        k = "substitution_or_type"
                    kind[k] += 1
                    by_fam[rec["family_id"]] += 1
                    if len(samples[k]) < 6:
                        samples[k].append((rec["family_id"][:24], f[:18], a[:70], b[:70], rec["query"][:80]))
        tot = sum(kind.values()) / 4
        out["o_anatomy"][arm] = dict(per_run={k: round(v / 4, 1) for k, v in kind.items()},
                                     top_fams=[(f, round(n / 4, 1)) for f, n in by_fam.most_common(10)])
        print(f"  [{arm}] 错值字段 {tot:.1f}/run：", {k: f"{v/4:.1f} ({100*v/sum(kind.values()):.0f}%)" for k, v in kind.most_common()})
        print("     Top 家族:", ", ".join(f"{f}({n/4:.1f})" for f, n in by_fam.most_common(8)))
        for k in kind:
            print(f"     · {k}:")
            for fam, f, a, b, q in samples[k][:5]:
                print(f"         {fam:24s} {f:18s} gen={a}")
                print(f"         {'':24s} {'':18s} gold={b}   | {q}")
    json.dump(out, open(RUNS + "/RESCORE_V2_CLEAN.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
